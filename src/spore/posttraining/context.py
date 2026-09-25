"""Reusable cell-context target lookup and supervision losses."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


class ContextTargetStore:
    """Resolve each cell ID to a deduplicated context target vector."""

    def __init__(self, embedding_dir: str | Path, cell_map_path: str | Path):
        embedding_root = Path(embedding_dir)
        self.embeddings = np.load(embedding_root / "context_embeddings.npy", mmap_mode="r")
        index = json.loads(
            (embedding_root / "context_embedding_index.json").read_text(encoding="utf-8")
        )
        index_by_id = {str(row["context_id"]): int(row["row"]) for row in index}
        cell_map = pd.read_csv(cell_map_path, dtype={"soma_joinid": str})
        required = {"soma_joinid", "joint_context_id"}
        missing = required.difference(cell_map.columns)
        if missing:
            raise ValueError(f"Context cell map is missing columns: {sorted(missing)}")
        self.targets: dict[str, tuple[str, int]] = {}
        for row in cell_map.itertuples(index=False):
            cell_id = str(row.soma_joinid)
            context_id = str(row.joint_context_id)
            if context_id not in index_by_id:
                raise ValueError(f"Cell {cell_id} references unknown context {context_id}")
            self.targets[cell_id] = (context_id, index_by_id[context_id])
        if len(self.targets) != len(cell_map):
            raise ValueError("Context cell map contains duplicate soma_joinid values")
        if self.embeddings.ndim != 2 or self.embeddings.shape[0] != len(index):
            raise ValueError("Context embedding matrix and index have inconsistent shapes")
        self.bank: torch.Tensor | None = None
        self.bank_rows: dict[str, int] | None = None

    def prepare_bank(self, context_ids: list[str], artifact_path: str | Path | None = None) -> str:
        """Freeze the unique training-context candidates for this run."""
        self.bank, self.bank_rows, checksum = build_context_bank(context_ids, self, artifact_path)
        return checksum

    def compute_loss(
        self, predicted: torch.Tensor, targets: torch.Tensor, context_ids: list[str],
        loss_type: str = "bank", temperature: float = 0.07,
    ) -> torch.Tensor:
        if loss_type == "bank":
            if self.bank is None or self.bank_rows is None:
                raise ValueError("prepare_bank must be called before bank context loss")
            rows = torch.tensor([self.bank_rows[context_id] for context_id in context_ids],
                                dtype=torch.long, device=predicted.device)
            return context_bank_loss(predicted, self.bank, rows, temperature)
        return context_loss(predicted, targets, context_ids, loss_type, temperature)

    def lookup(self, cell_id: str) -> tuple[str, np.ndarray]:
        try:
            context_id, row = self.targets[str(cell_id)]
        except KeyError as exc:
            raise KeyError(f"Cell {cell_id!r} is missing from the context cell map") from exc
        return context_id, np.asarray(self.embeddings[row], dtype=np.float32)


def context_loss(
    predicted: torch.Tensor,
    targets: torch.Tensor,
    context_ids: list[str],
    loss_type: str,
    temperature: float,
) -> torch.Tensor:
    """Compute cosine or multi-positive context supervision."""
    predicted = F.normalize(predicted, dim=-1)
    targets = F.normalize(targets, dim=-1)
    if loss_type == "cosine":
        return (1.0 - (predicted * targets).sum(dim=-1)).mean()
    if loss_type != "multi_positive":
        raise ValueError(f"Unknown context loss {loss_type!r}")
    if temperature <= 0:
        raise ValueError("context_temperature must be positive")
    similarities = predicted @ targets.T / temperature
    positive_mask = torch.tensor(
        [[left == right for right in context_ids] for left in context_ids],
        dtype=torch.bool,
        device=predicted.device,
    )
    positive_logits = similarities.masked_fill(~positive_mask, float("-inf"))
    return -(
        torch.logsumexp(positive_logits, dim=1)
        - torch.logsumexp(similarities, dim=1)
    ).mean()


def context_batch_activity(context_ids: list[str], loss_type: str) -> tuple[int, int]:
    """Return anchors with a non-degenerate Context objective and total anchors.

    The current multi-positive objective includes the diagonal as a positive.
    It is therefore exactly zero for a batch whose members all have the same
    context ID (including a trailing batch of one).  This helper deliberately
    measures *batch-level contrast availability*, rather than treating a
    final ``-0.0`` scalar as evidence about a whole epoch.
    """
    total = len(context_ids)
    if loss_type == "cosine":
        return total, total
    if loss_type == "bank":
        return total, total
    if loss_type != "multi_positive":
        raise ValueError(f"Unknown context loss {loss_type!r}")
    active = sum(any(other != context_id for other in context_ids) for context_id in context_ids)
    return active, total


def build_context_bank(
    context_ids: list[str],
    store: ContextTargetStore,
    artifact_path: str | Path | None = None,
) -> tuple[torch.Tensor, dict[str, int], str]:
    """Materialize the fixed context candidate bank for the bank loss.

    ``context_ids`` are the per-cell context IDs of the post-training split's
    training part.  The bank holds exactly one frozen L2-normalized embedding
    per unique training context, so the candidate set does not depend on
    microbatch size or gradient accumulation.  Returns ``(bank,
    row_by_context_id, sha256)``; when ``artifact_path`` is given, the
    context-ID→row mapping and checksum are persisted as JSON next to the run.
    """
    unique = sorted(set(context_ids))
    if not unique:
        raise ValueError("context bank requires at least one training context")
    # ContextTargetStore keys targets by cell ID; invert to context-ID rows.
    row_of_context: dict[str, int] = {}
    for context_id, row in store.targets.values():
        row_of_context.setdefault(context_id, row)
    missing = [context_id for context_id in unique if context_id not in row_of_context]
    if missing:
        raise ValueError(f"Training contexts missing from the context store: {missing[:10]}")
    rows = np.stack(
        [
            np.asarray(store.embeddings[row_of_context[context_id]], dtype=np.float32)
            for context_id in unique
        ]
    )
    bank = F.normalize(torch.from_numpy(rows), p=2, dim=-1, eps=1e-12)
    row_by_context = {context_id: row for row, context_id in enumerate(unique)}
    checksum = hashlib.sha256(np.ascontiguousarray(bank.numpy()).tobytes()).hexdigest()
    if artifact_path is not None:
        artifact = {
            "schema": "spore.context-bank.v1",
            "n_train_cells": len(context_ids),
            "n_contexts": len(unique),
            "bank_dim": int(bank.shape[1]),
            "sha256": checksum,
            "context_id_to_row": row_by_context,
        }
        Path(artifact_path).write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    return bank, row_by_context, checksum


def context_bank_loss(
    predicted: torch.Tensor,
    bank: torch.Tensor,
    target_rows: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """InfoNCE against the fixed bank, in cross-entropy (log-sum-exp) form.

    ``predicted`` rows are L2-normalized projector outputs, ``bank`` is the
    frozen normalized candidate matrix, and ``target_rows`` is each anchor's
    bank row index.  This equals
    ``-log exp(cos(pred, bank[target])/tau) / sum_u exp(cos(pred, bank[u])/tau)``
    averaged over the batch.
    """
    if temperature <= 0:
        raise ValueError("context_temperature must be positive")
    predicted = F.normalize(predicted, dim=-1)
    bank = F.normalize(bank.to(device=predicted.device, dtype=predicted.dtype), dim=-1)
    logits = predicted @ bank.T / temperature
    return F.cross_entropy(logits, target_rows.to(device=predicted.device))
