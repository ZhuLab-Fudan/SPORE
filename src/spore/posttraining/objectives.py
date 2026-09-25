"""Shared post-training objective composition.

Context-specific implementations live in :mod:`spore.posttraining.context` and
GenePT primitives in :mod:`spore.posttraining.gene`.  This module re-exports
the historical context symbols and hosts :func:`semantic_branch_loss`, the
single composition entry point for the three-branch (cell / context / gene
semantic) SPORE objective.  Its semantics mirror the reviewed Geneformer
inline training loop: ``cell_loss_weight * cell_loss`` plus
``context_weight * context_loss`` plus a linearly ramped GenePT term.

The function is backbone-agnostic: callers encode cells, run their own
projectors, and pass tensors in.  The historical path remains importable
because existing adapters and experiment scripts use it.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from .context import ContextTargetStore, context_bank_loss, context_loss
from .gene import NormalizedCosineRegressionLoss

__all__ = ["ContextTargetStore", "context_loss", "semantic_branch_loss"]


def semantic_branch_loss(
    cell_loss: torch.Tensor,
    *,
    cell_loss_weight: float = 1.0,
    context_predicted: torch.Tensor | None = None,
    context_targets: torch.Tensor | None = None,
    context_ids: list[str] | None = None,
    context_loss_type: str = "none",
    context_weight: float = 0.1,
    context_temperature: float = 0.07,
    context_bank: torch.Tensor | None = None,
    context_bank_rows: torch.Tensor | None = None,
    genept_predicted: torch.Tensor | None = None,
    genept_targets: torch.Tensor | None = None,
    genept_mask: torch.Tensor | None = None,
    genept_lambda_max: float = 0.05,
    genept_ramp_steps: int = 1,
    step: int = 1,
    gene_relational_lambda: float = 0.0,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Combine the cell, context, and gene semantic branches into one loss.

    The context branch is active when ``context_predicted`` is not None and the
    gene semantic branch when ``genept_predicted`` is not None; disabled
    branches contribute exactly nothing and log ``None``.  With
    ``context_loss_type="bank"`` the context term is InfoNCE against the fixed
    candidate bank (``context_bank`` plus each anchor's ``context_bank_rows``);
    the ``multi_positive``/``cosine`` paths are unchanged.  The GenePT weight
    ramps linearly as ``genept_lambda_max * min(1, step / genept_ramp_steps)``.
    ``gene_relational_lambda`` adds the optional gene-gene relational term on
    the masked predicted/target Gram matrices.  Returns ``(total_loss, logs)``
    with detached scalar logs keyed ``cell_loss``, ``context_loss``,
    ``genept_loss``, ``genept_mean_cosine``, ``genept_n_valid``.
    """
    total = cell_loss_weight * cell_loss
    logs: dict[str, Any] = {
        "cell_loss": float(cell_loss.detach().cpu()),
        "context_loss": None,
        "genept_loss": None,
        "genept_mean_cosine": None,
        "genept_n_valid": None,
    }
    if context_predicted is not None:
        if context_loss_type == "bank":
            if context_bank is None or context_bank_rows is None:
                raise ValueError("bank context loss requires context_bank and context_bank_rows")
            context_value = context_bank_loss(
                context_predicted, context_bank, context_bank_rows, context_temperature
            )
        else:
            if context_targets is None or context_ids is None:
                raise ValueError("context branch requires context_targets and context_ids")
            context_value = context_loss(
                context_predicted, context_targets, context_ids, context_loss_type, context_temperature
            )
        total = total + context_weight * context_value
        logs["context_loss"] = float(context_value.detach().cpu())
    if genept_predicted is not None:
        if genept_targets is None or genept_mask is None:
            raise ValueError("gene semantic branch requires genept_targets and genept_mask")
        if genept_ramp_steps < 1:
            raise ValueError("genept_ramp_steps must be positive")
        genept_value = NormalizedCosineRegressionLoss()(genept_predicted, genept_targets, genept_mask)
        ramp = genept_lambda_max * min(1.0, step / genept_ramp_steps)
        extra = genept_value
        mask = genept_mask.to(device=genept_predicted.device, dtype=torch.bool)
        if gene_relational_lambda > 0 and bool(mask.any()):
            predicted_norm = F.normalize(genept_predicted[mask], p=2, dim=-1, eps=1e-12)
            target_norm = F.normalize(genept_targets[mask].float(), p=2, dim=-1, eps=1e-12)
            relational = ((predicted_norm @ predicted_norm.T) - (target_norm @ target_norm.T)).pow(2).mean()
            extra = genept_value + gene_relational_lambda * relational
        with torch.no_grad():
            predicted_norm = F.normalize(genept_predicted.float(), p=2, dim=-1, eps=1e-12)
            target_norm = F.normalize(genept_targets.float(), p=2, dim=-1, eps=1e-12)
            logs["genept_mean_cosine"] = float((predicted_norm[mask] * target_norm[mask]).sum(dim=-1).mean().cpu())
            logs["genept_n_valid"] = int(mask.sum().cpu())
        total = total + ramp * extra
        logs["genept_loss"] = float(genept_value.detach().cpu())
    return total, logs
