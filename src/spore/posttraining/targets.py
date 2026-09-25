"""Shared target loading and sampling for semantic post-training."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def load_sparse_gene_targets(target_dir: str | Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load sparse GenePT targets without materializing a global dense matrix.

    Returns ``(token_ids, targets, mask)``. ``targets`` is indexed by the
    model vocabulary row, while ``mask`` identifies rows covered by GenePT.
    """
    root = Path(target_dir)
    token_ids = torch.from_numpy(np.load(root / "token_ids.npy", mmap_mode="r").copy()).long()
    targets = torch.from_numpy(np.load(root / "targets.npy", mmap_mode="r").copy()).float()
    mask_path = root / "mask.npy"
    # Model-specific mappers emit a genuinely sparse table, so every listed
    # row is covered. Geneformer keeps the older dense-row mask for compatibility.
    mask = (
        torch.from_numpy(np.load(mask_path, mmap_mode="r").copy()).bool()
        if mask_path.exists()
        else torch.ones(len(token_ids), dtype=torch.bool)
    )
    if token_ids.ndim != 1 or targets.ndim != 2 or mask.ndim != 1:
        raise ValueError(f"Invalid sparse GenePT target shapes in {root}")
    if not (len(token_ids) == len(targets) == len(mask)):
        raise ValueError(f"Sparse GenePT arrays have inconsistent lengths in {root}")
    if len(torch.unique(token_ids)) != len(token_ids):
        raise ValueError(f"Duplicate token ids in {root}")
    return token_ids, targets, mask


def sample_gene_ids(
    token_ids: torch.Tensor,
    mask: torch.Tensor,
    batch_size: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample covered model-vocabulary rows for a GenePT minibatch."""
    valid = token_ids[mask]
    if valid.numel() == 0:
        raise ValueError("GenePT target mapping has no covered tokens")
    if batch_size >= valid.numel():
        return valid
    return valid[torch.randperm(valid.numel(), generator=generator, device=valid.device)[:batch_size]]


def normalized_cosine_regression_loss(
    predicted: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Mean cosine regression over covered GenePT targets."""
    if not bool(mask.any()):
        return predicted.sum() * 0.0
    predicted = F.normalize(predicted[mask], dim=-1)
    target = F.normalize(target[mask], dim=-1)
    return (1.0 - (predicted * target).sum(dim=-1)).mean()
