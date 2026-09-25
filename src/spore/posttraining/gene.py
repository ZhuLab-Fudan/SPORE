"""Reusable GenePT semantic supervision primitives."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class GenePTProjector(nn.Module):
    """Low-capacity projector from a backbone gene representation to GenePT."""

    def __init__(self, input_dim: int, target_dim: int = 1536) -> None:
        super().__init__()
        self.projection = nn.Linear(input_dim, target_dim, bias=False)
        nn.init.xavier_uniform_(self.projection.weight)

    def forward(self, gene_repr: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.projection(gene_repr).float(), p=2, dim=-1, eps=1e-12)


class NormalizedCosineRegressionLoss(nn.Module):
    """Mean ``1 - cosine`` over valid target rows."""

    def forward(
        self,
        predicted: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if predicted.shape != target.shape:
            raise ValueError(f"Shape mismatch: {predicted.shape} vs {target.shape}")
        predicted = F.normalize(predicted.float(), p=2, dim=-1, eps=1e-12)
        target = F.normalize(target.float(), p=2, dim=-1, eps=1e-12).detach()
        per_gene_loss = 1.0 - (predicted * target).sum(dim=-1)
        if mask is None:
            return per_gene_loss.mean()
        mask = mask.to(device=per_gene_loss.device, dtype=torch.bool)
        if not mask.any():
            raise ValueError("No valid GenePT targets in gene batch")
        return per_gene_loss[mask].mean()


class GenePTSemanticObjective(nn.Module):
    """Project vocabulary representations toward fixed normalized GenePT targets."""

    def __init__(self, input_dim: int, target_matrix: torch.Tensor, target_mask: torch.Tensor) -> None:
        super().__init__()
        if target_matrix.ndim != 2:
            raise ValueError("target_matrix must have shape [vocab_size, target_dim]")
        if target_mask.shape != (target_matrix.shape[0],):
            raise ValueError("target_mask must have shape [vocab_size]")
        self.projector = GenePTProjector(input_dim, int(target_matrix.shape[1]))
        self.register_buffer("target_matrix", F.normalize(target_matrix.float(), dim=-1, eps=1e-12))
        self.register_buffer("target_mask", target_mask.bool())
        self.loss_fn = NormalizedCosineRegressionLoss()

    @property
    def target_dim(self) -> int:
        return int(self.target_matrix.shape[1])

    def forward(self, gene_token_ids: torch.Tensor, gene_repr: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        predicted = self.projector(gene_repr)
        target = self.target_matrix[gene_token_ids]
        mask = self.target_mask[gene_token_ids]
        loss = self.loss_fn(predicted, target, mask)
        with torch.no_grad():
            mean_cosine = (predicted[mask] * target[mask].float()).sum(dim=-1).mean()
        return loss, {
            "genept_loss": loss.detach(),
            "genept_mean_cosine": mean_cosine.detach(),
            "genept_n_valid": mask.sum().detach(),
        }


def sample_gene_ids(
    valid_gene_ids: torch.Tensor,
    batch_size: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Uniformly sample covered vocabulary rows without expression weighting."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if len(valid_gene_ids) <= batch_size:
        return valid_gene_ids
    permutation = torch.randperm(len(valid_gene_ids), generator=generator, device=valid_gene_ids.device)
    return valid_gene_ids[permutation[:batch_size]]
