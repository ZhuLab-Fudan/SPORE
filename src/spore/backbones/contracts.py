"""Small adapter contracts shared by model-specific post-training runners.

The adapters deliberately do not prescribe tokenization or normalization.
Those are native-model behavior and must remain explicit in each adapter.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Protocol

import torch
from torch import nn


@dataclass(frozen=True)
class NativeInputContract:
    """Auditable description of the input representation consumed by a model."""

    model_name: str
    gene_identifier: str
    count_scale: str
    normalization: str
    gene_embedding_frozen_by_default: bool = True


class BackboneAdapter(Protocol):
    """Interface required by a shared post-training runner."""

    model: nn.Module
    input_contract: NativeInputContract

    def encode(self, batch: Any) -> torch.Tensor:
        """Return one pooled cell representation per batch item."""

    def parameter_groups(self) -> dict[str, Iterable[nn.Parameter]]:
        """Return named parameter groups for optimizer construction."""


class CallableBackboneAdapter:
    """Minimal adapter for a loaded native model and its native encoder."""

    def __init__(
        self,
        model: nn.Module,
        encoder: Callable[[Any], torch.Tensor],
        input_contract: NativeInputContract,
        gene_embedding_prefixes: tuple[str, ...] = (),
    ) -> None:
        self.model = model
        self._encoder = encoder
        self.input_contract = input_contract
        self.gene_embedding_prefixes = gene_embedding_prefixes

    def encode(self, batch: Any) -> torch.Tensor:
        return self._encoder(batch)

    def parameter_groups(self) -> dict[str, Iterable[nn.Parameter]]:
        """Partition native parameters without changing ``requires_grad``."""
        gene_prefixes = self.gene_embedding_prefixes
        backbone: list[nn.Parameter] = []
        gene_embedding: list[nn.Parameter] = []
        for name, parameter in self.model.named_parameters():
            if any(name.startswith(prefix) for prefix in gene_prefixes):
                gene_embedding.append(parameter)
            else:
                backbone.append(parameter)
        return {"backbone": backbone, "gene_embedding": gene_embedding}
