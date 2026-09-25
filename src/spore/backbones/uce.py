"""UCE adapter boundary and native input contract.

The loading and sentence construction remain in the UCE package-specific
runner until Stage-1 parity tests are complete. This module provides the
shared adapter shape without changing the existing UCE entry point.
"""

from __future__ import annotations

from typing import Any, Callable

import torch
from torch import nn

from .contracts import CallableBackboneAdapter, NativeInputContract


UCE_INPUT_CONTRACT = NativeInputContract(
    model_name="UCE",
    gene_identifier="gene symbols mapped to the UCE vocabulary",
    count_scale="native UCE sentence/count representation",
    normalization="native UCE preprocessing; do not apply an extra log1p",
    gene_embedding_frozen_by_default=True,
)


class UCEBackboneAdapter(CallableBackboneAdapter):
    """Adapter for an already-loaded UCE model.

    ``encoder`` must be the native UCE forward path used by the validated
    baseline, returning a pooled cell representation. Keeping loading outside
    this class avoids importing UCE dependencies from the common Spore venv.
    """

    def __init__(self, model: nn.Module, encoder: Callable[[Any], torch.Tensor]) -> None:
        super().__init__(
            model,
            encoder,
            UCE_INPUT_CONTRACT,
            gene_embedding_prefixes=("pe_embedding.", "gene_embeddings."),
        )
