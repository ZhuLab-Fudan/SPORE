"""TranscriptFormer/TF-Sapiens adapter boundary and input contract."""

from __future__ import annotations

from typing import Any, Callable

import torch

from torch import nn

from .contracts import CallableBackboneAdapter, NativeInputContract


TRANSCRIPTFORMER_INPUT_CONTRACT = NativeInputContract(
    model_name="TF-Sapiens",
    gene_identifier="TranscriptFormer feature_id / configured native vocabulary",
    count_scale="raw counts scaled per cell to 10,000",
    normalization="model-internal log1p after scale normalization",
    gene_embedding_frozen_by_default=True,
)


class TranscriptFormerBackboneAdapter(CallableBackboneAdapter):
    """Adapter for an already-loaded TF-Sapiens/TranscriptFormer model.

    The callable must use the native `process_batch` and TranscriptFormer
    embedding path. In particular, this adapter does not normalize data itself.
    """

    def __init__(self, model: nn.Module, encoder: Callable[[Any], torch.Tensor]) -> None:
        super().__init__(
            model,
            encoder,
            TRANSCRIPTFORMER_INPUT_CONTRACT,
            gene_embedding_prefixes=("backbone.gene_embeddings.", "gene_embeddings."),
        )
