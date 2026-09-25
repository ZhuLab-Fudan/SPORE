from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def normalize_expression(expression: torch.Tensor) -> torch.Tensor:
    return expression / expression.sum(dim=1, keepdim=True).clamp_min(1e-8)


class MLPEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        n_hidden: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        if n_hidden < 1:
            raise ValueError("n_hidden must be >= 1")

        layers: list[nn.Module] = []
        current_dim = input_dim
        for _ in range(n_hidden):
            layers.extend(
                [
                    nn.Linear(current_dim, hidden_dim),
                    nn.BatchNorm1d(hidden_dim),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                ]
            )
            current_dim = hidden_dim
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class WeightedSumESM(nn.Module):
    def __init__(self, esm_embeddings: torch.Tensor, n_classes: int):
        super().__init__()
        self.register_buffer("gene_embeddings", esm_embeddings)
        self.classifier = nn.Linear(esm_embeddings.shape[1], n_classes)

    def encode(self, expression: torch.Tensor) -> torch.Tensor:
        weights = normalize_expression(expression)
        return weights @ self.gene_embeddings

    def forward(self, expression: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encode(expression))


class ExpressionMLPClassifier(nn.Module):
    """Naive raw-expression MLP baseline."""

    def __init__(
        self,
        n_genes: int,
        n_classes: int,
        hidden_dim: int = 128,
        n_hidden: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder = MLPEncoder(
            input_dim=n_genes,
            hidden_dim=hidden_dim,
            n_hidden=n_hidden,
            dropout=dropout,
        )
        self.classifier = nn.Linear(hidden_dim, n_classes)

    def encode(self, expression: torch.Tensor) -> torch.Tensor:
        return self.encoder(expression)

    def forward(self, expression: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encode(expression))


class ESM2ExpressionClassifier(nn.Module):
    """HCE/scTab-style classifier with ESM2 gene semantics as cell input features.

    HCE/scTab models consume dense expression vectors and emit cell-type logits.
    This model keeps that surface, but first pools fixed ESM2 gene embeddings by
    normalized gene expression. The resulting semantic cell vector can be used
    alone or concatenated to the raw expression vector before an MLP head.
    """

    def __init__(
        self,
        esm_embeddings: torch.Tensor,
        n_classes: int,
        hidden_dim: int = 128,
        n_hidden: int = 2,
        dropout: float = 0.1,
        input_mode: str = "semantic",
    ):
        super().__init__()
        if input_mode not in {"semantic", "concat"}:
            raise ValueError("input_mode must be 'semantic' or 'concat'")

        self.input_mode = input_mode
        self.register_buffer("gene_embeddings", esm_embeddings)
        semantic_dim = esm_embeddings.shape[1]
        input_dim = semantic_dim if input_mode == "semantic" else esm_embeddings.shape[0] + semantic_dim
        self.encoder = MLPEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            n_hidden=n_hidden,
            dropout=dropout,
        )
        self.classifier = nn.Linear(hidden_dim, n_classes)

    def semantic_pool(self, expression: torch.Tensor) -> torch.Tensor:
        weights = normalize_expression(expression)
        return weights @ self.gene_embeddings

    def encode(self, expression: torch.Tensor) -> torch.Tensor:
        semantic = self.semantic_pool(expression)
        if self.input_mode == "concat":
            semantic = torch.cat([expression, semantic], dim=1)
        return self.encoder(semantic)

    def forward(self, expression: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encode(expression))


class GeneTransformerClassifier(nn.Module):
    def __init__(
        self,
        n_genes: int,
        n_classes: int,
        embedding_dim: int = 16,
        n_heads: int = 2,
        n_layers: int = 1,
        esm_embeddings: torch.Tensor | None = None,
    ):
        super().__init__()
        if esm_embeddings is None:
            self.gene_embeddings = nn.Parameter(torch.randn(n_genes, embedding_dim) * 0.02)
            model_dim = embedding_dim
        else:
            self.gene_embeddings = nn.Parameter(esm_embeddings.clone(), requires_grad=False)
            model_dim = esm_embeddings.shape[1]

        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=n_heads,
            dim_feedforward=model_dim * 2,
            dropout=0.0,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.classifier = nn.Linear(model_dim, n_classes)

    def encode(self, expression: torch.Tensor) -> torch.Tensor:
        weights = normalize_expression(expression)
        tokens = self.gene_embeddings.unsqueeze(0) * weights.unsqueeze(-1)
        encoded = self.encoder(tokens)
        return encoded.sum(dim=1)

    def forward(self, expression: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encode(expression))


def hierarchical_cross_entropy_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    child_matrix: torch.Tensor,
    weight: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Hierarchical cross-entropy used by the HCE scTab fork.

    ``child_matrix[target, predicted]`` should be positive when the predicted
    class is the target itself or an allowed descendant of the target.
    """

    child_lookup_transposed = child_matrix.to(device=logits.device, dtype=logits.dtype).transpose(0, 1)
    hierarchical_probs = torch.softmax(logits, dim=-1) @ child_lookup_transposed
    return F.nll_loss(torch.log(hierarchical_probs.clamp_min(eps)), targets, weight=weight)
