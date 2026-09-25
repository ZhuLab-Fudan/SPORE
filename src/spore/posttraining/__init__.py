"""Canonical shared objectives and data utilities for Spore post-training."""

from .context import ContextTargetStore, context_batch_activity, context_loss
from .gene import (
    GenePTProjector,
    GenePTSemanticObjective,
    NormalizedCosineRegressionLoss,
    sample_gene_ids as sample_dense_gene_ids,
)
from .targets import (
    load_sparse_gene_targets,
    normalized_cosine_regression_loss,
    sample_gene_ids,
)
from .stages import STAGES, build_adamw, configure_trainable, trainable_parameter_summary
from .selection import VALID_SELECTION_METRICS, normalize_selection_metric, selection_value
from .pilot_subsets import load_subset_indices, nested_stratified_order

__all__ = [
    "ContextTargetStore",
    "context_batch_activity",
    "context_loss",
    "load_sparse_gene_targets",
    "normalized_cosine_regression_loss",
    "sample_gene_ids",
    "sample_dense_gene_ids",
    "STAGES",
    "build_adamw",
    "configure_trainable",
    "trainable_parameter_summary",
    "GenePTProjector",
    "GenePTSemanticObjective",
    "NormalizedCosineRegressionLoss",
    "VALID_SELECTION_METRICS",
    "normalize_selection_metric",
    "selection_value",
    "load_subset_indices",
    "nested_stratified_order",
]
