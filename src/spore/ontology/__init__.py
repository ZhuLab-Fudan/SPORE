"""Ontology-aware supervision utilities."""

from .aosl import asymmetric_ontology_soft_label_loss, build_aosl_artifacts
from .metrics import (
    build_child_matrix,
    correct_hierarchical_predictions,
    extended_classification_report,
    hierarchical_f1,
    hierarchy_classification_report,
    celltype_prediction_metrics,
)

__all__ = [
    "asymmetric_ontology_soft_label_loss",
    "build_aosl_artifacts",
    "build_child_matrix",
    "correct_hierarchical_predictions",
    "extended_classification_report",
    "hierarchical_f1",
    "hierarchy_classification_report",
    "celltype_prediction_metrics",
]
