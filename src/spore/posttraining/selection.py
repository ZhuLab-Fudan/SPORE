"""Validation-metric selection for post-training checkpoints."""

from __future__ import annotations

from collections.abc import Mapping


VALID_SELECTION_METRICS = frozenset(
    {
        "strict_accuracy",
        "strict_macro_f1",
        "hierarchy_corrected_accuracy",
        "hierarchy_corrected_macro_f1",
    }
)

# Deprecated plain names accepted for backward compatibility. ``macro_f1`` was
# historically used by the Geneformer runner to mean strict macro F1; it is now
# normalized to the canonical ``strict_macro_f1`` everywhere.
LEGACY_SELECTION_METRIC_ALIASES: Mapping[str, str] = {
    "macro_f1": "strict_macro_f1",
}


def normalize_selection_metric(metric: str) -> str:
    """Map a legacy selection-metric name to its canonical key.

    ``macro_f1`` is normalized to ``strict_macro_f1``; canonical keys pass
    through unchanged. Any other name raises ``ValueError``.
    """
    if metric in VALID_SELECTION_METRICS:
        return metric
    canonical = LEGACY_SELECTION_METRIC_ALIASES.get(metric)
    if canonical is not None:
        return canonical
    raise ValueError(
        f"Unsupported selection_metric {metric!r}; "
        f"choose one of {sorted(VALID_SELECTION_METRICS)}"
    )


def selection_value(report: Mapping[str, object], metric: str) -> float:
    """Return a declared validation metric, rejecting silent fallbacks."""
    metric = normalize_selection_metric(metric)
    value = report.get(metric)
    if value is None:
        raise ValueError(
            f"selection_metric {metric!r} is unavailable for this validation report"
        )
    return float(value)
