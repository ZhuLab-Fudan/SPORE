"""Optional hierarchy-aware metrics for closed-set cell-type evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


def celltype_prediction_metrics(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
    class_labels: list[str],
    *,
    ontology_owl: str | Path | None = None,
    child_matrix: np.ndarray | None = None,
    aliases: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Return the stable four-metric cell-type evaluation contract.

    ``accuracy``, ``macro_f1`` and ``micro_f1`` are always strict.  The
    ``hierarchy_corrected_*`` values apply only the conservative ontology rule
    documented by Spore: a prediction is accepted when it is the true class
    or a descendant of the true class.  No similarity or ancestor credit is
    granted.  When an ontology is unavailable, hierarchy metrics are omitted
    rather than fabricated.
    """
    true = np.asarray(y_true, dtype=np.int64)
    pred = np.asarray(y_pred, dtype=np.int64)
    if true.shape != pred.shape or true.ndim != 1:
        raise ValueError("y_true and y_pred must be one-dimensional arrays of equal shape")
    if not true.size:
        raise ValueError("cannot score an empty prediction set")
    labels = list(range(len(class_labels)))
    result: dict[str, Any] = {
        "metric_contract": "celltype_v2",
        "n": int(true.size),
        "strict_accuracy": float(accuracy_score(true, pred)),
        "strict_macro_f1": float(f1_score(true, pred, average="macro", labels=labels, zero_division=0)),
        "strict_micro_f1": float(f1_score(true, pred, average="micro", labels=labels, zero_division=0)),
        "strict_weighted_f1": float(f1_score(true, pred, average="weighted", labels=labels, zero_division=0)),
        "strict_balanced_accuracy": float(balanced_accuracy_score(true, pred)),
        "hierarchy_available": False,
    }
    if ontology_owl is not None and child_matrix is None:
        from spore.ontology.aosl import parse_is_a_owl

        graph, parsed_aliases = parse_is_a_owl(Path(ontology_owl))
        child_matrix = build_child_matrix(graph, class_labels, parsed_aliases)
    if child_matrix is not None:
        hierarchy = hierarchy_classification_report(true, pred, child_matrix, labels=labels)
        result.update(
            {
                "hierarchy_available": True,
                "hierarchy_corrected_accuracy": hierarchy["hierarchy_corrected_accuracy"],
                "hierarchy_corrected_macro_f1": hierarchy["hierarchy_corrected_macro_f1"],
                "hierarchy_corrected_micro_f1": hierarchy["hierarchy_corrected_micro_f1"],
                "hierarchy_accepted_rate": hierarchy["hierarchy_accepted_rate"],
            }
        )
    # Short names are retained for machine-facing consumers and tables.
    result["accuracy"] = result["strict_accuracy"]
    result["macro_f1"] = result["strict_macro_f1"]
    result["micro_f1"] = result["strict_micro_f1"]
    if result["hierarchy_available"]:
        result["hAcc"] = result["hierarchy_corrected_accuracy"]
        result["hMacroF1"] = result["hierarchy_corrected_macro_f1"]
        result["hMicroF1"] = result["hierarchy_corrected_micro_f1"]
    else:
        result["hAcc"] = result["hMacroF1"] = result["hMicroF1"] = None
    return result


def build_child_matrix(
    graph: dict[str, set[str]],
    class_ids: list[str],
    aliases: dict[str, str] | None = None,
) -> np.ndarray:
    """Return ``[true, prediction]`` reachability, including the diagonal.

    A prediction is hierarchy-compatible when it is the ground-truth class or
    one of its descendants.  ``graph`` is directed child -> parent, matching
    :func:`spore.ontology.aosl.parse_is_a_owl`.
    """
    aliases = aliases or {}
    canonical = [aliases.get(label, label) for label in class_ids]
    matrix = np.zeros((len(class_ids), len(class_ids)), dtype=bool)
    for true_idx, true_id in enumerate(canonical):
        matrix[true_idx, true_idx] = True
        for pred_idx, pred_id in enumerate(canonical):
            frontier = [pred_id]
            seen: set[str] = set()
            while frontier:
                node = frontier.pop()
                if node in seen:
                    continue
                seen.add(node)
                if node == true_id:
                    matrix[true_idx, pred_idx] = True
                    break
                frontier.extend(graph.get(node, set()))
    return matrix


def correct_hierarchical_predictions(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
    child_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Correct compatible descendants to the ground-truth class.

    Returns corrected predictions and a boolean acceptance mask.  The matrix
    follows scTab/HCE convention: ``child_matrix[true, pred]`` is true for the
    true node and all descendants.
    """
    true = np.asarray(y_true, dtype=np.int64)
    pred = np.asarray(y_pred, dtype=np.int64)
    matrix = np.asarray(child_matrix, dtype=bool)
    if true.shape != pred.shape or true.ndim != 1:
        raise ValueError("y_true and y_pred must be one-dimensional arrays of equal shape")
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("child_matrix must be square")
    if true.size and (true.min() < 0 or pred.min() < 0 or true.max() >= matrix.shape[0] or pred.max() >= matrix.shape[1]):
        raise ValueError("label indices are outside child_matrix")
    accepted = matrix[true, pred]
    corrected = pred.copy()
    corrected[accepted] = true[accepted]
    return corrected, accepted


def hierarchy_classification_report(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
    child_matrix: np.ndarray,
    labels: list[int] | None = None,
) -> dict[str, Any]:
    """Report strict metrics plus optional hierarchy-compatible metrics."""
    true = np.asarray(y_true, dtype=np.int64)
    pred = np.asarray(y_pred, dtype=np.int64)
    corrected, accepted = correct_hierarchical_predictions(true, pred, child_matrix)
    labels = labels if labels is not None else list(range(np.asarray(child_matrix).shape[0]))
    return {
        "strict_accuracy": float(accuracy_score(true, pred)),
        "strict_macro_f1": float(f1_score(true, pred, average="macro", labels=labels, zero_division=0)),
        "strict_micro_f1": float(f1_score(true, pred, average="micro", labels=labels, zero_division=0)),
        "hierarchy_corrected_accuracy": float(accuracy_score(true, corrected)),
        "hierarchy_corrected_macro_f1": float(
            f1_score(true, corrected, average="macro", labels=labels, zero_division=0)
        ),
        "hierarchy_corrected_micro_f1": float(
            f1_score(true, corrected, average="micro", zero_division=0)
        ),
        "hierarchy_accepted_rate": float(accepted.mean()) if accepted.size else 0.0,
    }


def ancestor_closure(graph: dict[str, set[str]], node: str) -> set[str]:
    """Return a node and all ``is_a`` ancestors in a child-to-parent graph."""
    closure = {node}
    frontier = [node]
    while frontier:
        current = frontier.pop()
        for parent in graph.get(current, set()):
            if parent not in closure:
                closure.add(parent)
                frontier.append(parent)
    return closure


def hierarchical_f1(
    y_true: list[str],
    y_pred: list[str],
    graph: dict[str, set[str]],
    aliases: dict[str, str] | None = None,
) -> dict[str, float]:
    """Compute the dataset-level ancestor-overlap F1 from Kiritchenko et al.

    The Cell Ontology is a DAG, so every ``is_a`` parent is retained. The
    aggregate is micro-style: intersections and denominators are summed over
    cells before precision, recall, and F1 are calculated.
    """
    aliases = aliases or {}
    true_ids = [aliases.get(value, value) for value in y_true]
    pred_ids = [aliases.get(value, value) for value in y_pred]
    if len(true_ids) != len(pred_ids):
        raise ValueError("y_true and y_pred must have equal length")
    intersection = predicted_total = true_total = 0
    for true_id, pred_id in zip(true_ids, pred_ids):
        true_path = ancestor_closure(graph, true_id)
        pred_path = ancestor_closure(graph, pred_id)
        intersection += len(true_path & pred_path)
        predicted_total += len(pred_path)
        true_total += len(true_path)
    precision = intersection / predicted_total if predicted_total else 0.0
    recall = intersection / true_total if true_total else 0.0
    f_measure = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "hierarchical_precision": float(precision),
        "hierarchical_recall": float(recall),
        "hierarchical_f1": float(f_measure),
    }


def extended_classification_report(
    y_true: list[int],
    y_pred: list[int],
    class_labels: list[str],
    graph: dict[str, set[str]],
    aliases: dict[str, str] | None = None,
) -> dict[str, float]:
    """Return strict, balanced, hierarchy-compatible, and ancestor-overlap metrics."""
    true = np.asarray(y_true, dtype=np.int64)
    pred = np.asarray(y_pred, dtype=np.int64)
    if true.shape != pred.shape or true.ndim != 1:
        raise ValueError("y_true and y_pred must be one-dimensional and aligned")
    if true.size == 0:
        raise ValueError("cannot score an empty prediction set")
    all_labels = list(range(len(class_labels)))
    strict = {
        "accuracy": float(accuracy_score(true, pred)),
        "macro_f1": float(f1_score(true, pred, average="macro", labels=all_labels, zero_division=0)),
        "micro_f1": float(f1_score(true, pred, average="micro", labels=all_labels, zero_division=0)),
        "weighted_f1": float(
            f1_score(true, pred, average="weighted", labels=all_labels, zero_division=0)
        ),
        "balanced_accuracy": float(balanced_accuracy_score(true, pred)),
    }
    compatible = hierarchy_classification_report(
        true,
        pred,
        build_child_matrix(graph, class_labels, aliases),
        labels=all_labels,
    )
    strict.update({key: value for key, value in compatible.items() if key.startswith("hierarchy_")})
    strict.update(
        hierarchical_f1(
            [class_labels[index] for index in true],
            [class_labels[index] for index in pred],
            graph,
            aliases,
        )
    )
    return strict
