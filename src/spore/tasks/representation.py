from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from spore.artifacts.contracts import load_contract, validate_contract


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    if suffix in {".jsonl", ".ndjson"}:
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        return pd.read_json(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"unsupported table format: {path}")


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


def classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str] | None = None,
) -> dict[str, Any]:
    y_true = np.asarray([str(item) for item in y_true])
    y_pred = np.asarray([str(item) for item in y_pred])
    if labels is None:
        labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))

    per_class = {}
    total = max(1, len(y_true))
    macro_scores = []
    weighted_score = 0.0
    recalls = []

    for label in labels:
        true_mask = y_true == label
        pred_mask = y_pred == label
        support = int(true_mask.sum())
        tp = int((true_mask & pred_mask).sum())
        fp = int((~true_mask & pred_mask).sum())
        fn = int((true_mask & ~pred_mask).sum())
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * precision * recall, precision + recall)
        macro_scores.append(f1)
        recalls.append(recall)
        weighted_score += support / total * f1
        per_class[label] = {
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    return {
        "n": int(len(y_true)),
        "accuracy": float((y_true == y_pred).mean()) if len(y_true) else 0.0,
        "macro_f1": float(np.mean(macro_scores)) if macro_scores else 0.0,
        "weighted_f1": float(weighted_score),
        "balanced_accuracy": float(np.mean(recalls)) if recalls else 0.0,
        "per_class": per_class,
    }


def grouped_classification_report(
    table: pd.DataFrame,
    label_column: str,
    prediction_column: str,
    group_columns: list[str],
) -> dict[str, Any]:
    reports = {}
    for group_column in group_columns:
        if group_column not in table.columns:
            continue
        values = {}
        for value, group_df in table.groupby(group_column, dropna=False):
            values[str(value)] = classification_report(
                group_df[label_column].to_numpy(),
                group_df[prediction_column].to_numpy(),
            )
        reports[group_column] = values
    return reports


def embedding_drift_metrics(
    original: np.ndarray,
    adapted: np.ndarray,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Measure representation movement from an original embedding space."""

    original = np.asarray(original, dtype=np.float32)
    adapted = np.asarray(adapted, dtype=np.float32)
    if original.shape != adapted.shape:
        raise ValueError(f"embedding shapes differ: {original.shape} != {adapted.shape}")
    if original.ndim != 2:
        raise ValueError("embeddings must be 2D arrays")

    delta = adapted - original
    original_norm = np.linalg.norm(original, axis=1)
    adapted_norm = np.linalg.norm(adapted, axis=1)
    delta_norm = np.linalg.norm(delta, axis=1)
    cosine = np.sum(original * adapted, axis=1) / np.clip(original_norm * adapted_norm, eps, None)
    original_fro = float(np.linalg.norm(original))

    return {
        "n": int(original.shape[0]),
        "dim": int(original.shape[1]),
        "mse": float(np.mean(delta * delta)) if original.size else 0.0,
        "rmse": float(np.sqrt(np.mean(delta * delta))) if original.size else 0.0,
        "mean_l2_delta": float(np.mean(delta_norm)) if len(delta_norm) else 0.0,
        "median_l2_delta": float(np.median(delta_norm)) if len(delta_norm) else 0.0,
        "relative_frobenius_delta": float(np.linalg.norm(delta) / original_fro) if original_fro else 0.0,
        "mean_cosine_similarity": float(np.mean(cosine)) if len(cosine) else 0.0,
        "median_cosine_similarity": float(np.median(cosine)) if len(cosine) else 0.0,
        "mean_cosine_distance": float(np.mean(1.0 - cosine)) if len(cosine) else 0.0,
        "max_abs_delta": float(np.max(np.abs(delta))) if delta.size else 0.0,
        "mean_original_norm": float(np.mean(original_norm)) if len(original_norm) else 0.0,
        "mean_adapted_norm": float(np.mean(adapted_norm)) if len(adapted_norm) else 0.0,
    }


def grouped_embedding_drift_metrics(
    original: np.ndarray,
    adapted: np.ndarray,
    metadata: pd.DataFrame,
    group_columns: list[str],
) -> dict[str, Any]:
    if len(original) != len(metadata) or len(adapted) != len(metadata):
        raise ValueError("embedding rows and metadata rows must match")
    metadata = metadata.reset_index(drop=True)
    reports = {}
    for group_column in group_columns:
        if group_column not in metadata.columns:
            continue
        values = {}
        for value, group_df in metadata.groupby(group_column, dropna=False):
            idx = group_df.index.to_numpy()
            values[str(value)] = embedding_drift_metrics(original[idx], adapted[idx])
        reports[group_column] = values
    return reports


def nearest_centroid_metrics(
    embeddings: np.ndarray,
    metadata: pd.DataFrame,
    label_column: str,
    split_column: str = "split",
    train_split: str = "train",
    test_split: str = "test",
) -> dict[str, Any]:
    if len(embeddings) != len(metadata):
        raise ValueError(f"embedding rows ({len(embeddings)}) != metadata rows ({len(metadata)})")
    if label_column not in metadata.columns:
        raise ValueError(f"label column missing from metadata: {label_column}")
    if split_column not in metadata.columns:
        raise ValueError(f"split column missing from metadata: {split_column}")

    labels = metadata[label_column].astype(str).to_numpy()
    train_idx = np.flatnonzero(metadata[split_column].astype(str).to_numpy() == train_split)
    test_idx = np.flatnonzero(metadata[split_column].astype(str).to_numpy() == test_split)
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError(f"need non-empty {train_split!r} and {test_split!r} splits")

    centroids = {}
    for label in sorted(set(labels[train_idx].tolist())):
        centroids[label] = embeddings[train_idx][labels[train_idx] == label].mean(axis=0)
    if not centroids:
        raise ValueError("no train centroids could be built")

    pred = []
    for vector in embeddings[test_idx]:
        best_label = min(
            centroids,
            key=lambda label: float(np.linalg.norm(vector - centroids[label])),
        )
        pred.append(best_label)

    return classification_report(labels[test_idx], np.asarray(pred))


def knn_metrics(
    embeddings: np.ndarray,
    metadata: pd.DataFrame,
    label_column: str,
    split_column: str = "split",
    train_split: str = "train",
    test_split: str = "test",
    k: int = 5,
    chunk_size: int = 1024,
) -> dict[str, Any]:
    if len(embeddings) != len(metadata):
        raise ValueError(f"embedding rows ({len(embeddings)}) != metadata rows ({len(metadata)})")
    if label_column not in metadata.columns:
        raise ValueError(f"label column missing from metadata: {label_column}")
    if split_column not in metadata.columns:
        raise ValueError(f"split column missing from metadata: {split_column}")
    if k < 1:
        raise ValueError("k must be >= 1")

    labels = metadata[label_column].astype(str).to_numpy()
    splits = metadata[split_column].astype(str).to_numpy()
    train_idx = np.flatnonzero(splits == train_split)
    test_idx = np.flatnonzero(splits == test_split)
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError(f"need non-empty {train_split!r} and {test_split!r} splits")

    train_x = embeddings[train_idx].astype(np.float32, copy=False)
    test_x = embeddings[test_idx].astype(np.float32, copy=False)
    train_labels = labels[train_idx]
    k = min(k, len(train_x))
    predictions: list[str] = []
    for start in range(0, len(test_x), chunk_size):
        chunk = test_x[start : start + chunk_size]
        distances = (
            np.sum(chunk * chunk, axis=1, keepdims=True)
            + np.sum(train_x * train_x, axis=1)[None, :]
            - 2.0 * chunk @ train_x.T
        )
        neighbor_idx = np.argpartition(distances, kth=k - 1, axis=1)[:, :k]
        for row in neighbor_idx:
            neighbor_labels, counts = np.unique(train_labels[row], return_counts=True)
            predictions.append(str(neighbor_labels[np.argmax(counts)]))

    return classification_report(labels[test_idx], np.asarray(predictions))


def evaluate_contract_outputs(
    contract_path: Path,
    label_column: str | None = None,
    prediction_column: str = "prediction",
    split_column: str = "split",
    train_split: str = "train",
    test_split: str = "test",
    group_columns: list[str] | None = None,
) -> dict[str, Any]:
    contract = load_contract(contract_path)
    base_dir = contract_path.parent
    validation_contract = dict(contract)
    validation_artifacts = dict(validation_contract.get("artifacts", {}))
    validation_artifacts.pop("metrics_json", None)
    validation_contract["artifacts"] = validation_artifacts
    validation = validate_contract(validation_contract, base_dir=base_dir, hash_files=False)
    artifacts = contract.get("artifacts", {})
    data = contract.get("data", {})
    label_column = label_column or data.get("label_column") or "label"
    group_columns = group_columns or ["dataset_id", "tissue", "tissue_general", "donor_id"]

    result: dict[str, Any] = {
        "contract": str(contract_path),
        "validation": validation,
        "classification": None,
        "grouped_classification": {},
        "embedding_probe": None,
        "embedding_knn": None,
        "embedding_drift": None,
        "grouped_embedding_drift": {},
    }

    def resolve_path(value: str | None) -> Path | None:
        if not value:
            return None
        path = Path(value)
        return path if path.is_absolute() else base_dir / path

    predictions_path = artifacts.get("predictions")
    resolved_predictions = resolve_path(predictions_path)
    if resolved_predictions and resolved_predictions.exists():
        predictions = read_table(resolved_predictions)
        if label_column not in predictions.columns:
            raise ValueError(f"label column missing from predictions: {label_column}")
        if prediction_column not in predictions.columns:
            raise ValueError(f"prediction column missing from predictions: {prediction_column}")
        result["classification"] = classification_report(
            predictions[label_column].to_numpy(),
            predictions[prediction_column].to_numpy(),
        )
        result["grouped_classification"] = grouped_classification_report(
            predictions,
            label_column=label_column,
            prediction_column=prediction_column,
            group_columns=group_columns,
        )

    embeddings_path = artifacts.get("embeddings")
    metadata_path = artifacts.get("metadata")
    resolved_embeddings = resolve_path(embeddings_path)
    resolved_metadata = resolve_path(metadata_path)
    if resolved_embeddings and resolved_metadata and resolved_embeddings.exists() and resolved_metadata.exists():
        embeddings = np.load(resolved_embeddings)
        metadata = read_table(resolved_metadata)
        result["embedding_probe"] = nearest_centroid_metrics(
            embeddings,
            metadata,
            label_column=label_column,
            split_column=split_column,
            train_split=train_split,
            test_split=test_split,
        )
        result["embedding_knn"] = knn_metrics(
            embeddings,
            metadata,
            label_column=label_column,
            split_column=split_column,
            train_split=train_split,
            test_split=test_split,
        )

    original_embeddings_path = artifacts.get("original_embeddings") or artifacts.get("reference_embeddings")
    resolved_original_embeddings = resolve_path(original_embeddings_path)
    if (
        resolved_original_embeddings
        and resolved_embeddings
        and resolved_metadata
        and resolved_original_embeddings.exists()
        and resolved_embeddings.exists()
        and resolved_metadata.exists()
    ):
        original_embeddings = np.load(resolved_original_embeddings)
        embeddings = np.load(resolved_embeddings)
        metadata = read_table(resolved_metadata).reset_index(drop=True)
        result["embedding_drift"] = embedding_drift_metrics(original_embeddings, embeddings)
        result["grouped_embedding_drift"] = grouped_embedding_drift_metrics(
            original_embeddings,
            embeddings,
            metadata,
            group_columns=[split_column, *group_columns],
        )

    return result
