"""Validate and probe a frozen cell-embedding artifact.

This shared cell-type task implementation is intentionally artifact-local: it
trains only an optional readout, never a foundation-model backbone.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from spore.tasks.representation import classification_report, write_json
from spore.artifacts.cell_embeddings import resolve_cell_embedding_files, validate_cell_embedding_files
from spore.ontology.metrics import celltype_prediction_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate/probe a frozen SporeBench embedding artifact.")
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--label-column", default="cell_type_ontology_term_id")
    parser.add_argument("--split-column", default="split")
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="val")
    parser.add_argument("--test-split", default="test")
    parser.add_argument("--id-column", default="soma_joinid")
    parser.add_argument("--centroid-batch-size", type=int, default=2048)
    parser.add_argument("--linear-probe", action="store_true")
    parser.add_argument("--mlp-probe", action="store_true")
    parser.add_argument("--mlp-hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--save-checkpoint",
        type=Path,
        help="Save the trained probe state and metadata for downstream post-training.",
    )
    parser.add_argument(
        "--save-predictions",
        type=Path,
        help="Save compact train-independent validation/test predictions for audit metrics.",
    )
    parser.add_argument(
        "--save-test-predictions",
        type=Path,
        help="Save only compact test predictions; does not change --save-predictions behavior.",
    )
    parser.add_argument(
        "--save-label-map",
        type=Path,
        help="Save the deterministic integer-to-label map used by the probe.",
    )
    parser.add_argument("--linear-epochs", type=int, default=20)
    parser.add_argument("--linear-batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument(
        "--ontology-owl",
        type=Path,
        help="OWL used to select a probe by hierarchy-corrected validation metrics.",
    )
    parser.add_argument(
        "--selection-metric",
        choices=("strict_accuracy", "strict_macro_f1", "hierarchy_corrected_accuracy", "hierarchy_corrected_macro_f1"),
        default="strict_macro_f1",
        help="Validation-only checkpoint-selection metric.",
    )
    return parser.parse_args()


def encode(values: pd.Series) -> tuple[np.ndarray, list[str]]:
    names = sorted({str(item) for item in values.tolist()})
    lookup = {name: idx for idx, name in enumerate(names)}
    return np.asarray([lookup[str(item)] for item in values.tolist()], dtype=np.int64), names


def split_indices(metadata: pd.DataFrame, split_column: str, split_name: str) -> np.ndarray:
    return np.flatnonzero(metadata[split_column].astype(str).to_numpy() == split_name).astype(np.int64)


def validate_artifact(embeddings: np.ndarray, metadata: pd.DataFrame, args: argparse.Namespace) -> dict:
    result = {
        "n_embedding_rows": int(embeddings.shape[0]),
        "embedding_dim": int(embeddings.shape[1]) if embeddings.ndim == 2 else None,
        "n_metadata_rows": int(len(metadata)),
        "row_count_ok": bool(embeddings.ndim == 2 and embeddings.shape[0] == len(metadata)),
        "required_columns_present": {},
        "split_counts": {},
        "id_unique": None,
        "n_unique_ids": None,
        "n_duplicate_ids": None,
    }
    for column in [args.label_column, args.split_column, args.id_column]:
        result["required_columns_present"][column] = bool(column in metadata.columns)
    if args.split_column in metadata.columns:
        result["split_counts"] = {
            str(key): int(value)
            for key, value in metadata[args.split_column].astype(str).value_counts(dropna=False).to_dict().items()
        }
    if args.id_column in metadata.columns:
        n_unique = int(metadata[args.id_column].astype(str).nunique())
        result["n_unique_ids"] = n_unique
        result["n_duplicate_ids"] = int(len(metadata) - n_unique)
        result["id_unique"] = bool(n_unique == len(metadata))
    return result


def nearest_centroid_vectorized(
    embeddings: np.ndarray,
    metadata: pd.DataFrame,
    label_ids: np.ndarray,
    label_names: list[str],
    args: argparse.Namespace,
) -> dict:
    train_idx = split_indices(metadata, args.split_column, args.train_split)
    test_idx = split_indices(metadata, args.split_column, args.test_split)
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise SystemExit("train/test splits must be non-empty for centroid probe")

    dim = embeddings.shape[1]
    centroids = np.zeros((len(label_names), dim), dtype=np.float32)
    counts = np.zeros(len(label_names), dtype=np.int64)
    for idx in train_idx:
        label = label_ids[idx]
        centroids[label] += embeddings[idx].astype(np.float32, copy=False)
        counts[label] += 1
    valid_labels = np.flatnonzero(counts > 0)
    centroids = centroids[valid_labels] / counts[valid_labels, None]

    predictions = []
    centroid_norms = np.sum(centroids * centroids, axis=1)
    for start in range(0, len(test_idx), args.centroid_batch_size):
        idx = test_idx[start : start + args.centroid_batch_size]
        batch = embeddings[idx].astype(np.float32, copy=False)
        distances = (
            np.sum(batch * batch, axis=1, keepdims=True)
            + centroid_norms[None, :]
            - 2.0 * batch @ centroids.T
        )
        pred_local = np.argmin(distances, axis=1)
        predictions.extend(valid_labels[pred_local].tolist())

    return classification_report(
        label_ids[test_idx],
        np.asarray(predictions, dtype=np.int64),
        labels=[str(idx) for idx in range(len(label_names))],
    )


def supervised_probe(
    embeddings: np.ndarray,
    metadata: pd.DataFrame,
    label_ids: np.ndarray,
    label_names: list[str],
    args: argparse.Namespace,
    mode: str,
) -> dict:
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)
    if args.device == "auto" and not torch.cuda.is_available():
        device = torch.device("cpu")

    x = torch.tensor(np.asarray(embeddings, dtype=np.float32), device=device)
    y = torch.tensor(label_ids, dtype=torch.long, device=device)
    train_idx = torch.tensor(split_indices(metadata, args.split_column, args.train_split), dtype=torch.long, device=device)
    val_idx_np = split_indices(metadata, args.split_column, args.val_split)
    test_idx_np = split_indices(metadata, args.split_column, args.test_split)
    test_idx = torch.tensor(test_idx_np, dtype=torch.long, device=device)

    if mode == "linear":
        model = torch.nn.Linear(x.shape[1], len(label_names)).to(device)
    elif mode == "mlp":
        model = torch.nn.Sequential(
            torch.nn.Linear(x.shape[1], args.mlp_hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(args.dropout),
            torch.nn.Linear(args.mlp_hidden_dim, len(label_names)),
        ).to(device)
    else:
        raise ValueError(f"unknown probe mode: {mode}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    history = []
    val_idx = torch.tensor(val_idx_np, dtype=torch.long, device=device)
    best_selection = float("-inf")
    best_epoch = 0
    best_state_dict = None

    def report(indices: np.ndarray, predictions: np.ndarray) -> dict:
        strict = classification_report(label_ids[indices], predictions)
        if args.ontology_owl is None:
            return {
                "strict_accuracy": strict["accuracy"],
                "strict_macro_f1": strict["macro_f1"],
                **strict,
            }
        return celltype_prediction_metrics(
            label_ids[indices], predictions, label_names, ontology_owl=args.ontology_owl
        )

    for epoch in range(1, args.linear_epochs + 1):
        order = train_idx[torch.randperm(len(train_idx), device=device)]
        losses = []
        model.train()
        for start in range(0, len(order), args.linear_batch_size):
            batch_idx = order[start : start + args.linear_batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[batch_idx]), y[batch_idx])
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            val_pred = model(x[val_idx]).argmax(dim=1).cpu().numpy()
        val_report = report(val_idx_np, val_pred)
        selection = float(val_report[args.selection_metric])
        if selection > best_selection:
            best_selection = selection
            best_epoch = epoch
            best_state_dict = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        history.append(
            {
                "epoch": epoch,
                "loss": float(np.mean(losses)) if losses else 0.0,
                "validation": val_report,
                "selection_metric": args.selection_metric,
                "selection_value": selection,
            }
        )

    if best_state_dict is None:
        raise RuntimeError("No validation checkpoint was produced")
    model.load_state_dict(best_state_dict)
    model.eval()
    with torch.no_grad():
        pred = model(x[test_idx]).argmax(dim=1).cpu().numpy()
        val_pred = model(x[val_idx]).argmax(dim=1).cpu().numpy()
    return {
        "history": history,
        "validation": report(val_idx_np, val_pred),
        "test": report(test_idx_np, pred),
        "validation_predictions": val_pred.tolist(),
        "test_predictions": pred.tolist(),
        "validation_indices": val_idx_np.tolist(),
        "test_indices": test_idx_np.tolist(),
        "model_state_dict": best_state_dict,
        "best_epoch": best_epoch,
        "best_selection_metric": args.selection_metric,
        "best_selection_value": best_selection,
    }


def main() -> int:
    args = parse_args()
    embeddings_path, metadata_path = resolve_cell_embedding_files(args.artifact_dir)
    validate_cell_embedding_files(embeddings_path, metadata_path)
    embeddings = np.load(embeddings_path, mmap_mode="r")
    metadata = pd.read_csv(metadata_path)
    labels, label_names = encode(metadata[args.label_column])

    metrics = {
        "artifact_dir": str(args.artifact_dir),
        "embeddings": str(embeddings_path),
        "metadata": str(metadata_path),
        "validation": validate_artifact(embeddings, metadata, args),
        "label_column": args.label_column,
        "n_labels": int(len(label_names)),
        "nearest_centroid": nearest_centroid_vectorized(embeddings, metadata, labels, label_names, args),
        "linear_probe": None,
        "mlp_probe": None,
    }
    if args.linear_probe:
        metrics["linear_probe"] = supervised_probe(embeddings, metadata, labels, label_names, args, mode="linear")
    if args.mlp_probe:
        metrics["mlp_probe"] = supervised_probe(embeddings, metadata, labels, label_names, args, mode="mlp")

    if args.save_checkpoint:
        if metrics["mlp_probe"] is None:
            raise SystemExit("--save-checkpoint requires --mlp-probe")
        checkpoint = {
            "classifier_state_dict": metrics["mlp_probe"].pop("model_state_dict"),
            "label_names": label_names,
            "artifact_dir": str(args.artifact_dir),
            "label_column": args.label_column,
            "split_column": args.split_column,
            "seed": args.seed,
            "mlp_hidden_dim": args.mlp_hidden_dim,
            "dropout": args.dropout,
            "epochs": args.linear_epochs,
            "batch_size": args.linear_batch_size,
            "lr": args.lr,
            "selection_metric": metrics["mlp_probe"]["best_selection_metric"],
            "selection_value": metrics["mlp_probe"]["best_selection_value"],
            "best_epoch": metrics["mlp_probe"]["best_epoch"],
            "ontology_owl": None if args.ontology_owl is None else str(args.ontology_owl),
        }
        args.save_checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, args.save_checkpoint)
        metrics["probe_checkpoint"] = str(args.save_checkpoint)
        # The probe states are useful in the checkpoint, but tensors must not
        # remain in the JSON metrics artifact.
        if metrics["linear_probe"] is not None:
            metrics["linear_probe"].pop("model_state_dict", None)

    if args.save_predictions:
        if metrics["mlp_probe"] is None:
            raise SystemExit("--save-predictions requires --mlp-probe")
        probe = metrics["mlp_probe"]
        rows = []
        if probe["validation_predictions"] is not None:
            rows.extend(
                {
                    "cell_id": str(metadata.iloc[index][args.id_column]),
                    "split": args.val_split,
                    "label_id": int(labels[index]),
                    "pred_id": int(prediction),
                }
                for index, prediction in zip(probe["validation_indices"], probe["validation_predictions"])
            )
        rows.extend(
            {
                "cell_id": str(metadata.iloc[index][args.id_column]),
                "split": args.test_split,
                "label_id": int(labels[index]),
                "pred_id": int(prediction),
            }
            for index, prediction in zip(probe["test_indices"], probe["test_predictions"])
        )
        args.save_predictions.parent.mkdir(parents=True, exist_ok=True)
        args.save_predictions.write_text(json.dumps(rows), encoding="utf-8")

    if args.save_test_predictions:
        if metrics["mlp_probe"] is None:
            raise SystemExit("--save-test-predictions requires --mlp-probe")
        probe = metrics["mlp_probe"]
        rows = [
            {
                "cell_id": str(metadata.iloc[index][args.id_column]),
                "split": args.test_split,
                "label_id": int(labels[index]),
                "pred_id": int(prediction),
            }
            for index, prediction in zip(probe["test_indices"], probe["test_predictions"])
        ]
        args.save_test_predictions.parent.mkdir(parents=True, exist_ok=True)
        args.save_test_predictions.write_text(json.dumps(rows), encoding="utf-8")

    # Keep the in-memory predictions until every requested compact artifact has
    # been written.  A caller may legitimately request both the combined
    # validation/test audit and the test-only package.
    if args.save_predictions or args.save_test_predictions:
        for key in (
            "validation_predictions",
            "test_predictions",
            "validation_indices",
            "test_indices",
        ):
            metrics["mlp_probe"].pop(key, None)

    if args.save_label_map:
        args.save_label_map.parent.mkdir(parents=True, exist_ok=True)
        args.save_label_map.write_text(
            json.dumps(
                {
                    "label_column": args.label_column,
                    "id_to_label": {str(index): name for index, name in enumerate(label_names)},
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    # Torch tensors are retained only long enough to materialize an optional
    # checkpoint.  Metrics JSON is deliberately lightweight and portable.
    for probe_name in ("linear_probe", "mlp_probe"):
        if metrics[probe_name] is not None:
            metrics[probe_name].pop("model_state_dict", None)

    output = args.output or (args.artifact_dir / "probe_metrics.json")
    write_json(output, metrics)
    centroid = metrics["nearest_centroid"]
    print(
        json.dumps(
            {
                "output": str(output),
                "validation": metrics["validation"],
                "nearest_centroid": {
                    "n": centroid["n"],
                    "accuracy": centroid["accuracy"],
                    "macro_f1": centroid["macro_f1"],
                    "weighted_f1": centroid["weighted_f1"],
                    "balanced_accuracy": centroid["balanced_accuracy"],
                },
                "linear_probe": None
                if metrics["linear_probe"] is None
                else {
                    "test": {
                        key: value
                        for key, value in metrics["linear_probe"]["test"].items()
                        if key != "per_class"
                    }
                },
                "mlp_probe": None
                if metrics["mlp_probe"] is None
                else {
                    "test": {
                        key: value
                        for key, value in metrics["mlp_probe"]["test"].items()
                        if key != "per_class"
                    }
                },
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
