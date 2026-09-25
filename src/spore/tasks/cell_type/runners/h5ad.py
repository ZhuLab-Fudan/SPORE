from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from spore.artifacts.gene_embeddings import load_aligned_gene_embeddings
from spore.runtime.run_metadata import default_run_name, experiment_config, write_experiment_config
from spore.tasks.cell_type.expression_models import ESM2ExpressionClassifier, ExpressionMLPClassifier, WeightedSumESM
from spore.tasks.cell_type.expression_training import macro_f1


DEFAULT_WANDB_BASE_URL = os.environ.get("WANDB_BASE_URL", "https://api.wandb.ai")
DEFAULT_WANDB_PROJECT = "spore"


class AnnDataExpressionDataset(Dataset):
    def __init__(self, x, labels: np.ndarray, indices: np.ndarray):
        self.x = x
        self.labels = labels.astype(np.int64)
        self.indices = indices.astype(np.int64)

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, item: int):
        row_id = int(self.indices[item])
        row = self.x[row_id]
        if hasattr(row, "toarray"):
            row = row.toarray()[0]
        else:
            row = np.asarray(row)
        return torch.tensor(row, dtype=torch.float32), torch.tensor(self.labels[row_id], dtype=torch.long)


def encode_labels(values) -> tuple[np.ndarray, list[str]]:
    labels = sorted({str(value) for value in values})
    lookup = {label: index for index, label in enumerate(labels)}
    return np.asarray([lookup[str(value)] for value in values], dtype=np.int64), labels


def resolve_label_column(obs, requested: str) -> str:
    if requested != "auto":
        if requested not in obs:
            raise SystemExit(f"requested label column is absent from h5ad obs: {requested}")
        return requested
    for candidate in ["cell_type_ontology_term_id", "cell_type_label", "cell_type"]:
        if candidate in obs:
            return candidate
    raise SystemExit(
        "h5ad obs must contain one label column: cell_type_ontology_term_id, "
        "cell_type_label, or cell_type"
    )


def split_indices_from_obs(obs, split_name: str) -> np.ndarray:
    return np.asarray(np.flatnonzero(obs["split"].astype(str).to_numpy() == split_name), dtype=np.int64)


def weighted_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    total = max(1, len(y_true))
    score = 0.0
    for label in labels:
        support = int((y_true == label).sum())
        if support == 0:
            continue
        tp = int(((y_true == label) & (y_pred == label)).sum())
        fp = int(((y_true != label) & (y_pred == label)).sum())
        fn = int(((y_true == label) & (y_pred != label)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        score += (support / total) * f1
    return float(score)


def evaluate(model, loader: DataLoader, device: torch.device) -> dict:
    y_true = []
    y_pred = []
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            pred = model(x).argmax(dim=1).cpu().numpy()
            y_pred.append(pred)
            y_true.append(y.numpy())
    truth = np.concatenate(y_true)
    pred = np.concatenate(y_pred)
    return {
        "accuracy": float((truth == pred).mean()),
        "f1_micro": float((truth == pred).mean()),
        "f1_macro": macro_f1(truth, pred),
        "f1_weighted": weighted_f1(truth, pred),
    }


def predict_arrays(model, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    y_true = []
    y_pred = []
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to(device)).argmax(dim=1).cpu().numpy()
            y_pred.append(pred)
            y_true.append(y.numpy())
    return np.concatenate(y_true), np.concatenate(y_pred)


def per_label_metrics(y_true: np.ndarray, y_pred: np.ndarray, label_names: list[str]) -> list[dict]:
    rows = []
    for label_id, label_name in enumerate(label_names):
        support = int((y_true == label_id).sum())
        tp = int(((y_true == label_id) & (y_pred == label_id)).sum())
        fp = int(((y_true != label_id) & (y_pred == label_id)).sum())
        fn = int(((y_true == label_id) & (y_pred != label_id)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append(
            {
                "label": label_name,
                "label_id": label_id,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }
        )
    return rows


def grouped_metrics(frame, group_column: str, label_names: list[str]) -> list[dict]:
    rows = []
    if group_column not in frame.columns:
        return rows
    for value, group in frame.groupby(group_column, dropna=False, observed=False):
        truth = group["y_true_id"].to_numpy(dtype=np.int64)
        pred = group["y_pred_id"].to_numpy(dtype=np.int64)
        rows.append(
            {
                group_column: value,
                "n_cells": int(len(group)),
                "accuracy": float((truth == pred).mean()) if len(group) else 0.0,
                "f1_micro": float((truth == pred).mean()) if len(group) else 0.0,
                "f1_macro": macro_f1(truth, pred),
                "f1_weighted": weighted_f1(truth, pred),
            }
        )
    return rows


def balanced_class_weights(labels: np.ndarray, n_classes: int, device: torch.device) -> torch.Tensor:
    counts = np.bincount(labels.astype(np.int64), minlength=n_classes).astype(np.float32)
    counts[counts == 0] = 1.0
    weights = counts.sum() / (n_classes * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def wandb_tags(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [tag.strip() for tag in value.split(",") if tag.strip()]


def jsonable_config(values: dict) -> dict:
    config = {}
    for key, value in values.items():
        if isinstance(value, Path):
            config[key] = str(value)
        else:
            config[key] = value
    return config


def init_wandb(args, config: dict):
    if not args.wandb or args.wandb_mode == "disabled":
        return None
    try:
        import wandb
    except ImportError as exc:
        raise SystemExit(
            "W&B logging is enabled by default for training, but the `wandb` package is not installed. "
            "Install it in the project uv environment with `uv sync`, or pass `--no-wandb` for a debug run."
        ) from exc

    if args.wandb_base_url:
        os.environ.setdefault("WANDB_BASE_URL", args.wandb_base_url)
    os.environ.setdefault("WANDB_PROJECT", args.wandb_project)
    if args.wandb_entity:
        os.environ.setdefault("WANDB_ENTITY", args.wandb_entity)

    wandb_dir = args.wandb_dir or args.output_dir
    wandb_dir.mkdir(parents=True, exist_ok=True)
    run_name = args.wandb_run_name or default_run_name(config)
    args.wandb_run_name = run_name
    return wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=run_name,
        group=args.wandb_group,
        tags=wandb_tags(args.wandb_tags),
        config=jsonable_config(config),
        mode=args.wandb_mode,
        dir=str(wandb_dir),
        job_type="train",
    )


def train_one_epoch(model, loader: DataLoader, optimizer, loss_fn, device: torch.device) -> float:
    model.train()
    losses = []
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else 0.0


def build_model(args, n_genes: int, n_classes: int, esm: torch.Tensor | None):
    if args.model == "expression_mlp":
        return ExpressionMLPClassifier(
            n_genes=n_genes,
            n_classes=n_classes,
            hidden_dim=args.hidden_dim,
            n_hidden=args.n_hidden,
            dropout=args.dropout,
        )
    if args.model == "weighted_sum_esm":
        if esm is None:
            raise ValueError("--embedding-file is required for weighted_sum_esm")
        return WeightedSumESM(esm, n_classes)
    if args.model == "esm2_expression_mlp":
        if esm is None:
            raise ValueError("--embedding-file is required for esm2_expression_mlp")
        return ESM2ExpressionClassifier(
            esm_embeddings=esm,
            n_classes=n_classes,
            hidden_dim=args.hidden_dim,
            n_hidden=args.n_hidden,
            dropout=args.dropout,
            input_mode=args.esm_input_mode,
        )
    raise ValueError(f"unsupported model: {args.model}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a small Spore classifier from h5ad.")
    parser.add_argument("--h5ad", type=Path, required=True)
    parser.add_argument(
        "--model",
        choices=["expression_mlp", "weighted_sum_esm", "esm2_expression_mlp"],
        default="esm2_expression_mlp",
    )
    parser.add_argument("--embedding-file", type=Path)
    parser.add_argument("--missing-embeddings", choices=["error", "zero"], default="error")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--n-hidden", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--esm-input-mode", choices=["semantic", "concat"], default="semantic")
    parser.add_argument(
        "--class-weights",
        choices=["balanced", "none"],
        default="balanced",
        help="Training loss class weighting. `balanced` follows the scTab/HCE baseline convention.",
    )
    parser.add_argument(
        "--label-column",
        default="auto",
        help=(
            "Observation column to predict. Default `auto` uses "
            "cell_type_ontology_term_id when available, then cell_type_label, then cell_type."
        ),
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    wandb_group = parser.add_mutually_exclusive_group()
    wandb_group.add_argument(
        "--wandb",
        action="store_true",
        dest="wandb",
        default=True,
        help=(
            "Enable W&B logging. Enabled by default for real training and defaults "
            "to a user-configured W&B endpoint."
        ),
    )
    wandb_group.add_argument(
        "--no-wandb",
        action="store_false",
        dest="wandb",
        help="Disable W&B logging for a debug/offline run.",
    )
    parser.add_argument("--wandb-base-url", default=DEFAULT_WANDB_BASE_URL)
    parser.add_argument("--wandb-project", default=DEFAULT_WANDB_PROJECT)
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-run-name")
    parser.add_argument("--wandb-group")
    parser.add_argument("--wandb-tags", help="Comma-separated W&B tags.")
    parser.add_argument("--wandb-dir", type=Path)
    parser.add_argument(
        "--wandb-mode",
        choices=["online", "offline", "disabled"],
        default="online",
        help="W&B SDK mode used only when --wandb is set.",
    )
    return parser.parse_args()


def main() -> int:
    import anndata as ad

    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    adata = ad.read_h5ad(args.h5ad)
    if "split" not in adata.obs:
        raise SystemExit("h5ad obs must contain a `split` column with train/val/test")
    label_column = resolve_label_column(adata.obs, args.label_column)
    labels, label_names = encode_labels(adata.obs[label_column].astype(str).tolist())
    train_idx = split_indices_from_obs(adata.obs, "train")
    val_idx = split_indices_from_obs(adata.obs, "val")
    test_idx = split_indices_from_obs(adata.obs, "test")

    esm = None
    embedding_summary = None
    if args.embedding_file is not None:
        gene_ids = [str(value) for value in adata.var["feature_id"].tolist()]
        aligned = load_aligned_gene_embeddings(
            args.embedding_file,
            gene_ids,
            missing=args.missing_embeddings,
        )
        esm = torch.tensor(aligned.matrix, dtype=torch.float32)
        embedding_summary = {
            "embedding_file": str(args.embedding_file),
            "shape": list(aligned.matrix.shape),
            "matched_genes": len(aligned.matched_gene_ids),
            "missing_genes": len(aligned.missing_gene_ids),
            "coverage": aligned.coverage,
        }

    run_config = {
        **vars(args),
        "input_mode": "h5ad",
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "n_classes": len(label_names),
        "label_column": label_column,
        "split_counts_train": int(len(train_idx)),
        "split_counts_val": int(len(val_idx)),
        "split_counts_test": int(len(test_idx)),
        "embedding": embedding_summary,
    }
    wandb_run = init_wandb(args, run_config)
    run_config["wandb_run_name"] = args.wandb_run_name
    config_path = args.output_dir / "experiment_config.yaml"
    write_experiment_config(config_path, experiment_config(vars(args), run_config))

    device = torch.device(args.device)
    model = build_model(args, adata.n_vars, len(label_names), esm).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_weight = None
    if args.class_weights == "balanced":
        loss_weight = balanced_class_weights(labels[train_idx], len(label_names), device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=loss_weight)

    train_loader = DataLoader(
        AnnDataExpressionDataset(adata.X, labels, train_idx),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        AnnDataExpressionDataset(adata.X, labels, val_idx),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        AnnDataExpressionDataset(adata.X, labels, test_idx),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    history = []
    best_val = -1.0
    best_path = args.output_dir / f"{args.model}.pt"
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val_metrics = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val": val_metrics})
        if wandb_run is not None:
            wandb_run.log(
                {
                    "epoch": epoch,
                    "train/loss": train_loss,
                    "val/accuracy": val_metrics["accuracy"],
                    "val/f1_micro": val_metrics["f1_micro"],
                    "val/f1_macro": val_metrics["f1_macro"],
                    "val/f1_weighted": val_metrics["f1_weighted"],
                },
                step=epoch,
            )
        if val_metrics["f1_macro"] > best_val:
            best_val = val_metrics["f1_macro"]
            torch.save(model.state_dict(), best_path)
        print(json.dumps(history[-1], sort_keys=True))

    try:
        state_dict = torch.load(best_path, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(best_path, map_location=device)
    model.load_state_dict(state_dict)
    y_true, y_pred = predict_arrays(model, test_loader, device)
    test_obs = adata.obs.iloc[test_idx].copy()
    test_obs["y_true_id"] = y_true
    test_obs["y_pred_id"] = y_pred
    test_obs["y_true"] = [label_names[int(value)] for value in y_true]
    test_obs["y_pred"] = [label_names[int(value)] for value in y_pred]

    import pandas as pd

    detailed_path = args.output_dir / f"{args.model}_detailed_results.csv"
    per_class_path = args.output_dir / f"{args.model}_per_class_metrics.csv"
    overall_path = args.output_dir / f"{args.model}_overall_metrics.csv"
    test_obs.to_csv(detailed_path, index=False)
    pd.DataFrame(per_label_metrics(y_true, y_pred, label_names)).to_csv(per_class_path, index=False)
    grouped_paths = {}
    grouped_names = {
        "dataset_id": "dataset",
        "assay": "assay",
        "disease": "disease",
        "tissue": "tissue",
        "tissue_general": "tissue_general",
        "donor_id": "donor",
    }
    for column, output_name in grouped_names.items():
        rows = grouped_metrics(test_obs, column, label_names)
        if rows:
            path = args.output_dir / f"{args.model}_per_{output_name}_metrics.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            grouped_paths[output_name] = str(path)

    test_metrics = {
        "accuracy": float((y_true == y_pred).mean()),
        "f1_micro": float((y_true == y_pred).mean()),
        "f1_macro": macro_f1(y_true, y_pred),
        "f1_weighted": weighted_f1(y_true, y_pred),
    }
    pd.DataFrame([test_metrics]).to_csv(overall_path, index=False)

    metrics = {
        "model": args.model,
        "h5ad": str(args.h5ad),
        "wandb": {
            "enabled": bool(args.wandb),
            "base_url": args.wandb_base_url if args.wandb else None,
            "project": args.wandb_project if args.wandb else None,
            "mode": args.wandb_mode if args.wandb else "disabled",
            "run_id": getattr(wandb_run, "id", None) if wandb_run is not None else None,
            "run_url": getattr(wandb_run, "url", None) if wandb_run is not None else None,
        },
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "n_classes": len(label_names),
        "label_column": label_column,
        "split_counts": {
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "test": int(len(test_idx)),
        },
        "embedding": embedding_summary,
        "class_weights": args.class_weights,
        "history": history,
        "test": test_metrics,
        "checkpoint": str(best_path),
        "experiment_config": str(config_path),
        "overall_metrics": str(overall_path),
        "per_class_metrics": str(per_class_path),
        "detailed_results": str(detailed_path),
        "grouped_metrics": grouped_paths,
        "label_names": label_names,
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if wandb_run is not None:
        wandb_run.log(
            {
                "test/accuracy": test_metrics["accuracy"],
                "test/f1_micro": test_metrics["f1_micro"],
                "test/f1_macro": test_metrics["f1_macro"],
                "test/f1_weighted": test_metrics["f1_weighted"],
                "best_val/f1_macro": best_val,
            },
            step=args.epochs,
        )
        wandb_run.summary.update(
            {
                "test_accuracy": test_metrics["accuracy"],
                "test_f1_macro": test_metrics["f1_macro"],
                "test_f1_weighted": test_metrics["f1_weighted"],
                "best_val_f1_macro": best_val,
                "metrics_json": str(args.output_dir / "metrics.json"),
            }
        )
        wandb_run.finish()
    print(json.dumps(metrics["test"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
