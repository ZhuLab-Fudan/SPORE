"""Evaluate native scTab cell-type classifier inference on an AnnData input."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

from .extraction.sctab import (
    load_model,
    make_dense_batch,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-h5ad", type=Path, required=True)
    parser.add_argument("--var-parquet", type=Path, required=True)
    parser.add_argument(
        "--gene-key",
        choices=["feature_id", "feature_name"],
        default="feature_id",
        help="Input AnnData var key used to align scTab genes.",
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--model-kind",
        choices=["sctab", "mlp", "linear"],
        default="sctab",
        help="Official scTab checkpoint family: TabNet, MLP, or Linear.",
    )
    parser.add_argument(
        "--cell-type-lookup",
        type=Path,
        required=True,
        help="Official scTab categorical_lookup/cell_type.parquet.",
    )
    parser.add_argument("--label-col", default="cell_type")
    parser.add_argument(
        "--split-col",
        default="split",
        help="Optional observation column used to restrict inference/evaluation.",
    )
    parser.add_argument(
        "--split-value",
        help="If set, only rows with split-col equal to this value are inferred/evaluated.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--expression-source",
        choices=["raw.X", "X"],
        default="raw.X",
        help=(
            "Expression matrix to feed scTab. The official scTab inference "
            "path uses raw counts from raw.X, then applies size-factor log1p."
        ),
    )
    parser.add_argument(
        "--input-transform",
        choices=["sf-log1p", "none", "scale10000-log1p"],
        default="sf-log1p",
        help=(
            "Expression transform before inference. Use sf-log1p for official raw-count "
            "scTab inference; scale10000-log1p is a diagnostic for proportion-scale X."
        ),
    )
    return parser.parse_args()


def load_class_labels(path: Path, expected: int) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing scTab class lookup {path}. Native classifier metrics require "
            "the official categorical_lookup/cell_type.parquet file from the scTab "
            "Merlin training store; do not infer the order from labels."
        )
    frame = pd.read_parquet(path)
    if "label" not in frame.columns:
        raise KeyError(f"{path} must contain a 'label' column")
    if len(frame) != expected:
        raise ValueError(f"{path} has {len(frame)} labels, but model expects {expected}")
    return frame["label"].astype(str).tolist()


def align_input_for_model(
    input_h5ad: Path,
    var_parquet: Path,
    *,
    model_gene_dim: int,
    gene_key: str,
    expression_source: str,
    split_col: str,
    split_value: str | None,
) -> tuple[ad.AnnData, pd.DataFrame, object, np.ndarray, np.ndarray, dict[str, object]]:
    adata = ad.read_h5ad(input_h5ad)
    n_cells_input = int(adata.n_obs)
    if split_value is not None:
        if split_col not in adata.obs:
            raise KeyError(f"Missing split column {split_col!r} in {input_h5ad}")
        split_mask = adata.obs[split_col].astype(str).to_numpy() == str(split_value)
        if not np.any(split_mask):
            raise RuntimeError(f"No rows found with {split_col} == {split_value!r}")
        adata = adata[split_mask].copy()

    if expression_source == "raw.X":
        if adata.raw is None:
            raise ValueError(
                f"{input_h5ad} has no .raw matrix. Native scTab inference expects "
                "raw counts in raw.X, matching the official scTab tutorial. Use "
                "--expression-source X only for an explicitly labeled diagnostic run."
            )
        source_matrix = adata.raw.X
        source_var = adata.raw.var
    else:
        source_matrix = adata.X
        source_var = adata.var

    genes = pd.read_parquet(var_parquet)
    if gene_key == "feature_id":
        wanted_all = (
            genes["feature_id"].astype(str).tolist()
            if "feature_id" in genes
            else genes.index.astype(str).tolist()
        )
    else:
        column = "feature_name" if "feature_name" in genes else "gene_names"
        if column not in genes:
            raise KeyError(f"{var_parquet} must contain {column} for feature_name alignment")
        wanted_all = genes[column].astype(str).tolist()

    wanted = wanted_all[:model_gene_dim]
    if len(wanted) != model_gene_dim:
        raise RuntimeError(f"Need {model_gene_dim} genes, found {len(wanted)} in {var_parquet}")

    if gene_key in source_var:
        source_gene_ids = source_var[gene_key].astype(str)
        input_gene_source = f"{expression_source}.var[{gene_key}]"
    else:
        source_gene_ids = source_var.index.astype(str)
        input_gene_source = f"{expression_source}.var_names"
        print(f"[scTab-native] source var lacks {gene_key!r}; falling back to var_names", flush=True)

    available = pd.Series(np.arange(source_matrix.shape[1]), index=source_gene_ids)
    n_source_duplicate_gene_labels = int(available.index.duplicated().sum())
    if n_source_duplicate_gene_labels:
        available = available[~available.index.duplicated(keep="first")]
    indices = available.reindex(wanted)
    keep = indices.notna().to_numpy()
    if int(keep.sum()) < 1000:
        raise RuntimeError(f"Only {int(keep.sum())}/{len(wanted)} scTab genes matched input")

    source_indices = np.full(len(wanted), -1, dtype=np.int64)
    source_indices[keep] = indices[keep].astype(int).to_numpy()
    report = {
        "n_cells_input": n_cells_input,
        "n_cells": int(adata.n_obs),
        "split_col": split_col,
        "split_value": split_value,
        "n_genes_model": int(model_gene_dim),
        "n_genes_source_list": int(len(wanted_all)),
        "n_genes_matched": int(keep.sum()),
        "gene_coverage": float(keep.sum() / len(wanted)),
        "gene_key": gene_key,
        "expression_source": expression_source,
        "input_gene_source": input_gene_source,
        "n_source_duplicate_gene_labels": n_source_duplicate_gene_labels,
    }
    return adata, adata.obs.copy(), source_matrix, keep, source_indices, report


def sf_log1p_norm(batch: torch.Tensor) -> torch.Tensor:
    counts = torch.sum(batch, dim=1, keepdim=True)
    counts = counts + (counts == 0).to(batch.dtype)
    return torch.log1p((10000.0 / counts) * batch)


def scale10000_log1p(batch: torch.Tensor) -> torch.Tensor:
    return torch.log1p(10000.0 * batch)


def main() -> int:
    args = parse_args()
    model = load_model(args)
    class_labels = load_class_labels(args.cell_type_lookup, int(model.type_dim))
    adata, obs, source_matrix, keep, source_indices, report = align_input_for_model(
        args.input_h5ad,
        args.var_parquet,
        model_gene_dim=int(model.gene_dim),
        gene_key=args.gene_key,
        expression_source=args.expression_source,
        split_col=args.split_col,
        split_value=args.split_value,
    )
    if args.label_col not in obs:
        raise KeyError(f"Missing label column {args.label_col!r} in {args.input_h5ad}")

    model = model.to(args.device)
    pred_ids: list[np.ndarray] = []
    confidences: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, adata.n_obs, args.batch_size):
            end = min(start + args.batch_size, adata.n_obs)
            dense = make_dense_batch(source_matrix, start, end, keep, source_indices)
            batch = torch.as_tensor(dense, device=args.device)
            if args.input_transform == "sf-log1p":
                batch = sf_log1p_norm(batch)
            elif args.input_transform == "scale10000-log1p":
                batch = scale10000_log1p(batch)
            if args.model_kind == "sctab":
                prob = model.predict_cell_types(batch)
            else:
                prob = torch.softmax(model(batch), dim=1)
            conf, pred = torch.max(prob, dim=1)
            pred_ids.append(pred.detach().cpu().numpy().astype(np.int64))
            confidences.append(conf.detach().cpu().numpy().astype(np.float32))
            print(f"[scTab-native] {end}/{adata.n_obs}", flush=True)

    y_pred_id = np.concatenate(pred_ids)
    y_conf = np.concatenate(confidences)
    y_pred = np.asarray([class_labels[i] for i in y_pred_id], dtype=object)
    y_true = obs[args.label_col].astype(str).to_numpy()
    valid = pd.notna(y_true) & (y_true != "") & (y_true != "nan")
    in_sctab_label_space = np.isin(y_true, class_labels)
    eval_mask = valid & in_sctab_label_space
    if not np.any(eval_mask):
        raise RuntimeError("No input labels overlap the scTab classifier label space")

    metrics = {
        "model_name": "scTab-native-classifier",
        "input_h5ad": str(args.input_h5ad),
        "checkpoint": str(args.checkpoint),
        "var_parquet": str(args.var_parquet),
        "cell_type_lookup": str(args.cell_type_lookup),
        "label_col": args.label_col,
        "expression_source": args.expression_source,
        "input_transform": args.input_transform,
        "n_cells": int(adata.n_obs),
        "n_eval_cells": int(eval_mask.sum()),
        "n_true_labels": int(pd.Series(y_true[eval_mask]).nunique()),
        "n_sctab_classes": int(len(class_labels)),
        "n_true_labels_outside_sctab_space": int(pd.Series(y_true[valid & ~in_sctab_label_space]).nunique()),
        "accuracy": float(accuracy_score(y_true[eval_mask], y_pred[eval_mask])),
        "macro_f1": float(f1_score(y_true[eval_mask], y_pred[eval_mask], average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true[eval_mask], y_pred[eval_mask], average="weighted", zero_division=0)
        ),
        "mean_confidence": float(np.mean(y_conf[eval_mask])),
        "protocol": "native scTab classifier-head inference; exact label match",
        **report,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "adata_order": obs.index.astype(str),
            "true_label": y_true,
            "predicted_label": y_pred,
            "predicted_class_id": y_pred_id,
            "confidence": y_conf,
            "eval_mask": eval_mask,
        }
    ).to_csv(args.output_dir / "predictions.csv", index=False)
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
