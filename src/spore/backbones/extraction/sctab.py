"""scTab classifier embedding extraction under the Spore artifact contract.

The checkpoint reconstruction, source-gene ordering, and TabNet/MLP encoder
choice remain specific to the external scTab package.  This module centralizes
that reusable model adapter while the benchmark script supplies only its
independent package runtime.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch
from scipy import sparse

from spore.artifacts.cell_embeddings import write_cell_embedding_artifact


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
    parser.add_argument("--model-kind", choices=["sctab", "mlp"], default="sctab")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def load_model(args: argparse.Namespace):
    from cellnet.models import LinearClassifier, MLPClassifier, TabnetClassifier

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    state = ckpt["state_dict"]
    hp = dict(ckpt["hyper_parameters"])
    class_weights = state["class_weights"].cpu().numpy()
    child_matrix = state["child_lookup"].cpu().numpy()
    augmentations = state.get("augmentations")
    if augmentations is None:
        augmentations_np = np.zeros((1, hp["gene_dim"]), dtype=np.float32)
    else:
        augmentations_np = augmentations.cpu().numpy()

    common = {
        "gene_dim": hp["gene_dim"],
        "type_dim": hp["type_dim"],
        "class_weights": class_weights,
        "child_matrix": child_matrix,
        "train_set_size": hp["train_set_size"],
        "val_set_size": hp["val_set_size"],
        "batch_size": hp["batch_size"],
        "learning_rate": hp.get("learning_rate", 0.005),
        "weight_decay": hp.get("weight_decay", 0.05),
    }
    if args.model_kind == "sctab":
        model = TabnetClassifier(
            **common,
            augmentations=augmentations_np,
            augment_training_data=hp.get("augment_training_data", True),
            lambda_sparse=hp.get("lambda_sparse", 1e-5),
            n_d=hp.get("n_d", 128),
            n_a=hp.get("n_a", 64),
            n_steps=hp.get("n_steps", 1),
            gamma=hp.get("gamma", 1.3),
            n_independent=hp.get("n_independent", 5),
            n_shared=hp.get("n_shared", 3),
            epsilon=hp.get("epsilon", 1e-15),
            virtual_batch_size=hp.get("virtual_batch_size", 256),
            momentum=hp.get("momentum", 0.02),
            mask_type=hp.get("mask_type", "entmax"),
        )
    elif args.model_kind == "mlp":
        model = MLPClassifier(
            **common,
            augmentations=augmentations_np,
            augment_training_data=hp.get("augment_training_data", True),
            hidden_size=hp.get("hidden_size", 128),
            n_hidden=hp.get("n_hidden", 8),
            dropout=hp.get("dropout", 0.1),
        )
    else:
        model = LinearClassifier(
            **common,
            use_class_weights=hp.get("use_class_weights", True),
        )
    model.load_state_dict(state, strict=True)
    return model.eval()


def aligned_matrix(input_h5ad: Path, var_parquet: Path) -> tuple[np.ndarray, pd.DataFrame, dict[str, object]]:
    """Retained legacy helper; callers must use ``aligned_matrix_for_model``."""
    adata = ad.read_h5ad(input_h5ad)
    raise RuntimeError("internal error: aligned_matrix requires model_gene_dim and gene_key")


def aligned_matrix_for_model(
    input_h5ad: Path,
    var_parquet: Path,
    model_gene_dim: int,
    gene_key: str,
) -> tuple[ad.AnnData, pd.DataFrame, np.ndarray, np.ndarray, dict[str, object]]:
    adata = ad.read_h5ad(input_h5ad)
    genes = pd.read_parquet(var_parquet)
    if gene_key == "feature_id":
        if "feature_id" in genes:
            wanted_all = genes["feature_id"].astype(str).tolist()
        else:
            wanted_all = genes.index.astype(str).tolist()
    else:
        column = "feature_name" if "feature_name" in genes else "gene_names"
        if column not in genes:
            raise KeyError(f"{var_parquet} must contain {column} for feature_name alignment")
        wanted_all = genes[column].astype(str).tolist()
    wanted = wanted_all[:model_gene_dim]
    if len(wanted) != model_gene_dim:
        raise RuntimeError(f"Need {model_gene_dim} genes, found {len(wanted)} in {var_parquet}")
    if gene_key in adata.var:
        source_gene_ids = adata.var[gene_key].astype(str)
        input_gene_source = f"var[{gene_key}]"
    else:
        source_gene_ids = adata.var_names.astype(str)
        input_gene_source = "var_names"
        print(
            f"[scTab] input var lacks {gene_key!r}; falling back to var_names",
            flush=True,
        )
    available = pd.Series(np.arange(adata.n_vars), index=source_gene_ids)
    indices = available.reindex(wanted)
    keep = indices.notna().to_numpy()
    if int(keep.sum()) < 1000:
        raise RuntimeError(f"Only {int(keep.sum())}/{len(wanted)} scTab genes matched input")

    source_indices = np.full(len(wanted), -1, dtype=np.int64)
    source_indices[keep] = indices[keep].astype(int).to_numpy()
    report = {
        "n_cells": int(adata.n_obs),
        "n_genes_model": model_gene_dim,
        "n_genes_source_list": len(wanted_all),
        "n_genes_matched": int(keep.sum()),
        "gene_coverage": float(keep.sum() / len(wanted)),
        "gene_key": gene_key,
        "input_gene_source": input_gene_source,
        "gene_order_note": (
            "Used the first checkpoint-width entries from the supplied scTab gene list. "
            "This is exploratory unless the supplied file is the original training var.parquet."
        ),
    }
    return adata, adata.obs.copy(), keep, source_indices, report


def make_dense_batch(
    source,
    start: int,
    end: int,
    keep: np.ndarray,
    source_indices: np.ndarray,
) -> np.ndarray:
    batch = np.zeros((end - start, len(source_indices)), dtype=np.float32)
    cols = source_indices[keep]
    values = source[start:end, cols]
    if sparse.issparse(values):
        values = values.toarray()
    batch[:, keep] = np.asarray(values, dtype=np.float32)
    return batch


def main() -> int:
    args = parse_args()
    model = load_model(args)
    adata, obs, keep, source_indices, report = aligned_matrix_for_model(
        args.input_h5ad,
        args.var_parquet,
        model_gene_dim=int(model.gene_dim),
        gene_key=args.gene_key,
    )
    model = model.to(args.device)
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, adata.n_obs, args.batch_size):
            end = min(start + args.batch_size, adata.n_obs)
            dense = make_dense_batch(adata.X, start, end, keep, source_indices)
            batch = torch.as_tensor(dense, device=args.device)
            if args.model_kind == "sctab":
                emb = model.predict_embedding(batch)
            else:
                emb = model.classifier.encoder(batch)
            chunks.append(emb.detach().cpu().numpy().astype(np.float32))
            print(f"[scTab] {end}/{adata.n_obs}", flush=True)
    embeddings = np.concatenate(chunks, axis=0)

    obs.insert(0, "adata_order", obs.index.astype(str))
    report.update(
        {
            "input_h5ad": str(args.input_h5ad),
            "var_parquet": str(args.var_parquet),
            "checkpoint": str(args.checkpoint),
            "model_kind": args.model_kind,
            "interpretation": "supervised_cell_type_classifier_embedding",
        }
    )
    report = write_cell_embedding_artifact(args.output_dir, embeddings, obs, report)
    print(json.dumps(report, indent=2))
    return 0
