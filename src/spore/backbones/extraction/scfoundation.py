"""scFoundation frozen cell-embedding extraction under the Spore artifact contract.

The reconstruction/token path is model native and deliberately retained
verbatim: it is not interchangeable with other foundation-model preprocessors.
Only the executable/package-runtime bridge belongs in ``scripts/benchmark``.
"""

from __future__ import annotations

import argparse
import json
import sys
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
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--gene-index",
        type=Path,
        default=Path("Packages/scFoundation/OS_scRNA_gene_index.19264.tsv"),
    )
    parser.add_argument("--gene-key", default="feature_name")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--end-index", type=int, default=0, help="Exclusive end index; 0 means all cells.")
    parser.add_argument("--pre-normalized", choices=["F", "T"], default="F")
    parser.add_argument("--tgthighres", default="t4")
    parser.add_argument("--pool-type", choices=["all", "max"], default="all")
    parser.add_argument(
        "--max-expr-genes",
        type=int,
        default=5000,
        help="Keep only the top expressed model genes per cell before adding scFoundation tokens.",
    )
    return parser.parse_args()


def load_scfoundation(checkpoint: Path, device: str):
    """Load the upstream package from its native checkout without modifying it."""
    model_dir = Path("Packages/scFoundation/model").resolve()
    sys.path.insert(0, str(model_dir))
    from load import gatherData, load_model_frommmf  # type: ignore

    model, config = load_model_frommmf(str(checkpoint), "cell")
    model.eval().to(device)
    return model, config, gatherData


def input_gene_ids(adata: ad.AnnData, gene_key: str) -> pd.Index:
    if gene_key in adata.var:
        return pd.Index(adata.var[gene_key].astype(str), name=f"var[{gene_key}]")
    return pd.Index(adata.var_names.astype(str), name="var_names")


def align_indices(
    adata: ad.AnnData,
    gene_index: Path,
    gene_key: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    genes = pd.read_csv(gene_index, sep="\t")
    wanted = genes["gene_name"].astype(str).tolist()
    source_gene_ids = input_gene_ids(adata, gene_key)
    available = pd.Series(np.arange(adata.n_vars), index=source_gene_ids)
    available = available[~available.index.duplicated(keep="first")]
    indices = available.reindex(wanted)
    keep = indices.notna().to_numpy()
    if int(keep.sum()) < 1000:
        raise RuntimeError(f"Only {int(keep.sum())}/{len(wanted)} scFoundation genes matched input")
    source_indices = np.full(len(wanted), -1, dtype=np.int64)
    source_indices[keep] = indices[keep].astype(int).to_numpy()
    report = {
        "n_cells": int(adata.n_obs),
        "n_genes_model": len(wanted),
        "n_genes_matched": int(keep.sum()),
        "gene_coverage": float(keep.sum() / len(wanted)),
        "gene_key": gene_key,
        "input_gene_source": str(source_gene_ids.name),
        "gene_index": str(gene_index),
    }
    return keep, source_indices, report


def dense_expression_batch(source, start: int, end: int, keep: np.ndarray, source_indices: np.ndarray) -> np.ndarray:
    batch = np.zeros((end - start, len(source_indices)), dtype=np.float32)
    values = source[start:end, source_indices[keep]]
    if sparse.issparse(values):
        values = values.toarray()
    batch[:, keep] = np.asarray(values, dtype=np.float32)
    return batch


def keep_top_expr_genes(expr: np.ndarray, max_expr_genes: int) -> np.ndarray:
    if max_expr_genes <= 0 or expr.shape[1] <= max_expr_genes:
        return expr
    for row in expr:
        nnz = np.flatnonzero(row > 0)
        if nnz.size <= max_expr_genes:
            continue
        top = nnz[np.argpartition(row[nnz], -max_expr_genes)[-max_expr_genes:]]
        mask = np.ones(nnz.size, dtype=bool)
        keep = set(top.tolist())
        drop = [idx for idx in nnz if idx not in keep]
        row[drop] = 0
    return expr


def prepare_tokens(
    batch: np.ndarray,
    pre_normalized: str,
    tgthighres: str,
    max_expr_genes: int,
    device: str,
) -> torch.Tensor:
    sums = batch.sum(axis=1)
    safe_sums = np.maximum(sums, 1e-8)
    if pre_normalized == "F":
        expr = np.log1p(batch / safe_sums[:, None] * 1e4)
        total = expr.sum(axis=1)
    else:
        expr = batch
        total = sums
    expr = keep_top_expr_genes(expr, max_expr_genes)
    log_total = np.log10(np.maximum(total, 1e-8))
    if tgthighres.startswith("f"):
        highres = log_total + np.log10(float(tgthighres[1:]))
    elif tgthighres.startswith("a"):
        highres = log_total + float(tgthighres[1:])
    elif tgthighres.startswith("t"):
        highres = np.full_like(log_total, float(tgthighres[1:]))
    else:
        raise ValueError("tgthighres must start with f, a, or t")
    tokens = np.concatenate([expr, highres[:, None], log_total[:, None]], axis=1)
    return torch.as_tensor(tokens, dtype=torch.float32, device=device)


def infer_cell_embeddings(model, config: dict, gatherData, tokens: torch.Tensor, pool_type: str) -> torch.Tensor:
    value_labels = tokens > 0
    x, x_padding = gatherData(tokens, value_labels, config["pad_token_id"])
    data_gene_ids = torch.arange(tokens.shape[1], device=tokens.device).repeat(tokens.shape[0], 1)
    position_gene_ids, _ = gatherData(data_gene_ids, value_labels, config["pad_token_id"])
    x = model.token_emb(torch.unsqueeze(x, 2).float(), output_weight=0)
    x = x + model.pos_emb(position_gene_ids)
    geneemb = model.encoder(x, x_padding)
    if pool_type == "max":
        return torch.max(geneemb, dim=1).values
    cls_1 = geneemb[:, -1, :]
    cls_2 = geneemb[:, -2, :]
    max_pool = torch.max(geneemb[:, :-2, :], dim=1).values
    mean_pool = torch.mean(geneemb[:, :-2, :], dim=1)
    return torch.cat([cls_1, cls_2, max_pool, mean_pool], dim=1)


def main() -> int:
    args = parse_args()
    adata = ad.read_h5ad(args.input_h5ad)
    start_index = max(0, args.start_index)
    end_index = args.end_index if args.end_index > 0 else adata.n_obs
    if start_index >= end_index or end_index > adata.n_obs:
        raise ValueError(f"Invalid range [{start_index}, {end_index}) for {adata.n_obs} cells")
    keep, source_indices, report = align_indices(adata, args.gene_index, args.gene_key)
    model, config, gatherData = load_scfoundation(args.checkpoint, args.device)
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(start_index, end_index, args.batch_size):
            end = min(start + args.batch_size, end_index)
            dense = dense_expression_batch(adata.X, start, end, keep, source_indices)
            tokens = prepare_tokens(
                dense,
                args.pre_normalized,
                args.tgthighres,
                args.max_expr_genes,
                args.device,
            )
            emb = infer_cell_embeddings(model, config, gatherData, tokens, args.pool_type)
            chunks.append(emb.detach().cpu().numpy().astype(np.float32))
            print(f"[scFoundation] {end}/{end_index}", flush=True)
    embeddings = np.concatenate(chunks, axis=0)
    obs = adata.obs.iloc[start_index:end_index].copy()
    obs.insert(0, "adata_order", obs.index.astype(str))
    report.update(
        {
            "input_h5ad": str(args.input_h5ad),
            "start_index": int(start_index),
            "end_index": int(end_index),
            "checkpoint": str(args.checkpoint),
            "pre_normalized": args.pre_normalized,
            "tgthighres": args.tgthighres,
            "pool_type": args.pool_type,
            "max_expr_genes": args.max_expr_genes,
            "interpretation": "scFoundation frozen cell embedding",
        }
    )
    report = write_cell_embedding_artifact(args.output_dir, embeddings, obs, report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
