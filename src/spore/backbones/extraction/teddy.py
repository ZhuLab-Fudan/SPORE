"""Extract TEDDY-G cell embeddings from an external h5ad/loom file.

This is the Spore-owned TEDDY extraction runner for scFM-Bench datasets.
Maps gene identifiers to TEDDY's Ensembl ID vocabulary via the Geneformer
gene_name_id_dict, ranks genes by expression, and runs TEDDY inference.
"""

from __future__ import annotations

import argparse
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adata", type=Path, required=True, help="Input h5ad file.")
    p.add_argument("--model-dir", type=Path, required=True, help="TEDDY model directory (with vocab.txt, config.json, model.safetensors).")
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional Spore TEDDY training checkpoint; replaces the frozen model weights.",
    )
    p.add_argument("--dict-dir", type=Path, required=True, help="Geneformer dicts dir (gene_name_id_dict.pkl).")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--dataset-name", default="pancreas_scib")
    p.add_argument("--layer-key", default="counts")
    p.add_argument("--gene-col", default="gene_symbols", help="var column with gene symbols.")
    p.add_argument("--label-col", default="celltype")
    p.add_argument("--batch-col", default="batch")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-cells", type=int, default=0, help="Limit cells (0=all).")
    return p.parse_args()


def extract_embeddings(
    adata_path: Path,
    model_dir: Path,
    dict_dir: Path,
    output_dir: Path,
    dataset_name: str,
    layer_key: str,
    gene_col: str,
    label_col: str,
    batch_col: str,
    batch_size: int,
    max_length: int,
    device_str: str,
    max_cells: int,
    checkpoint: Path | None,
) -> dict[str, Any]:
    import scanpy as sc
    import torch
    from teddy.models.teddy_g.model import TeddyGConfig, TeddyGModel
    from teddy.tokenizer.gene_tokenizer import GeneTokenizer

    output_dir.mkdir(parents=True, exist_ok=True)

    # Load gene name → Ensembl mapping
    dict_path = dict_dir / "gene_name_id_dict.pkl"
    if not dict_path.exists():
        for candidate in (
            dict_dir / "gene_name_id_dict_gc104M.pkl",
            dict_dir / "gene_dictionaries_30m" / "gene_name_id_dict_gc30M.pkl",
        ):
            if candidate.exists():
                dict_path = candidate
                break
    if not dict_path.exists():
        raise FileNotFoundError(
            f"No Geneformer gene-name dictionary found under {dict_dir}"
        )
    gene_name_to_ensembl = None
    try:
        with open(dict_path, "rb") as f:
            gene_name_to_ensembl = pickle.load(f)
    except (pickle.UnpicklingError, EOFError, ValueError) as exc:
        # Some distributed Geneformer checkouts contain Git-LFS pointer files
        # instead of the optional symbol dictionary.  Norman h5ads already
        # carry Ensembl IDs in var_names, so use those directly when present.
        print(
            f"Could not load Geneformer dictionary {dict_path}: {exc}; "
            "falling back to Ensembl IDs in var_names",
            flush=True,
        )

    # Load data
    adata = sc.read_h5ad(adata_path)
    if layer_key != "X" and layer_key in adata.layers:
        adata.X = adata.layers[layer_key].copy()

    n_cells = adata.n_obs
    if max_cells > 0:
        n_cells = min(n_cells, max_cells)
        adata = adata[:n_cells].copy()

    # Map gene symbols → Ensembl IDs
    symbols = adata.var[gene_col].astype(str).tolist() if gene_col in adata.var else adata.var_names.astype(str).tolist()
    var_names = adata.var_names.astype(str).tolist()
    ensembl_ids = []
    matched_idx = []
    for i, sym in enumerate(symbols):
        eid = gene_name_to_ensembl.get(sym) if gene_name_to_ensembl is not None else None
        if eid is None and var_names[i].startswith(("ENSG", "ENSMUSG")):
            eid = var_names[i]
        if eid is not None:
            ensembl_ids.append(eid)
            matched_idx.append(i)

    print(f"Genes matched: {len(ensembl_ids)}/{len(symbols)}", flush=True)

    # Load TEDDY model & tokenizer
    tokenizer = GeneTokenizer.from_pretrained(str(model_dir))
    gene_token_ids = np.asarray(
        [tokenizer.vocab.get(eid, -1) for eid in ensembl_ids], dtype=np.int64
    )
    valid_genes = gene_token_ids >= 0
    gene_token_ids = gene_token_ids[valid_genes]
    matched_idx = [matched_idx[i] for i in range(len(matched_idx)) if valid_genes[i]]
    print(f"Genes in TEDDY vocab: {len(gene_token_ids)}", flush=True)

    if len(gene_token_ids) < 100:
        raise RuntimeError(f"Too few genes matched: {len(gene_token_ids)}")

    device = torch.device(device_str)
    config = TeddyGConfig.from_pretrained(str(model_dir))
    if not hasattr(TeddyGModel, "all_tied_weights_keys"):
        TeddyGModel.all_tied_weights_keys = {}
    model = TeddyGModel(config)
    weights_path = model_dir / "model.safetensors"
    if checkpoint is not None:
        checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state_dict = checkpoint_data.get("model", checkpoint_data)
        if not isinstance(state_dict, dict):
            raise TypeError(f"Unsupported TEDDY checkpoint format: {checkpoint}")
        incompatible = model.load_state_dict(state_dict, strict=False)
        print(
            f"Loaded trained TEDDY backbone checkpoint: {checkpoint} "
            f"(missing={len(incompatible.missing_keys)}, unexpected={len(incompatible.unexpected_keys)})",
            flush=True,
        )
    elif weights_path.exists():
        from safetensors.torch import load_file
        state_dict = load_file(str(weights_path))
        model.load_state_dict(state_dict, strict=False)
    else:
        model = TeddyGModel.from_pretrained(str(model_dir), config=config)
    model = model.to(device).eval()
    emb_dim = int(model.config.d_model)
    max_len = min(max_length, int(model.config.max_position_embeddings))
    keep = max_len - 1  # reserve slot for CLS

    # Extract expression matrix (subset to matched genes)
    expr = adata.X[slice(n_cells), matched_idx]
    if hasattr(expr, "toarray"):
        expr = expr.toarray()
    expr = np.asarray(expr, dtype=np.float32)

    # Pre-compute token IDs for all cells
    cls_id = tokenizer.cls_token_id
    pad_id = tokenizer.pad_token_id
    token_ids = np.full((n_cells, max_len), pad_id, dtype=np.int64)
    attn_mask = np.zeros((n_cells, max_len), dtype=np.int64)
    token_ids[:, 0] = cls_id
    attn_mask[:, 0] = 1

    for i in range(n_cells):
        row = expr[i]
        valid = (gene_token_ids >= 0) & (row > 0)
        vi = np.flatnonzero(valid)
        if len(vi) == 0:
            continue
        if len(vi) > keep:
            vi = vi[np.argsort(-row[vi])[:keep]]
        else:
            vi = vi[np.argsort(-row[vi])]
        selected = gene_token_ids[vi].astype(np.int64)
        n_sel = min(len(selected), keep)
        token_ids[i, 1:1+n_sel] = selected[:n_sel]
        attn_mask[i, 1:1+n_sel] = 1
        if (i + 1) % 2000 == 0:
            print(f"  Tokenized {i+1}/{n_cells}", flush=True)

    # Extract embeddings
    embeddings = np.zeros((n_cells, emb_dim), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, n_cells, batch_size):
            end = min(start + batch_size, n_cells)
            batch_tokens = torch.from_numpy(token_ids[start:end]).to(device)
            batch_mask = torch.from_numpy(attn_mask[start:end]).to(device)
            output = model(gene_ids=batch_tokens, attention_mask=batch_mask)
            cell_emb = output["cell_emb"].detach().cpu().numpy().astype(np.float32)
            embeddings[start:end] = cell_emb
            if (start // batch_size + 1) % 20 == 0:
                print(f"  Embedded {end}/{n_cells}", flush=True)
    output_dir.joinpath("model_outputs").mkdir(parents=True, exist_ok=True)

    # Save artifacts
    
    np.save(str(output_dir / "model_outputs" / "cell_emb.npy"), embeddings)
    
    obs = adata.obs.copy()
    obs["adata_order"] = obs.index.astype(str)
    if label_col not in obs.columns:
        obs[label_col] = "unknown"
    if batch_col not in obs.columns:
        obs[batch_col] = "batch0"
    cols = ["adata_order", label_col]
    cols.append(batch_col)
    obs[cols].to_csv(
        output_dir / "model_outputs" / "adata_obs.csv",
        index=("adata_order" not in obs.columns),
    )

    config_out = {
        "args": {
            "adata": str(adata_path), "model_dir": str(model_dir),
            "dict_dir": str(dict_dir), "output_dir": str(output_dir),
            "dataset_name": dataset_name, "layer_key": layer_key,
            "gene_col": gene_col, "label_col": label_col, "batch_col": batch_col,
            "batch_size": batch_size, "max_length": max_length, "device": device_str,
            "checkpoint": str(checkpoint) if checkpoint is not None else None,
        },
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "extraction": {
            "n_cells": n_cells, "embedding_dim": emb_dim,
            "embedding_path": str(output_dir / "model_outputs" / "cell_emb.npy"),
            "n_genes_matched": int(len(gene_token_ids)),
        },
    }
    with open(output_dir / "embedding_config.json", "w") as f:
        json.dump(config_out, f, indent=2)

    print(f"Saved {embeddings.shape} to {output_dir / 'model_outputs' / 'cell_emb.npy'}", flush=True)
    return config_out


def main() -> int:
    args = parse_args()
    # Map CLI arg names to function arg names
    kwargs = vars(args)
    kwargs["adata_path"] = kwargs.pop("adata")
    kwargs["device_str"] = kwargs.pop("device")
    kwargs["dict_dir"] = kwargs.pop("dict_dir")
    kwargs["model_dir"] = kwargs.pop("model_dir")
    extract_embeddings(**kwargs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
