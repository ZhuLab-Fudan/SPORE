#!/usr/bin/env python3
"""Export UCE AnnData embeddings to the standard Spore benchmark layout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from spore.artifacts.cell_embeddings import write_cell_embedding_artifact


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-h5ad", type=Path, required=True)
    parser.add_argument("--source-h5ad", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--embedding-key", default="X_uce")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    emb_adata = ad.read_h5ad(args.input_h5ad)
    if args.embedding_key not in emb_adata.obsm:
        raise KeyError(f"{args.embedding_key!r} not found in {args.input_h5ad}")
    source = ad.read_h5ad(args.source_h5ad, backed="r")
    embeddings = np.asarray(emb_adata.obsm[args.embedding_key], dtype=np.float32)
    if embeddings.shape[0] != emb_adata.n_obs:
        raise ValueError(
            f"embedding rows {embeddings.shape[0]} != embedding AnnData rows {emb_adata.n_obs}"
        )

    source_obs_names = pd.Index(source.obs_names.astype(str))
    embedding_obs_names = pd.Index(emb_adata.obs_names.astype(str))
    if embedding_obs_names.has_duplicates:
        raise ValueError("embedding AnnData obs_names are not unique")
    if source_obs_names.has_duplicates:
        raise ValueError("source AnnData obs_names are not unique")
    if not embedding_obs_names.isin(source_obs_names).all():
        extra = embedding_obs_names[~embedding_obs_names.isin(source_obs_names)].tolist()
        raise ValueError(
            "embedding AnnData contains obs_names absent from source AnnData: "
            f"{extra[:10]}"
        )

    source_obs = pd.DataFrame(source.obs.copy())
    source_obs.index = source_obs_names
    obs = source_obs.loc[embedding_obs_names].copy()
    obs.insert(0, "adata_order", embedding_obs_names.astype(str))
    missing_source_obs_names = source_obs_names[~source_obs_names.isin(embedding_obs_names)]
    report = {
        "input_h5ad": str(args.input_h5ad),
        "source_h5ad": str(args.source_h5ad),
        "embedding_key": args.embedding_key,
        "source_n_obs": int(source.n_obs),
        "embedding_n_obs": int(emb_adata.n_obs),
        "missing_source_n_obs": int(len(missing_source_obs_names)),
        "missing_source_obs_names_preview": missing_source_obs_names[:20].tolist(),
    }
    report = write_cell_embedding_artifact(
        args.output_dir,
        embeddings,
        obs,
        report,
        write_root_copies=False,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
