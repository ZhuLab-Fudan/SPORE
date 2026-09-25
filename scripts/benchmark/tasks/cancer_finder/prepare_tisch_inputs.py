#!/usr/bin/env python
"""Build compact Cancer-Finder inputs from Spore TISCH embedding artifacts.

scFM-Bench's SequencingCancerFinder loader expects one h5ad per held-out
domain and reads both `X` and `obsm[input_features]`. For embedding-based
models, storing the full expression matrix is unnecessary and can make the
loader densify a very large matrix. This script writes one compact h5ad per
TISCH tissue domain with a one-gene dummy `X`, binary malignancy labels, and
the selected embedding in `obsm`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--embedding-key", default="scGPT")
    parser.add_argument("--label-col", default="Celltype (malignancy)")
    parser.add_argument("--malignant-value", default="Malignant cells")
    parser.add_argument(
        "--input-root",
        type=Path,
        default=None,
        help="Optional TISCH h5ad root for restoring labels absent from embedding obs CSVs.",
    )
    parser.add_argument("--report", type=Path, default=None)
    return parser.parse_args()


def make_label(values: pd.Series, malignant_value: str) -> pd.Series:
    normalized = values.astype("string").fillna("").str.strip()
    return (normalized == malignant_value).astype("int8")


def load_dataset_artifact(
    dataset_dir: Path,
    embedding_key: str,
    label_col: str,
    malignant_value: str,
    input_root: Path | None = None,
) -> ad.AnnData:
    obs_path = dataset_dir / "model_outputs" / "adata_obs.csv"
    emb_path = dataset_dir / "model_outputs" / "cell_emb.npy"
    if not obs_path.exists() or not emb_path.exists():
        raise FileNotFoundError(f"Missing obs or embedding artifact under {dataset_dir}")

    obs = pd.read_csv(obs_path, index_col=0)
    emb = np.load(emb_path)
    if emb.shape[0] != obs.shape[0]:
        raise ValueError(f"Row mismatch for {dataset_dir}: obs={obs.shape[0]} emb={emb.shape[0]}")
    if label_col not in obs:
        if input_root is None:
            raise KeyError(f"{label_col!r} not found in {obs_path}; pass --input-root to restore it")
        source_path = input_root / dataset_dir.parent.name / f"{dataset_dir.name}.h5ad"
        if not source_path.is_file():
            raise FileNotFoundError(f"cannot restore {label_col!r}; missing source h5ad {source_path}")
        source = ad.read_h5ad(source_path, backed="r")
        try:
            if label_col not in source.obs:
                raise KeyError(f"{label_col!r} not found in source h5ad {source_path}")
            if "adata_order" in obs:
                order = pd.to_numeric(obs["adata_order"], errors="raise").astype("int64").to_numpy()
            else:
                # ``read_csv(index_col=0)`` turns the exporter’s first CSV
                # column into the index.  Depending on the exporter version
                # this is either a numeric row order or the original cell ID.
                try:
                    order = pd.to_numeric(obs.index, errors="raise").astype("int64").to_numpy()
                except ValueError:
                    order = source.obs.index.get_indexer(obs.index.astype(str))
                    if (order < 0).any():
                        raise KeyError(f"cannot align embedding cell IDs with source h5ad {source_path}")
            if (order < 0).any() or (order >= source.n_obs).any():
                raise IndexError(f"adata_order out of bounds while restoring labels from {source_path}")
            obs[label_col] = source.obs.iloc[order][label_col].to_numpy()
        finally:
            source.file.close()

    malignancy_label = obs[label_col].astype("string").fillna("missing").astype(str)
    obs = pd.DataFrame(
        {
            "label": make_label(obs[label_col], malignant_value).to_numpy(),
            "source_dataset": dataset_dir.name,
            "tisch_domain": dataset_dir.parent.name,
            "malignancy_label": malignancy_label.to_numpy(),
        },
        index=obs.index.astype(str),
    )

    x = sp.csr_matrix((obs.shape[0], 1), dtype=np.float32)
    var = pd.DataFrame(index=["dummy_gene"])
    out = ad.AnnData(X=x, obs=obs, var=var)
    out.obsm[embedding_key] = emb.astype(np.float32, copy=False)
    return out


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "embedding_root": str(args.embedding_root),
        "output_dir": str(args.output_dir),
        "embedding_key": args.embedding_key,
        "domains": {},
    }

    for domain_dir in sorted(p for p in args.embedding_root.iterdir() if p.is_dir()):
        datasets = [
            p for p in sorted(domain_dir.iterdir())
            if (p / "model_outputs" / "cell_emb.npy").exists()
        ]
        if not datasets:
            continue
        adatas = [
            load_dataset_artifact(
                p,
                args.embedding_key,
                args.label_col,
                args.malignant_value,
                args.input_root,
            )
            for p in datasets
        ]
        combined = ad.concat(adatas, join="outer", merge="first", index_unique=None)
        combined.obs_names_make_unique()
        combined.obs_names = [f"{domain_dir.name}:{name}" for name in combined.obs_names]
        for column in combined.obs.columns:
            if column != "label":
                combined.obs[column] = (
                    combined.obs[column].astype("string").fillna("missing").astype(str)
                )
        out_path = args.output_dir / f"{domain_dir.name}.h5ad"
        # HDF5 files on a shared mount must never be observed half-written by
        # the downstream Cancer-Finder loader.  A process-specific temporary
        # file also avoids path-level HDF5 lock contention between independent
        # checkpoint evaluation roots.  ``replace`` is atomic on the target
        # filesystem, so readers see either the previous complete input or the
        # new complete input.
        tmp_path = out_path.with_name(f".{out_path.stem}.{os.getpid()}.tmp.h5ad")
        try:
            combined.write_h5ad(tmp_path, compression="gzip")
            tmp_path.replace(out_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()
        report["domains"][domain_dir.name] = {
            "path": str(out_path),
            "n_cells": int(combined.n_obs),
            "embedding_dim": int(combined.obsm[args.embedding_key].shape[1]),
            "label_counts": combined.obs["label"].value_counts().sort_index().astype(int).to_dict(),
            "datasets": [p.name for p in datasets],
        }

    report_path = args.report or (args.output_dir / "prepare_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
