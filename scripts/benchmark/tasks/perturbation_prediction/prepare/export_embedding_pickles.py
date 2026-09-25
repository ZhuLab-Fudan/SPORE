#!/usr/bin/env python3
"""Package cell embeddings into PertEval's Norman pickle format."""

from __future__ import annotations

import argparse
import gzip
import pickle
from pathlib import Path

import anndata as ad
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["norman_1", "norman_2"], required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--ctrl-h5ad", type=Path, required=True)
    parser.add_argument("--ctrl-emb", type=Path, required=True)
    parser.add_argument("--pert-h5ad", type=Path, required=True)
    parser.add_argument("--pert-emb", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--condition-col", default="condition")
    parser.add_argument("--max-cells-per-pert", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_embeddings(path: Path) -> np.ndarray:
    arr = np.load(path, mmap_mode="r")
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embeddings at {path}, got shape={arr.shape}")
    return np.asarray(arr, dtype=np.float32)


def write_gzip_pickle(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as handle:
        pickle.dump(obj, handle, protocol=pickle.HIGHEST_PROTOCOL)


def main() -> int:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    ctrl = ad.read_h5ad(args.ctrl_h5ad, backed="r")
    pert = ad.read_h5ad(args.pert_h5ad, backed="r")
    ctrl_emb = load_embeddings(args.ctrl_emb)
    pert_emb = load_embeddings(args.pert_emb)

    if ctrl_emb.shape[0] != ctrl.n_obs:
        raise ValueError(
            f"Control embedding rows {ctrl_emb.shape[0]} != h5ad rows {ctrl.n_obs}"
        )
    if pert_emb.shape[0] != pert.n_obs:
        raise ValueError(
            f"Perturbation embedding rows {pert_emb.shape[0]} != h5ad rows {pert.n_obs}"
        )
    if args.condition_col not in pert.obs:
        raise KeyError(f"{args.condition_col!r} not found in {args.pert_h5ad}")

    conditions = pert.obs[args.condition_col].astype(str).to_numpy()
    pert_dict: dict[str, np.ndarray] = {}
    for condition in sorted(set(conditions)):
        if condition == "ctrl" or condition == "":
            continue
        idx = np.flatnonzero(conditions == condition)
        if args.max_cells_per_pert > 0 and idx.size > args.max_cells_per_pert:
            idx = np.sort(rng.choice(idx, size=args.max_cells_per_pert, replace=False))
        pert_dict[condition] = np.asarray(pert_emb[idx], dtype=np.float32)

    ctrl_out = args.output_dir / f"{args.dataset}_{args.method}_fm_ctrl.pkl.gz"
    pert_out = args.output_dir / f"{args.dataset}_{args.method}_fm_pert.pkl.gz"
    write_gzip_pickle(ctrl_out, ctrl_emb)
    write_gzip_pickle(pert_out, pert_dict)
    print(
        {
            "dataset": args.dataset,
            "method": args.method,
            "ctrl_shape": tuple(int(x) for x in ctrl_emb.shape),
            "n_perturbations": len(pert_dict),
            "embedding_dim": int(ctrl_emb.shape[1]),
            "ctrl_out": str(ctrl_out),
            "pert_out": str(pert_out),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
