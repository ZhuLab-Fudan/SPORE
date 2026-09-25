#!/usr/bin/env python
"""Run FRoGS-style gene embedding classification tasks (RF).

This script is a thin Spore-owned wrapper around
``src.spore.tasks.gene_function``.  The heavy lifting (data loading,
coverage tracking, and random-forest evaluation) lives in the library module so
that other runners and YAML-based workflows can reuse it without copying code.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from spore.tasks.gene_function import run_frogs_rf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frogs-root", type=Path, default=Path("Packages/scFM-Bench/FRoGS"))
    parser.add_argument("--gene-emb-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("results/tables"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--n-jobs", type=int, default=-1, help="n_jobs for RandomForestClassifier")
    parser.add_argument(
        "--include-model",
        action="append",
        default=None,
        help="Optional model name to include after gene_vec_*.csv name normalization. Repeatable.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    gene_emb_dir = args.gene_emb_dir or args.frogs_root / "gene_embs"
    manifest = run_frogs_rf(
        frogs_root=args.frogs_root,
        gene_emb_dir=gene_emb_dir,
        output_dir=args.output_dir,
        seeds=args.seeds,
        n_jobs=args.n_jobs,
        include_models=set(args.include_model) if args.include_model else None,
    )
    print(json.dumps({"manifest": manifest, "rows": len(pd.read_csv(Path(manifest["outputs"]["runs"])))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
