#!/usr/bin/env python3
"""Run UGRN VVP+GDT ensemble from cached feature parquet files.

This wrapper deliberately does not implement model-specific VVP/GDT feature
extraction.  It is the second-stage evaluator: given UGRN-compatible cached
features, it delegates classifier training and weighted ensembling to
``Packages/UGRN/transfer_ours.py`` with ``--cache_only``.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ugrn-root", type=Path, default=Path("Packages/UGRN"))
    parser.add_argument("--python", type=Path, default=None)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--save-root", type=Path, required=True)
    parser.add_argument("--exp-name", required=True)
    parser.add_argument("--genelink-root", type=Path, required=True)
    parser.add_argument("--train-source", nargs="+", default=["STRING:hESC"])
    parser.add_argument("--benchmark", default="all")
    parser.add_argument("--dataset", default="all")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--pos-neg-ratio", type=float, default=1.0)
    parser.add_argument("--integ-batch-size", type=int, default=8)
    parser.add_argument("--feature-type", default="combined", choices=["embedding", "perturbation", "combined"])
    parser.add_argument("--mode", nargs="+", default=["perturbation", "grad"], choices=["perturbation", "grad"])
    parser.add_argument("--ensemble-weights", nargs="+", type=float, default=[0.5, 0.5])
    parser.add_argument("--embedding-dim", type=int, default=512)
    parser.add_argument("--add-name", default="")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ugrn_root = args.ugrn_root.resolve()
    python_bin = args.python or (ugrn_root / ".venv/bin/python")
    cmd = [
        str(python_bin),
        "transfer_ours.py",
        "--cache_only",
        "--feature_dir",
        str(args.feature_dir),
        "--save_root",
        str(args.save_root),
        "--exp_name",
        args.exp_name,
        "--genelink_root",
        str(args.genelink_root),
        "--benchmark",
        args.benchmark,
        "--dataset",
        args.dataset,
        "--runs",
        str(args.runs),
        "--epochs",
        str(args.epochs),
        "--pos_neg_ratio",
        str(args.pos_neg_ratio),
        "--integ_batch_size",
        str(args.integ_batch_size),
        "--feature_type",
        args.feature_type,
        "--embedding_dim",
        str(args.embedding_dim),
        "--mode",
        *args.mode,
        "--ensemble_weights",
        *[str(weight) for weight in args.ensemble_weights],
        "--train_source",
        *args.train_source,
    ]
    if args.add_name:
        cmd.extend(["--add_name", args.add_name])
    subprocess.run(cmd, cwd=ugrn_root, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
