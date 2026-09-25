#!/usr/bin/env python
"""Run UGRN Baseline-Emb from an existing gene embedding CSV."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from spore.tasks.grn.transfer import run_baseline_emb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--genelink-root", type=Path, required=True)
    parser.add_argument("--gene-embedding-csv", type=Path, required=True)
    parser.add_argument(
        "--gene-id-map",
        type=Path,
        default=None,
        help="Optional GeneID,Symbol CSV for FRoGS-style numeric gene-vector keys.",
    )
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--benchmark", default="all")
    parser.add_argument("--dataset", default="all")
    parser.add_argument("--train-source", nargs="+", default=["STRING:hESC"])
    parser.add_argument("--num-tfs", type=int, default=500)
    parser.add_argument(
        "--pair-mode",
        default="sum",
        choices=["sum", "concat", "concat_absdiff_product"],
        help="Pair feature construction. 'sum' mirrors local transfer_base.py.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--pos-neg-ratio", type=float, default=1.0)
    parser.add_argument("--train-fraction", type=float, default=1.0)
    parser.add_argument(
        "--eval-scope",
        default="all_non_train",
        choices=["all_non_train", "paper_non_hesc"],
        help="Rows used for Test Avg. paper_non_hesc matches the UGRN paper table.",
    )
    parser.add_argument("--force-extract", action="store_true")
    parser.add_argument("--no-save-features", action="store_true")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = run_baseline_emb(
        genelink_root=args.genelink_root,
        gene_embedding_csv=args.gene_embedding_csv,
        gene_id_map=args.gene_id_map,
        output_dir=args.output_dir,
        feature_dir=args.feature_dir,
        model_name=args.model_name,
        benchmark=args.benchmark,
        dataset=args.dataset,
        train_source=args.train_source,
        num_tfs=args.num_tfs,
        pair_mode=args.pair_mode,
        seed=args.seed,
        runs=args.runs,
        epochs=args.epochs,
        batch_size=args.batch_size,
        pos_neg_ratio=args.pos_neg_ratio,
        train_fraction=args.train_fraction,
        eval_scope=args.eval_scope,
        force_extract=args.force_extract,
        save_features=not args.no_save_features,
        device_name=args.device,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
