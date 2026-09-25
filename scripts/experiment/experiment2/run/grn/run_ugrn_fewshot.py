#!/usr/bin/env python3
"""Run Experiment 2 UGRN few-shot Baseline-Emb probes from gene vectors.

The first fraction generates the shared Spore CSV feature cache. Later
fractions reuse that cache and only change the labeled training subset. This
wrapper does not call UGRN's native checkpoint extractor.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from spore.tasks.grn.transfer import run_baseline_emb


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--genelink-root", type=Path, required=True)
    parser.add_argument("--gene-embedding-csv", type=Path, required=True)
    parser.add_argument("--gene-id-map", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.01, 0.05, 0.10, 0.25, 1.0])
    parser.add_argument("--benchmark", default="all")
    parser.add_argument("--dataset", default="all")
    parser.add_argument("--train-source", nargs="+", default=["STRING:hESC"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--pos-neg-ratio", type=float, default=1.0)
    parser.add_argument("--eval-scope", default="paper_non_hesc", choices=["all_non_train", "paper_non_hesc"])
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    if any(not 0 < fraction <= 1 for fraction in args.fractions):
        parser.error("fractions must be in (0, 1]")

    for fraction in args.fractions:
        tag = f"{fraction:.2f}".replace(".", "p")
        output_dir = args.output_root / args.model_name / tag
        run_baseline_emb(
            genelink_root=args.genelink_root,
            gene_embedding_csv=args.gene_embedding_csv,
            gene_id_map=args.gene_id_map,
            output_dir=output_dir,
            feature_dir=args.feature_dir,
            model_name=args.model_name,
            benchmark=args.benchmark,
            dataset=args.dataset,
            train_source=args.train_source,
            seed=42,
            runs=args.runs,
            epochs=args.epochs,
            batch_size=args.batch_size,
            pos_neg_ratio=args.pos_neg_ratio,
            train_fraction=fraction,
            eval_scope=args.eval_scope,
            save_features=True,
            device_name=args.device,
        )
        print(f"[UGRN] completed model={args.model_name} train_fraction={fraction}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
