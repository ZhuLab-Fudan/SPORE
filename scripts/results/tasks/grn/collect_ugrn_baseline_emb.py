#!/usr/bin/env python
"""Collect UGRN Baseline-Emb summary files into a compact result table."""

from __future__ import annotations

import argparse
from pathlib import Path

from spore.tasks.grn.transfer import write_compact_grn_matrix, write_detailed_grn_matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", nargs="+", type=Path)
    parser.add_argument("--output-csv", type=Path, default=Path("results/tables/grn/ugrn_baseline_emb_summary.csv"))
    parser.add_argument("--output-md", type=Path, default=Path("results/tables/grn/ugrn_baseline_emb_summary.md"))
    parser.add_argument(
        "--detailed-output-csv",
        type=Path,
        default=None,
        help="Optional paper-style NET x DATA table.",
    )
    parser.add_argument("--detailed-output-md", type=Path, default=None)
    parser.add_argument(
        "--eval-scope",
        default="paper_non_hesc",
        choices=["all_non_train", "paper_non_hesc"],
        help="Rows included in the optional detailed table.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    compact = write_compact_grn_matrix(args.summary, args.output_csv, args.output_md)
    print(compact.to_string(index=False))
    if args.detailed_output_csv:
        detailed_md = args.detailed_output_md or args.detailed_output_csv.with_suffix(".md")
        detailed = write_detailed_grn_matrix(
            args.summary,
            args.detailed_output_csv,
            detailed_md,
            eval_scope=args.eval_scope,
        )
        print(detailed.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
