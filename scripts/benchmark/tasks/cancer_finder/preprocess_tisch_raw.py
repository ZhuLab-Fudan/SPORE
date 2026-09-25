#!/usr/bin/env python3
"""Convert scFM-Bench TISCH raw HDF5 files to per-dataset h5ad files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from spore.tasks.cancer_finder.tisch import preprocess_tisch_raw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = preprocess_tisch_raw(
        source_root=args.source_root,
        output_root=args.output_root,
        report_path=args.report,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
