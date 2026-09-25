#!/usr/bin/env python3
"""Build FRoGS gene_id2symbol.csv from the FRoGS Fig.1b source table."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fig1b",
        type=Path,
        default=Path("Packages/scFM-Bench/FRoGS/data/go_terms/Fig.1b.csv"),
        help="FRoGS Fig.1b CSV with GeneID and Symbol columns.",
    )
    parser.add_argument(
        "--tissue-specific",
        type=Path,
        default=Path("Packages/scFM-Bench/FRoGS/data/tissue_specific.txt"),
        help="Optional tissue-specific Entrez ID list used for coverage reporting.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("Packages/scFM-Bench/FRoGS/data/gene_id2symbol.csv"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("docs/benchmark/scfm_bench/reports/frogs_gene_id2symbol_report.json"),
    )
    return parser.parse_args()


def read_fig_mapping(path: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"GeneID", "Symbol"}
        if not required <= set(reader.fieldnames or []):
            raise SystemExit(f"{path} must contain columns: {sorted(required)}")
        for row in reader:
            gene_id = row["GeneID"].strip()
            symbol = row["Symbol"].strip()
            if not gene_id or not symbol:
                continue
            gene_id = str(int(float(gene_id)))
            mapping.setdefault(gene_id, symbol)
    return mapping


def read_tissue_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = [item.strip() for item in line.split(",") if item.strip()]
        ids.update(parts[1:])
    return ids


def main() -> int:
    args = parse_args()
    mapping = read_fig_mapping(args.fig1b)
    tissue_ids = read_tissue_ids(args.tissue_specific)
    missing_tissue_ids = sorted(tissue_ids - set(mapping), key=lambda item: int(item))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["GeneID", "Symbol"])
        for gene_id in sorted(mapping, key=lambda item: int(item)):
            writer.writerow([gene_id, mapping[gene_id]])

    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "fig1b": str(args.fig1b),
        "output": str(args.output),
        "n_mapped_gene_ids": len(mapping),
        "tissue_specific": str(args.tissue_specific),
        "n_tissue_gene_ids": len(tissue_ids),
        "n_tissue_gene_ids_covered": len(tissue_ids & set(mapping)),
        "tissue_gene_id_coverage": None
        if not tissue_ids
        else len(tissue_ids & set(mapping)) / len(tissue_ids),
        "missing_tissue_gene_ids": missing_tissue_ids,
        "notes": "Mapping is derived from FRoGS Fig.1b; unresolved tissue-only IDs are reported, not guessed.",
    }
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
