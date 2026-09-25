#!/usr/bin/env python3
"""Collector: derive the E4 component-ablation table from the E1 matrix.

This selects registered Geneformer component rows from the E1 evidence matrix
and maps internal setting keys to the paper-facing display names.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


SETTINGS = (
    "frozen",
    "flat CellPT",
    "ontology classification PT",
    "ontology classification + context PT",
    "Gene Semantic projector-only",
    "Spore (Cell+Context+Gene) PT",
)
DISPLAY_NAMES = dict(zip(SETTINGS, (
    "Frozen", "Cell (flat)", "Cell (ontology)", "Context",
    "Gene semantic", "SPORE",
), strict=True))
FIELDS = (
    "method",
    "setting",
    "cell_type",
    "cancer_finder",
    "drug_sensitivity",
    "gene_go",
    "gene_tissue",
    "ugrn",
    "perturbation_prediction",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("results/tables/baseline_downstream_task_matrix.csv"),
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path(
            "results/tables/experiment4_ablation/component_ablation_from_e1.csv"
        ),
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=Path(
            "results/tables/experiment4_ablation/component_ablation_from_e1.md"
        ),
    )
    return parser.parse_args()


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    selected = [
        row for row in rows if row.get("method") == "Geneformer" and row.get("setting") in SETTINGS
    ]
    found = {row["setting"] for row in selected}
    missing = [setting for setting in SETTINGS if setting not in found]
    if missing:
        raise ValueError(f"Missing E1 Geneformer settings: {missing}")
    return [next(row for row in selected if row["setting"] == setting) for setting in SETTINGS]


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(
            {field: DISPLAY_NAMES[row["setting"]] if field == "setting" else row.get(field, "")
             for field in FIELDS}
            for row in rows
        )


def write_markdown(path: Path, rows: list[dict[str, str]], source: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ("Setting", "Cell type", "Cancer-Finder", "Drug sensitivity", "Gene-GO", "Gene-Tissue", "UGRN", "Perturbation")
    fields = ("setting", "cell_type", "cancer_finder", "drug_sensitivity", "gene_go", "gene_tissue", "ugrn", "perturbation_prediction")
    with path.open("w") as handle:
        handle.write("# Experiment 4 Component Ablation Derived From Experiment 1\n\n")
        handle.write(
            "This table is a deterministic view of the Geneformer supervision "
            f"ladder already reported in `{source.as_posix()}`. It does not "
            "represent a new training run. The values preserve the E1 matrix "
            "exactly; execution-state strings remain visible. Dataset/label "
            "scaling is a separate fixed-compute E4 result.\n\n"
        )
        handle.write("| " + " | ".join(columns) + " |\n")
        handle.write("| " + " | ".join("---" for _ in columns) + " |\n")
        for row in rows:
            handle.write("| " + " | ".join(
                DISPLAY_NAMES[row["setting"]] if field == "setting" else row[field]
                for field in fields
            ) + " |\n")


def main() -> None:
    args = parse_args()
    rows = load_rows(args.input)
    write_csv(args.output_csv, rows)
    write_markdown(args.output_md, rows, args.input)


if __name__ == "__main__":
    main()
