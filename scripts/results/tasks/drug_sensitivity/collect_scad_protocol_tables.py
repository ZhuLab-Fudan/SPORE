#!/usr/bin/env python3
"""Collect paper-facing SCAD protocol tables.

The pre-search table is copied from the already published compact SCAD means
and is intentionally retained as a diagnostic baseline. Strict-search rows
are emitted only when all four drugs for a method have completed.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


DRUGS = {"Sorafenib", "NVP-TAE684", "PLX4720_451Lu", "Etoposide"}
MIN_COMPLETED_TRIALS = 15
METHOD_LABELS = {
    "strict_geneformer": "Geneformer frozen",
    "strict_scgpt": "scGPT frozen",
    "sccello": "scCello frozen",
    "scfoundation": "scFoundation frozen",
    "uce": "UCE frozen",
    "geneformer_posttrain": "Geneformer full-FT post-train",
    "geneformer_aosl_pt": "Geneformer ontology PT (AOSL)",
    "geneformer_context_pt": "Geneformer ontology+context PT",
    "uce_full_after_head": "UCE full-FT post-train (flat CE)",
    "transcriptformer_tf_sapiens": "TF-Sapiens frozen",
    "teddy_full_after_mlp_head": "TEDDY-G 70M full-FT post-train",
    "sccello_full_after_mlp_head": "scCello full-FT post-train",
}


def args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--previous",
        type=Path,
        default=Path("results/tables/drug_sensitivity/scfm_bench_scad_paper_embedding_rerun_mean.csv"),
    )
    parser.add_argument(
        "--strict-root",
        type=Path,
        default=Path("./external/scfm_bench/scad_strict_hparam_selection_v2"),
    )
    parser.add_argument(
        "--tables-dir", type=Path, default=Path("results/tables/drug_sensitivity")
    )
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, title: str, headers: list[str], rows: list[dict[str, str]]) -> None:
    lines = [f"# {title}", "", "| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(row.get(header, "") for header in headers) + " |" for row in rows)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def collect_previous(source: Path) -> list[dict[str, str]]:
    with source.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [
        {
            "method": row["method_baseline"],
            "n_drugs": row["n_drugs"],
            "mean_test_auc": row["mean_test_auc"],
            "mean_test_auprc": row["mean_test_auprc"],
            "source": str(source),
        }
        for row in rows
    ]


def collect_strict(root: Path) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    candidates = list(root.glob("*/**/best.json")) + list(
        root.glob("*/**/best_interim.json")
    )
    for path in candidates:
        payload = json.loads(path.read_text(encoding="utf-8"))
        software = str(payload.get("software", ""))
        if software not in METHOD_LABELS:
            continue
        if str(payload.get("drug", "")) not in DRUGS:
            continue
        trials_path = path.with_name("trials.csv")
        if not trials_path.exists():
            continue
        with trials_path.open("r", encoding="utf-8", newline="") as handle:
            n_trials = sum(1 for _ in csv.DictReader(handle))
        completed = int(payload.get("n_completed_trials", payload.get("n_trials", 0)))
        if completed < MIN_COMPLETED_TRIALS:
            continue
        grouped[software].append({**payload, "source": str(path), "completed": completed})

    detailed: list[dict[str, str]] = []
    summary: list[dict[str, str]] = []
    for software, rows in sorted(grouped.items()):
        # Prefer a completed best.json over an interim snapshot if both exist.
        unique: dict[str, dict] = {}
        for row in sorted(rows, key=lambda item: item["source"].endswith("best_interim.json")):
            unique[row["drug"]] = row
        if set(unique) != DRUGS:
            continue
        ordered = [unique[drug] for drug in sorted(DRUGS)]
        for row in ordered:
            detailed.append(
                {
                    "method": METHOD_LABELS[software],
                    "drug": row["drug"],
                    "test_auc": f"{float(row['best_auc']):.10f}",
                    "trials_completed": str(row["completed"]),
                    "status": "interim snapshot" if row["source"].endswith("best_interim.json") else "complete",
                    "source": row["source"],
                }
            )
        summary.append(
            {
                "method": METHOD_LABELS[software],
                "n_drugs": str(len(ordered)),
                "mean_test_auc": f"{mean(float(row['best_auc']) for row in ordered):.4f}",
                "trials_completed": ", ".join(str(row["completed"]) for row in ordered),
                "status": "interim snapshot" if any(row["source"].endswith("best_interim.json") for row in ordered) else "complete",
                "source": str(root),
            }
        )
    return detailed, summary


def main() -> int:
    parsed = args()
    previous = collect_previous(parsed.previous)
    previous_csv = parsed.tables_dir / "scfm_bench_scad_before_hparam_search.csv"
    previous_md = parsed.tables_dir / "scfm_bench_scad_before_hparam_search.md"
    write_csv(previous_csv, previous)
    write_md(
        previous_md,
        "SCAD Results Before scFM Hyperparameter Search",
        ["method", "n_drugs", "mean_test_auc", "mean_test_auprc", "source"],
        previous,
    )

    detailed, strict = collect_strict(parsed.strict_root)
    strict_csv = parsed.tables_dir / "scfm_bench_scad_strict_hparam_selection_detailed.csv"
    strict_md = parsed.tables_dir / "scfm_bench_scad_strict_hparam_selection_detailed.md"
    summary_csv = parsed.tables_dir / "scfm_bench_scad_strict_hparam_selection_summary.csv"
    summary_md = parsed.tables_dir / "scfm_bench_scad_strict_hparam_selection_summary.md"
    if detailed:
        write_csv(strict_csv, detailed)
        write_md(strict_md, "Strict SCAD Hyperparameter Search: Per-drug Results", ["method", "drug", "test_auc", "trials_completed", "status", "source"], detailed)
    if strict:
        write_csv(summary_csv, strict)
        write_md(summary_md, "Strict SCAD Hyperparameter Search: Current Best Methods", ["method", "n_drugs", "mean_test_auc", "trials_completed", "status", "source"], strict)
    print(f"Wrote pre-search backup for {len(previous)} methods; strict complete methods: {len(strict)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
