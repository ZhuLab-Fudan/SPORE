#!/usr/bin/env python3
"""Collector: formal Table 6 Full-Spore metrics from checkpoint artifacts.

The formal Table 6 protocol uses the nested, label-stratified 1/3/10/30/100%
train subsets. Every nonempty endpoint is read only from the matching formal
checkpoint artifact. Missing endpoints remain blank rather than borrowing from
a prefix pilot, historic diagnostic, or a different checkpoint.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from sklearn.metrics import roc_auc_score


FRACTION_METADATA = {
    "1pct": (0.01, 698),
    "3pct": (0.03, 2094),
    "10pct": (0.10, 6981),
    "30pct": (0.30, 20943),
    "100pct": (1.0, 69809),
}
RUN_IDS = {
    "1pct": "table6_full_spore_1pct_seed37_fixedsteps_20260907",
    "3pct": "table6_full_spore_3pct_seed37_fixedsteps_20260907",
    "10pct": "table6_full_spore_10pct_seed37_fixedsteps_20260907",
    "30pct": "table6_full_spore_30pct_seed37_fixedsteps_20260907",
    "100pct": "table6_full_spore_100pct_seed37",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("./data/sporebench_v0_1/results/experiment4"),
    )
    parser.add_argument(
        "--csv-out",
        type=Path,
        default=Path("results/tables/experiment4_ablation/table6_full_spore_scaling_fixedsteps_20260907.csv"),
    )
    parser.add_argument(
        "--markdown-out",
        type=Path,
        default=Path("results/tables/experiment4_ablation/table6_full_spore_scaling_fixedsteps_20260907.md"),
    )
    parser.add_argument(
        "--scfm-results-root",
        type=Path,
        default=Path("./data/results/scfm_bench"),
    )
    parser.add_argument(
        "--ugrn-results-root",
        type=Path,
        default=Path("./data/ugrn/results/experiment4"),
    )
    return parser.parse_args()


def _read_frogs_accuracy(path: Path, task: str) -> float | None:
    if not path.is_file():
        return None
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("task") == task and row.get("accuracy_mean"):
                return float(row["accuracy_mean"])
    return None


def _read_ugrn_auprc(path: Path) -> float | None:
    if not path.is_file():
        return None
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("data") == "Test Avg" and row.get("mean_test_aupr"):
                return float(row["mean_test_aupr"])
    return None


def _read_cancerfinder_auroc(root: Path) -> float | None:
    """Return the four-domain mean AUROC only when every domain is complete."""
    values: list[float] = []
    for domain in ("Blood", "Bone", "Brain", "Eye"):
        prediction = root / domain / "Geneformer" / "dropout_0.1_decay_1e-06" / "predictions.csv"
        if not prediction.is_file():
            return None
        with prediction.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if not rows or not {"y_true", "y_pred"}.issubset(rows[0]):
            return None
        values.append(
            float(
                roc_auc_score(
                    [int(row["y_true"]) for row in rows],
                    [float(row["y_pred"]) for row in rows],
                )
            )
        )
    return sum(values) / len(values)


def _read_scad_macro_auc(root: Path, method: str) -> float | None:
    """Read test AUCs from validation-selected strict SCAD trials.

    ``best.json.best_auc`` is the Optuna objective. In the formal lane that
    objective is validation AUC, so it must not be reported as test AUC. The
    per-drug trial ledger retains both metrics; choose the highest validation
    AUC and report that exact trial's held-out test AUC.
    """
    values: list[float] = []
    for drug in ("Sorafenib", "NVP-TAE684", "PLX4720_451Lu", "Etoposide"):
        run_dir = root / method / drug
        best_path = run_dir / "best.json"
        trials_path = run_dir / "trials.csv"
        if not best_path.is_file() or not trials_path.is_file():
            return None
        payload = json.loads(best_path.read_text(encoding="utf-8"))
        if int(payload.get("n_trials", 0)) != 25:
            return None
        with trials_path.open(newline="", encoding="utf-8") as handle:
            trials = list(csv.DictReader(handle))
        eligible = [
            row
            for row in trials
            if row.get("selection_metric") == "val_auc"
            and row.get("val_auc") not in {None, ""}
            and row.get("auc") not in {None, ""}
            and row.get("failed_parse", "False").lower() != "true"
        ]
        if len(eligible) != 25:
            return None
        selected = max(eligible, key=lambda row: float(row["val_auc"]))
        values.append(float(selected["auc"]))
    return sum(values) / len(values)


def load_row(
    results_root: Path,
    scfm_results_root: Path,
    ugrn_results_root: Path,
    fraction: str,
) -> dict[str, object]:
    train_fraction, train_cells = FRACTION_METADATA[fraction]
    configured_root = results_root / RUN_IDS[fraction]
    # The Geneformer trainer appends ``_seed{seed}`` to output_dir. Keep the
    # YAML root human-readable, but resolve the actual artifact rather than
    # assuming that it has the identical basename.
    candidates = [configured_root / "metrics.json"]
    candidates.extend(
        sorted(results_root.glob(f"{RUN_IDS[fraction]}_seed*/metrics.json"))
    )
    metrics_path = next((path for path in candidates if path.exists()), candidates[0])
    row: dict[str, object] = {
        "fraction": fraction,
        "train_fraction": train_fraction,
        "train_cells": train_cells,
        "status": "pending",
        "strict_accuracy": None,
        "strict_macro_f1": None,
        "hacc": None,
        "hmacro_f1": None,
        "best_epoch": None,
        "best_step": None,
        "gene_go_accuracy": None,
        "gene_tissue_accuracy": None,
        "ugrn_auprc": None,
        "cancerfinder_auroc": None,
        "drug_sensitivity_auc": None,
        "source_metrics_json": str(metrics_path),
    }
    if not metrics_path.exists():
        return row

    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    test = payload["test"]
    best = payload["best"]
    row.update(
        status="cell_type_complete",
        strict_accuracy=test["strict_accuracy"],
        strict_macro_f1=test["strict_macro_f1"],
        hacc=test["hAcc"],
        hmacro_f1=test["hMacroF1"],
        best_epoch=best["epoch"],
        best_step=best["step"],
    )
    task_prefix = f"table6_full_spore_{fraction}_fixedsteps_20260908"
    frogs_summary = (
        scfm_results_root / "frogs" / "experiment4" / task_prefix
        / "scfm_bench_frogs_gene_tasks_summary.csv"
    )
    ugrn_summary = (
        ugrn_results_root / task_prefix
        / f"ugrn_baseline_emb_geneformer_table6_full_spore_{fraction}_fixedsteps_summary.csv"
    )
    row.update(
        gene_go_accuracy=_read_frogs_accuracy(frogs_summary, "go"),
        gene_tissue_accuracy=_read_frogs_accuracy(frogs_summary, "tissue"),
        ugrn_auprc=_read_ugrn_auprc(ugrn_summary),
        cancerfinder_auroc=_read_cancerfinder_auroc(
            scfm_results_root / "cancerfinder" / "experiment4" / task_prefix
        ),
        drug_sensitivity_auc=_read_scad_macro_auc(
            scfm_results_root / "scad_strict_hparam_selection_v3" / "experiment4",
            f"geneformer_table6_full_spore_{fraction}_fixedsteps",
        ),
    )
    downstream_keys = (
        "cancerfinder_auroc",
        "drug_sensitivity_auc",
        "gene_go_accuracy",
        "gene_tissue_accuracy",
        "ugrn_auprc",
    )
    if all(row[key] is not None for key in downstream_keys):
        row["status"] = "formal_bundle_complete"
    elif any(row[key] is not None for key in downstream_keys):
        row["status"] = "partial_e1_bundle"
    return row


def render_markdown(rows: list[dict[str, object]]) -> str:
    lines = [
        "# Table 6 Formal Full-Spore Fixed-Step Scaling",
        "",
        "Formal source ledger for Geneformer Full Spore (A1 Cell Ontology, A2 Tissue "
        "Context, A3 Gene Semantic), seed 37. The train subsets are nested and "
        "label-stratified over `1/3/10/30/100%`; every point receives 2,000 optimizer "
        "steps, and validation/test partitions are held fixed.",
        "",
        "Each nonempty endpoint is collected from the matching formal checkpoint's E1 "
        "artifact. Blank cells are pending, not zero. Earlier `1/5/10/25/100%` prefix "
        "and diagnostic tables are not sources for this formal table.",
        "",
        "| Train fraction | Train cells | Status | Strict accuracy | Strict macro-F1 | hAcc | hMacro-F1 | Cancer-Finder AUROC | Drug sensitivity AUC | Gene-GO | Gene-Tissue | UGRN AUPRC | Best epoch | Best step |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        if row["status"] == "pending":
            lines.append(
                "| {fraction} | {train_cells} | pending |  |  |  |  |  |  |  |  |  |  |  |".format(**row)
            )
        else:
            lines.append(
                "| {fraction} | {train_cells} | {status} | {strict_accuracy:.4f} | "
                "{strict_macro_f1:.4f} | {hacc:.4f} | {hmacro_f1:.4f} | "
                "{cancerfinder} | {drug_sensitivity} | {gene_go} | {gene_tissue} | {ugrn} | {best_epoch} | {best_step} |".format(
                    **row,
                    cancerfinder="" if row["cancerfinder_auroc"] is None else f"{row['cancerfinder_auroc']:.4f}",
                    drug_sensitivity="" if row["drug_sensitivity_auc"] is None else f"{row['drug_sensitivity_auc']:.4f}",
                    gene_go="" if row["gene_go_accuracy"] is None else f"{row['gene_go_accuracy']:.4f}",
                    gene_tissue="" if row["gene_tissue_accuracy"] is None else f"{row['gene_tissue_accuracy']:.4f}",
                    ugrn="" if row["ugrn_auprc"] is None else f"{row['ugrn_auprc']:.4f}",
                )
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    rows = [
        load_row(args.results_root, args.scfm_results_root, args.ugrn_results_root, fraction)
        for fraction in FRACTION_METADATA
    ]
    args.csv_out.parent.mkdir(parents=True, exist_ok=True)
    with args.csv_out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    args.markdown_out.write_text(render_markdown(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
