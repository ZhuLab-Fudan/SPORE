#!/usr/bin/env python
"""Collect scFM-Bench downstream metrics into repo-level tables."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cancerfinder-root",
        type=Path,
        default=Path("results/raw/scfm_bench/cancerfinder_scgpt"),
    )
    parser.add_argument("--cancerfinder-model-dir", default="scGPT")
    parser.add_argument("--cancerfinder-model-label", default="scGPT-human")
    parser.add_argument(
        "--cancerfinder-output-name",
        default="scfm_bench_cancerfinder_scgpt_summary",
    )
    parser.add_argument(
        "--scad-root",
        type=Path,
        default=Path("results/raw/scfm_bench/scad_expression_baseline"),
    )
    parser.add_argument("--scad-model-label", default="expression_baseline_emb0")
    parser.add_argument(
        "--scad-output-name",
        default="scfm_bench_scad_expression_baseline_summary",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/tables"))
    return parser.parse_args()


def write_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path.with_suffix(".csv"), index=False)
    columns = list(df.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in df.iterrows():
        values = ["" if pd.isna(row[col]) else str(row[col]) for col in columns]
        lines.append("| " + " | ".join(values) + " |")
    path.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def task_output_path(output_dir: Path, output_name: str) -> Path:
    if output_dir.name != "tables":
        return output_dir / output_name
    if "cancerfinder" in output_name:
        return output_dir / "cancer_finder" / output_name
    if "scad" in output_name:
        return output_dir / "drug_sensitivity" / output_name
    return output_dir / output_name


def collect_cancerfinder(root: Path, model_dir: str, model_label: str) -> pd.DataFrame:
    """Collect Cancer-Finder metrics from scFM-Bench logs or predictions.

    Older scGPT/Geneformer runs write ``train_log_val.txt`` with a final
    metrics block. Some TEDDY runs only have ``predictions.csv`` containing
    ``y_true`` and probability-like ``y_pred`` columns, so compute the same
    summary directly in that case.
    """
    rows = []
    run_dirs = sorted(root.glob(f"*/{model_dir}/dropout_0.1_decay_1e-06"))
    for run_dir in run_dirs:
        domain = run_dir.relative_to(root).parts[0]
        log_path = run_dir / "train_log_val.txt"
        pred_path = run_dir / "predictions.csv"
        values = {}
        source = log_path
        if log_path.exists():
            lines = log_path.read_text(encoding="utf-8").splitlines()
            best_idx = next((i for i, line in enumerate(lines) if line.startswith("Best result:")), None)
            if best_idx is None:
                continue
            for line in lines[best_idx + 1: best_idx + 4]:
                match = re.match(r"\s*(Acc|AUROC|AUPRC):\s*([0-9.]+)", line)
                if match:
                    values[match.group(1).lower()] = float(match.group(2))
        elif pred_path.exists():
            pred = pd.read_csv(pred_path)
            if not {"y_true", "y_pred"}.issubset(pred.columns):
                continue
            y_true = pred["y_true"].astype(int)
            y_score = pred["y_pred"].astype(float)
            y_label = (y_score >= 0.5).astype(int)
            values = {
                "acc": accuracy_score(y_true, y_label),
                "auroc": roc_auc_score(y_true, y_score),
                "auprc": average_precision_score(y_true, y_score),
            }
            source = pred_path
        else:
            continue
        rows.append(
            {
                "task": "Cancer-Finder",
                "dataset": "TISCH",
                "model": model_label,
                "held_out_domain": domain,
                "accuracy": values.get("acc"),
                "auroc": values.get("auroc"),
                "auprc": values.get("auprc"),
                "source_log": str(source),
            }
        )
    return pd.DataFrame(rows).sort_values(["held_out_domain"]).reset_index(drop=True)


def collect_scad(root: Path, model_label: str) -> pd.DataFrame:
    columns = [
        "task",
        "dataset",
        "model",
        "drug",
        "bulk_auc",
        "bulk_auprc",
        "test_auc",
        "test_auprc",
        "source_log",
        "source_result",
    ]
    rows = []
    pattern = re.compile(
        r"BULK AUC:(?P<bulk_auc>[0-9.eE+-]+)\s+"
        r"BULK APR:(?P<bulk_apr>[0-9.eE+-]+)\s+"
        r"Average Test AUC = (?P<test_auc>[0-9.eE+-]+);\s+"
        r"Average Test Precision Recall = (?P<test_pr>[0-9.eE+-]+);\s+"
        r"path = (?P<path>.+)$"
    )
    for path in sorted(root.glob("**/*_train_test_summary_5folds_5seeds.txt")):
        if path.name.startswith("_"):
            continue
        drug = path.name.replace("_train_test_summary_5folds_5seeds.txt", "")
        if drug in {"xTrimoGene", "Geneformer", "scGPT", "scCello", "TEDDY"}:
            drug = path.parent.name
        text = path.read_text(encoding="utf-8").strip()
        match = pattern.search(text)
        if not match:
            continue
        rows.append(
            {
                "task": "DrugSensitivity/SCAD",
                "dataset": "SCAD processed split_norm",
                "model": model_label,
                "drug": drug,
                "bulk_auc": float(match.group("bulk_auc")),
                "bulk_auprc": float(match.group("bulk_apr")),
                "test_auc": float(match.group("test_auc")),
                "test_auprc": float(match.group("test_pr")),
                "source_log": str(path),
                "source_result": match.group("path"),
            }
        )
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns).sort_values(["drug"]).reset_index(drop=True)


def main() -> int:
    args = parse_args()
    cancerfinder = collect_cancerfinder(
        args.cancerfinder_root,
        args.cancerfinder_model_dir,
        args.cancerfinder_model_label,
    )
    scad = collect_scad(args.scad_root, args.scad_model_label)
    write_table(cancerfinder, task_output_path(args.output_dir, args.cancerfinder_output_name))
    write_table(scad, task_output_path(args.output_dir, args.scad_output_name))
    print(
        {
            "cancerfinder_rows": int(len(cancerfinder)),
            "scad_rows": int(len(scad)),
            "output_dir": str(args.output_dir),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
