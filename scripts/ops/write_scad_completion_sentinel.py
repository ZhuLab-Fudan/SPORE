#!/usr/bin/env python3
"""Write a SCAD completion sentinel only after four strict searches are valid."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


DRUGS = ("Sorafenib", "NVP-TAE684", "PLX4720_451Lu", "Etoposide")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-trials", type=int, default=25)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    records = []
    for drug in DRUGS:
        run_dir = args.results_root / args.method / drug
        best = run_dir / "best.json"
        trials = run_dir / "trials.csv"
        if not best.is_file() or not trials.is_file():
            raise FileNotFoundError(f"missing strict SCAD artifact for {drug}: {run_dir}")
        payload = json.loads(best.read_text(encoding="utf-8"))
        if int(payload.get("n_trials", 0)) != args.n_trials:
            raise ValueError(f"{drug} has {payload.get('n_trials')} trials, expected {args.n_trials}")
        with trials.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        valid = [
            row
            for row in rows
            if row.get("selection_metric") == "val_auc"
            and row.get("val_auc") not in {None, ""}
            and row.get("auc") not in {None, ""}
            and row.get("failed_parse", "False").lower() != "true"
        ]
        if len(valid) != args.n_trials:
            raise ValueError(f"{drug} has {len(valid)} valid validation-selected trials")
        selected = max(valid, key=lambda row: float(row["val_auc"]))
        records.append(
            {
                "drug": drug,
                "selected_validation_auc": float(selected["val_auc"]),
                "selected_test_auc": float(selected["auc"]),
                "trial": int(selected["trial"]),
                "best_json": str(best),
                "trials_csv": str(trials),
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "spore.scad-strict-completion.v1",
        "method": args.method,
        "n_trials_per_drug": args.n_trials,
        "drugs": records,
        "macro_test_auc": sum(row["selected_test_auc"] for row in records) / len(records),
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
