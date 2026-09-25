"""Compute strict and hierarchy-compatible metrics from named predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from spore.ontology.metrics import hierarchy_classification_report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--label-lookup", type=Path, required=True)
    parser.add_argument("--child-matrix", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    predictions = pd.read_csv(args.predictions)
    if "eval_mask" in predictions:
        predictions = predictions[predictions["eval_mask"].astype(str).str.lower().eq("true")]
    lookup = pd.read_parquet(args.label_lookup)
    labels = lookup["label"].astype(str).tolist()
    label_to_id = {label: i for i, label in enumerate(labels)}
    true_in_space = predictions["true_label"].astype(str).isin(label_to_id)
    pred_in_space = predictions["predicted_label"].astype(str).isin(label_to_id)
    valid = true_in_space & pred_in_space
    predictions = predictions[valid]
    true = [label_to_id[x] for x in predictions["true_label"].astype(str)]
    pred = [label_to_id[x] for x in predictions["predicted_label"].astype(str)]
    report = hierarchy_classification_report(true, pred, np.load(args.child_matrix))
    report.update(
        {
            "n": len(predictions),
            "n_true_labels_outside_classifier_space": int((~true_in_space).sum()),
            "n_predicted_labels_outside_classifier_space": int((~pred_in_space).sum()),
            "label_lookup": str(args.label_lookup),
            "child_matrix": str(args.child_matrix),
            "predictions": str(args.predictions),
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
