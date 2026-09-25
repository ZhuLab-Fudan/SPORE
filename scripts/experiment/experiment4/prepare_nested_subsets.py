#!/usr/bin/env python3
"""Create the fixed E4 nested, label-round-robin training subsets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from datasets import load_from_disk

from spore.posttraining.pilot_subsets import nested_stratified_order


FRACTIONS = (0.01, 0.03, 0.10, 0.30, 1.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--label-column", default="cell_type_ontology_term_id")
    parser.add_argument("--seed", type=int, default=37)
    args = parser.parse_args()

    dataset = load_from_disk(str(args.train_dataset))
    labels = [str(label) for label in dataset[args.label_column]]
    if len(labels) != 69809:
        raise ValueError(f"expected the fixed 69,809-row training pool, got {len(labels)}")
    order = nested_stratified_order(np.arange(len(labels), dtype=np.int64), labels, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    entries = {}
    for fraction in FRACTIONS:
        key = f"{round(fraction * 100)}pct"
        indices = order[:round(len(order) * fraction)]
        name = f"{key}.json"
        (args.output_dir / name).write_text(json.dumps(indices) + "\n", encoding="utf-8")
        entries[key] = {"fraction": fraction, "n_cells": len(indices), "indices": name,
                        "n_labels": len({labels[index] for index in indices})}
    manifest = {"source_n_obs": len(labels), "label_column": args.label_column,
                "seed": args.seed, "method": "seeded label-round-robin", "nested": True,
                "subsets": entries}
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
