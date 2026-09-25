#!/usr/bin/env python3
"""Compute the E3 truth-supported (observed-label) hMacro-F1 candidate table."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd

from spore.ontology.aosl import parse_is_a_owl
from spore.tasks.cell_type.annotation import parse_ontology_contract, score_predictions


METHOD_FILES = {
    "CellTypist": "predictions/celltypist.csv",
    "scTab Linear": "predictions/sctab_linear.csv",
    "scTab MLP": "predictions/sctab_mlp.csv",
    "scTab TabNet": "predictions/sctab_tabnet.csv",
    "HCE-scTab TabNet": "predictions/hce_sctab.csv",
    "SPORE / Geneformer": "predictions/geneformer_pt.csv",
    "SPORE / UCE": "predictions/uce_pt.csv",
    "SPORE / TF-Sapiens": "predictions/tf_sapiens_pt.csv",
}


def args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root", type=Path,
        default=Path("inputs/e3"),
    )
    parser.add_argument("--ontology", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path,
        default=Path("outputs/e3/ood_truth_supported_hmacro.csv"),
    )
    return parser.parse_args()


def main() -> int:
    options = args()
    graph, _ = parse_is_a_owl(options.ontology)
    contract = parse_ontology_contract(options.ontology)
    predictions = {
        method: pd.read_csv(options.input_root / relative)
        for method, relative in METHOD_FILES.items()
    }
    required = {"true_cl", "pred_cl"}
    for method, frame in predictions.items():
        # Frozen-baseline exports retain the locked ontology truth under its
        # explicit Census column name; PT exports already use true_cl.
        if "true_cl" not in frame and "cell_type_ontology_term_id" in frame:
            frame["true_cl"] = frame["cell_type_ontology_term_id"]
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{method}: missing columns {sorted(missing)}")
    truth_labels = sorted(predictions[next(iter(predictions))]["true_cl"].astype(str).unique())
    rows: list[dict[str, object]] = []
    for method, frame in predictions.items():
        metrics = score_predictions(
            frame["true_cl"].astype(str).tolist(),
            frame["pred_cl"].astype(str).tolist(),
            truth_labels,
            graph,
            contract.alternative_ids,
            replacements=contract.replacements,
            obsolete_ids=contract.obsolete_ids,
        )
        rows.append({
            "method": method,
            "setting": "study-disjoint OOD",
            "n_cells": len(frame),
            "truth_supported_classes": len(truth_labels),
            "ontology_corrected_accuracy": metrics["ontology_corrected_accuracy"],
            "ontology_corrected_hmacro_f1": metrics["ontology_corrected_macro_f1"],
            "strict_macro_f1": metrics["strict_macro_f1"],
            "hierarchical_f1": metrics["hierarchical_f1"],
            "lcad_error": metrics["lcad_error"],
        })
    options.output.parent.mkdir(parents=True, exist_ok=True)
    with options.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    labels_path = options.output.with_name(options.output.stem + "_labels.txt")
    markdown = options.output.with_suffix(".md")
    lines = [
        "# E3 OOD truth-supported hMacro-F1 candidate table",
        "",
        "Same 10,500-cell post-2023 study-disjoint OOD set and ontology-corrected scoring as the registered E3 table; macro-F1 target labels are the 56 classes observed in OOD truth.",
        "",
        "| Method | n cells | Truth-supported classes | Ontology-corrected hMacro-F1 | Strict Macro-F1 | hF | LCAD error |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['method']} | {row['n_cells']} | {row['truth_supported_classes']} | "
            f"{row['ontology_corrected_hmacro_f1']:.6f} | {row['strict_macro_f1']:.6f} | "
            f"{row['hierarchical_f1']:.6f} | {row['lcad_error']:.6f} |"
        )
    lines.extend([
        "",
        "This is a replacement-ready candidate view. The registered fixed-164-class table remains unchanged until the reporting estimand is explicitly approved.",
        "",
        f"Truth-supported label list: `{labels_path.name}`.",
    ])
    markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    labels_path.write_text("\n".join(truth_labels) + "\n", encoding="utf-8")
    print(f"wrote {options.output}")
    print(f"truth-supported labels: {len(truth_labels)}; methods: {len(rows)}")
    for row in rows:
        print(f"{row['method']}: {row['ontology_corrected_hmacro_f1']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
