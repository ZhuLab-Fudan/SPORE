"""Collect all reproducible cell-type metrics from compact predictions.

This collector never touches embeddings or checkpoints. It is intentionally
separate from the paper matrix so strict legacy aggregates remain auditable.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from spore.ontology.aosl import normalize_cl_id, parse_is_a_owl
from spore.ontology.metrics import extended_classification_report


def _load_label_map(directory: Path, shared: Path | None) -> dict[int, str]:
    path = directory / "label_map.json"
    if not path.exists():
        path = shared
    if path is not None and path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload = payload.get("id_to_label", payload)
        return {int(key): normalize_cl_id(value) for key, value in payload.items()}
    names = directory / "label_names.json"
    if names.exists():
        payload = json.loads(names.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            payload = payload.get("label_names", payload.get("names", payload))
        return {index: normalize_cl_id(value) for index, value in enumerate(payload)}
    raise FileNotFoundError(f"no label_map.json or label_names.json in {directory}")


def _load_predictions(directory: Path) -> list[dict[str, object]]:
    path = directory / "test_predictions.json"
    if not path.exists():
        path = directory / "test_val_predictions.json"
    if not path.exists():
        raise FileNotFoundError(f"no test prediction file in {directory}")
    rows = json.loads(path.read_text(encoding="utf-8"))
    if rows and "split" in rows[0]:
        rows = [row for row in rows if row["split"] == "test"]
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ontology-owl", type=Path, required=True)
    parser.add_argument("--shared-label-map", type=Path)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("prediction_dirs", nargs="+", type=Path)
    args = parser.parse_args()

    graph, aliases = parse_is_a_owl(args.ontology_owl)
    rows: list[dict[str, object]] = []
    for directory in args.prediction_dirs:
        try:
            predictions = _load_predictions(directory)
            id_to_label = _load_label_map(directory, args.shared_label_map)
            class_ids = [id_to_label[index] for index in range(len(id_to_label))]
            y_true = [int(row["label_id"]) for row in predictions]
            y_pred = [int(row["pred_id"]) for row in predictions]
            metrics = extended_classification_report(y_true, y_pred, class_ids, graph, aliases)
        except (FileNotFoundError, KeyError, ValueError) as error:
            print(f"skip {directory}: {error}")
            continue
        rows.append({"run": directory.name, "source": str(directory), "n": len(predictions), **metrics})

    rows.sort(key=lambda row: str(row["run"]))
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        fields = list(rows[0]) if rows else ["run"]
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Cell-Type Prediction Metrics",
        "",
        f"Ontology: `{args.ontology_owl}`",
        "",
        "Strict metrics, conservative hierarchy-compatible metrics, and ancestor-overlap hierarchical F1 are computed from saved test predictions. Flat micro-F1 is retained as an audit because it equals accuracy for single-label classification. LCAD is intentionally not filled here until the scFM-Bench legacy ontology/edge-weight files are supplied; the published LCAD protocol is not interchangeable with the current OWL-only graph.",
        "",
        "| Run | N | Acc. | Macro-F1 | Micro-F1 | Weighted-F1 | Bal. Acc. | hF | hAcc. | hMacro-F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['run']} | {row['n']} | {float(row['accuracy']):.4f} | "
            f"{float(row['macro_f1']):.4f} | {float(row['micro_f1']):.4f} | "
            f"{float(row['weighted_f1']):.4f} | {float(row['balanced_accuracy']):.4f} | "
            f"{float(row['hierarchical_f1']):.4f} | {float(row['hierarchy_corrected_accuracy']):.4f} | "
            f"{float(row['hierarchy_corrected_macro_f1']):.4f} |"
        )
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"n_runs": len(rows), "output_csv": str(args.output_csv), "output_md": str(args.output_md)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
