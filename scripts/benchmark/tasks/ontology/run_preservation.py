#!/usr/bin/env python3
"""Evaluate ontology-aware class-distance preservation for cell embeddings.

Thin CLI wrapper around ``spore.tasks.ontology_preservation``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from spore.tasks.ontology_preservation import run_ontology_preservation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adata", type=Path, required=True)
    parser.add_argument("--embedding-file", type=Path, required=True)
    parser.add_argument("--metadata-csv", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--label-col", default="cell_type_ontology_term_id")
    parser.add_argument("--min-cells-per-label", type=int, default=10)
    parser.add_argument("--trim-proportion", type=float, default=0.2)
    parser.add_argument("--count-reference-csv", type=Path)
    parser.add_argument("--pca-reference-csv", type=Path)
    parser.add_argument("--cl-owl", type=Path, required=True)
    parser.add_argument(
        "--celltype-relationship-json",
        type=Path,
        help="Optional scCello-style JSON list with Cell Ontology id/pId edges.",
    )
    parser.add_argument("--method-variant", default="spore_cl_dag_shortest_path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    metrics = run_ontology_preservation(
        adata_path=args.adata,
        embedding_file=args.embedding_file,
        metadata_csv=args.metadata_csv,
        output_dir=args.output_dir,
        dataset_name=args.dataset_name,
        model_name=args.model_name,
        cl_owl=args.cl_owl,
        label_col=args.label_col,
        min_cells_per_label=args.min_cells_per_label,
        trim_proportion=args.trim_proportion,
        count_reference_csv=args.count_reference_csv,
        pca_reference_csv=args.pca_reference_csv,
        celltype_relationship_json=args.celltype_relationship_json,
        method_variant=args.method_variant,
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "metrics_json": str(args.output_dir / "metrics.json"),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
