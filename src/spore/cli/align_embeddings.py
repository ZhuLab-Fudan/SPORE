from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from spore.artifacts.gene_embeddings import load_aligned_gene_embeddings


def read_gene_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Align gene embedding files to a target gene ID order."
    )
    parser.add_argument("--embedding-file", type=Path, required=True)
    parser.add_argument("--gene-ids", type=Path, required=True, help="One gene ID per line.")
    parser.add_argument("--output", type=Path, help="Optional .npy output for aligned matrix.")
    parser.add_argument("--missing", choices=["error", "zero"], default="error")
    parser.add_argument("--embedding-key", help="HDF5 dataset path for embedding matrix.")
    parser.add_argument("--gene-id-key", help="HDF5 dataset path for gene IDs.")
    args = parser.parse_args()

    gene_ids = read_gene_ids(args.gene_ids)
    aligned = load_aligned_gene_embeddings(
        args.embedding_file,
        gene_ids,
        missing=args.missing,
        embedding_key=args.embedding_key,
        gene_id_key=args.gene_id_key,
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.output, aligned.matrix)

    summary = {
        "embedding_file": str(args.embedding_file),
        "gene_ids": str(args.gene_ids),
        "output": None if args.output is None else str(args.output),
        "shape": list(aligned.matrix.shape),
        "matched_genes": len(aligned.matched_gene_ids),
        "missing_genes": len(aligned.missing_gene_ids),
        "coverage": aligned.coverage,
        "missing_preview": aligned.missing_gene_ids[:20],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
