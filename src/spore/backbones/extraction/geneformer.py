"""Geneformer frozen cell-embedding extraction behind a Spore artifact contract.

The model-native tokenizer and extractor remain deliberately explicit here:
Geneformer consumes loom shards with its own tokenization and returns a CSV
whose numeric embedding columns are separated into the standard Spore
``embeddings.npy`` and ``metadata.csv`` artifact pair.  The thin executable
adapter stays under ``scripts/benchmark/geneformer/`` because it must run in
the package-owned Geneformer environment.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


LABEL_COLUMNS = [
    "soma_joinid",
    "dataset_id",
    "assay",
    "cell_type",
    "cell_type_ontology_term_id",
    "tissue",
    "tissue_general",
    "disease",
    "donor_id",
    "suspension_type",
    "is_primary_data",
    "split",
    "label",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Geneformer tokenizer and embedding extractor.")
    parser.add_argument("--loom-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-prefix", default="spore_geneformer")
    parser.add_argument("--embedding-prefix", default="geneformer_embeddings")
    parser.add_argument("--nproc", type=int, default=4)
    parser.add_argument("--forward-batch-size", type=int, default=16)
    parser.add_argument("--max-ncells", type=int, default=0, help="0 means all tokenized cells.")
    parser.add_argument("--skip-tokenize", action="store_true")
    return parser.parse_args()


def split_embedding_csv(path: Path, output_dir: Path) -> tuple[np.ndarray, pd.DataFrame]:
    """Write the unchanged Spore embedding/metadata artifact pair from Geneformer CSV."""
    table = pd.read_csv(path, index_col=0)
    numeric_cols = [col for col in table.columns if str(col).isdigit()]
    if not numeric_cols:
        numeric_cols = [col for col in table.columns if pd.api.types.is_numeric_dtype(table[col])]
    embeddings = table[numeric_cols].to_numpy(dtype=np.float32)
    metadata = table[[col for col in table.columns if col not in numeric_cols]].copy()
    np.save(output_dir / "embeddings.npy", embeddings)
    metadata.to_csv(output_dir / "metadata.csv", index=False)
    return embeddings, metadata


def main() -> int:
    """Run the unchanged native Geneformer extraction and write compact provenance."""
    from geneformer import EmbExtractor, TranscriptomeTokenizer
    import geneformer.emb_extractor as geneformer_emb_extractor
    from tqdm import trange

    # Some Geneformer releases import tqdm.notebook.trange at module import time,
    # which fails in non-Jupyter tmux jobs without ipywidgets. Keep extraction
    # terminal-safe without modifying the external package checkout.
    geneformer_emb_extractor.trange = trange

    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = (args.output_dir / args.dataset_prefix).with_suffix(".dataset")
    if not args.skip_tokenize or not dataset_path.exists():
        attr_map = {col: col for col in LABEL_COLUMNS}
        tokenizer = TranscriptomeTokenizer(attr_map, nproc=args.nproc)
        tokenizer.tokenize_data(args.loom_dir, args.output_dir, args.dataset_prefix)

    extractor = EmbExtractor(
        model_type="Pretrained",
        num_classes=0,
        emb_mode="cell",
        cell_emb_style="mean_pool",
        max_ncells=None if args.max_ncells <= 0 else args.max_ncells,
        emb_layer=-1,
        emb_label=LABEL_COLUMNS,
        forward_batch_size=args.forward_batch_size,
        nproc=args.nproc,
    )
    extractor.extract_embs(args.model_dir, dataset_path, args.output_dir, args.embedding_prefix)
    csv_path = (args.output_dir / args.embedding_prefix).with_suffix(".csv")
    embeddings, metadata = split_embedding_csv(csv_path, args.output_dir)

    metrics = {
        "model": "geneformer",
        "n_cells": int(embeddings.shape[0]),
        "embedding_dim": int(embeddings.shape[1]),
        "embedding_file": "embeddings.npy",
        "metadata_file": "metadata.csv",
        "tokenized_dataset": str(dataset_path),
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    provenance = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": "geneformer_frozen",
        "loom_dir": str(args.loom_dir),
        "model_dir": str(args.model_dir),
        "dataset_path": str(dataset_path),
        "nproc": args.nproc,
        "forward_batch_size": args.forward_batch_size,
        "max_ncells": None if args.max_ncells <= 0 else args.max_ncells,
        "embedding_csv": str(csv_path),
    }
    (args.output_dir / "provenance.yaml").write_text(yaml.safe_dump(provenance, sort_keys=False), encoding="utf-8")
    print(json.dumps({"event": "geneformer_embeddings_complete", **metrics}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
