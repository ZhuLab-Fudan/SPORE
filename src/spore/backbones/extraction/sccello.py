"""Narrow scCello extraction from an existing Geneformer-tokenized dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenized-dataset", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help=(
            "Optional scCello classifier checkpoint. The extractor loads only "
            "backbone.* tensors and ignores the task head."
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-cells", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def run(args: argparse.Namespace) -> dict[str, object]:
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from datasets import load_from_disk
    from torch.utils.data import DataLoader
    from transformers import BertConfig

    # Upstream helpers import the model before cell_ontology imports helpers.
    # Preserving that order avoids the package's circular-import failure.
    from sccello.src.utils import helpers as _helpers  # noqa: F401
    from sccello.src.model_prototype_contrastive import (
        PrototypeContrastiveForMaskedLM,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_from_disk(str(args.tokenized_dataset))
    if args.max_cells > 0:
        dataset = dataset.select(range(min(args.max_cells, len(dataset))))
    config = BertConfig.from_pretrained(str(args.model_dir))
    config._attn_implementation = "eager"
    model = PrototypeContrastiveForMaskedLM.from_pretrained(
        str(args.model_dir),
        config=config,
    )
    if args.checkpoint is not None:
        checkpoint = torch.load(args.checkpoint, map_location="cpu")
        state = {
            key.removeprefix("backbone."): value
            for key, value in checkpoint.items()
            if key.startswith("backbone.")
        }
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(
            json.dumps(
                {
                    "loaded_checkpoint": str(args.checkpoint),
                    "loaded_backbone_tensors": len(state),
                    "missing_keys": len(missing),
                    "unexpected_keys": len(unexpected),
                }
            ),
            flush=True,
        )
    device = torch.device(args.device)
    model = model.to(device).eval()
    pad_id = int(model.config.pad_token_id)
    cls_id = int(model.config.vocab_size - 1)

    def collate(features):
        sequences = [
            [cls_id] + list(feature["input_ids"])[: args.max_length - 1]
            for feature in features
        ]
        width = max(len(sequence) for sequence in sequences)
        input_ids = []
        attention_mask = []
        for sequence in sequences:
            padding = width - len(sequence)
            input_ids.append(sequence + [pad_id] * padding)
            attention_mask.append([1] * len(sequence) + [0] * padding)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )
    chunks = []
    with torch.no_grad():
        for batch_index, batch in enumerate(loader, start=1):
            output = model.bert(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            # Match upstream pass_cell_cls=1, normalize=1 behavior.
            embeddings = model.cell_cls(output.last_hidden_state)[:, 0]
            embeddings = F.normalize(embeddings, p=2, dim=-1)
            chunks.append(embeddings.cpu().numpy().astype(np.float32))
            if batch_index % 100 == 0:
                print(
                    f"[scCello] {min(batch_index * args.batch_size, len(dataset))}/"
                    f"{len(dataset)}",
                    flush=True,
                )

    embeddings = np.concatenate(chunks, axis=0)
    model_output = args.output_dir / "model_outputs"
    model_output.mkdir(parents=True, exist_ok=True)
    np.save(model_output / "cell_emb.npy", embeddings)
    metadata_columns = [
        column
        for column in (
            "adata_order",
            "soma_joinid",
            "split",
            "label",
            "cell_type",
            "cell_type_ontology_term_id",
            "batch",
            "dataset_id",
            "donor_id",
        )
        if column in dataset.column_names
    ]
    pd.DataFrame({column: dataset[column] for column in metadata_columns}).to_csv(
        model_output / "adata_obs.csv",
        index=False,
    )
    metrics = {
        "model": "scCello",
        "checkpoint": str(args.checkpoint) if args.checkpoint is not None else None,
        "n_cells": int(embeddings.shape[0]),
        "embedding_dim": int(embeddings.shape[1]),
        "tokenized_dataset": str(args.tokenized_dataset),
        "embedding_file": str(model_output / "cell_emb.npy"),
    }
    (args.output_dir / "embedding_config.json").write_text(
        json.dumps(metrics, indent=2) + "\n",
        encoding="utf-8",
    )
    return metrics


def main() -> int:
    print(json.dumps(run(parse_args()), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
