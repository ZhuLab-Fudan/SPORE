#!/usr/bin/env python3
"""Run direct context retrieval from an existing trained Geneformer Spore checkpoint.

This is an inference-only path. It never creates an optimizer or updates the
checkpoint. The current 100k context bank is an ID/donor-held-out sanity bank;
an OOD run must provide a training-only candidate bank explicitly.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from spore.posttraining.runners.geneformer import (
    GeneformerCellClassifier,
    GeneformerCells,
    build_label_map,
    make_collator,
    set_trainable_mode,
)
from spore.posttraining.context import ContextTargetStore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--context-embedding-dir", type=Path, required=True)
    parser.add_argument("--context-cell-map", type=Path, required=True)
    parser.add_argument("--context-index", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-examples", type=int)
    parser.add_argument(
        "--dump-scores",
        action="store_true",
        help=(
            "also write the full query-by-prototype score matrix and its row "
            "labels. Opt-in and purely additive: predictions.csv and metrics.json "
            "are byte-identical either way, so paired analyses that need more than "
            "the top-5 (semantic margin, tissue-level rank) can be run without "
            "re-deriving anything."
        ),
    )
    return parser.parse_args()


def load_prototypes(index_path: Path, embedding_dir: Path) -> tuple[list[str], list[dict[str, object]], torch.Tensor]:
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index = sorted(index, key=lambda row: int(row["row"]))
    embeddings = np.load(embedding_dir / "context_embeddings.npy")
    if embeddings.shape[0] != len(index):
        raise ValueError("context embedding matrix and index have different lengths")
    values = torch.as_tensor(embeddings, dtype=torch.float32)
    values = torch.nn.functional.normalize(values, dim=1)
    return [str(row["context_id"]) for row in index], [row["payload"] for row in index], values


def disease_f1(true_terms: list[str], pred_terms: list[str]) -> float:
    left, right = set(true_terms), set(pred_terms)
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    precision = len(left & right) / len(right)
    recall = len(left & right) / len(left)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


@torch.no_grad()
def main() -> int:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    checkpoint = args.checkpoint_dir / "best_model.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    train_dataset = config["train_dataset"]
    split_path = config[f"{args.split}_dataset"]
    label_to_id = build_label_map(train_dataset, config["label_column"])
    context_store = ContextTargetStore(args.context_embedding_dir, args.context_cell_map)
    context_ids, payloads, prototypes = load_prototypes(args.context_index, args.context_embedding_dir)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    genept_weight = state.get("genept_projector.weight")
    genept_target_dim = int(genept_weight.shape[0]) if genept_weight is not None else None

    model = GeneformerCellClassifier(
        config["pretrained_path"],
        len(label_to_id),
        float(config.get("dropout", 0.1)),
        context_dim=int(prototypes.shape[1]),
        context_projector_hidden_dim=int(config.get("context_projector_hidden_dim", 512)),
        genept_target_dim=genept_target_dim,
    )
    set_trainable_mode(model, config.get("mode", "full"), config.get("genept_mode", "none"))
    device = torch.device(args.device if args.device != "auto" or torch.cuda.is_available() else "cpu")
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    prototypes = prototypes.to(device)

    dataset = GeneformerCells(
        split_path,
        label_to_id,
        config["label_column"],
        config.get("id_column", "soma_joinid"),
        args.max_examples,
        metadata_columns=config.get("metadata_columns", []),
        context_targets=context_store,
    )
    collator = make_collator(int(model.config.pad_token_id or 0), int(config.get("max_length") or model.config.max_position_embeddings))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collator)

    rows: list[dict[str, object]] = []
    score_rows: list[np.ndarray] = []
    query_rows: list[np.ndarray] = []
    top1_hits: list[bool] = []
    top5_hits: list[bool] = []
    reciprocal_ranks: list[float] = []
    component_rows: list[dict[str, object]] = []
    for batch in loader:
        pooled = model.encode(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        queries = model.context_embedding(pooled)
        scores = queries @ prototypes.T
        if args.dump_scores:
            score_rows.append(scores.detach().to(torch.float32).cpu().numpy())
            query_rows.append(queries.detach().to(torch.float32).cpu().numpy())
        k = min(5, scores.shape[1])
        top_scores, top_indices = scores.topk(k=k, dim=1)
        for idx in range(len(batch["cell_ids"])):
            true_id = str(batch["context_ids"][idx])
            ranked = top_indices[idx].tolist()
            true_rank = next((rank + 1 for rank, value in enumerate(torch.argsort(scores[idx], descending=True).tolist()) if context_ids[value] == true_id), None)
            top1 = context_ids[ranked[0]] == true_id
            top5 = true_id in {context_ids[value] for value in ranked}
            true_payload = payloads[context_ids.index(true_id)]
            pred_payload = payloads[ranked[0]]
            row = {
                "cell_id": str(batch["cell_ids"][idx]),
                "true_context_id": true_id,
                "pred_context_id": context_ids[ranked[0]],
                "rank_true_context": true_rank,
                "top1_score": float(top_scores[idx, 0].cpu()),
                "top5_context_ids": json.dumps([context_ids[value] for value in ranked]),
                "true_tissue": true_payload["tissue"],
                "pred_tissue": pred_payload["tissue"],
                "true_tissue_general": true_payload["tissue_general"],
                "pred_tissue_general": pred_payload["tissue_general"],
                "true_disease_terms": json.dumps(true_payload["disease_terms"]),
                "pred_disease_terms": json.dumps(pred_payload["disease_terms"]),
            }
            rows.append(row)
            top1_hits.append(top1)
            top5_hits.append(top5)
            reciprocal_ranks.append(1.0 / true_rank if true_rank else 0.0)
            component_rows.append({
                "true_context_id": true_id,
                "fine_tissue_correct": pred_payload["tissue"] == true_payload["tissue"],
                "tissue_general_correct": pred_payload["tissue_general"] == true_payload["tissue_general"],
                "disease_f1": disease_f1(true_payload["disease_terms"], pred_payload["disease_terms"]),
            })

    predictions = pd.DataFrame(rows)
    components = pd.DataFrame(component_rows)
    class_counts = predictions["true_context_id"].value_counts()
    class_hits = predictions.assign(hit=top5_hits).groupby("true_context_id")["hit"].mean()
    metrics = {
        "protocol": "Spore direct context retrieval; donor-held-out ID sanity",
        "checkpoint": str(checkpoint),
        "split": args.split,
        "n_cells": int(len(predictions)),
        "n_context_prototypes": len(context_ids),
        "recall_at_1": float(np.mean(top1_hits)),
        "recall_at_5": float(np.mean(top5_hits)),
        "macro_recall_at_5": float(class_hits.mean()),
        "mrr": float(np.mean(reciprocal_ranks)),
        "fine_tissue_accuracy": float(components["fine_tissue_correct"].mean()),
        "tissue_general_accuracy": float(components["tissue_general_correct"].mean()),
        "disease_f1": float(components["disease_f1"].mean()),
        "study_ood": False,
        "note": "The current candidate bank is built from the 100k context manifest and is not a strict study-OOD bank.",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output_dir / "predictions.csv", index=False)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    if args.dump_scores:
        # Row labels come from the written predictions so the matrix can never
        # drift out of alignment with predictions.csv.
        np.save(args.output_dir / "scores.npy", np.concatenate(score_rows).astype(np.float32))
        np.save(args.output_dir / "queries.npy", np.concatenate(query_rows).astype(np.float32))
        (args.output_dir / "score_columns.json").write_text(
            json.dumps(
                {"cell_ids": predictions["cell_id"].tolist(), "context_ids": context_ids},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
