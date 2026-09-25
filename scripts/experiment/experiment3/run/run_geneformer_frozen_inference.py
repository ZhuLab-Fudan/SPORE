#!/usr/bin/env python3
"""Run Geneformer V1 tokenization and the frozen integrated E3 cell head."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import anndata as ad
import loompy
import numpy as np
import pandas as pd
import torch
import yaml
from datasets import load_from_disk
from geneformer import TranscriptomeTokenizer
from scipy import sparse
from torch.utils.data import DataLoader

from spore.posttraining.runners.geneformer import GeneformerCellClassifier, make_collator


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--input-h5ad", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--label-map", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def write_loom(input_h5ad: Path, loom_path: Path) -> int:
    data = ad.read_h5ad(input_h5ad)
    required_obs = ["soma_joinid", "dataset_id", "study_key", "cell_type_ontology_term_id"]
    missing = [column for column in required_obs if column not in data.obs]
    if missing:
        raise KeyError(f"input H5AD is missing required obs columns: {missing}")
    if "feature_id" not in data.var:
        raise KeyError("input H5AD is missing var['feature_id']")
    if data.obs["soma_joinid"].astype(str).duplicated().any():
        raise ValueError("input H5AD has duplicate soma_joinid values")
    matrix = data.X.T
    if sparse.issparse(matrix):
        matrix = matrix.tocsc().astype(np.float32)
    else:
        matrix = np.asarray(matrix, dtype=np.float32)
    row_attrs = {"ensembl_id": data.var["feature_id"].astype(str).to_numpy()}
    if "feature_name" in data.var:
        row_attrs["feature_name"] = data.var["feature_name"].astype(str).to_numpy()
    col_attrs = {
        "n_counts": np.asarray(data.X.sum(axis=1)).reshape(-1).astype(np.float32),
        "filter_pass": np.ones(data.n_obs, dtype=np.int8),
    }
    for column in required_obs:
        col_attrs[column] = data.obs[column].astype("string").fillna("").astype(str).to_numpy()
    loom_path.parent.mkdir(parents=True, exist_ok=True)
    loompy.create(str(loom_path), matrix, row_attrs=row_attrs, col_attrs=col_attrs)
    return int(data.n_obs)


def tokenize(cfg: dict, work_dir: Path, expected: int) -> Path:
    dataset_name = "geneformer_ood"
    loom_dir = work_dir / "loom"
    loom_path = loom_dir / f"{dataset_name}.loom"
    dataset_dir = work_dir / "tokenized"
    dataset_path = dataset_dir / f"{dataset_name}.dataset"
    if dataset_path.exists():
        if len(load_from_disk(str(dataset_path))) != expected:
            raise ValueError(f"existing tokenized dataset has wrong coverage: {dataset_path}")
        return dataset_path
    if not loom_path.exists():
        raise FileNotFoundError(loom_path)
    dict_dir = Path(cfg["dictionary_dir"])
    tokenizer = TranscriptomeTokenizer(
        {
            "soma_joinid": "soma_joinid",
            "dataset_id": "dataset_id",
            "study_key": "study_key",
            "cell_type_ontology_term_id": "cell_type_ontology_term_id",
        },
        nproc=int(cfg.get("tokenizer_nproc", 4)),
        model_version="V2",
        special_token=False,
        model_input_size=2048,
        gene_median_file=dict_dir / "gene_median_dictionary_gc104M.pkl",
        token_dictionary_file=dict_dir / "token_dictionary_gc104M.pkl",
        gene_mapping_file=None,
    )
    dataset_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.tokenize_data(loom_dir, dataset_dir, dataset_name)
    dataset = load_from_disk(str(dataset_path))
    if len(dataset) != expected:
        raise ValueError(f"Geneformer tokenizer changed cell coverage: {len(dataset)} != {expected}")
    return dataset_path


def main() -> int:
    args = parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty output: {args.output_dir}")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    args.work_dir.mkdir(parents=True, exist_ok=True)
    loom_path = args.work_dir / "loom" / "geneformer_ood.loom"
    if loom_path.exists():
        with loompy.connect(str(loom_path), mode="r") as loom:
            expected = int(loom.shape[1])
    else:
        expected = write_loom(args.input_h5ad, loom_path)
    dataset_path = tokenize(cfg, args.work_dir, expected)
    dataset = load_from_disk(str(dataset_path))

    label_payload = json.loads(args.label_map.read_text(encoding="utf-8"))
    id_to_label_raw = label_payload["id_to_label"]
    id_to_label = {int(key): str(value) for key, value in id_to_label_raw.items()}
    label_names = [id_to_label[index] for index in range(len(id_to_label))]
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    n_labels, hidden_size = state["classifier.weight"].shape
    if n_labels != len(label_names):
        raise ValueError("checkpoint classifier width differs from frozen label map")
    context_dim = int(state["context_projector.2.weight"].shape[0])
    context_hidden = int(state["context_projector.0.weight"].shape[0])
    genept_dim = int(state["genept_projector.weight"].shape[0])
    model = GeneformerCellClassifier(
        cfg["pretrained_path"],
        n_labels=n_labels,
        dropout=float(cfg.get("dropout", 0.1)),
        context_dim=context_dim,
        context_projector_hidden_dim=context_hidden,
        genept_target_dim=genept_dim,
    )
    if model.config.hidden_size != hidden_size:
        raise ValueError("checkpoint hidden width differs from pretrained architecture")
    model.load_state_dict(state, strict=True)
    device_name = str(cfg.get("device", "auto"))
    device = torch.device("cuda" if device_name == "auto" and torch.cuda.is_available() else device_name)
    model.to(device).eval()
    collator = make_collator(pad_id=int(model.config.pad_token_id or 0), max_length=2048)

    class Rows(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return len(dataset)

        def __getitem__(self, index: int) -> dict:
            row = dataset[index]
            return {
                "input_ids": row["input_ids"],
                "label": 0,
                "cell_id": str(row["soma_joinid"]),
                "label_name": str(row["cell_type_ontology_term_id"]),
                "dataset_id": str(row["dataset_id"]),
                "study_key": str(row["study_key"]),
            }

    loader = DataLoader(
        Rows(),
        batch_size=int(cfg.get("batch_size", 64)),
        shuffle=False,
        num_workers=int(cfg.get("num_workers", 0)),
        collate_fn=collator,
    )
    prediction_rows: list[dict[str, str]] = []
    embedding_batches: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            pooled = model.encode(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            predictions = model.classifier(model.dropout(pooled)).argmax(1).cpu().tolist()
            embedding_batches.append(pooled.float().cpu().numpy())
            for index, pred in enumerate(predictions):
                prediction_rows.append(
                    {
                        "soma_joinid": batch["cell_ids"][index],
                        "dataset_id": batch["dataset_id"][index],
                        "study_key": batch["study_key"][index],
                        "true_cl": batch["label_names"][index],
                        "pred_cl": label_names[pred],
                    }
                )
    predictions = pd.DataFrame(prediction_rows)
    if len(predictions) != expected or predictions["soma_joinid"].duplicated().any():
        raise ValueError("Geneformer predictions failed exact cell-coverage validation")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = args.output_dir / "predictions.csv"
    embeddings_path = args.output_dir / "cell_emb.npy"
    predictions.to_csv(predictions_path, index=False)
    np.save(embeddings_path, np.vstack(embedding_batches).astype(np.float32))
    dict_dir = Path(cfg["dictionary_dir"])
    manifest = {
        "protocol": "experiment3_geneformer_frozen_direct_inference",
        "status": "predictions_complete_metrics_pending",
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256(args.checkpoint),
        "label_map": str(args.label_map),
        "label_map_sha256": sha256(args.label_map),
        "input_h5ad": str(args.input_h5ad),
        "input_h5ad_sha256": sha256(args.input_h5ad),
        "tokenized_dataset": str(dataset_path),
        "tokenization": {
            "expression": "raw counts in X",
            "gene_ids": "var['feature_id'] official Ensembl IDs",
            "model_contract": "Geneformer V1",
            "model_input_size": 2048,
            "special_token": False,
            "gene_mapping_file": None,
            "gene_median_sha256": sha256(dict_dir / "gene_median_dictionary_gc104M.pkl"),
            "token_dictionary_sha256": sha256(dict_dir / "token_dictionary_gc104M.pkl"),
        },
        "pooling": "first token, identical to the globally trained integrated head",
        "n_cells": len(predictions),
        "n_labels": len(label_names),
        "embedding_dim": int(hidden_size),
        "embeddings": str(embeddings_path),
        "embeddings_sha256": sha256(embeddings_path),
        "predictions": str(predictions_path),
        "predictions_sha256": sha256(predictions_path),
        "fit_performed": False,
        "target_labels_used_for_fitting": False,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
