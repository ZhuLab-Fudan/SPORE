#!/usr/bin/env python3
"""Native UCE post-training implementation on the official sentence path."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pickle
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from spore.ontology.aosl import asymmetric_ontology_soft_label_loss, build_aosl_artifacts, parse_is_a_owl
from spore.ontology.metrics import build_child_matrix, celltype_prediction_metrics
from spore.posttraining import (
    ContextTargetStore,
    build_adamw,
    context_batch_activity,
    configure_trainable,
    load_sparse_gene_targets,
    normalized_cosine_regression_loss,
    sample_gene_ids,
    normalize_selection_metric,
    selection_value,
)
from spore.posttraining.lora import (
    apply_lora,
    configure_lora_trainable,
    merged_state_dict,
)

uce_root_setting = os.environ.get("UCE_ROOT")
if uce_root_setting:
    UCE_ROOT = Path(uce_root_setting).expanduser().resolve()
else:
    upstream_spec = importlib.util.find_spec("eval_data")
    if upstream_spec is None or upstream_spec.origin is None:
        raise RuntimeError("Set UCE_ROOT to the acquired upstream UCE checkout")
    UCE_ROOT = Path(upstream_spec.origin).resolve().parent
if not (UCE_ROOT / "eval_data.py").is_file() or not (UCE_ROOT / "model.py").is_file():
    raise RuntimeError("UCE_ROOT must contain upstream eval_data.py and model.py")
if str(UCE_ROOT) not in sys.path:
    sys.path.insert(0, str(UCE_ROOT))
from eval_data import MultiDatasetSentenceCollator, MultiDatasetSentences  # noqa: E402
from model import TransformerModel  # noqa: E402


class CellTypeModel(nn.Module):
    def __init__(self, backbone: nn.Module, n_labels: int, hidden_dim: int, dropout: float, context_dim: int | None = None, genept_dim: int | None = None) -> None:
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Sequential(
            nn.Linear(1280, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, n_labels)
        )
        self.context_projector = (
            nn.Sequential(nn.Linear(1280, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, context_dim))
            if context_dim is not None else None
        )
        self.genept_projector = nn.Linear(5120, genept_dim, bias=False) if genept_dim else None

    def encode(self, sentences: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        token_embeddings = self.backbone.pe_embedding(sentences.long())
        token_embeddings = F.normalize(token_embeddings, dim=2)
        _, cell_embedding = self.backbone(token_embeddings.permute(1, 0, 2), mask=mask)
        return cell_embedding

    def forward(self, sentences: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encode(sentences, mask))


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


class SeededSentenceDataset(Dataset):
    """Make UCE's native per-cell sentence sampling reproducible.

    Upstream ``MultiDatasetSentences`` samples genes via NumPy's process-wide
    RNG in ``__getitem__``.  A fixed row seed preserves its native sampling
    rule while preventing dataloader order or an earlier validation pass from
    changing a cell's input sentence.  This wrapper is opt-in so archived
    configurations retain their historical behavior.
    """

    def __init__(self, dataset: Dataset, *, seed: int, stream: int) -> None:
        self.dataset = dataset
        self.seed = int(seed)
        self.stream = int(stream)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        state = np.random.get_state()
        try:
            row_seed = (self.seed + self.stream * 1_000_003 + int(index)) % (2**32)
            np.random.seed(row_seed)
            return self.dataset[int(index)]
        finally:
            np.random.set_state(state)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("config", type=Path); return p.parse_args()


def main() -> int:
    import yaml
    cfg = yaml.safe_load(parse_args().config.read_text(encoding="utf-8"))

    def expand(value):
        if isinstance(value, str):
            return os.path.expandvars(value)
        if isinstance(value, dict):
            return {key: expand(item) for key, item in value.items()}
        if isinstance(value, list):
            return [expand(item) for item in value]
        return value

    # Launch machine profiles export path variables; this keeps the experiment
    # config portable without changing its training semantics.
    cfg = expand(cfg)
    set_seed(int(cfg.get("seed", 37)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Some NAS/FUSE mounts reject a redundant mkdir even when the directory is
    # already visible. Avoid changing the experiment path or copying the large
    # UCE cache: only create local output/work directories when they are absent.
    work = Path(cfg["work_dir"])
    if not work.exists():
        work.mkdir(parents=True, exist_ok=True)
    output = Path(cfg["output_dir"])
    if not output.exists():
        output.mkdir(parents=True, exist_ok=True)
    name = cfg.get("dataset_name", "input_gene_symbols")
    with (work / f"{name}_shapes_dict.pkl").open("rb") as f: shapes = pickle.load(f)
    args = SimpleNamespace(
        pad_length=int(cfg.get("pad_length", 1536)), pad_token_idx=0, chrom_token_left_idx=1,
        chrom_token_right_idx=2, cls_token_idx=3, CHROM_TOKEN_OFFSET=143574,
    sample_size=int(cfg.get("sample_size", 1024)), npzs_dir=str(work) + "/",
    )
    dataset = MultiDatasetSentences([name], shapes, args,
        dataset_to_protein_embeddings_path=str(work / f"{name}_pe_idx.torch"),
        datasets_to_chroms_path=str(work / f"{name}_chroms.pkl"),
        datasets_to_starts_path=str(work / f"{name}_starts.pkl"), npzs_dir=str(work) + "/")

    sampling_seed = cfg.get("sentence_sampling_seed")

    def sampled_dataset(stream: int) -> Dataset:
        if sampling_seed is None:
            return dataset
        return SeededSentenceDataset(dataset, seed=int(sampling_seed), stream=stream)

    collator = MultiDatasetSentenceCollator(args)
    adata = ad.read_h5ad(cfg["metadata_h5ad"], backed="r")
    label_col = cfg.get("label_col", "cell_type_ontology_term_id")
    mode = str(cfg.get("mode", ""))
    is_embedding_export = mode in {"export_embeddings", "export_frozen_embeddings"}
    export_checkpoint = None
    if mode == "export_embeddings":
        export_checkpoint = torch.load(
            cfg["posttrain_checkpoint"], map_location="cpu", weights_only=True
        )
    if label_col in adata.obs:
        labels_raw = adata.obs[label_col].astype(str).to_numpy()
    elif is_embedding_export:
        labels_raw = np.full(adata.n_obs, "unknown", dtype=object)
    else:
        raise KeyError(f"Missing label column {label_col!r} in {cfg['metadata_h5ad']}")
    if export_checkpoint is not None:
        names = list(export_checkpoint.get("label_names") or [])
        if not names:
            classifier_weights = [
                value for key, value in export_checkpoint["model_state_dict"].items()
                if key.startswith("classifier.") and value.ndim == 2
            ]
            if not classifier_weights:
                raise KeyError("Cannot infer classifier size from export checkpoint")
            names = [f"label_{i}" for i in range(int(classifier_weights[-1].shape[0]))]
        # Export does not use labels, but the model wrapper still needs a valid
        # classifier shape. Keep a harmless placeholder target for the dataset.
        labels = np.zeros(adata.n_obs, dtype=np.int64)
    else:
        names = sorted(set(labels_raw.tolist())); mapping = {x: i for i, x in enumerate(names)}
        labels = np.asarray([mapping[x] for x in labels_raw], dtype=np.int64)
    split_col = cfg.get("split_col", "split")
    if split_col in adata.obs:
        splits = adata.obs[split_col].astype(str).to_numpy()
        train_idx = np.flatnonzero(splits == "train"); val_idx = np.flatnonzero(splits == "val")
        test_idx = np.flatnonzero(splits == "test")
    elif is_embedding_export:
        train_idx = val_idx = test_idx = np.arange(adata.n_obs, dtype=np.int64)
    else:
        raise KeyError(f"Missing split column {split_col!r} in {cfg['metadata_h5ad']}")
    if cfg.get("pilot_subset_manifest"):
        from spore.posttraining import load_subset_indices
        train_key = cfg.get("pilot_train_subset")
        val_key = cfg.get("pilot_val_subset")
        if not train_key or not val_key:
            raise ValueError("pilot_subset_manifest requires pilot_train_subset and pilot_val_subset")
        train_idx = load_subset_indices(
            cfg["pilot_subset_manifest"], str(train_key), source_n_obs=adata.n_obs
        )
        val_idx = load_subset_indices(
            cfg["pilot_subset_manifest"], str(val_key), source_n_obs=adata.n_obs
        )

    model = TransformerModel(token_dim=5120, d_model=1280, nhead=20, d_hid=int(cfg.get("d_hid", 5120)),
        nlayers=int(cfg.get("nlayers", 33)), output_dim=1280, dropout=0.05)
    empty = torch.zeros(145469, 5120); model.pe_embedding = nn.Embedding.from_pretrained(empty)
    state = torch.load(cfg["model_checkpoint"], map_location="cpu", weights_only=True); model.load_state_dict(state, strict=True)
    # UCE's loader still resolves ``model_files/new_species_protein_embeddings.csv``
    # relative to its package root. Keep that external-package assumption local
    # to this call instead of requiring every launch YAML to use that cwd.
    previous_cwd = Path.cwd()
    os.chdir(UCE_ROOT)
    try:
        from evaluate import get_ESM2_embeddings

        esm_embeddings = get_ESM2_embeddings(
            SimpleNamespace(token_file=cfg["token_file"], token_dim=5120)
        )
    finally:
        os.chdir(previous_cwd)
    # GenePT controls whether the semantic projector loss is computed; it does
    # not itself decide whether the large native vocabulary is updated.
    model.pe_embedding = nn.Embedding.from_pretrained(
        esm_embeddings, freeze=bool(cfg.get("freeze_gene_embeddings", True))
    )
    context_targets = None
    context_dim = None
    if cfg.get("context_loss", "none") != "none":
        if not cfg.get("context_embedding_dir") or not cfg.get("context_cell_map"):
            raise ValueError("context_embedding_dir and context_cell_map are required for context loss")
        context_targets = ContextTargetStore(cfg["context_embedding_dir"], cfg["context_cell_map"])
        context_dim = int(context_targets.embeddings.shape[1])
        if cfg["context_loss"] == "bank":
            train_cell_ids = [str(adata.obs.iloc[int(row)].get("soma_joinid", row)) for row in train_idx]
            train_context_ids = [context_targets.lookup(cell_id)[0] for cell_id in train_cell_ids]
            context_targets.prepare_bank(train_context_ids, output / "context_bank.json")
    genept = None
    genept_dim = None
    if cfg.get("genept_mode", "none") != "none":
        if not cfg.get("genept_targets_dir"):
            raise ValueError("genept_targets_dir is required when genept_mode is enabled")
        genept = load_sparse_gene_targets(cfg["genept_targets_dir"])
        genept_dim = int(genept[1].shape[1])
    wrapped = CellTypeModel(
        model, len(names), int(cfg.get("hidden_dim", 512)), float(cfg.get("dropout", 0.1)),
        context_dim, genept_dim,
    ).to(device)
    if cfg.get("init_checkpoint") and not is_embedding_export:
        init = torch.load(cfg["init_checkpoint"], map_location="cpu", weights_only=True)
        if "classifier_state_dict" in init:
            classifier_state = init["classifier_state_dict"]
        elif "model_state_dict" in init:
            classifier_state = {
                key[len("classifier.") :]: value
                for key, value in init["model_state_dict"].items()
                if key.startswith("classifier.")
            }
            if not classifier_state:
                raise KeyError("Stage-1 model_state_dict contains no classifier.* parameters")
        else:
            classifier_state = init
        wrapped.classifier.load_state_dict(classifier_state)

    if is_embedding_export:
        checkpoint_path = None
        if export_checkpoint is not None:
            checkpoint_path = Path(cfg["posttrain_checkpoint"])
            backbone_state = {
                key[len("backbone.") :]: value
                for key, value in export_checkpoint["model_state_dict"].items()
                if key.startswith("backbone.")
            }
            if not backbone_state:
                raise KeyError("Export checkpoint has no backbone.* parameters")
            wrapped.backbone.load_state_dict(backbone_state, strict=True)
        wrapped.eval()
        loader = DataLoader(
            sampled_dataset(0),
            batch_size=int(cfg.get("embedding_batch_size", cfg.get("eval_batch_size", 1))),
            shuffle=False,
            collate_fn=collator,
        )
        embeddings = np.empty((len(dataset), 1280), dtype=np.float32)
        with torch.no_grad():
            for sentences, mask, idxs, _ in loader:
                cell_embedding = wrapped.encode(sentences.to(device), mask.to(device))
                row_indices = idxs.detach().cpu().numpy().astype(np.int64, copy=False)
                embeddings[row_indices] = cell_embedding.float().cpu().numpy()
        model_output = output / "model_outputs"
        model_output.mkdir(parents=True, exist_ok=True)
        np.save(model_output / "cell_emb.npy", embeddings)
        metadata = adata.obs.copy()
        metadata.insert(0, "row_index", np.arange(len(metadata), dtype=np.int64))
        metadata.to_csv(model_output / "adata_obs.csv", index=False)
        provenance = {
            "method": (
                "UCE post-trained cell embeddings"
                if checkpoint_path is not None else "UCE frozen native cell embeddings"
            ),
            "checkpoint": None if checkpoint_path is None else str(checkpoint_path),
            "base_checkpoint": str(cfg["model_checkpoint"]),
            "input_h5ad": str(cfg["metadata_h5ad"]),
            "n_cells": int(len(embeddings)),
            "embedding_dim": int(embeddings.shape[1]),
            "embedding_file": str(model_output / "cell_emb.npy"),
            "metadata_file": str(model_output / "adata_obs.csv"),
            "sentence_sampling_seed": sampling_seed,
            "sentence_sampling_stream": 0,
        }
        (output / "embedding_config.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
        print(json.dumps({"event": "uce_posttrain_embeddings_complete", **provenance}), flush=True)
        return 0
    if cfg.get("smoke_only"):
        loader = DataLoader(sampled_dataset(0), batch_size=1, shuffle=False, collate_fn=collator)
        sentences, mask, _, _ = next(iter(loader)); sentences, mask = sentences.to(device), mask.to(device)
        with torch.no_grad(): logits = wrapped(sentences, mask)
        print(json.dumps({"event":"uce_native_inference_smoke", "input_shape":list(sentences.shape), "logits_shape":list(logits.shape), "finite":bool(torch.isfinite(logits).all())}))
        return 0

    aosl_targets = None
    if cfg.get("loss", "flat_ce") == "aosl":
        if not cfg.get("ontology_owl"):
            raise ValueError("ontology_owl is required for AOSL")
        artifacts = build_aosl_artifacts(
            Path(cfg["ontology_owl"]), names,
            float(cfg.get("ontology_beta", 0.5)), float(cfg.get("ontology_tau", 1.0)),
            output / "ontology_aosl",
            Path(cfg["ontology_relationships"]) if cfg.get("ontology_relationships") else None,
        )
        aosl_targets = torch.from_numpy(artifacts["soft_targets"])

    def semantic_batch_loss(sentences, mask, idxs, labels):
        pooled = wrapped.encode(sentences, mask)
        logits = wrapped.classifier(pooled)
        cell_loss = (
            asymmetric_ontology_soft_label_loss(logits, labels, aosl_targets.to(device))
            if aosl_targets is not None else F.cross_entropy(logits, labels)
        )
        total = float(cfg.get("cell_loss_weight", 1.0)) * cell_loss
        context_value = None
        if context_targets is not None:
            cell_ids = [str(adata.obs.iloc[int(row)].get("soma_joinid", row)) for row in idxs.cpu().numpy()]
            rows = [context_targets.lookup(cell_id) for cell_id in cell_ids]
            target = torch.tensor(np.stack([row[1] for row in rows]), device=device)
            context_value = context_targets.compute_loss(
                wrapped.context_projector(pooled), target, [row[0] for row in rows],
                cfg["context_loss"], float(cfg.get("context_temperature", 0.07)),
            )
            total = total + float(cfg.get("context_weight", 0.1)) * context_value
        genept_value = None
        if genept is not None:
            token_ids, targets, target_mask = (item.to(device) for item in genept)
            sampled = sample_gene_ids(token_ids, target_mask, int(cfg.get("genept_batch_size", 1024)))
            rows = torch.searchsorted(token_ids, sampled)
            raw = wrapped.backbone.pe_embedding(sampled)
            genept_value = normalized_cosine_regression_loss(
                wrapped.genept_projector(raw), targets[rows], target_mask[rows]
            )
            total = total + float(cfg.get("genept_lambda", 0.05)) * genept_value
        return total, cell_loss, context_value, genept_value

    train_subset = Subset(sampled_dataset(11), train_idx.tolist())
    val_subset = Subset(sampled_dataset(17), val_idx.tolist())
    test_subset = Subset(sampled_dataset(23), test_idx.tolist())
    train_loader = DataLoader(train_subset, batch_size=int(cfg.get("batch_size", 1)), shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_subset, batch_size=int(cfg.get("eval_batch_size", cfg.get("batch_size", 1))), shuffle=False, collate_fn=collator)
    test_loader = DataLoader(test_subset, batch_size=int(cfg.get("eval_batch_size", cfg.get("batch_size", 1))), shuffle=False, collate_fn=collator)

    child_matrix = None
    if cfg.get("ontology_owl"):
        graph, aliases = parse_is_a_owl(Path(cfg["ontology_owl"]))
        child_matrix = build_child_matrix(graph, names, aliases)

    def evaluate_split(loader: DataLoader, indices: np.ndarray) -> tuple[dict[str, object], list[dict[str, object]]]:
        wrapped.eval()
        y_true: list[int] = []
        y_pred: list[int] = []
        rows: list[dict[str, object]] = []
        with torch.no_grad():
            for sentences, mask, idxs, _ in loader:
                logits = wrapped(sentences.to(device), mask.to(device))
                predictions = logits.argmax(dim=1).cpu().numpy().astype(np.int64)
                row_indices = idxs.cpu().numpy().astype(np.int64)
                truth = labels[row_indices]
                y_true.extend(truth.tolist())
                y_pred.extend(predictions.tolist())
                for row_index, true_label, pred_label in zip(row_indices, truth, predictions):
                    rows.append(
                        {
                            "row_index": int(row_index),
                            "cell_id": str(adata.obs.iloc[int(row_index)].get("soma_joinid", row_index)),
                            "split": str(splits[int(row_index)]) if split_col in adata.obs else "all",
                            "label_id": int(true_label),
                            "pred_id": int(pred_label),
                            "label_name": str(names[int(true_label)]),
                            "pred_name": str(names[int(pred_label)]),
                        }
                    )
        return celltype_prediction_metrics(y_true, y_pred, names, child_matrix=child_matrix), rows
    stage = str(cfg.get("stage", "full_after_head"))
    lora_rank = cfg.get("lora_rank")
    if lora_rank is not None and cfg.get("top_n_backbone_layers") is not None:
        raise ValueError("lora_rank and top_n_backbone_layers are mutually exclusive")
    configure_trainable(
        wrapped,
        stage,
        gene_embedding_prefixes=("backbone.pe_embedding.",),
        freeze_gene_embeddings=bool(cfg.get("freeze_gene_embeddings", True)),
        top_n_backbone_layers=cfg.get("top_n_backbone_layers"),
        layer_prefixes=("backbone.transformer_encoder.layers.",),
    )
    if lora_rank is not None:
        # The fused QKV in-proj weights are plain parameters, so LoRA wraps
        # the attention output projection and both FFN linear modules.
        replaced = apply_lora(
            wrapped,
            rank=int(lora_rank),
            alpha=float(cfg.get("lora_alpha", 16.0)),
            match=lambda name: name.endswith((".self_attn.out_proj", ".linear1", ".linear2")),
            layer_prefixes=("backbone.transformer_encoder.layers.",),
        )
        configure_lora_trainable(
            wrapped,
            gene_embedding_prefixes=("backbone.pe_embedding.",),
            freeze_gene_embeddings=bool(cfg.get("freeze_gene_embeddings", True)),
        )
        print(
            json.dumps(
                {
                    "event": "lora_applied",
                    "rank": int(lora_rank),
                    "alpha": float(cfg.get("lora_alpha", 16.0)),
                    "replaced_modules": len(replaced),
                }
            ),
            flush=True,
        )
    from spore.posttraining import trainable_parameter_summary
    trainable_parameters = trainable_parameter_summary(
        wrapped, gene_embedding_prefixes=("backbone.pe_embedding.",)
    )
    optimizer = build_adamw(
        wrapped,
        head_lr=float(cfg.get("head_lr", 1e-4)),
        backbone_lr=float(cfg.get("backbone_lr", 1e-6)),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
        gene_embedding_prefixes=("backbone.pe_embedding.",),
        gene_embedding_lr=cfg.get("gene_embedding_lr"),
    )
    selection_metric = normalize_selection_metric(str(cfg.get("selection_metric", "hierarchy_corrected_macro_f1")))
    # Pure Stage-1 parity/readout check on the exact pilot validation cells.
    # It is recorded for delta interpretation, never for checkpoint selection.
    epoch_zero_validation, _ = evaluate_split(val_loader, val_idx)
    print(
        json.dumps(
            {
                "event": "epoch_zero_validation",
                "selection_metric": selection_metric,
                "selection_value": selection_value(epoch_zero_validation, selection_metric),
                "hierarchy_corrected_accuracy": epoch_zero_validation.get("hierarchy_corrected_accuracy"),
                "hierarchy_corrected_macro_f1": epoch_zero_validation.get("hierarchy_corrected_macro_f1"),
            }
        ),
        flush=True,
    )
    best = -1.0
    best_epoch = 0
    history = []
    accumulation_steps = max(1, int(cfg.get("gradient_accumulation_steps", 1)))
    optimizer_steps_total = 0
    training_started_at = time.monotonic()
    train_cells_seen = 0
    epoch_context_losses: list[float] = []
    epoch_context_active_anchors = 0
    epoch_context_total_anchors = 0

    def update_best(selection: float, epoch: int) -> bool:
        nonlocal best, best_epoch
        if selection <= best:
            return False
        best = selection
        best_epoch = epoch
        if not bool(cfg.get("save_best_checkpoint", True)):
            return True
        payload = {
            "label_names": names,
            "config": cfg,
            "selection_metric": selection_metric,
            "selection_value": selection,
            "best_optimizer_step": optimizer_steps_total,
        }
        if stage == "head_only":
            payload["classifier_state_dict"] = {
                key: value.detach().cpu() for key, value in wrapped.classifier.state_dict().items()
            }
        else:
            # LoRA checkpoints are saved with the update folded into the
            # base weights so downstream native inference stays LoRA-unaware.
            source = merged_state_dict(wrapped) if lora_rank is not None else wrapped.state_dict()
            payload["model_state_dict"] = {
                key: value.detach().cpu() for key, value in source.items()
            }
        torch.save(payload, output / "best_model.pt")
        return True

    def validate(epoch: int, micro_step: int, *, reason: str) -> dict[str, object]:
        val_report, _ = evaluate_split(val_loader, val_idx)
        val_f1 = float(val_report["strict_macro_f1"])
        selection = selection_value(val_report, selection_metric)
        record = {
            "epoch": epoch,
            "micro_step": micro_step,
            "validation_reason": reason,
            "train_loss": float(np.mean(losses)),
            "validation": val_report,
            "val_accuracy": val_report["strict_accuracy"],
            "val_macro_f1": val_f1,
            "selection_metric": selection_metric,
            "selection_value": selection,
            "cell_loss": float(cell_loss.detach().cpu()),
            "context_loss": float(context_value.detach().cpu()) if context_value is not None else None,
            "context_loss_last_batch": float(context_value.detach().cpu()) if context_value is not None else None,
            "context_loss_epoch_mean": float(np.mean(epoch_context_losses)) if epoch_context_losses else None,
            "context_active_anchor_fraction": (
                epoch_context_active_anchors / epoch_context_total_anchors
                if epoch_context_total_anchors else None
            ),
            "context_active_anchors": epoch_context_active_anchors if context_value is not None else None,
            "context_total_anchors": epoch_context_total_anchors if context_value is not None else None,
            "genept_loss": float(genept_value.detach().cpu()) if genept_value is not None else None,
            "micro_steps": micro_step,
            "optimizer_steps": optimizer_steps_total,
            "effective_batch_size": int(cfg.get("batch_size", 1)) * accumulation_steps,
            "gradient_accumulation_steps": accumulation_steps,
        }
        history.append(record)
        improved = update_best(selection, epoch)
        print(json.dumps({**record, "improved": improved}), flush=True)
        return val_report

    reached_optimizer_budget = False
    for epoch in range(1, int(cfg.get("epochs", 3)) + 1):
        wrapped.train(); losses = []
        epoch_context_losses = []
        epoch_context_active_anchors = 0
        epoch_context_total_anchors = 0
        optimizer.zero_grad(set_to_none=True)
        for step, (sentences, mask, idxs, _) in enumerate(train_loader, start=1):
            sentences, mask = sentences.to(device), mask.to(device)
            y = torch.tensor(labels[idxs.long().numpy()], dtype=torch.long, device=device)
            train_cells_seen += int(y.shape[0])
            with torch.autocast(
                device_type="cuda", dtype=torch.bfloat16,
                enabled=bool(cfg.get("mixed_precision", False)) and device.type == "cuda",
            ):
                loss, cell_loss, context_value, genept_value = semantic_batch_loss(sentences, mask, idxs, y)
            if context_value is not None:
                cell_ids = [str(adata.obs.iloc[int(row)].get("soma_joinid", row)) for row in idxs.cpu().numpy()]
                resolved_context_ids = [context_targets.lookup(cell_id)[0] for cell_id in cell_ids]
                active, total = context_batch_activity(resolved_context_ids, cfg["context_loss"])
                epoch_context_active_anchors += active
                epoch_context_total_anchors += total
                epoch_context_losses.append(float(context_value.detach().cpu()))
            (loss / accumulation_steps).backward()
            is_last_batch = step == len(train_loader)
            did_optimizer_step = False
            if step % accumulation_steps == 0 or is_last_batch:
                torch.nn.utils.clip_grad_norm_(wrapped.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps_total += 1
                did_optimizer_step = True
            losses.append(float(loss.detach().cpu()))
            log_every_steps = int(cfg.get("log_every_steps", 0))
            if log_every_steps and step % log_every_steps == 0:
                print(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "micro_step": step,
                            "optimizer_steps": optimizer_steps_total,
                            "train_loss": losses[-1],
                        }
                    ),
                    flush=True,
                )
            interval = cfg.get("validation_interval_steps")
            if interval is not None and did_optimizer_step and optimizer_steps_total % int(interval) == 0:
                validate(epoch, step, reason="interval")
                wrapped.train()
            if cfg.get("max_optimizer_steps") is not None and optimizer_steps_total >= int(cfg["max_optimizer_steps"]):
                reached_optimizer_budget = True
                break
        validate(epoch, step, reason="epoch_end")
        if epoch - best_epoch >= int(cfg.get("patience", 5)):
            print(json.dumps({"event": "early_stopping", "epoch": epoch, "best_epoch": best_epoch}), flush=True)
            break
        if reached_optimizer_budget:
            print(json.dumps({"event": "reached_max_optimizer_steps", "max_optimizer_steps": int(cfg["max_optimizer_steps"])}), flush=True)
            break
    validation_report, validation_predictions = evaluate_split(val_loader, val_idx)
    skip_test_evaluation = bool(cfg.get("skip_test_evaluation", False))
    test_report, test_predictions = (None, []) if skip_test_evaluation else evaluate_split(test_loader, test_idx)
    prediction_file = output / "test_predictions.json"
    if not skip_test_evaluation:
        prediction_file.write_text(json.dumps(test_predictions, indent=2) + "\n", encoding="utf-8")
    (output / "validation_predictions.json").write_text(json.dumps(validation_predictions, indent=2) + "\n", encoding="utf-8")
    training_wall_seconds = time.monotonic() - training_started_at
    metrics = {
        "best_selection_metric": selection_metric,
        "best_selection_value": best,
        "best_epoch": best_epoch,
        "best_val_macro_f1": max(record["val_macro_f1"] for record in history),
        "history": history,
        "epoch_zero": {"validation": epoch_zero_validation},
        "validation": validation_report,
        "test": test_report,
        "prediction_artifact": None if skip_test_evaluation else {
            "path": str(prediction_file),
            "n_test": len(test_predictions),
            "schema": "celltype_prediction_v1",
        },
        "split_counts": {"train": int(len(train_idx)), "val": int(len(val_idx)), "test": int(len(test_idx))},
        "config": cfg,
        "optimization": {
            "micro_batch_size": int(cfg.get("batch_size", 1)),
            "gradient_accumulation_steps": accumulation_steps,
            "effective_batch_size": int(cfg.get("batch_size", 1)) * accumulation_steps,
            "optimizer_steps_total": optimizer_steps_total,
            "max_optimizer_steps": cfg.get("max_optimizer_steps"),
            "validation_interval_steps": cfg.get("validation_interval_steps"),
            "training_wall_seconds": training_wall_seconds,
            "train_cells_seen": train_cells_seen,
            "training_cells_per_second": train_cells_seen / max(training_wall_seconds, 1e-9),
        },
        "trainable_parameters": trainable_parameters,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (output / "label_map.json").write_text(
        json.dumps(
            {
                "label_column": label_col,
                "id_to_label": {str(index): label for index, label in enumerate(names)},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"event":"uce_two_stage_complete", "output_dir":str(output), **metrics}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
