"""Train or evaluate a cell-type head on tokenized Geneformer datasets.

This module is intentionally Spore-owned. Geneformer's built-in MTL loader
requires train and validation label maps to be identical, which is brittle for
rare labels in our deterministic CELLxGENE split. Here the label map is built
once from train and reused for validation/test.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from datasets import load_from_disk
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import BertConfig, BertModel
from spore.ontology.aosl import asymmetric_ontology_soft_label_loss, build_aosl_artifacts, parse_is_a_owl
from spore.ontology.metrics import build_child_matrix, celltype_prediction_metrics
from spore.posttraining.context import ContextTargetStore
from spore.posttraining.gene import NormalizedCosineRegressionLoss, sample_gene_ids
from spore.posttraining.selection import normalize_selection_metric, selection_value


@dataclass
class RunConfig:
    train_dataset: str
    val_dataset: str
    test_dataset: str
    pretrained_path: str
    output_dir: str
    init_checkpoint: str | None = None
    label_column: str = "cell_type_ontology_term_id"
    id_column: str = "soma_joinid"
    mode: str = "head_only"
    max_length: int | None = None
    batch_size: int = 16
    epochs: int = 1
    lr: float = 1e-4
    head_lr: float | None = None
    weight_decay: float = 0.01
    dropout: float = 0.1
    seed: int = 13
    device: str = "auto"
    max_train_examples: int | None = None
    train_indices_path: str | None = None
    max_val_examples: int | None = None
    max_test_examples: int | None = None
    max_train_steps: int | None = None
    eval_every_steps: int = 250
    num_workers: int = 0
    metadata_columns: list[str] | None = None
    extract_embeddings: int = 1
    extract_only: bool = False
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: list[str] | None = None
    loss: str = "flat_ce"
    ontology_owl: str | None = None
    ontology_relationships: str | None = None
    ontology_beta: float = 0.5
    ontology_tau: float = 0.5
    context_embedding_dir: str | None = None
    context_cell_map: str | None = None
    context_loss: str = "none"
    cell_loss_weight: float = 1.0
    context_weight: float = 0.1
    context_temperature: float = 0.07
    context_projector_hidden_dim: int = 512
    # Existing Geneformer PT checkpoints were selected on legacy ``macro_f1``
    # (strict macro F1). The default now uses the hierarchy-corrected metric;
    # see docs/handoffs/selection_metric_unification_20260924.md.
    selection_metric: str = "hierarchy_corrected_macro_f1"
    genept_targets_dir: str | None = None
    genept_mode: str = "none"
    genept_lambda_max: float = 0.05
    genept_ramp_ratio: float = 0.10
    genept_batch_size: int = 1024
    genept_loss_interval: int = 1
    genept_projector_lr_multiplier: float = 10.0
    genept_projector_warmup_ratio: float = 0.05
    genept_shuffle_seed: int | None = None
    freeze_classifier: bool = False
    # A3 redesign (2026-09-15): semantic residual injection E* = E + alpha W r
    # with alpha initialized to zero, plus an optional gene-gene relational
    # term on the sampled GenePT batch.
    gene_residual: bool = False
    gene_residual_lr_multiplier: float = 10.0
    gene_relational_lambda: float = 0.0
    # E4 diagnostics (opt-in, development only).
    gradient_affinity_every: int | None = None
    record_parameter_drift: bool = False


class GeneformerCells(Dataset):
    def __init__(
        self,
        path: str,
        label_to_id: dict[str, int],
        label_column: str,
        id_column: str,
        max_examples: int | None = None,
        indices_path: str | None = None,
        metadata_columns: list[str] | None = None,
        context_targets: ContextTargetStore | None = None,
    ):
        self.dataset = load_from_disk(path)
        if indices_path is not None:
            indices = json.loads(Path(indices_path).read_text(encoding="utf-8"))
            if isinstance(indices, dict):
                indices = indices["indices"]
            if not isinstance(indices, list) or not all(isinstance(i, int) for i in indices):
                raise ValueError(f"Expected a JSON list of integer row indices: {indices_path}")
            if any(i < 0 or i >= len(self.dataset) for i in indices):
                raise IndexError(f"Index manifest contains rows outside dataset: {indices_path}")
            self.dataset = self.dataset.select(indices)
        elif max_examples is not None:
            self.dataset = self.dataset.select(range(min(max_examples, len(self.dataset))))
        self.label_to_id = label_to_id
        self.label_column = label_column
        self.id_column = id_column
        self.metadata_columns = metadata_columns or []
        self.context_targets = context_targets

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.dataset[idx]
        label = str(row[self.label_column])
        if label not in self.label_to_id:
            raise KeyError(f"Label {label!r} is not present in train label map")
        item: dict[str, Any] = {
            "input_ids": row["input_ids"],
            "label": self.label_to_id[label],
            "cell_id": str(row.get(self.id_column, row.get("unique_cell_id", idx))),
            "label_name": label,
        }
        if self.context_targets is not None:
            context_id, context_target = self.context_targets.lookup(item["cell_id"])
            item["context_id"] = context_id
            item["context_target"] = context_target
        for column in self.metadata_columns:
            item[column] = row.get(column)
        return item


def make_collator(pad_id: int, max_length: int):
    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        lengths = [min(len(item["input_ids"]), max_length) for item in batch]
        width = max(lengths)
        input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), width), dtype=torch.long)
        for row_idx, item in enumerate(batch):
            values = item["input_ids"][: lengths[row_idx]]
            input_ids[row_idx, : lengths[row_idx]] = torch.tensor(values, dtype=torch.long)
            attention_mask[row_idx, : lengths[row_idx]] = 1
        result: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": torch.tensor([item["label"] for item in batch], dtype=torch.long),
            "cell_ids": [item["cell_id"] for item in batch],
            "label_names": [item["label_name"] for item in batch],
        }
        if "context_target" in batch[0]:
            result["context_targets"] = torch.tensor(
                np.stack([item["context_target"] for item in batch]), dtype=torch.float32
            )
            result["context_ids"] = [item["context_id"] for item in batch]
        # Pass through any additional metadata columns present in the batch.
        reserved = {
            "input_ids", "attention_mask", "labels", "cell_ids", "label_names",
            "context_target", "context_id",
        }
        for key in batch[0]:
            if key not in reserved:
                result[key] = [item[key] for item in batch]
        return result

    return collate


class GeneformerCellClassifier(nn.Module):
    def __init__(
        self,
        pretrained_path: str,
        n_labels: int,
        dropout: float,
        context_dim: int | None = None,
        context_projector_hidden_dim: int = 512,
        genept_target_dim: int | None = None,
        gene_residual: bool = False,
    ):
        super().__init__()
        self.config = BertConfig.from_pretrained(pretrained_path)
        self.bert = BertModel.from_pretrained(pretrained_path)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.config.hidden_size, n_labels)
        self.context_projector = (
            nn.Sequential(
                nn.Linear(self.config.hidden_size, context_projector_hidden_dim),
                nn.GELU(),
                nn.Linear(context_projector_hidden_dim, context_dim),
            )
            if context_dim is not None
            else None
        )
        self.genept_projector = (
            nn.Linear(self.config.hidden_size, genept_target_dim, bias=False)
            if genept_target_dim is not None
            else None
        )
        if self.genept_projector is not None:
            nn.init.xavier_uniform_(self.genept_projector.weight)
        # Semantic residual injection: E* = E + alpha * W @ r.  alpha starts
        # at zero so the injected interface is exactly the pretrained table
        # before the first optimizer step.
        self.gene_residual_W = (
            nn.Linear(genept_target_dim, self.config.hidden_size, bias=False)
            if gene_residual and genept_target_dim is not None
            else None
        )
        self.gene_residual_alpha = (
            nn.Parameter(torch.zeros(1)) if self.gene_residual_W is not None else None
        )
        if self.gene_residual_W is not None:
            nn.init.xavier_uniform_(self.gene_residual_W.weight)
        self.register_buffer("gene_residual_targets", None, persistent=True)

    def set_gene_residual_targets(self, targets: torch.Tensor) -> None:
        """Register the (vocab x target_dim) GenePT target table."""
        self.gene_residual_targets = targets.detach().to(self.gene_residual_W.weight.device)

    def gene_interface(self) -> torch.Tensor:
        """The downstream-readable static gene table (E or E*)."""
        E = self.bert.embeddings.word_embeddings.weight
        if self.gene_residual_W is None or self.gene_residual_targets is None:
            return E
        u = self.gene_residual_W(self.gene_residual_targets)
        return E + self.gene_residual_alpha * u

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.gene_residual_W is not None:
            # Inject the semantic residual through BertModel's supported
            # inputs_embeds path so mask extension/pooling stay native.
            inputs_embeds = F.embedding(input_ids, self.gene_interface())
            output = self.bert(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
            return output.last_hidden_state[:, 0, :]
        output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return output.last_hidden_state[:, 0, :]

    def context_embedding(self, pooled: torch.Tensor) -> torch.Tensor:
        if self.context_projector is None:
            raise RuntimeError("Context projector is disabled for this run")
        return F.normalize(self.context_projector(pooled), dim=-1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.dropout(self.encode(input_ids, attention_mask)))


def apply_lora(model: GeneformerCellClassifier, r: int, alpha: int, dropout: float, target_modules: list[str] | None) -> None:
    """Wrap the BERT backbone with a LoRA adapter using PEFT."""
    from peft import LoraConfig, get_peft_model

    modules = target_modules if target_modules else ["query", "value"]
    peft_config = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=modules,
    )
    model.bert = get_peft_model(model.bert, peft_config)


def set_trainable_mode(model: GeneformerCellClassifier, mode: str, genept_mode: str = "none") -> None:
    if mode not in {"head_only", "last_layer", "full", "lora"}:
        raise ValueError(f"Unknown mode {mode!r}; expected head_only, last_layer, full, or lora")
    if mode == "lora":
        # PEFT freezes non-LoRA backbone parameters and marks LoRA matrices trainable.
        # We only need to ensure the classifier head is trainable.
        for param in model.classifier.parameters():
            param.requires_grad = True
        if model.genept_projector is not None:
            for param in model.genept_projector.parameters():
                param.requires_grad = genept_mode in {"projector_only", "joint", "shuffled"}
        return
    for param in model.bert.parameters():
        param.requires_grad = mode == "full" and genept_mode != "projector_only"
    if mode == "last_layer":
        for param in model.bert.encoder.layer[-1].parameters():
            param.requires_grad = True
    for param in model.classifier.parameters():
        param.requires_grad = not getattr(model, "_freeze_classifier", False)
    if model.genept_projector is not None:
        for param in model.genept_projector.parameters():
            param.requires_grad = genept_mode in {"projector_only", "joint", "shuffled"}


def read_config(path: Path | None, overrides: argparse.Namespace) -> RunConfig:
    data: dict[str, Any] = {}
    if path is not None:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for key, value in vars(overrides).items():
        if key == "config" or value is None:
            continue
        data[key] = value
    return RunConfig(**data)


def build_label_map(train_dataset_path: str, label_column: str) -> dict[str, int]:
    train = load_from_disk(train_dataset_path)
    labels = sorted({str(item) for item in train[label_column]})
    return {label: idx for idx, label in enumerate(labels)}


def report(y_true: list[int], y_pred: list[int]) -> dict[str, float | int]:
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    label_names: list[str] | None = None,
    child_matrix: np.ndarray | None = None,
) -> tuple[dict[str, float | int], list[dict[str, Any]]]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    rows: list[dict[str, Any]] = []
    for batch in loader:
        logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        pred = logits.argmax(dim=1).cpu().tolist()
        true = batch["labels"].tolist()
        y_true.extend(true)
        y_pred.extend(pred)
        rows.extend({"cell_id": cid, "label_id": t, "pred_id": p} for cid, t, p in zip(batch["cell_ids"], true, pred))
    metrics = report(y_true, y_pred)
    if label_names is not None:
        contract = celltype_prediction_metrics(y_true, y_pred, label_names, child_matrix=child_matrix)
        metrics.update({k: v for k, v in contract.items() if k not in metrics})
    return metrics, rows


@torch.no_grad()
def evaluate_context(
    model: GeneformerCellClassifier,
    loader: DataLoader,
    device: torch.device,
    loss_type: str,
    temperature: float,
    context_store: ContextTargetStore,
) -> float | None:
    if model.context_projector is None:
        return None
    model.eval()
    total = 0.0
    count = 0
    for batch in loader:
        valid = (
            [idx for idx, context_id in enumerate(batch["context_ids"])
             if context_id in context_store.bank_rows]
            if loss_type == "bank" else list(range(len(batch["context_ids"])))
        )
        if not valid:
            continue
        pooled = model.encode(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        predicted = model.context_embedding(pooled)[valid]
        value = context_store.compute_loss(
            predicted,
            batch["context_targets"][valid].to(device),
            [batch["context_ids"][idx] for idx in valid],
            loss_type,
            temperature,
        )
        size = len(valid)
        total += float(value.cpu()) * size
        count += size
    return total / count if count else None


@torch.no_grad()
def extract_embeddings(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    split_name: str,
    id_to_label: dict[int, str],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Return cell embeddings and metadata rows for a split.

    Embeddings are the [CLS] token representation from the BERT backbone,
    i.e. the same pooled representation used by the classifier head.
    """
    model.eval()
    embedding_batches: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    for batch in loader:
        emb = model.encode(batch["input_ids"].to(device), batch["attention_mask"].to(device)).cpu().numpy()
        embedding_batches.append(emb)
        logits = model.classifier(model.dropout(torch.from_numpy(emb).to(device)))
        preds = logits.argmax(dim=1).cpu().tolist()
        for i in range(emb.shape[0]):
            row: dict[str, Any] = {
                "soma_joinid": str(batch["cell_ids"][i]),
                "split": split_name,
                "cell_type_ontology_term_id": str(batch["label_names"][i]),
                "pred_cell_type_ontology_term_id": str(id_to_label.get(preds[i], preds[i])),
            }
            for key, values in batch.items():
                if key in {"input_ids", "attention_mask", "labels", "cell_ids", "label_names"}:
                    continue
                row[key] = str(values[i]) if values[i] is not None else ""
            rows.append(row)
    return np.vstack(embedding_batches), rows


def write_embeddings(output_dir: Path, embeddings: np.ndarray, rows: list[dict[str, Any]]) -> dict[str, str]:
    np.save(output_dir / "embeddings.npy", embeddings)
    fieldnames = list(rows[0].keys())
    metadata_path = output_dir / "metadata.csv"
    with metadata_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return {
        "embeddings": str(output_dir / "embeddings.npy"),
        "metadata": str(metadata_path),
        "n_cells": int(embeddings.shape[0]),
        "embedding_dim": int(embeddings.shape[1]),
    }


def load_initial_checkpoint(model: GeneformerCellClassifier, path: str | None) -> dict[str, list[str]] | None:
    """Load a compatible Stage-1/model artifact without changing defaults."""
    if not path:
        return None
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported checkpoint payload at {path}")
    missing, unexpected = model.load_state_dict(state, strict=False)
    return {"missing": list(missing), "unexpected": list(unexpected)}


def _grad_dict(parameters) -> dict[str, torch.Tensor]:
    return {
        name: parameter.grad.detach().flatten().float()
        for name, parameter in parameters
        if parameter.grad is not None
    }


def _gradient_affinity(model: GeneformerCellClassifier, batch: dict, device: torch.device,
                       aosl_targets: torch.Tensor | None, context_targets,
                       genept: tuple, args, genept_loss_fn, step: int,
                       genept_ramp_steps: int) -> dict[str, float] | None:
    """Pairwise cosine between per-branch gradients on shared parameters."""
    model.train()
    shared = [
        (name, parameter)
        for name, parameter in model.bert.named_parameters()
        if parameter.requires_grad
    ]
    if not shared:
        return None

    def branch_grad(name: str) -> dict[str, torch.Tensor]:
        model.zero_grad(set_to_none=True)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        pooled = model.encode(input_ids, attention_mask)
        if name == "cell":
            logits = model.classifier(model.dropout(pooled))
            targets = batch["labels"].to(device)
            loss = (
                asymmetric_ontology_soft_label_loss(logits, targets, aosl_targets.to(device))
                if aosl_targets is not None else F.cross_entropy(logits, targets)
            )
        elif name == "context":
            if context_targets is None:
                return None
            loss = context_targets.compute_loss(model.context_embedding(pooled), batch["context_targets"].to(device),
                                batch["context_ids"], args.context_loss, args.context_temperature)
        else:  # genept
            if genept is None:
                return None
            token_ids, targets_all, mask = (item.to(device) for item in genept)
            sampled = sample_gene_ids(token_ids, args.genept_batch_size,
                                      generator=torch.Generator(device=device).manual_seed(args.seed + step))
            rows = torch.searchsorted(token_ids, sampled)
            gene_repr = F.embedding(sampled, model.gene_interface())
            predicted = model.genept_projector(gene_repr)
            loss = genept_loss_fn(predicted, targets_all[rows], mask[rows])
        loss.backward()
        return _grad_dict(shared)

    grads = {"cell": branch_grad("cell"), "context": branch_grad("context"), "genept": branch_grad("genept")}
    model.zero_grad(set_to_none=True)
    present = {key: value for key, value in grads.items() if value}
    if len(present) < 2:
        return None
    result: dict[str, float] = {}
    for left, right in (("cell", "context"), ("cell", "genept"), ("context", "genept")):
        if left not in present or right not in present:
            continue
        # Align over the parameter intersection: different branches touch
        # different parameter subsets (the genept branch stops at the
        # embedding layer), so the raw concatenations differ in length.
        common = sorted(set(present[left]) & set(present[right]))
        if not common:
            continue
        a = torch.cat([present[left][name] for name in common])
        b = torch.cat([present[right][name] for name in common])
        result[f"{left}_{right}"] = float(
            torch.nn.functional.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()
        )
    return result


def _parameter_drift(model: GeneformerCellClassifier, init_params: dict[str, torch.Tensor]) -> dict[str, float] | None:
    """Relative L2 update norm and cosine vs the initial trainable parameters."""
    deltas = []
    init_norms = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or name not in init_params:
            continue
        init = init_params[name].to(parameter.device)
        delta = parameter.detach().float() - init
        deltas.append(delta.flatten())
        init_norms.append(init.flatten())
    if not deltas:
        return None
    delta = torch.cat(deltas)
    init = torch.cat(init_norms)
    return {
        "relative_l2": float(delta.norm().item() / max(init.norm().item(), 1e-12)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a Geneformer cell-type classifier on prepared Spore splits.")
    parser.add_argument("config", type=Path, nargs="?")
    parser.add_argument("--train-dataset")
    parser.add_argument("--val-dataset")
    parser.add_argument("--test-dataset")
    parser.add_argument("--pretrained-path")
    parser.add_argument("--output-dir")
    parser.add_argument("--init-checkpoint", help="Optional Stage-1/model state used to initialize this run.")
    parser.add_argument("--label-column")
    parser.add_argument("--id-column")
    parser.add_argument("--mode", choices=["head_only", "last_layer", "full", "lora"])
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--head-lr", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    parser.add_argument("--max-train-examples", type=int)
    parser.add_argument("--train-indices-path")
    parser.add_argument("--max-val-examples", type=int)
    parser.add_argument("--max-test-examples", type=int)
    parser.add_argument("--max-train-steps", type=int)
    parser.add_argument("--eval-every-steps", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--metadata-columns", nargs="+", default=["dataset_id", "donor_id", "tissue_general", "cell_type", "tissue", "disease", "assay"])
    parser.add_argument("--extract-embeddings", type=int, default=1, help="Extract embeddings after training (1) or skip (0).")
    parser.add_argument("--extract-only", action="store_true", default=None, help="Skip training and only extract embeddings from best_model.pt.")
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-target-modules", nargs="+", default=None)
    parser.add_argument("--loss", choices=["flat_ce", "aosl"])
    parser.add_argument("--ontology-owl")
    parser.add_argument("--ontology-relationships")
    parser.add_argument("--ontology-beta", type=float)
    parser.add_argument("--ontology-tau", type=float)
    parser.add_argument("--context-embedding-dir")
    parser.add_argument("--context-cell-map")
    parser.add_argument("--context-loss", choices=["none", "cosine", "multi_positive"])
    parser.add_argument("--cell-loss-weight", type=float)
    parser.add_argument("--context-weight", type=float)
    parser.add_argument("--context-temperature", type=float)
    parser.add_argument("--context-projector-hidden-dim", type=int)
    parser.add_argument(
        "--selection-metric",
        choices=["hierarchy_corrected_macro_f1", "strict_macro_f1", "macro_f1", "context_loss"],
    )
    parser.add_argument("--genept-targets-dir")
    parser.add_argument("--genept-mode", choices=["none", "projector_only", "joint", "shuffled"])
    parser.add_argument("--genept-lambda-max", type=float)
    parser.add_argument("--genept-ramp-ratio", type=float)
    parser.add_argument("--genept-batch-size", type=int)
    parser.add_argument("--genept-loss-interval", type=int)
    parser.add_argument("--genept-projector-lr-multiplier", type=float)
    parser.add_argument("--genept-projector-warmup-ratio", type=float)
    parser.add_argument("--genept-shuffle-seed", type=int)
    parser.add_argument("--gene-residual", action="store_true", default=None)
    parser.add_argument("--gene-residual-lr-multiplier", type=float)
    parser.add_argument("--gene-relational-lambda", type=float)
    parser.add_argument("--gradient-affinity-every", type=int)
    parser.add_argument("--record-parameter-drift", action="store_true", default=None)
    parser.add_argument("--freeze-classifier", action="store_true", default=None)
    parsed = parser.parse_args()
    args = read_config(parsed.config, parsed)
    if args.selection_metric != "context_loss":
        args.selection_metric = normalize_selection_metric(args.selection_metric)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output_dir = Path(args.output_dir)
    # Spore: avoid overwriting runs that differ only by seed. If the final path
    # component does not already encode the seed, append it now, unless we are
    # only extracting from an existing checkpoint.
    expected_suffix = f"_seed{args.seed}"
    if not args.extract_only and output_dir.name != expected_suffix and not output_dir.name.endswith(expected_suffix):
        output_dir = output_dir.parent / f"{output_dir.name}{expected_suffix}"
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)
    model_config = BertConfig.from_pretrained(args.pretrained_path)
    max_length = args.max_length or int(model_config.max_position_embeddings)
    label_to_id = build_label_map(args.train_dataset, args.label_column)
    id_to_label = {idx: label for label, idx in label_to_id.items()}
    child_matrix: np.ndarray | None = None
    if args.ontology_owl:
        graph, aliases = parse_is_a_owl(Path(args.ontology_owl))
        child_matrix = build_child_matrix(graph, list(label_to_id), aliases)
    context_targets = None
    context_dim = None
    if args.context_loss != "none":
        if not args.context_embedding_dir or not args.context_cell_map:
            raise ValueError("context_embedding_dir and context_cell_map are required for context loss")
        context_targets = ContextTargetStore(args.context_embedding_dir, args.context_cell_map)
        context_dim = int(context_targets.embeddings.shape[1])
    genept_targets: torch.Tensor | None = None
    genept_mask: torch.Tensor | None = None
    genept_valid_ids: torch.Tensor | None = None
    genept_target_dim: int | None = None
    if args.genept_mode != "none":
        if not args.genept_targets_dir:
            raise ValueError("genept_targets_dir is required when genept_mode is enabled")
        target_dir = Path(args.genept_targets_dir)
        genept_targets = torch.from_numpy(np.array(np.load(target_dir / "targets.npy", mmap_mode="r"), copy=True)).float()
        genept_mask = torch.from_numpy(np.array(np.load(target_dir / "mask.npy", mmap_mode="r"), copy=True)).bool()
        if genept_targets.ndim != 2 or genept_mask.shape != (genept_targets.shape[0],):
            raise ValueError("GenePT targets.npy and mask.npy have inconsistent shapes")
        if args.genept_mode == "shuffled":
            generator = torch.Generator().manual_seed(args.genept_shuffle_seed or args.seed)
            valid_rows = torch.where(genept_mask)[0]
            permutation = valid_rows[torch.randperm(len(valid_rows), generator=generator)]
            shuffled = genept_targets[permutation].clone()
            genept_targets = genept_targets.clone()
            genept_targets[valid_rows] = shuffled
        genept_valid_ids = torch.where(genept_mask)[0]
        if len(genept_valid_ids) == 0:
            raise ValueError("GenePT target mapping has zero covered vocabulary rows")
        genept_target_dim = int(genept_targets.shape[1])
    aosl_targets: torch.Tensor | None = None
    if args.loss == "aosl":
        if not args.ontology_owl:
            raise ValueError("--ontology-owl is required when --loss aosl")
        ontology_dir = output_dir / "ontology_aosl"
        artifacts = build_aosl_artifacts(
            Path(args.ontology_owl),
            list(label_to_id),
            args.ontology_beta,
            args.ontology_tau,
            ontology_dir,
            Path(args.ontology_relationships) if args.ontology_relationships else None,
        )
        aosl_targets = torch.from_numpy(artifacts["soft_targets"])
    pad_id = int(model_config.pad_token_id or 0)
    collator = make_collator(pad_id=pad_id, max_length=max_length)
    metadata_columns = args.metadata_columns or []

    if args.extract_only:
        model = GeneformerCellClassifier(
            args.pretrained_path, len(label_to_id), args.dropout,
            context_dim=context_dim,
            context_projector_hidden_dim=args.context_projector_hidden_dim,
            genept_target_dim=genept_target_dim,
            gene_residual=args.gene_residual,
        )
        if args.mode == "lora":
            apply_lora(model, args.lora_r, args.lora_alpha, args.lora_dropout, args.lora_target_modules)
        checkpoint_report = load_initial_checkpoint(model, args.init_checkpoint)
        model._freeze_classifier = args.freeze_classifier
        set_trainable_mode(model, args.mode, args.genept_mode)
        model.to(device)
        if args.gene_residual:
            model.set_gene_residual_targets(
                torch.zeros(int(model_config.vocab_size), int(genept_target_dim or 0), device=device)
            )
        model.load_state_dict(torch.load(output_dir / "best_model.pt", map_location=device, weights_only=True))
    else:
        train_data = GeneformerCells(args.train_dataset, label_to_id, args.label_column, args.id_column, args.max_train_examples, args.train_indices_path, context_targets=context_targets)
        val_data = GeneformerCells(args.val_dataset, label_to_id, args.label_column, args.id_column, args.max_val_examples, context_targets=context_targets)
        test_data = GeneformerCells(args.test_dataset, label_to_id, args.label_column, args.id_column, args.max_test_examples, context_targets=context_targets)
        if args.context_loss == "bank":
            cell_ids = [str(value) for value in train_data.dataset[args.id_column]]
            train_context_ids = [context_targets.lookup(cell_id)[0] for cell_id in cell_ids]
            context_targets.prepare_bank(train_context_ids, output_dir / "context_bank.json")
        train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collator)
        val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collator)
        test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collator)

        model = GeneformerCellClassifier(
            args.pretrained_path, len(label_to_id), args.dropout,
            context_dim=context_dim,
            context_projector_hidden_dim=args.context_projector_hidden_dim,
            genept_target_dim=genept_target_dim,
            gene_residual=args.gene_residual,
        )
        if args.mode == "lora":
            apply_lora(model, args.lora_r, args.lora_alpha, args.lora_dropout, args.lora_target_modules)
        checkpoint_report = load_initial_checkpoint(model, args.init_checkpoint)
        model._freeze_classifier = args.freeze_classifier
        set_trainable_mode(model, args.mode, args.genept_mode)
        model.to(device)
        genept_targets_device = genept_targets.to(device) if genept_targets is not None else None
        genept_mask_device = genept_mask.to(device) if genept_mask is not None else None
        if args.gene_residual:
            if genept_targets_device is None:
                raise ValueError("gene_residual requires genept targets")
            # The targets table is indexed by token id and covers only the
            # gene-token prefix of the vocabulary; pad the remainder so the
            # residual interface aligns with the full embedding table.
            vocab = int(model_config.vocab_size)
            padded = torch.zeros(vocab, genept_targets_device.shape[1], device=device)
            rows = min(vocab, genept_targets_device.shape[0])
            padded[:rows] = genept_targets_device[:rows] * genept_mask_device[:rows, None]
            model.set_gene_residual_targets(padded)

        genept_params = [
            param for name, param in model.named_parameters()
            if param.requires_grad
            and (name.startswith("genept_projector.") or name.startswith("gene_residual_"))
        ]
        genept_param_ids = {id(param) for param in genept_params}
        body_params = [param for name, param in model.named_parameters() if param.requires_grad and not name.startswith("classifier.") and id(param) not in genept_param_ids]
        head_params = [param for name, param in model.named_parameters() if param.requires_grad and name.startswith("classifier.")]
        groups = [
            {"params": body_params, "lr": args.lr},
            {"params": head_params, "lr": args.head_lr or args.lr},
            {"params": genept_params, "lr": args.lr * args.genept_projector_lr_multiplier},
        ]
        optimizer = torch.optim.AdamW([group for group in groups if group["params"]], weight_decay=args.weight_decay)

        drift_init: dict[str, torch.Tensor] | None = None
        is_context = args.selection_metric == "context_loss"
        best_value = -float("inf") if not is_context else float("inf")
        best = {"macro_f1": -1.0, "context_loss": None, "selection_metric": args.selection_metric, "selection_value": None, "step": 0, "epoch": 0}
        history = []
        step = 0
        genept_loss_fn = NormalizedCosineRegressionLoss()
        total_steps = args.max_train_steps or (len(train_loader) * args.epochs)
        genept_warmup_steps = int(total_steps * args.genept_projector_warmup_ratio) if genept_targets is not None else 0
        genept_ramp_steps = max(1, int(total_steps * args.genept_ramp_ratio)) if genept_targets is not None else 1
        if genept_warmup_steps and args.mode == "full":
            for param in model.bert.parameters():
                param.requires_grad = False
        for epoch in range(1, args.epochs + 1):
            model.train()
            for batch in train_loader:
                step += 1
                if genept_warmup_steps and step == genept_warmup_steps + 1:
                    set_trainable_mode(model, args.mode, args.genept_mode)
                optimizer.zero_grad(set_to_none=True)
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                pooled = model.encode(input_ids, attention_mask)
                logits = model.classifier(model.dropout(pooled))
                targets = batch["labels"].to(device)
                cell_loss = asymmetric_ontology_soft_label_loss(logits, targets, aosl_targets.to(device)) if aosl_targets is not None else F.cross_entropy(logits, targets)
                context_loss_value = None
                loss = args.cell_loss_weight * cell_loss
                if context_targets is not None:
                    context_loss_value = context_targets.compute_loss(model.context_embedding(pooled), batch["context_targets"].to(device), batch["context_ids"], args.context_loss, args.context_temperature)
                    loss = loss + args.context_weight * context_loss_value
                genept_loss_value = None
                genept_mean_cosine = None
                genept_n_valid = None
                if genept_targets is not None and step % args.genept_loss_interval == 0:
                    sampled_ids = sample_gene_ids(genept_valid_ids.to(device), args.genept_batch_size, generator=torch.Generator(device=device).manual_seed(args.seed + step))
                    gene_repr = F.embedding(sampled_ids, model.gene_interface())
                    predicted_genept = model.genept_projector(gene_repr)
                    target = genept_targets_device[sampled_ids]
                    target_mask = genept_mask_device[sampled_ids]
                    genept_loss_value = genept_loss_fn(predicted_genept, target, target_mask)
                    genept_ramp = args.genept_lambda_max * min(1.0, step / genept_ramp_steps)
                    genept_extra = genept_loss_value
                    if args.gene_relational_lambda > 0 and bool(target_mask.any()):
                        predicted_norm = F.normalize(predicted_genept[target_mask], p=2, dim=-1, eps=1e-12)
                        target_norm = F.normalize(target[target_mask], p=2, dim=-1, eps=1e-12)
                        relational = ((predicted_norm @ predicted_norm.T) - (target_norm @ target_norm.T)).pow(2).mean()
                        genept_extra = genept_loss_value + args.gene_relational_lambda * relational
                    with torch.no_grad():
                        predicted_norm = F.normalize(predicted_genept.float(), p=2, dim=-1, eps=1e-12)
                        target_norm = F.normalize(target.float(), p=2, dim=-1, eps=1e-12)
                        genept_mean_cosine = float((predicted_norm[target_mask] * target_norm[target_mask]).sum(dim=-1).mean().cpu())
                        genept_n_valid = int(target_mask.sum().cpu())
                    loss = loss + genept_ramp * genept_extra
                loss.backward()
                optimizer.step()
                if step % args.eval_every_steps == 0:
                    val_metrics, _ = evaluate(model, val_loader, device, list(label_to_id), child_matrix)
                    val_context_loss = evaluate_context(model, val_loader, device, args.context_loss, args.context_temperature, context_targets) if context_targets is not None else None
                    record = {"epoch": epoch, "step": step, "loss": float(loss.detach().cpu()), "cell_loss": float(cell_loss.detach().cpu()), "context_loss": float(context_loss_value.detach().cpu()) if context_loss_value is not None else None, "genept_loss": float(genept_loss_value.detach().cpu()) if genept_loss_value is not None else None, "genept_mean_cosine": genept_mean_cosine, "genept_n_valid": genept_n_valid, "val_context_loss": val_context_loss, "val": val_metrics}
                    if args.gradient_affinity_every and step % args.gradient_affinity_every == 0:
                        genept_tuple = (
                            (genept_valid_ids, genept_targets_device, genept_mask_device)
                            if genept_valid_ids is not None else None
                        )
                        affinity = _gradient_affinity(
                            model, batch, device, aosl_targets, context_targets, genept_tuple,
                            args, genept_loss_fn, step, genept_ramp_steps,
                        )
                        if affinity:
                            record["gradient_affinity"] = affinity
                    if args.record_parameter_drift:
                        if drift_init is None:
                            drift_init = {
                                name: parameter.detach().float().cpu()
                                for name, parameter in model.named_parameters()
                                if parameter.requires_grad
                            }
                        drift = _parameter_drift(model, drift_init)
                        if drift:
                            record["parameter_drift"] = drift
                    history.append(record)
                    if is_context:
                        candidate = float(val_context_loss)
                        better = candidate < best_value
                    else:
                        candidate = selection_value(val_metrics, args.selection_metric)
                        better = candidate > best_value
                    if better:
                        best_value = candidate
                        best = {"macro_f1": float(val_metrics["macro_f1"]), "context_loss": val_context_loss, "selection_metric": args.selection_metric, "selection_value": candidate, "step": step, "epoch": epoch}
                        torch.save(model.state_dict(), output_dir / "best_model.pt")
                if args.max_train_steps is not None and step >= args.max_train_steps:
                    break
            val_metrics, _ = evaluate(model, val_loader, device, list(label_to_id), child_matrix)
            val_context_loss = evaluate_context(model, val_loader, device, args.context_loss, args.context_temperature, context_targets) if context_targets is not None else None
            history.append({"epoch": epoch, "step": step, "loss": float(loss.detach().cpu()), "cell_loss": float(cell_loss.detach().cpu()), "context_loss": float(context_loss_value.detach().cpu()) if context_loss_value is not None else None, "genept_loss": float(genept_loss_value.detach().cpu()) if genept_loss_value is not None else None, "genept_mean_cosine": genept_mean_cosine, "genept_n_valid": genept_n_valid, "val_context_loss": val_context_loss, "val": val_metrics})
            if is_context:
                candidate = float(val_context_loss)
                better = candidate < best_value
            else:
                candidate = selection_value(val_metrics, args.selection_metric)
                better = candidate > best_value
            if better:
                best_value = candidate
                best = {"macro_f1": float(val_metrics["macro_f1"]), "context_loss": val_context_loss, "selection_metric": args.selection_metric, "selection_value": candidate, "step": step, "epoch": epoch}
                torch.save(model.state_dict(), output_dir / "best_model.pt")
            if args.max_train_steps is not None and step >= args.max_train_steps:
                break

        if (output_dir / "best_model.pt").exists():
            model.load_state_dict(torch.load(output_dir / "best_model.pt", map_location=device, weights_only=True))
        val_metrics, val_predictions = evaluate(model, val_loader, device, list(label_to_id), child_matrix)
        test_metrics, test_predictions = evaluate(model, test_loader, device, list(label_to_id), child_matrix)
        val_context_metric = evaluate_context(model, val_loader, device, args.context_loss, args.context_temperature, context_targets) if context_targets is not None else None
        test_context_metric = evaluate_context(model, test_loader, device, args.context_loss, args.context_temperature, context_targets) if context_targets is not None else None

    # Extract embeddings for all splits using the best model.
    embedding_artifact: dict[str, Any] | None = None
    if args.extract_embeddings:
        extract_data = {
            "train": GeneformerCells(
                args.train_dataset,
                label_to_id,
                args.label_column,
                args.id_column,
                max_examples=args.max_train_examples,
                indices_path=args.train_indices_path,
                metadata_columns=metadata_columns,
                context_targets=context_targets,
            ),
            "val": GeneformerCells(
                args.val_dataset,
                label_to_id,
                args.label_column,
                args.id_column,
                max_examples=args.max_val_examples,
                metadata_columns=metadata_columns,
                context_targets=context_targets,
            ),
            "test": GeneformerCells(
                args.test_dataset,
                label_to_id,
                args.label_column,
                args.id_column,
                max_examples=args.max_test_examples,
                metadata_columns=metadata_columns,
                context_targets=context_targets,
            ),
        }
        extract_loaders = {
            name: DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collator)
            for name, ds in extract_data.items()
        }
        all_embeddings: list[np.ndarray] = []
        all_rows: list[dict[str, Any]] = []
        for split_name, loader in extract_loaders.items():
            emb, rows = extract_embeddings(model, loader, device, split_name, id_to_label)
            all_embeddings.append(emb)
            all_rows.extend(rows)
        embeddings = np.vstack(all_embeddings)
        embedding_artifact = write_embeddings(output_dir, embeddings, all_rows)

    if not args.extract_only:
        run_config = asdict(args)
        run_config["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
        run_config["n_labels"] = len(label_to_id)
        run_config["max_length_resolved"] = max_length
        run_config["trainable_parameters"] = int(sum(param.numel() for param in model.parameters() if param.requires_grad))
        run_config["total_parameters"] = int(sum(param.numel() for param in model.parameters()))
        validation_contract = celltype_prediction_metrics(
            [row["label_id"] for row in val_predictions],
            [row["pred_id"] for row in val_predictions],
            list(label_to_id),
            ontology_owl=args.ontology_owl,
        )
        test_contract = celltype_prediction_metrics(
            [row["label_id"] for row in test_predictions],
            [row["pred_id"] for row in test_predictions],
            list(label_to_id),
            ontology_owl=args.ontology_owl,
        )
        test_prediction_path = output_dir / "test_predictions.json"
        metrics: dict[str, Any] = {"metric_contract": "celltype_v2", "config": run_config, "best": best, "history": history, "validation": {**val_metrics, **validation_contract}, "test": {**test_metrics, **test_contract}, "validation_context_loss": val_context_metric, "test_context_loss": test_context_metric, "prediction_artifact": {"path": str(test_prediction_path), "n_test": len(test_predictions), "schema": "celltype_prediction_v1"}}
        if args.init_checkpoint:
            metrics["initial_checkpoint"] = {
                "path": args.init_checkpoint,
                "load_report": checkpoint_report,
            }
        if embedding_artifact is not None:
            metrics["embedding_artifact"] = embedding_artifact
        (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        (output_dir / "label_map.json").write_text(json.dumps({"label_to_id": label_to_id, "id_to_label": id_to_label}, indent=2), encoding="utf-8")
        (output_dir / "experiment_config.yaml").write_text(yaml.safe_dump(run_config, sort_keys=True), encoding="utf-8")
        (output_dir / "val_predictions.json").write_text(json.dumps(val_predictions), encoding="utf-8")
        (output_dir / "test_predictions.json").write_text(json.dumps(test_predictions), encoding="utf-8")
        if args.mode == "lora":
            adapter_dir = output_dir / "lora_adapter"
            model.bert.save_pretrained(adapter_dir)
            metrics["lora_adapter_dir"] = str(adapter_dir)
        print(json.dumps({"output_dir": str(output_dir), "best": best, "validation": val_metrics, "test": test_metrics, "embedding_artifact": embedding_artifact}, indent=2))
    else:
        print(json.dumps({"output_dir": str(output_dir), "embedding_artifact": embedding_artifact}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
