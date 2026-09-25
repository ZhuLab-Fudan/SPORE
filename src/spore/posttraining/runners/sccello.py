"""scCello cell-type head/full-backbone training on the SporeBench split."""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from spore.ontology.aosl import (
    asymmetric_ontology_soft_label_loss,
    build_aosl_artifacts,
    parse_is_a_owl,
)
from spore.ontology.metrics import build_child_matrix, celltype_prediction_metrics
from spore.posttraining.context import ContextTargetStore, build_context_bank
from spore.posttraining.gene import sample_gene_ids
from spore.posttraining.objectives import semantic_branch_loss
from spore.posttraining.selection import normalize_selection_metric


@dataclass
class RunConfig:
    tokenized_dataset: str
    model_dir: str
    output_dir: str
    init_checkpoint: str | None = None
    mode: str = "head_only"
    label_column: str = "cell_type_ontology_term_id"
    id_column: str = "soma_joinid"
    seed: int = 37
    batch_size: int = 8
    epochs: int = 3
    learning_rate: float = 1e-4
    head_learning_rate: float | None = None
    weight_decay: float = 0.01
    head_weight_decay: float | None = None
    max_length: int = 2048
    head_type: str = "linear"
    head_hidden_dim: int = 512
    dropout: float = 0.1
    gradient_clip_norm: float = 0.0
    eval_every_steps: int = 0
    max_train_examples: int | None = None
    max_eval_examples: int | None = None
    max_test_examples: int | None = None
    max_train_steps: int | None = None
    class_weights: str = "none"
    log_every_steps: int = 200
    device: str = "cuda"
    ontology_owl: str | None = None
    selection_metric: str = "hierarchy_corrected_macro_f1"
    loss: str = "flat_ce"
    ontology_beta: float = 0.5
    ontology_tau: float = 0.5
    context_embedding_dir: str | None = None
    context_cell_map: str | None = None
    context_loss: str = "none"
    cell_loss_weight: float = 1.0
    context_weight: float = 0.1
    context_temperature: float = 0.07
    context_projector_hidden_dim: int = 512
    genept_mode: str = "none"
    genept_targets_dir: str | None = None
    genept_lambda_max: float = 0.05
    genept_ramp_ratio: float = 0.10
    genept_batch_size: int = 8192
    genept_projector_lr_multiplier: float = 10.0
    genept_projector_warmup_ratio: float = 0.05


class CellDataset(Dataset):
    def __init__(
        self,
        hf_dataset: Any,
        label_to_id: dict[str, int],
        label_column: str,
        id_column: str,
        max_examples: int | None,
        context_targets: ContextTargetStore | None = None,
    ) -> None:
        if max_examples is not None:
            hf_dataset = hf_dataset.select(range(min(max_examples, len(hf_dataset))))
        self.dataset = hf_dataset
        self.label_to_id = label_to_id
        self.label_column = label_column
        self.id_column = id_column
        self.context_targets = context_targets
        self.labels = [self.label_to_id[str(label)] for label in hf_dataset[label_column]]
        if id_column in hf_dataset.column_names:
            self.cell_ids = [str(cell_id) for cell_id in hf_dataset[id_column]]
        else:
            self.cell_ids = [str(index) for index in range(len(hf_dataset))]

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.dataset[index]
        item: dict[str, Any] = {
            "input_ids": row["input_ids"],
            "label": self.labels[index],
            "cell_id": self.cell_ids[index],
        }
        if self.context_targets is not None:
            context_id, context_target = self.context_targets.lookup(item["cell_id"])
            item["context_id"] = context_id
            item["context_target"] = context_target
        return item


def read_config(path: Path, overrides: argparse.Namespace) -> RunConfig:
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping config in {path}")
    for key, value in vars(overrides).items():
        if key == "config" or value is None:
            continue
        data[key] = value
    config = RunConfig(**data)
    config.selection_metric = normalize_selection_metric(config.selection_metric)
    return config


def split_dataset(dataset: Any, split: str, max_examples: int | None = None) -> Any:
    indices = []
    for idx, value in enumerate(dataset["split"]):
        if str(value) == split:
            indices.append(idx)
            if max_examples is not None and len(indices) >= max_examples:
                break
    return dataset.select(indices)


def build_label_map(dataset: Any, label_column: str) -> dict[str, int]:
    labels = sorted(
        {str(label) for split, label in zip(dataset["split"], dataset[label_column]) if str(split) == "train"}
    )
    return {label: index for index, label in enumerate(labels)}


def make_collator(pad_id: int, cls_id: int, max_length: int):
    def collate(features: list[dict[str, Any]]) -> dict[str, Any]:
        sequences = [[cls_id] + list(feature["input_ids"])[: max_length - 1] for feature in features]
        width = max(len(sequence) for sequence in sequences)
        input_ids = []
        attention_mask = []
        for sequence in sequences:
            pad = width - len(sequence)
            input_ids.append(sequence + [pad_id] * pad)
            attention_mask.append([1] * len(sequence) + [0] * pad)
        result: dict[str, Any] = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor([feature["label"] for feature in features], dtype=torch.long),
            "cell_ids": [feature["cell_id"] for feature in features],
        }
        if "context_target" in features[0]:
            result["context_targets"] = torch.tensor(
                np.stack([feature["context_target"] for feature in features]), dtype=torch.float32
            )
            result["context_ids"] = [feature["context_id"] for feature in features]
        return result

    return collate


def metric_report(y_true: list[int], y_pred: list[int]) -> dict[str, float | int]:
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def build_head(
    input_dim: int,
    n_classes: int,
    head_type: str,
    hidden_dim: int,
    dropout: float,
) -> nn.Module:
    if head_type == "linear":
        return nn.Sequential(nn.Dropout(dropout), nn.Linear(input_dim, n_classes))
    if head_type == "mlp":
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )
    raise ValueError(f"Unknown head_type {head_type!r}; expected linear or mlp")


class ScCelloClassifier(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        hidden_size: int,
        n_classes: int,
        mode: str,
        head_type: str,
        head_hidden_dim: int,
        dropout: float,
        context_dim: int | None = None,
        context_projector_hidden_dim: int = 512,
        genept_target_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = build_head(hidden_size, n_classes, head_type, head_hidden_dim, dropout)
        self.context_projector = (
            nn.Sequential(
                nn.Linear(hidden_size, context_projector_hidden_dim),
                nn.GELU(),
                nn.Linear(context_projector_hidden_dim, context_dim),
            )
            if context_dim is not None
            else None
        )
        self.genept_projector = (
            nn.Linear(hidden_size, genept_target_dim, bias=False)
            if genept_target_dim is not None
            else None
        )
        if self.genept_projector is not None:
            nn.init.xavier_uniform_(self.genept_projector.weight)
        self.mode = mode
        if mode == "head_only":
            for param in self.backbone.parameters():
                param.requires_grad = False
            self.backbone.eval()
        elif mode != "full":
            raise ValueError(f"Unknown mode {mode!r}; expected head_only or full")

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # The pooled cell embedding is L2-normalized; the classifier head and
        # both semantic projectors all consume this same normalized vector.
        if self.mode == "head_only":
            self.backbone.eval()
        outputs = self.backbone.bert(input_ids=input_ids, attention_mask=attention_mask)
        embeddings = self.backbone.cell_cls(outputs.last_hidden_state)[:, 0]
        return F.normalize(embeddings, p=2, dim=-1)

    def context_embedding(self, pooled: torch.Tensor) -> torch.Tensor:
        if self.context_projector is None:
            raise RuntimeError("Context projector is disabled for this run")
        return F.normalize(self.context_projector(pooled), dim=-1)

    def gene_interface(self) -> torch.Tensor:
        """The downstream-readable static gene table."""
        return self.backbone.bert.embeddings.word_embeddings.weight

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(input_ids, attention_mask))


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, label_names: list[str], child_matrix: np.ndarray | None) -> tuple[dict[str, float | int], list[dict[str, Any]]]:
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
        rows.extend({"cell_id": cell_id, "label_id": label, "pred_id": pred_id} for cell_id, label, pred_id in zip(batch["cell_ids"], true, pred))
    report = celltype_prediction_metrics(y_true, y_pred, label_names, child_matrix=child_matrix)
    report.update(metric_report(y_true, y_pred))
    return report, rows


def compute_class_weights(train_dataset: CellDataset, n_classes: int, device: torch.device, mode: str) -> torch.Tensor | None:
    if mode == "none":
        return None
    if mode != "balanced":
        raise ValueError(f"Unknown class_weights {mode!r}; expected none or balanced")
    counts = np.bincount(train_dataset.labels, minlength=n_classes)
    counts = np.maximum(counts, 1)
    weights = counts.sum() / (len(counts) * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def run(config: RunConfig) -> dict[str, Any]:
    from datasets import load_from_disk
    from transformers import BertConfig

    # Historical launches exported PYTHONPATH=Packages/scCello; scientific
    # launches only guarantee the spore package, so fall back to the checkout
    # layout when the upstream package is not already importable.
    package_root = Path(__file__).resolve().parents[4] / "Packages" / "scCello"
    if package_root.is_dir() and str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))
    from sccello.src.utils import helpers as _helpers  # noqa: F401
    from sccello.src.model_prototype_contrastive import PrototypeContrastiveForSequenceClassification

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[scCello] loading dataset: {config.tokenized_dataset}", flush=True)
    dataset = load_from_disk(config.tokenized_dataset)
    print(f"[scCello] dataset rows={len(dataset)} columns={dataset.column_names}", flush=True)
    label_to_id = build_label_map(dataset, config.label_column)
    print(f"[scCello] labels={len(label_to_id)}", flush=True)
    train_raw = split_dataset(dataset, "train", config.max_train_examples)
    val_raw = split_dataset(dataset, "val", config.max_eval_examples)
    test_raw = split_dataset(dataset, "test", config.max_test_examples)
    print(f"[scCello] split rows train={len(train_raw)} val={len(val_raw)} test={len(test_raw)}", flush=True)
    id_to_label = {index: label for label, index in label_to_id.items()}
    label_names = [label for label, _ in sorted(label_to_id.items(), key=lambda item: item[1])]

    context_targets = None
    context_dim = None
    if config.context_loss != "none":
        if not config.context_embedding_dir or not config.context_cell_map:
            raise ValueError("context_embedding_dir and context_cell_map are required for context loss")
        context_targets = ContextTargetStore(config.context_embedding_dir, config.context_cell_map)
        context_dim = int(context_targets.embeddings.shape[1])
    genept_targets: torch.Tensor | None = None
    genept_mask: torch.Tensor | None = None
    genept_valid_ids: torch.Tensor | None = None
    genept_target_dim: int | None = None
    if config.genept_mode != "none":
        if config.genept_mode != "joint":
            raise ValueError(f"Unknown genept_mode {config.genept_mode!r}; expected none or joint")
        if not config.genept_targets_dir:
            raise ValueError("genept_targets_dir is required when genept_mode is enabled")
        target_dir = Path(config.genept_targets_dir)
        # Dense table indexed by model token id; scCello shares the Geneformer
        # vocabulary (its extra [cls] row is appended last), so the same table
        # covers the gene rows without re-mapping.
        genept_targets = torch.from_numpy(np.array(np.load(target_dir / "targets.npy", mmap_mode="r"), copy=True)).float()
        genept_mask = torch.from_numpy(np.array(np.load(target_dir / "mask.npy", mmap_mode="r"), copy=True)).bool()
        if genept_targets.ndim != 2 or genept_mask.shape != (genept_targets.shape[0],):
            raise ValueError("GenePT targets.npy and mask.npy have inconsistent shapes")
        genept_valid_ids = torch.where(genept_mask)[0]
        if len(genept_valid_ids) == 0:
            raise ValueError("GenePT target mapping has zero covered vocabulary rows")
        genept_target_dim = int(genept_targets.shape[1])
    aosl_targets: torch.Tensor | None = None
    if config.loss == "aosl":
        if not config.ontology_owl:
            raise ValueError("ontology_owl is required when loss=aosl")
        artifacts = build_aosl_artifacts(
            Path(config.ontology_owl),
            label_names,
            config.ontology_beta,
            config.ontology_tau,
            output_dir / "ontology_aosl",
        )
        aosl_targets = torch.from_numpy(artifacts["soft_targets"])
    elif config.loss != "flat_ce":
        raise ValueError(f"Unknown loss {config.loss!r}; expected flat_ce or aosl")

    print(f"[scCello] loading model: {config.model_dir}", flush=True)
    bert_config = BertConfig.from_pretrained(config.model_dir)
    bert_config._attn_implementation = "eager"
    bert_config.num_labels = len(label_to_id)
    backbone = PrototypeContrastiveForSequenceClassification.from_pretrained(
        config.model_dir,
        config=bert_config,
        data_source="sporebench",
        normalize_flag=True,
        pass_cell_cls=True,
    )
    print("[scCello] model loaded", flush=True)

    device = torch.device(config.device)
    model = ScCelloClassifier(
        backbone,
        int(bert_config.hidden_size),
        len(label_to_id),
        config.mode,
        config.head_type,
        config.head_hidden_dim,
        config.dropout,
        context_dim=context_dim,
        context_projector_hidden_dim=config.context_projector_hidden_dim,
        genept_target_dim=genept_target_dim,
    ).to(device)
    checkpoint_report = None
    if config.init_checkpoint:
        print(f"[scCello] loading init checkpoint: {config.init_checkpoint}", flush=True)
        # Stage-1 head-only checkpoints predate the semantic projectors; those
        # new parameters keep their random initialization.
        missing, unexpected = model.load_state_dict(
            torch.load(config.init_checkpoint, map_location=device), strict=False
        )
        checkpoint_report = {"missing": list(missing), "unexpected": list(unexpected)}
        print(f"[scCello] init checkpoint report: {checkpoint_report}", flush=True)
    train_data = CellDataset(train_raw, label_to_id, config.label_column, config.id_column, config.max_train_examples, context_targets=context_targets)
    val_data = CellDataset(val_raw, label_to_id, config.label_column, config.id_column, config.max_eval_examples, context_targets=context_targets)
    test_data = CellDataset(test_raw, label_to_id, config.label_column, config.id_column, config.max_test_examples, context_targets=context_targets)
    context_bank = None
    context_bank_row_by_id = None
    if config.context_loss == "bank":
        train_context_ids = [context_targets.lookup(cell_id)[0] for cell_id in train_data.cell_ids]
        context_bank, context_bank_row_by_id, bank_checksum = build_context_bank(
            train_context_ids, context_targets, output_dir / "context_bank.json"
        )
        print(f"[scCello] context bank: {len(context_bank_row_by_id)} unique contexts, sha256={bank_checksum[:12]}...", flush=True)
    collator = make_collator(int(bert_config.pad_token_id), int(bert_config.vocab_size - 1), config.max_length)
    train_loader = DataLoader(train_data, batch_size=config.batch_size, shuffle=True, num_workers=0, collate_fn=collator)
    val_loader = DataLoader(val_data, batch_size=config.batch_size, shuffle=False, num_workers=0, collate_fn=collator)
    test_loader = DataLoader(test_data, batch_size=config.batch_size, shuffle=False, num_workers=0, collate_fn=collator)
    child_matrix = None
    if config.ontology_owl:
        graph, aliases = parse_is_a_owl(Path(config.ontology_owl))
        child_matrix = build_child_matrix(graph, label_names, aliases)

    head_lr = config.head_learning_rate or config.learning_rate
    head_weight_decay = config.head_weight_decay if config.head_weight_decay is not None else config.weight_decay
    # Mirror the Geneformer grouping: the context projector follows the body
    # learning rate, the GenePT projector gets its own multiplied group.
    genept_params = [
        param for name, param in model.named_parameters()
        if param.requires_grad and name.startswith("genept_projector.")
    ]
    genept_param_ids = {id(param) for param in genept_params}
    body_params = [
        param for name, param in model.named_parameters()
        if param.requires_grad and not name.startswith("head.") and id(param) not in genept_param_ids
    ]
    head_params = [
        param for name, param in model.named_parameters()
        if param.requires_grad and name.startswith("head.")
    ]
    optimizer_groups = [
        {
            "params": body_params,
            "lr": config.learning_rate,
            "weight_decay": config.weight_decay,
        },
        {
            "params": head_params,
            "lr": head_lr,
            "weight_decay": head_weight_decay,
        },
        {
            "params": genept_params,
            "lr": config.learning_rate * config.genept_projector_lr_multiplier,
            "weight_decay": config.weight_decay,
        },
    ]
    optimizer = torch.optim.AdamW([group for group in optimizer_groups if group["params"]])
    total_steps = config.max_train_steps or (len(train_loader) * config.epochs)
    genept_warmup_steps = int(total_steps * config.genept_projector_warmup_ratio) if genept_targets is not None else 0
    genept_ramp_steps = max(1, int(total_steps * config.genept_ramp_ratio)) if genept_targets is not None else 1
    if genept_warmup_steps and config.mode == "full":
        for param in model.backbone.parameters():
            param.requires_grad = False
    genept_targets_device = genept_targets.to(device) if genept_targets is not None else None
    genept_mask_device = genept_mask.to(device) if genept_mask is not None else None
    context_bank_device = context_bank.to(device) if context_bank is not None else None
    branches_enabled = context_targets is not None or genept_targets is not None
    class_weights = compute_class_weights(train_data, len(label_to_id), device, config.class_weights)
    best = {"macro_f1": -1.0, "selection_metric": config.selection_metric, "selection_value": -1.0, "epoch": 0, "step": 0}
    history: list[dict[str, Any]] = []
    step = 0
    for epoch in range(1, config.epochs + 1):
        print(f"[scCello] epoch {epoch}/{config.epochs} start", flush=True)
        model.train()
        if config.mode == "head_only":
            model.backbone.eval()
        epoch_losses: list[float] = []
        for batch in train_loader:
            step += 1
            if genept_warmup_steps and config.mode == "full" and step == genept_warmup_steps + 1:
                for param in model.backbone.parameters():
                    param.requires_grad = True
            optimizer.zero_grad(set_to_none=True)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            branch_logs: dict[str, Any] = {}
            if not branches_enabled:
                logits = model(input_ids, attention_mask)
                loss = F.cross_entropy(logits, labels, weight=class_weights)
            else:
                pooled = model.encode(input_ids, attention_mask)
                logits = model.head(pooled)
                if aosl_targets is not None:
                    cell_loss = asymmetric_ontology_soft_label_loss(
                        logits, labels, aosl_targets.to(device), class_weights
                    )
                else:
                    cell_loss = F.cross_entropy(logits, labels, weight=class_weights)
                context_predicted = None
                context_bank_rows = None
                if context_targets is not None:
                    context_predicted = model.context_embedding(pooled)
                    if context_bank_row_by_id is not None:
                        context_bank_rows = torch.tensor(
                            [context_bank_row_by_id[context_id] for context_id in batch["context_ids"]],
                            dtype=torch.long,
                            device=device,
                        )
                genept_predicted = None
                genept_target = None
                genept_target_mask = None
                if genept_targets is not None:
                    sampled_ids = sample_gene_ids(
                        genept_valid_ids.to(device),
                        config.genept_batch_size,
                        generator=torch.Generator(device=device).manual_seed(config.seed + step),
                    )
                    gene_repr = F.embedding(sampled_ids, model.gene_interface())
                    genept_predicted = model.genept_projector(gene_repr)
                    genept_target = genept_targets_device[sampled_ids]
                    genept_target_mask = genept_mask_device[sampled_ids]
                loss, branch_logs = semantic_branch_loss(
                    cell_loss,
                    cell_loss_weight=config.cell_loss_weight,
                    context_predicted=context_predicted,
                    context_targets=batch["context_targets"].to(device) if context_targets is not None else None,
                    context_ids=batch["context_ids"] if context_targets is not None else None,
                    context_loss_type=config.context_loss,
                    context_weight=config.context_weight,
                    context_temperature=config.context_temperature,
                    context_bank=context_bank_device,
                    context_bank_rows=context_bank_rows,
                    genept_predicted=genept_predicted,
                    genept_targets=genept_target,
                    genept_mask=genept_target_mask,
                    genept_lambda_max=config.genept_lambda_max,
                    genept_ramp_steps=genept_ramp_steps,
                    step=step,
                )
            loss.backward()
            if config.gradient_clip_norm and config.gradient_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    max_norm=config.gradient_clip_norm,
                )
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))
            if config.log_every_steps > 0 and step % config.log_every_steps == 0:
                branch_note = ""
                if branch_logs:
                    branch_note = (
                        f" cell={branch_logs['cell_loss']:.4f}"
                        f" context={branch_logs['context_loss']}"
                        f" genept={branch_logs['genept_loss']}"
                        f" genept_cos={branch_logs['genept_mean_cosine']}"
                    )
                print(
                    f"[scCello] epoch={epoch} step={step} loss={float(loss.detach().cpu()):.4f}{branch_note}",
                    flush=True,
                )
            if config.eval_every_steps and step % config.eval_every_steps == 0:
                val_metrics, _ = evaluate(model, val_loader, device, label_names, child_matrix)
                history.append({"epoch": epoch, "step": step, "loss": float(loss.detach().cpu()), **branch_logs, "validation": val_metrics})
                candidate = float(val_metrics[config.selection_metric])
                if candidate > float(best["selection_value"]):
                    best = {"macro_f1": float(val_metrics["macro_f1"]), "selection_metric": config.selection_metric, "selection_value": candidate, "epoch": epoch, "step": step}
                    torch.save(model.state_dict(), output_dir / "best_model.pt")
            if config.max_train_steps is not None and step >= config.max_train_steps:
                break
        print(f"[scCello] epoch {epoch} validation", flush=True)
        val_metrics, _ = evaluate(model, val_loader, device, label_names, child_matrix)
        train_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
        history.append({"epoch": epoch, "step": step, "loss": train_loss, **branch_logs, "validation": val_metrics})
        print(
            f"[scCello] epoch={epoch} train_loss={train_loss:.4f} "
            f"val_macro_f1={float(val_metrics['macro_f1']):.4f}",
            flush=True,
        )
        candidate = float(val_metrics[config.selection_metric])
        if candidate > float(best["selection_value"]):
            best = {"macro_f1": float(val_metrics["macro_f1"]), "selection_metric": config.selection_metric, "selection_value": candidate, "epoch": epoch, "step": step}
            torch.save(model.state_dict(), output_dir / "best_model.pt")
        if config.max_train_steps is not None and step >= config.max_train_steps:
            break

    if (output_dir / "best_model.pt").exists():
        model.load_state_dict(torch.load(output_dir / "best_model.pt", map_location=device))
    validation, val_predictions = evaluate(model, val_loader, device, label_names, child_matrix)
    test, test_predictions = evaluate(model, test_loader, device, label_names, child_matrix)
    metrics = {
        "config": asdict(config),
        "n_labels": len(label_to_id),
        "best": best,
        "history": history,
        "validation": validation,
        "test": test,
    }
    if config.init_checkpoint:
        metrics["initial_checkpoint"] = {
            "path": config.init_checkpoint,
            "load_report": checkpoint_report,
        }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "label_to_id.json").write_text(json.dumps(label_to_id, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "id_to_label.json").write_text(json.dumps(id_to_label, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "validation_predictions.json").write_text(json.dumps(val_predictions), encoding="utf-8")
    (output_dir / "test_predictions.json").write_text(json.dumps(test_predictions), encoding="utf-8")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--mode", choices=["head_only", "full"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--head-learning-rate", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--head-weight-decay", type=float)
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--head-type", choices=["linear", "mlp"])
    parser.add_argument("--head-hidden-dim", type=int)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--gradient-clip-norm", type=float)
    parser.add_argument("--eval-every-steps", type=int)
    parser.add_argument("--max-train-examples", type=int)
    parser.add_argument("--max-eval-examples", type=int)
    parser.add_argument("--max-test-examples", type=int)
    parser.add_argument("--max-train-steps", type=int)
    parser.add_argument("--class-weights", choices=["none", "balanced"])
    parser.add_argument("--log-every-steps", type=int)
    parser.add_argument("--device")
    parser.add_argument("--output-dir")
    parser.add_argument("--init-checkpoint")
    parser.add_argument("--ontology-owl")
    parser.add_argument("--selection-metric", choices=["hierarchy_corrected_macro_f1", "strict_macro_f1", "macro_f1"])
    parser.add_argument("--loss", choices=["flat_ce", "aosl"])
    parser.add_argument("--ontology-beta", type=float)
    parser.add_argument("--ontology-tau", type=float)
    parser.add_argument("--context-embedding-dir")
    parser.add_argument("--context-cell-map")
    parser.add_argument("--context-loss", choices=["none", "cosine", "multi_positive", "bank"])
    parser.add_argument("--cell-loss-weight", type=float)
    parser.add_argument("--context-weight", type=float)
    parser.add_argument("--context-temperature", type=float)
    parser.add_argument("--context-projector-hidden-dim", type=int)
    parser.add_argument("--genept-mode", choices=["none", "joint"])
    parser.add_argument("--genept-targets-dir")
    parser.add_argument("--genept-lambda-max", type=float)
    parser.add_argument("--genept-ramp-ratio", type=float)
    parser.add_argument("--genept-batch-size", type=int)
    parser.add_argument("--genept-projector-lr-multiplier", type=float)
    parser.add_argument("--genept-projector-warmup-ratio", type=float)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    metrics = run(read_config(args.config, args))
    print(json.dumps({"best": metrics["best"], "validation": metrics["validation"], "test": metrics["test"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
