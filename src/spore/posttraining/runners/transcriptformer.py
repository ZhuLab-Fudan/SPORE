#!/usr/bin/env python3
"""Two-stage TF-Sapiens cell-type post-training.

This implementation trains an in-model MLP classification head on top of the official
TranscriptFormer cell embedding. Stage 1 freezes the full TF-Sapiens backbone;
Stage 2 loads the Stage-1 checkpoint, unfreezes the cellular backbone, and keeps
the pretrained ESM/gene embedding layer frozen. ``eval_only`` loads a completed
checkpoint and exports test predictions without any optimizer or training step.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from omegaconf import OmegaConf
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.nn.attention.flex_attention import and_masks, create_block_mask
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from tqdm.auto import tqdm

from transcriptformer.data.dataclasses import BatchData
from transcriptformer.data.dataloader import (
    get_counts_layer,
    load_gene_features,
    process_batch,
)
from transcriptformer.model.layers import mean_embeddings
from transcriptformer.model.masks import pad_mask_factory
from transcriptformer.model.model import ESM2CE, Transcriptformer
from transcriptformer.tokenizer.tokenizer import BatchGeneTokenizer, BatchObsTokenizer
from transcriptformer.tokenizer.vocab import load_vocabs_and_embeddings
from spore.ontology.aosl import asymmetric_ontology_soft_label_loss, build_aosl_artifacts, parse_is_a_owl
from spore.ontology.metrics import build_child_matrix, celltype_prediction_metrics
from spore.posttraining import (
    build_adamw,
    ContextTargetStore,
    context_batch_activity,
    configure_trainable,
    load_subset_indices,
    load_sparse_gene_targets,
    normalized_cosine_regression_loss,
    sample_gene_ids,
    normalize_selection_metric,
    selection_value,
    trainable_parameter_summary,
)
from spore.posttraining.lora import (
    apply_lora,
    configure_lora_trainable,
    load_merged_state_dict,
    merged_state_dict,
)


@dataclass
class TrainConfig:
    checkpoint_dir: str
    input_h5ad: str
    output_dir: str
    stage: str
    init_checkpoint: str | None = None
    label_column: str = "cell_type_ontology_term_id"
    id_column: str = "soma_joinid"
    split_column: str = "split"
    train_split: str = "train"
    val_split: str = "val"
    test_split: str = "test"
    gene_col_name: str = "feature_id"
    sequence_length: int | None = None
    seed: int = 37
    epochs: int = 20
    batch_size: int = 2
    gradient_accumulation_steps: int = 1
    eval_batch_size: int | None = None
    lr: float = 1e-4
    backbone_lr: float = 1e-6
    gene_embedding_lr: float | None = None
    weight_decay: float = 1e-4
    hidden_dim: int = 512
    dropout: float = 0.1
    gradient_clip_norm: float = 1.0
    log_every_steps: int = 200
    patience: int = 5
    num_workers: int = 0
    max_train_examples: int | None = None
    max_val_examples: int | None = None
    max_test_examples: int | None = None
    pilot_subset_manifest: str | None = None
    pilot_train_subset: str | None = None
    pilot_val_subset: str | None = None
    skip_test_evaluation: bool = False
    save_best_checkpoint: bool = True
    compile_block_mask: bool = False
    freeze_gene_embeddings: bool = True
    top_n_backbone_layers: int | None = None
    lora_rank: int | None = None
    lora_alpha: float = 16.0
    max_optimizer_steps: int | None = None
    validation_interval_steps: int | None = None
    loss: str = "flat_ce"
    ontology_owl: str | None = None
    ontology_relationships: str | None = None
    ontology_beta: float = 0.5
    ontology_tau: float = 1.0
    context_embedding_dir: str | None = None
    context_cell_map: str | None = None
    context_loss: str = "none"
    cell_loss_weight: float = 1.0
    context_weight: float = 0.1
    # Linear ramp of the effective context weight from 0 to context_weight
    # over the first N optimizer steps (A1-dominant curriculum).
    context_weight_ramp_steps: int | None = None
    context_temperature: float = 0.07
    context_projector_hidden_dim: int = 512
    genept_targets_dir: str | None = None
    genept_mode: str = "none"
    genept_lambda: float = 0.05
    genept_batch_size: int = 1024
    mixed_precision: bool = False
    normalize_to_scale: float | None = None
    use_raw: bool | None = None
    ddp: bool = False
    selection_metric: str = "hierarchy_corrected_macro_f1"

    def __post_init__(self) -> None:
        for name in [
            "lr",
            "backbone_lr",
            "weight_decay",
            "dropout",
            "gradient_clip_norm",
        ]:
            setattr(self, name, float(getattr(self, name)))
        for name in [
            "seed",
            "epochs",
            "batch_size",
            "gradient_accumulation_steps",
            "hidden_dim",
            "log_every_steps",
            "patience",
            "num_workers",
        ]:
            setattr(self, name, int(getattr(self, name)))
        if self.gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be >= 1")
        if self.eval_batch_size is not None:
            self.eval_batch_size = int(self.eval_batch_size)
        if self.gene_embedding_lr is not None:
            self.gene_embedding_lr = float(self.gene_embedding_lr)
        for name in ["top_n_backbone_layers", "max_optimizer_steps", "validation_interval_steps", "lora_rank", "context_weight_ramp_steps"]:
            value = getattr(self, name)
            if value is not None:
                value = int(value)
                if value < 1:
                    raise ValueError(f"{name} must be positive when set")
                setattr(self, name, value)
        self.lora_alpha = float(self.lora_alpha)
        if self.lora_rank is not None and self.top_n_backbone_layers is not None:
            raise ValueError("lora_rank and top_n_backbone_layers are mutually exclusive")
        if self.sequence_length is not None:
            self.sequence_length = int(self.sequence_length)
            if self.sequence_length < 2:
                raise ValueError("sequence_length must be at least 2")
        for name in ["max_train_examples", "max_val_examples", "max_test_examples"]:
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, int(value))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    return parser.parse_args()


def load_config(path: Path) -> TrainConfig:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    config = TrainConfig(**data)
    config.selection_metric = normalize_selection_metric(config.selection_metric)
    return config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def encode_labels(values: list[str]) -> tuple[dict[str, int], list[str]]:
    label_names = sorted(set(values))
    return {label: idx for idx, label in enumerate(label_names)}, label_names


class SplitAnnDataset(Dataset):
    def __init__(
        self,
        h5ad_path: Path,
        row_indices: np.ndarray,
        label_ids: np.ndarray,
        gene_vocab: dict[str, int],
        aux_vocab: dict[str, dict[str, int]] | None,
        data_config: Any,
        max_examples: int | None = None,
    ) -> None:
        super().__init__()
        if max_examples is not None:
            row_indices = row_indices[:max_examples]
        self.row_indices = np.asarray(row_indices, dtype=np.int64)
        self.label_ids = np.asarray(label_ids, dtype=np.int64)
        self.adata = ad.read_h5ad(h5ad_path, backed="r")
        self.gene_vocab = gene_vocab
        self.aux_vocab = aux_vocab
        self.max_len = int(data_config.max_len if hasattr(data_config, "max_len") else data_config.get("max_len", 2048))
        self.max_len = int(getattr(data_config, "seq_len", self.max_len))
        self.normalize_to_scale = getattr(data_config, "normalize_to_scale", None)
        if self.normalize_to_scale == 0:
            self.normalize_to_scale = None
        self.sort_genes = bool(getattr(data_config, "sort_genes", False))
        self.randomize_order = bool(getattr(data_config, "randomize_genes", False))
        self.pad_zeros = bool(getattr(data_config, "pad_zeros", True))
        self.pad_token = str(getattr(data_config, "gene_pad_token", "[PAD]"))
        self.filter_to_vocab = bool(getattr(data_config, "filter_to_vocabs", True))
        self.clip_counts = getattr(data_config, "clip_counts", 30)
        self.use_raw = getattr(data_config, "use_raw", None)
        if self.use_raw == "auto":
            self.use_raw = None
        self.remove_duplicate_genes = bool(getattr(data_config, "remove_duplicate_genes", False))
        self.gene_col_name = str(getattr(data_config, "gene_col_name", "feature_id"))

        gene_names, success, adata_checked = load_gene_features(
            self.adata,
            self.gene_col_name,
            self.remove_duplicate_genes,
            use_raw=self.use_raw,
        )
        if not success:
            raise ValueError(f"Failed to load gene features from {h5ad_path}")
        self.adata = adata_checked
        self.filter_idx = None
        if self.filter_to_vocab:
            self.filter_idx = [i for i, name in enumerate(gene_names) if name in self.gene_vocab]
            gene_names = gene_names[self.filter_idx]
            if len(gene_names) == 0:
                raise ValueError("No genes remain after filtering to TranscriptFormer vocabulary")
        self.gene_names = gene_names
        self.X = get_counts_layer(self.adata, self.use_raw)
        self.gene_tokenizer = BatchGeneTokenizer(gene_vocab)
        self.aux_tokenizer = BatchObsTokenizer(aux_vocab) if aux_vocab is not None else None

    def __len__(self) -> int:
        return int(len(self.row_indices))

    def __getitem__(self, idx: int) -> tuple[BatchData, torch.Tensor]:
        row = int(self.row_indices[idx])
        x_row = self.X[row]
        if hasattr(x_row, "toarray"):
            x_row = x_row.toarray().ravel()
        else:
            x_row = np.asarray(x_row).ravel()
        if self.filter_idx is not None:
            x_row = x_row[self.filter_idx]
        obs_row = self.adata.obs.iloc[row : row + 1]
        batch = process_batch(
            np.expand_dims(x_row, axis=0),
            obs_row,
            self.gene_names,
            self.gene_tokenizer,
            self.aux_tokenizer,
            self.sort_genes,
            self.randomize_order,
            self.max_len,
            self.pad_zeros,
            self.pad_token,
            self.gene_vocab,
            self.normalize_to_scale,
            self.clip_counts,
            self.aux_vocab,
        )
        data = BatchData(
            gene_counts=batch["gene_counts"][0],
            gene_token_indices=batch["gene_token_indices"][0],
            file_path=None,
            aux_token_indices=batch.get("aux_token_indices")[0] if batch.get("aux_token_indices") is not None else None,
            obs={"cell_id": [str(self.adata.obs.iloc[row].get("soma_joinid", row))]},
        )
        return data, torch.tensor(int(self.label_ids[row]), dtype=torch.long)


def collate_batch(batch: list[tuple[BatchData, torch.Tensor]]) -> tuple[BatchData, torch.Tensor]:
    items, labels = zip(*batch, strict=True)
    data = BatchData(
        gene_counts=torch.stack([item.gene_counts for item in items]),
        gene_token_indices=torch.stack([item.gene_token_indices for item in items]),
        file_path=None,
        aux_token_indices=(
            torch.stack([item.aux_token_indices for item in items])
            if items[0].aux_token_indices is not None
            else None
        ),
        obs={"cell_id": sum((item.obs["cell_id"] for item in items), [])},
    )
    return data, torch.stack(list(labels))


def move_batch(batch: BatchData, device: torch.device) -> BatchData:
    return BatchData(
        gene_counts=batch.gene_counts.to(device),
        gene_token_indices=batch.gene_token_indices.to(device),
        file_path=None,
        aux_token_indices=batch.aux_token_indices.to(device) if batch.aux_token_indices is not None else None,
        obs=batch.obs,
    )


def load_transcriptformer(cfg: TrainConfig, device: torch.device) -> Transcriptformer:
    checkpoint_dir = Path(cfg.checkpoint_dir)
    config_dict = json.loads((checkpoint_dir / "config.json").read_text(encoding="utf-8"))
    base_cfg = OmegaConf.create(config_dict)
    repo_root = Path(__file__).resolve().parents[4]
    infer_cfg = OmegaConf.load(repo_root / "Packages/TranscriptFormer/conf/inference_config.yaml")
    model_cfg = OmegaConf.merge(base_cfg, infer_cfg)
    model_cfg.model.inference_config.load_checkpoint = str(checkpoint_dir / "model_weights.pt")
    model_cfg.model.data_config.aux_vocab_path = str(checkpoint_dir / "vocabs")
    model_cfg.model.data_config.esm2_mappings_path = str(checkpoint_dir / "vocabs")
    model_cfg.model.data_config.gene_col_name = cfg.gene_col_name
    model_cfg.model.data_config.seq_len = model_cfg.model.model_config.seq_len
    if cfg.sequence_length is not None:
        if cfg.sequence_length > int(model_cfg.model.model_config.seq_len):
            raise ValueError("sequence_length cannot exceed the pretrained model sequence length")
        model_cfg.model.data_config.seq_len = cfg.sequence_length
    if cfg.normalize_to_scale is not None:
        model_cfg.model.data_config.normalize_to_scale = float(cfg.normalize_to_scale)
    if cfg.use_raw is not None:
        model_cfg.model.data_config.use_raw = bool(cfg.use_raw)
    model_cfg.model.model_config.compile_block_mask = bool(cfg.compile_block_mask)
    model_cfg.model.inference_config.batch_size = int(cfg.batch_size)

    (gene_vocab, aux_vocab), emb_matrix = load_vocabs_and_embeddings(model_cfg)
    model_type = model_cfg.model.get("model_type", "transcriptformer")
    model_cls = ESM2CE if model_type == "esm2ce" else Transcriptformer
    model = model_cls(
        data_config=model_cfg.model.data_config,
        model_config=model_cfg.model.model_config,
        loss_config=model_cfg.model.loss_config,
        inference_config=model_cfg.model.inference_config,
        gene_vocab_dict=gene_vocab,
        aux_vocab_dict=aux_vocab,
        emb_matrix=emb_matrix,
    )
    state = torch.load(checkpoint_dir / "model_weights.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model._spore_gene_vocab = gene_vocab
    model._spore_aux_vocab = aux_vocab
    model._spore_data_config = model_cfg.model.data_config
    return model


def cell_embedding(model: Transcriptformer, batch: BatchData) -> torch.Tensor:
    aux_token_indices = batch.aux_token_indices
    gene_token_indices = batch.gene_token_indices
    gene_counts = batch.gene_counts
    right_shifted_counts = torch.cat([torch.ones_like(gene_counts[:, :1]), gene_counts[:, :-1]], dim=1)
    right_shifted_gene_embeddings, _ = model.get_gene_embeddings(batch)
    if aux_token_indices is not None:
        aux_embeddings = model.get_aux_embeddings(aux_token_indices)
        right_shifted_gene_embeddings = torch.cat([aux_embeddings, right_shifted_gene_embeddings], dim=1)
        right_shifted_counts = torch.cat([torch.ones_like(aux_token_indices), right_shifted_counts], dim=1)
    right_shifted_gene_tokens = torch.cat(
        [
            model.gene_vocab.start_idx * torch.ones_like(gene_token_indices[:, :1]),
            gene_token_indices[:, :-1],
        ],
        dim=1,
    )
    pad_mask = model._pad_mask(right_shifted_gene_tokens, aux_token_indices, dtype="bool")
    mask_mod = and_masks(pad_mask_factory(pad_mask), model.causal_mask)
    block_mask = create_block_mask(
        mask_mod,
        right_shifted_gene_embeddings.shape[0],
        H=None,
        Q_LEN=right_shifted_gene_embeddings.shape[1],
        KV_LEN=right_shifted_gene_embeddings.shape[1],
        device=right_shifted_gene_embeddings.device,
        BLOCK_SIZE=model.model_config.block_len,
        _compile=model.model_config.compile_block_mask,
    )
    log_counts = torch.log1p(right_shifted_counts + model.model_config.log_counts_eps)
    score_mod = model._score_mod_factory(log_counts, emb_mode=True)
    transformer_output = model.transformer_encoder(
        x=right_shifted_gene_embeddings,
        score_mod=score_mod,
        block_mask=block_mask,
    )
    if aux_token_indices is not None:
        num_aux_tokens = aux_token_indices.shape[1]
        gene_output = transformer_output[:, num_aux_tokens:, :]
        pad_mask = pad_mask[:, num_aux_tokens:]
    else:
        gene_output = transformer_output
    return mean_embeddings(gene_output, pad_mask)


class CellTypeModel(nn.Module):
    def __init__(self, backbone: Transcriptformer, n_labels: int, hidden_dim: int, dropout: float, context_dim: int | None = None, genept_dim: int | None = None) -> None:
        super().__init__()
        self.backbone = backbone
        dim = int(backbone.model_config.embed_dim)
        self.classifier = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_labels),
        )
        dim = int(backbone.model_config.embed_dim)
        self.context_projector = (
            nn.Sequential(nn.Linear(dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, context_dim))
            if context_dim is not None else None
        )
        self.genept_projector = (
            nn.Linear(backbone.gene_embeddings.embedding_dim, genept_dim, bias=False)
            if genept_dim is not None else None
        )

    def forward(self, batch: BatchData, return_pooled: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        pooled = cell_embedding(self.backbone, batch)
        logits = self.classifier(pooled)
        return (logits, pooled) if return_pooled else logits


def unwrap_model(model: nn.Module) -> CellTypeModel:
    return model.module if isinstance(model, DistributedDataParallel) else model


def init_distributed(cfg: TrainConfig) -> tuple[bool, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    enabled = bool(cfg.ddp or world_size > 1)
    if not enabled:
        return False, 0, 1, torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available():
        raise RuntimeError("DDP requires CUDA")
    # TranscriptFormer uses compiled flex_attention (a higher-order op). The
    # PyTorch DDPOptimizer bucket pass cannot process that graph; disabling
    # only that optional pass preserves the compiled attention and standard
    # DDP gradient synchronization.
    try:
        from torch import _dynamo
        _dynamo.config.optimize_ddp = False
    except (ImportError, AttributeError):
        pass
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", str(local_rank)))
    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend="nccl", init_method="env://")
    torch.cuda.set_device(local_rank)
    return True, rank, world_size, torch.device("cuda", local_rank)


def set_trainable(model: CellTypeModel, cfg: TrainConfig) -> None:
    configure_trainable(
        model,
        cfg.stage,
        gene_embedding_prefixes=("backbone.gene_embeddings.",),
        freeze_gene_embeddings=cfg.freeze_gene_embeddings,
        top_n_backbone_layers=cfg.top_n_backbone_layers,
        layer_prefixes=("backbone.transformer_encoder.encoder_layers.",),
    )


def evaluate(
    model: CellTypeModel,
    loader: DataLoader,
    device: torch.device,
    label_ids: np.ndarray,
    *,
    class_labels: list[str] | None = None,
    child_matrix: np.ndarray | None = None,
) -> dict[str, Any]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    total_loss = 0.0
    n_batches = 0
    with torch.no_grad():
        for batch, labels in loader:
            batch = move_batch(batch, device)
            labels = labels.to(device)
            logits = model(batch)
            total_loss += float(F.cross_entropy(logits, labels).detach().cpu())
            n_batches += 1
            y_true.extend(labels.cpu().numpy().astype(int).tolist())
            y_pred.extend(logits.argmax(dim=1).cpu().numpy().astype(int).tolist())
    result = {
        "loss": total_loss / max(n_batches, 1),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=list(range(len(label_ids)))),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", labels=list(range(len(label_ids)))),
        "classification_report": classification_report(y_true, y_pred, output_dict=True, zero_division=0),
        "y_true": y_true,
        "y_pred": y_pred,
    }
    if class_labels is not None:
        result.update(celltype_prediction_metrics(y_true, y_pred, class_labels, child_matrix=child_matrix))
    return result


def effective_context_weight(cfg: TrainConfig, optimizer_steps: int) -> float:
    if not cfg.context_weight_ramp_steps:
        return cfg.context_weight
    return cfg.context_weight * min(1.0, optimizer_steps / cfg.context_weight_ramp_steps)


def compute_training_loss(
    model, batch, labels, cfg, aosl_targets, context_targets, genept,
    *, context_weight_override: float | None = None,
):
    base_model = unwrap_model(model)
    if isinstance(model, DistributedDataParallel):
        logits, pooled = model(batch, return_pooled=True)
    else:
        pooled = cell_embedding(base_model.backbone, batch)
        logits = base_model.classifier(pooled)
    cell_loss = (
        asymmetric_ontology_soft_label_loss(logits, labels, aosl_targets.to(logits.device))
        if aosl_targets is not None else F.cross_entropy(logits, labels)
    )
    total = cfg.cell_loss_weight * cell_loss
    context_value = None
    if context_targets is not None:
        ids = batch.obs["cell_id"]
        context_rows = [context_targets.lookup(cell_id) for cell_id in ids]
        target = torch.tensor(np.stack([row[1] for row in context_rows]), device=pooled.device)
        context_value = context_targets.compute_loss(
            base_model.context_projector(pooled), target, [row[0] for row in context_rows],
            cfg.context_loss, cfg.context_temperature,
        )
        effective_weight = (
            cfg.context_weight if context_weight_override is None else context_weight_override
        )
        total = total + effective_weight * context_value
    genept_value = None
    if genept is not None:
        token_ids, targets, mask = (item.to(pooled.device) for item in genept)
        sampled = sample_gene_ids(token_ids, mask, cfg.genept_batch_size)
        target_rows = torch.searchsorted(token_ids, sampled)
        raw = base_model.backbone.gene_embeddings.embedding(sampled)
        genept_value = normalized_cosine_regression_loss(
            base_model.genept_projector(raw), targets[target_rows], mask[target_rows]
        )
        total = total + cfg.genept_lambda * genept_value
    return total, cell_loss, context_value, genept_value


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    ddp, rank, world_size, device = init_distributed(cfg)
    set_seed(cfg.seed + rank)
    is_main = rank == 0
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    obs = ad.read_h5ad(cfg.input_h5ad, backed="r").obs
    export_state = None
    if cfg.stage == "export_embeddings":
        if cfg.init_checkpoint:
            export_state = torch.load(cfg.init_checkpoint, map_location="cpu", weights_only=True)
    if cfg.label_column in obs:
        labels_raw = obs[cfg.label_column].astype(str).to_numpy()
    elif cfg.stage == "export_embeddings":
        labels_raw = np.full(len(obs), "unknown", dtype=object)
    else:
        raise KeyError(f"Missing label column {cfg.label_column!r} in {cfg.input_h5ad}")
    if export_state is not None:
        saved_label_to_id = export_state.get("label_to_id")
        if isinstance(saved_label_to_id, dict) and saved_label_to_id:
            label_to_id = {str(key): int(value) for key, value in saved_label_to_id.items()}
            label_names = [key for key, _ in sorted(label_to_id.items(), key=lambda item: item[1])]
        elif export_state.get("label_names"):
            # Stage-1 artifacts store the ordered CL IDs as ``label_names``.
            # Reconstructing this mapping is essential: assigning all labels
            # to zero silently destroys epoch-0 validation and training.
            label_names = [str(value) for value in export_state["label_names"]]
            label_to_id = {label: idx for idx, label in enumerate(label_names)}
        else:
            classifier_weights = [
                value for key, value in export_state["model_state_dict"].items()
                if key.startswith("classifier.") and value.ndim == 2
            ]
            if not classifier_weights:
                raise KeyError("Cannot infer classifier size from export checkpoint")
            label_names = [f"label_{i}" for i in range(int(classifier_weights[-1].shape[0]))]
            label_to_id = {label: i for i, label in enumerate(label_names)}
        if cfg.stage == "export_embeddings":
            label_ids = np.zeros(len(labels_raw), dtype=np.int64)
        else:
            unknown = sorted(set(labels_raw).difference(label_to_id))
            if unknown:
                raise ValueError(f"Input labels missing from Stage-1 label_names: {unknown[:10]}")
            label_ids = np.asarray([label_to_id[label] for label in labels_raw], dtype=np.int64)
    else:
        label_to_id, label_names = encode_labels(labels_raw.tolist())
        label_ids = np.asarray([label_to_id[label] for label in labels_raw], dtype=np.int64)
    if cfg.split_column in obs:
        split_values = obs[cfg.split_column].astype(str).to_numpy()
        train_idx = np.flatnonzero(split_values == cfg.train_split).astype(np.int64)
        val_idx = np.flatnonzero(split_values == cfg.val_split).astype(np.int64)
        test_idx = np.flatnonzero(split_values == cfg.test_split).astype(np.int64)
    elif cfg.stage == "export_embeddings":
        all_rows = np.arange(len(obs), dtype=np.int64)
        train_idx = val_idx = test_idx = all_rows
    else:
        raise KeyError(f"Missing split column {cfg.split_column!r} in {cfg.input_h5ad}")
    if cfg.pilot_subset_manifest:
        if not cfg.pilot_train_subset or not cfg.pilot_val_subset:
            raise ValueError("pilot_subset_manifest requires pilot_train_subset and pilot_val_subset")
        train_idx = load_subset_indices(
            cfg.pilot_subset_manifest, cfg.pilot_train_subset, source_n_obs=len(obs)
        )
        val_idx = load_subset_indices(
            cfg.pilot_subset_manifest, cfg.pilot_val_subset, source_n_obs=len(obs)
        )

    context_targets = None
    context_dim = None
    if cfg.context_loss != "none":
        if not cfg.context_embedding_dir or not cfg.context_cell_map:
            raise ValueError("context_embedding_dir and context_cell_map are required for context loss")
        context_targets = ContextTargetStore(cfg.context_embedding_dir, cfg.context_cell_map)
        context_dim = int(context_targets.embeddings.shape[1])
    genept = None
    genept_dim = None
    if cfg.genept_mode != "none":
        if not cfg.genept_targets_dir:
            raise ValueError("genept_targets_dir is required when genept_mode is enabled")
        genept = load_sparse_gene_targets(cfg.genept_targets_dir)
        genept_dim = int(genept[1].shape[1])

    backbone = load_transcriptformer(cfg, device)
    model = CellTypeModel(backbone, len(label_names), cfg.hidden_dim, cfg.dropout, context_dim, genept_dim).to(device)
    if cfg.init_checkpoint:
        state = export_state or torch.load(cfg.init_checkpoint, map_location=device, weights_only=True)
        if cfg.stage == "export_embeddings" and "model_state_dict" in state:
            backbone_state = {
                key[len("backbone.") :]: value
                for key, value in state["model_state_dict"].items()
                if key.startswith("backbone.")
            }
            if not backbone_state:
                raise KeyError("Export checkpoint has no backbone.* parameters")
            model.backbone.load_state_dict(backbone_state, strict=True)
        elif "model_state_dict" in state:
            model.load_state_dict(state["model_state_dict"], strict=cfg.loss == "flat_ce" and cfg.context_loss == "none" and cfg.genept_mode == "none")
        elif "classifier_state_dict" in state:
            model.classifier.load_state_dict(state["classifier_state_dict"])
        else:
            raise KeyError(f"Unsupported checkpoint keys: {sorted(state.keys())}")

    if cfg.stage == "export_embeddings":
        checkpoint_path = Path(cfg.init_checkpoint or "")
        if cfg.init_checkpoint:
            if not checkpoint_path.exists():
                raise FileNotFoundError(
                    "export_embeddings init_checkpoint does not exist: "
                    f"{checkpoint_path}"
                )
            export_state = export_state or torch.load(checkpoint_path, map_location=device, weights_only=True)
            if "model_state_dict" not in export_state:
                raise KeyError(f"Expected model_state_dict in {checkpoint_path}")
            export_backbone_state = {
                key[len("backbone.") :]: value
                for key, value in export_state["model_state_dict"].items()
                if key.startswith("backbone.")
            }
            if not export_backbone_state:
                raise KeyError(f"No backbone.* parameters found in {checkpoint_path}")
            model.backbone.load_state_dict(export_backbone_state, strict=True)
        data_config = model.backbone._spore_data_config
        all_idx = np.arange(len(labels_raw), dtype=np.int64)
        export_dataset = SplitAnnDataset(
            Path(cfg.input_h5ad),
            all_idx,
            label_ids,
            model.backbone._spore_gene_vocab,
            model.backbone._spore_aux_vocab,
            data_config,
        )
        export_loader = DataLoader(
            export_dataset,
            batch_size=cfg.eval_batch_size or cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            collate_fn=collate_batch,
        )
        embeddings = np.empty(
            (len(export_dataset), int(model.backbone.model_config.embed_dim)),
            dtype=np.float32,
        )
        model.eval()
        with torch.no_grad():
            offset = 0
            for batch, _ in tqdm(export_loader, desc="export embeddings"):
                batch = move_batch(batch, device)
                values = cell_embedding(model.backbone, batch).float().cpu().numpy()
                embeddings[offset : offset + len(values)] = values
                offset += len(values)
        model_output = output_dir / "model_outputs"
        model_output.mkdir(parents=True, exist_ok=True)
        np.save(model_output / "cell_emb.npy", embeddings)
        metadata = ad.read_h5ad(cfg.input_h5ad, backed="r").obs.copy()
        metadata.insert(0, "row_index", np.arange(len(metadata), dtype=np.int64))
        metadata.to_csv(model_output / "adata_obs.csv", index=False)
        provenance = {
            "method": (
                "TF-Sapiens post-trained cell embeddings"
                if cfg.init_checkpoint else "TF-Sapiens frozen native cell embeddings"
            ),
            "checkpoint": None if not cfg.init_checkpoint else str(checkpoint_path),
            "base_checkpoint": cfg.checkpoint_dir,
            "input_h5ad": cfg.input_h5ad,
            "n_cells": int(len(embeddings)),
            "embedding_dim": int(embeddings.shape[1]),
            "embedding_file": str(model_output / "cell_emb.npy"),
            "metadata_file": str(model_output / "adata_obs.csv"),
        }
        (output_dir / "embedding_config.json").write_text(
            json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps({"event": "transcriptformer_posttrain_embeddings_complete", **provenance}), flush=True)
        return 0

    set_trainable(model, cfg)
    if cfg.lora_rank is not None:
        # Attention projections only (self_attn.linears.0-3 per encoder
        # layer); the FFN and gene table stay frozen under the base weights.
        replaced = apply_lora(
            model,
            rank=cfg.lora_rank,
            alpha=cfg.lora_alpha,
            match=lambda name: ".self_attn.linears." in name,
            layer_prefixes=("backbone.transformer_encoder.encoder_layers.",),
        )
        configure_lora_trainable(
            model,
            gene_embedding_prefixes=("backbone.gene_embeddings.",),
            freeze_gene_embeddings=cfg.freeze_gene_embeddings,
        )
        if is_main:
            print(
                json.dumps(
                    {
                        "event": "lora_applied",
                        "rank": cfg.lora_rank,
                        "alpha": cfg.lora_alpha,
                        "replaced_modules": len(replaced),
                    }
                ),
                flush=True,
            )
    trainable_parameters = trainable_parameter_summary(
        model, gene_embedding_prefixes=("backbone.gene_embeddings.",)
    )

    aosl_targets = None
    child_matrix = None
    if cfg.ontology_owl:
        graph, aliases = parse_is_a_owl(Path(cfg.ontology_owl))
        child_matrix = build_child_matrix(graph, label_names, aliases)
    if cfg.loss == "aosl":
        if not cfg.ontology_owl:
            raise ValueError("ontology_owl is required for AOSL")
        artifacts = build_aosl_artifacts(
            Path(cfg.ontology_owl), label_names, cfg.ontology_beta, cfg.ontology_tau,
            output_dir / "ontology_aosl",
            Path(cfg.ontology_relationships) if cfg.ontology_relationships else None,
        )
        aosl_targets = torch.from_numpy(artifacts["soft_targets"])
        child_matrix = np.load(output_dir / "ontology_aosl" / "ontology_child_matrix.npy")

    data_config = model.backbone._spore_data_config
    train_dataset = SplitAnnDataset(
        Path(cfg.input_h5ad),
        train_idx,
        label_ids,
        model.backbone._spore_gene_vocab,
        model.backbone._spore_aux_vocab,
        data_config,
        cfg.max_train_examples,
    )
    if cfg.context_loss == "bank":
        train_cell_ids = [str(obs.iloc[int(row)][cfg.id_column]) for row in train_dataset.row_indices]
        train_context_ids = [context_targets.lookup(cell_id)[0] for cell_id in train_cell_ids]
        context_targets.prepare_bank(
            train_context_ids, output_dir / "context_bank.json" if is_main else None
        )
    val_dataset = SplitAnnDataset(
        Path(cfg.input_h5ad),
        val_idx,
        label_ids,
        model.backbone._spore_gene_vocab,
        model.backbone._spore_aux_vocab,
        data_config,
        cfg.max_val_examples,
    )
    test_dataset = SplitAnnDataset(
        Path(cfg.input_h5ad),
        test_idx,
        label_ids,
        model.backbone._spore_gene_vocab,
        model.backbone._spore_aux_vocab,
        data_config,
        cfg.max_test_examples,
    )
    eval_batch_size = cfg.eval_batch_size or cfg.batch_size
    train_sampler = DistributedSampler(train_dataset, shuffle=True) if ddp else None
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=cfg.num_workers,
        collate_fn=collate_batch,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=collate_batch,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=collate_batch,
    )

    if cfg.stage == "eval_only":
        test_metrics = evaluate(model, test_loader, device, np.arange(len(label_names)))
        test_contract = celltype_prediction_metrics(
            test_metrics["y_true"], test_metrics["y_pred"], label_names, ontology_owl=cfg.ontology_owl
        )
        id_column = cfg.id_column if cfg.id_column in obs.columns else "row_index"
        rows = [
            {
                "cell_id": str(obs.iloc[int(index)][id_column]) if id_column != "row_index" else str(int(index)),
                "split": cfg.test_split,
                "label_id": int(true),
                "pred_id": int(pred),
            }
            for index, true, pred in zip(test_idx, test_metrics["y_true"], test_metrics["y_pred"])
        ]
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "test_predictions.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        (output_dir / "label_names.json").write_text(json.dumps(label_names, indent=2) + "\n", encoding="utf-8")
        (output_dir / "metrics.json").write_text(
            json.dumps(
                {
                    "stage": cfg.stage,
                    "checkpoint": cfg.init_checkpoint,
                    "metric_contract": "celltype_v2",
                    "test_accuracy": test_metrics["accuracy"],
                    "test_macro_f1": test_metrics["macro_f1"],
                    "test_weighted_f1": test_metrics["weighted_f1"],
                    "test": test_contract,
                    "n_test": len(rows),
                    "config": asdict(cfg),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(json.dumps({"stage": cfg.stage, "test_accuracy": test_metrics["accuracy"], "n_test": len(rows)}), flush=True)
        return 0

    # Validate the initialized Stage-1 head before any backbone update.
    epoch_zero_val = evaluate(model, val_loader, device, np.arange(len(label_names)), class_labels=label_names, child_matrix=child_matrix)
    if is_main:
        print(
            json.dumps(
                {
                    "event": "epoch_zero_validation_complete",
                    "stage": cfg.stage,
                    "selection_metric": cfg.selection_metric,
                    "selection_value": selection_value(epoch_zero_val, cfg.selection_metric),
                    "hierarchy_corrected_accuracy": epoch_zero_val.get("hierarchy_corrected_accuracy"),
                    "hierarchy_corrected_macro_f1": epoch_zero_val.get("hierarchy_corrected_macro_f1"),
                }
            ),
            flush=True,
        )
    epoch_zero_test = (
        None if cfg.skip_test_evaluation else evaluate(
            model, test_loader, device, np.arange(len(label_names)),
            class_labels=label_names, child_matrix=child_matrix,
        )
    )
    # Preserve the full scalar contract for the Stage-1 parity gate.  A
    # strict-only readout cannot establish compatibility with the current
    # hierarchy-corrected cell-type protocol.
    epoch_zero = {
        "epoch": 0,
        "stage": "stage1_native_eval",
        "val_accuracy": epoch_zero_val["accuracy"],
        "val_macro_f1": epoch_zero_val["macro_f1"],
        "val_hierarchy_corrected_accuracy": epoch_zero_val.get("hierarchy_corrected_accuracy"),
        "val_hierarchy_corrected_macro_f1": epoch_zero_val.get("hierarchy_corrected_macro_f1"),
        "test_accuracy": None if epoch_zero_test is None else epoch_zero_test["accuracy"],
        "test_macro_f1": None if epoch_zero_test is None else epoch_zero_test["macro_f1"],
        "test_hierarchy_corrected_accuracy": (
            None if epoch_zero_test is None else epoch_zero_test.get("hierarchy_corrected_accuracy")
        ),
        "test_hierarchy_corrected_macro_f1": (
            None if epoch_zero_test is None else epoch_zero_test.get("hierarchy_corrected_macro_f1")
        ),
    }
    if is_main:
        print(json.dumps({**epoch_zero, "ddp_world_size": world_size}), flush=True)

    # A zero-update invocation is an explicit Stage-1 -> Stage-2 parity gate.
    # It evaluates the cached-probe head through the live native forward path,
    # writes an auditable receipt, and returns before constructing an optimizer
    # or changing a backbone parameter.
    if cfg.epochs == 0:
        validation_contract = celltype_prediction_metrics(
            epoch_zero_val["y_true"], epoch_zero_val["y_pred"], label_names, ontology_owl=cfg.ontology_owl
        )
        test_contract = None if epoch_zero_test is None else celltype_prediction_metrics(
            epoch_zero_test["y_true"], epoch_zero_test["y_pred"], label_names, ontology_owl=cfg.ontology_owl
        )
        metrics = {
            "metric_contract": "celltype_v2",
            "stage": cfg.stage,
            "parity_only": True,
            "checkpoint": cfg.init_checkpoint,
            "epoch_zero": epoch_zero,
            "validation": validation_contract,
            "test": test_contract,
            "split_counts": {"train": int(len(train_idx)), "val": int(len(val_idx)), "test": int(len(test_idx))},
            "n_labels": int(len(label_names)),
            "label_column": cfg.label_column,
            "config": asdict(cfg),
        }
        (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        (output_dir / "label_names.json").write_text(json.dumps(label_names, indent=2) + "\n", encoding="utf-8")
        if is_main:
            print(json.dumps({"event": "stage2_epoch_zero_parity_complete", **epoch_zero}), flush=True)
        return 0

    optimizer = build_adamw(
        model,
        head_lr=cfg.lr,
        backbone_lr=cfg.backbone_lr,
        weight_decay=cfg.weight_decay,
        gene_embedding_prefixes=("backbone.gene_embeddings.",),
        gene_embedding_lr=cfg.gene_embedding_lr,
    )
    if ddp:
        model = DistributedDataParallel(
            model, device_ids=[device.index], output_device=device.index, find_unused_parameters=True
        )
    best_val = -1.0
    best_epoch = 0
    best_state_dict = None
    history = []
    optimizer_steps_total = 0
    training_started_at = time.monotonic()
    train_cells_seen = 0
    epoch_context_losses: list[float] = []
    epoch_context_active_anchors = 0
    epoch_context_total_anchors = 0

    def update_best(selection: float, epoch: int) -> bool:
        nonlocal best_val, best_epoch, best_state_dict
        if selection <= best_val:
            return False
        best_val = selection
        best_epoch = epoch
        if not cfg.save_best_checkpoint:
            return True
        if cfg.stage == "head_only":
            best_state_dict = {
                key: value.detach().cpu().clone()
                for key, value in unwrap_model(model).classifier.state_dict().items()
            }
            payload = {"classifier_state_dict": best_state_dict}
        else:
            # LoRA checkpoints are saved with the update folded into the
            # base weights so downstream native inference stays LoRA-unaware.
            source = (
                merged_state_dict(unwrap_model(model))
                if cfg.lora_rank is not None
                else unwrap_model(model).state_dict()
            )
            best_state_dict = {
                key: value.detach().cpu().clone()
                for key, value in source.items()
            }
            payload = {"model_state_dict": best_state_dict}
        payload.update(
            {
                "config": asdict(cfg),
                "label_names": label_names,
                "best_epoch": best_epoch,
                "best_selection_metric": cfg.selection_metric,
                "best_selection_value": best_val,
                "best_optimizer_step": optimizer_steps_total,
            }
        )
        if is_main:
            torch.save(payload, output_dir / "best_model.pt")
        return True

    def validate(epoch: int, micro_step: int, *, reason: str) -> dict[str, Any]:
        val_metrics = evaluate(
            unwrap_model(model), val_loader, device, np.arange(len(label_names)),
            class_labels=label_names, child_matrix=child_matrix,
        )
        selection = selection_value(val_metrics, cfg.selection_metric)
        record = {
            "epoch": epoch,
            "micro_step": micro_step,
            "validation_reason": reason,
            "train_loss": float(np.mean(losses)) if losses else 0.0,
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "selection_metric": cfg.selection_metric,
            "selection_value": selection,
            "cell_loss": float(cell_loss.detach().cpu()),
            # Historical runs stored only the final micro-batch here.  Keep
            # that field compatible, but make epoch-wide branch activity
            # explicit so a trailing singleton cannot be misread as a dead
            # Context objective.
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
            "effective_batch_size": cfg.batch_size * cfg.gradient_accumulation_steps * world_size,
            "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
        }
        history.append(record)
        improved = update_best(selection, epoch)
        if is_main:
            print(json.dumps({**record, "improved": improved, "ddp_world_size": world_size}), flush=True)
        return val_metrics

    reached_optimizer_budget = False
    for epoch in range(1, cfg.epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        losses = []
        epoch_context_losses = []
        epoch_context_active_anchors = 0
        epoch_context_total_anchors = 0
        optimizer.zero_grad(set_to_none=True)
        for step, (batch, labels) in enumerate(tqdm(train_loader, desc=f"epoch {epoch}"), start=1):
            batch = move_batch(batch, device)
            labels = labels.to(device)
            train_cells_seen += int(labels.shape[0])
            autocast = torch.autocast(
                device_type="cuda", dtype=torch.bfloat16,
                enabled=cfg.mixed_precision and device.type == "cuda",
            )
            with autocast:
                loss, cell_loss, context_value, genept_value = compute_training_loss(
                    model, batch, labels, cfg, aosl_targets, context_targets, genept,
                    context_weight_override=effective_context_weight(cfg, optimizer_steps_total),
                )
            if context_value is not None:
                context_ids = [str(value) for value in batch.obs["cell_id"]]
                # Re-resolve IDs through the store because batch.obs holds
                # cell IDs, while activity is defined over context IDs.
                resolved_context_ids = [context_targets.lookup(cell_id)[0] for cell_id in context_ids]
                active, total = context_batch_activity(resolved_context_ids, cfg.context_loss)
                epoch_context_active_anchors += active
                epoch_context_total_anchors += total
                epoch_context_losses.append(float(context_value.detach().cpu()))
            (loss / cfg.gradient_accumulation_steps).backward()
            is_last_batch = step == len(train_loader)
            did_optimizer_step = False
            if step % cfg.gradient_accumulation_steps == 0 or is_last_batch:
                if cfg.gradient_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps_total += 1
                did_optimizer_step = True
            losses.append(float(loss.detach().cpu()))
            if is_main and cfg.log_every_steps and step % cfg.log_every_steps == 0:
                print(f"epoch={epoch} step={step} loss={losses[-1]:.4f}", flush=True)
            if (
                cfg.validation_interval_steps is not None
                and did_optimizer_step
                and optimizer_steps_total % cfg.validation_interval_steps == 0
            ):
                validate(epoch, step, reason="interval")
                model.train()
            if cfg.max_optimizer_steps is not None and optimizer_steps_total >= cfg.max_optimizer_steps:
                reached_optimizer_budget = True
                break
        val_metrics = validate(epoch, step, reason="epoch_end")
        if epoch - best_epoch >= cfg.patience:
            should_stop = torch.tensor([1], device=device)
            if ddp:
                torch.distributed.broadcast(should_stop, src=0)
            if is_main:
                print(f"early stopping at epoch={epoch}; best_epoch={best_epoch}", flush=True)
            break
        if reached_optimizer_budget:
            if is_main:
                print(f"reached max_optimizer_steps={cfg.max_optimizer_steps}", flush=True)
            break

    if best_state_dict is not None:
        if cfg.lora_rank is not None:
            # The merged checkpoint has native key names; fold it back into
            # the wrapped modules and zero the low-rank deltas.
            load_merged_state_dict(unwrap_model(model), best_state_dict)
        else:
            state_on_device = {key: value.to(device) for key, value in best_state_dict.items()}
            if cfg.stage == "head_only":
                unwrap_model(model).classifier.load_state_dict(state_on_device)
            else:
                unwrap_model(model).load_state_dict(state_on_device)
    test_metrics = (
        None if cfg.skip_test_evaluation else evaluate(
            unwrap_model(model), test_loader, device, np.arange(len(label_names)),
            class_labels=label_names, child_matrix=child_matrix,
        )
    )
    validation_contract = celltype_prediction_metrics(
        val_metrics["y_true"], val_metrics["y_pred"], label_names, ontology_owl=cfg.ontology_owl
    )
    test_contract = None if test_metrics is None else celltype_prediction_metrics(
        test_metrics["y_true"], test_metrics["y_pred"], label_names, ontology_owl=cfg.ontology_owl
    )
    training_wall_seconds = time.monotonic() - training_started_at
    metrics = {
        "metric_contract": "celltype_v2",
        "stage": cfg.stage,
        "best_epoch": best_epoch,
        "best_selection_metric": cfg.selection_metric,
        "best_selection_value": best_val,
        "test_accuracy": None if test_metrics is None else test_metrics["accuracy"],
        "test_macro_f1": None if test_metrics is None else test_metrics["macro_f1"],
        "test_weighted_f1": None if test_metrics is None else test_metrics["weighted_f1"],
        "validation": validation_contract,
        "test": test_contract,
        "epoch_zero": epoch_zero,
        "split_counts": {
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "test": int(len(test_idx)),
        },
        "n_labels": int(len(label_names)),
        "label_column": cfg.label_column,
        "history": history,
        "config": asdict(cfg),
        "optimization": {
            "micro_batch_size": cfg.batch_size,
            "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
            "effective_batch_size": cfg.batch_size * cfg.gradient_accumulation_steps * world_size,
            "world_size": world_size,
            "optimizer_steps_total": optimizer_steps_total,
            "max_optimizer_steps": cfg.max_optimizer_steps,
            "validation_interval_steps": cfg.validation_interval_steps,
            "training_wall_seconds": training_wall_seconds,
            "train_cells_seen": train_cells_seen,
            "training_cells_per_second": train_cells_seen / max(training_wall_seconds, 1e-9),
        },
        "trainable_parameters": trainable_parameters,
        "prediction_artifact": None if test_metrics is None else {
            "path": str(output_dir / "test_predictions.json"),
            "n_test": int(len(test_metrics["y_true"])),
            "schema": "celltype_prediction_v1",
        },
    }
    if ddp and not is_main:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
        return 0
    metrics["ddp"] = {"enabled": ddp, "world_size": world_size}
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (output_dir / "label_names.json").write_text(json.dumps(label_names, indent=2) + "\n", encoding="utf-8")
    (output_dir / "label_map.json").write_text(
        json.dumps(
            {
                "label_column": cfg.label_column,
                "id_to_label": {str(index): label for index, label in enumerate(label_names)},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if test_metrics is not None:
        (output_dir / "test_predictions.json").write_text(
            json.dumps(
                [
                    {"label_id": int(true), "pred_id": int(pred)}
                    for true, pred in zip(test_metrics["y_true"], test_metrics["y_pred"])
                ],
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    metrics.pop("y_true", None)
    metrics.pop("y_pred", None)
    print(json.dumps(metrics, indent=2), flush=True)
    if ddp:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
