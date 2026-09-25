#!/usr/bin/env python3
"""Two-stage scGPT cell-type post-training on native scGPT input paths.

This is the canonical model-native runner. Reviewed launch configurations
invoke this module directly from the editable-installed scGPT environment.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import scanpy as sc
import torch
import torch.nn.functional as F
from scgpt.data_collator import DataCollator
from scgpt.preprocess import Preprocessor
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from spore.backbones.extraction.scgpt import load_model, load_vocab


class NativeTokenDataset(Dataset):
    """Raw-count cells matching scGPT's official ``get_batch_cell_embeddings`` path."""

    def __init__(self, count_matrix, gene_ids: np.ndarray, labels: np.ndarray, indices: np.ndarray, cls_id: int) -> None:
        self.count_matrix = count_matrix
        self.gene_ids = gene_ids
        self.indices = indices
        self.cls_id = cls_id
        self.labels = torch.tensor(labels[indices], dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.count_matrix[self.indices[index]]
        if hasattr(row, "toarray"):
            row = row.toarray().ravel()
        else:
            row = np.asarray(row).ravel()
        nonzero = np.flatnonzero(row)
        genes = np.concatenate(([self.cls_id], self.gene_ids[nonzero]))
        values = np.concatenate(
            # Match scGPT's official get_batch_cell_embeddings path used by
            # the frozen main-table artifact: <cls> carries pad_value=-2.
            (np.asarray([-2.0], dtype=np.float32), row[nonzero].astype(np.float32, copy=False))
        )
        return {
            "genes": torch.from_numpy(genes.astype(np.int64, copy=False)),
            "expressions": torch.from_numpy(values),
            "labels": self.labels[index],
        }


class CachedTokenDataset(Dataset):
    """Fixed token sequences shared by paired frozen and post-trained runs."""

    def __init__(self, cache_dir: Path, labels: np.ndarray, indices: np.ndarray) -> None:
        self.genes = np.load(cache_dir / "genes.npy", mmap_mode="r")
        self.values = np.load(cache_dir / "values.npy", mmap_mode="r")
        self.labels = labels
        self.indices = indices
        if len(self.genes) != len(self.values):
            raise ValueError("Cached genes and values have different row counts")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = int(self.indices[index])
        return {
            "genes": torch.from_numpy(np.asarray(self.genes[row], dtype=np.int64)),
            "values": torch.from_numpy(np.asarray(self.values[row], dtype=np.float32)),
            "labels": torch.tensor(self.labels[row], dtype=torch.long),
        }


class ProcessedTokenDataset(Dataset):
    """Use preprocessed scFM-Bench bins without applying a second transform."""

    def __init__(self, binned_matrix, gene_ids: np.ndarray, labels: np.ndarray, indices: np.ndarray, cls_id: int) -> None:
        self.binned_matrix = binned_matrix
        self.gene_ids = gene_ids
        self.labels = labels
        self.indices = indices
        self.cls_id = cls_id

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.binned_matrix[self.indices[index]]
        if hasattr(row, "toarray"):
            row = row.toarray().ravel()
        else:
            row = np.asarray(row).ravel()
        nonzero = np.flatnonzero(row)
        genes = np.concatenate(([self.cls_id], self.gene_ids[nonzero]))
        # Match scGPT's official frozen-probe path: <cls> carries the
        # configured pad value (-2), as in get_batch_cell_embeddings().
        values = np.concatenate(([-2.0], row[nonzero].astype(np.float32, copy=False)))
        return {
            "genes": torch.from_numpy(genes.astype(np.int64, copy=False)),
            "values": torch.from_numpy(values.astype(np.float32, copy=False)),
            "labels": torch.tensor(self.labels[self.indices[index]], dtype=torch.long),
        }


def prepare_native(cfg: dict, vocab) -> tuple[sc.AnnData, np.ndarray]:
    """Load raw X and return vocabulary-aligned gene IDs without preprocessing."""
    adata = sc.read_h5ad(cfg["input_h5ad"])
    gene_col = cfg.get("gene_col", "feature_id")
    if gene_col not in adata.var:
        raise KeyError(f"{gene_col!r} is missing from input var columns")
    gene_names = adata.var[gene_col].astype(str).to_numpy()
    in_vocab = np.asarray([gene in vocab for gene in gene_names], dtype=bool)
    if float(in_vocab.mean()) < float(cfg.get("min_match_frac", 0.5)):
        raise ValueError(f"Only {in_vocab.mean():.3f} of input genes match scGPT vocabulary")
    adata = adata[:, in_vocab].copy()
    gene_ids = np.asarray(vocab(adata.var[gene_col].astype(str).tolist()), dtype=np.int64)
    return adata, gene_ids


def prepare_scfmbench(cfg: dict, vocab) -> tuple[sc.AnnData, np.ndarray]:
    """Apply the frozen scFM-Bench scGPT preprocessing contract once."""
    adata = sc.read_h5ad(cfg["input_h5ad"])
    if adata.raw is not None:
        adata.X = adata.raw.X.copy()
        adata.raw = None
    gene_col = cfg.get("gene_col", "feature_id")
    if gene_col not in adata.var:
        raise KeyError(f"{gene_col!r} is missing from input var columns")
    gene_names = adata.var[gene_col].astype(str).to_numpy()
    in_vocab = np.asarray([gene in vocab for gene in gene_names], dtype=bool)
    if float(in_vocab.mean()) < float(cfg.get("min_match_frac", 0.5)):
        raise ValueError(f"Only {in_vocab.mean():.3f} of input genes match scGPT vocabulary")
    adata = adata[:, in_vocab].copy()
    adata.X = adata.X.astype(np.float32) if hasattr(adata.X, "astype") else np.asarray(adata.X, dtype=np.float32)
    preprocessor = Preprocessor(
        use_key="X",
        filter_gene_by_counts=int(cfg.get("filter_gene_by_counts", 3)),
        filter_cell_by_counts=False,
        normalize_total=float(cfg.get("normalize_total", 1e4)),
        result_normed_key="X_normed",
        log1p=True,
        result_log1p_key="X_log1p",
        subset_hvg=int(cfg.get("n_hvg", 1200)),
        hvg_flavor="seurat_v3",
        binning=int(cfg.get("n_bins", 51)),
        result_binned_key="X_binned",
    )
    preprocessor(adata, batch_key=None)
    gene_ids = np.asarray(vocab(adata.var[gene_col].astype(str).tolist()), dtype=np.int64)
    return adata, gene_ids


def prepare_hvg_only(cfg: dict, vocab) -> tuple[sc.AnnData, np.ndarray]:
    """Implement protocol B: raw-count Seurat-v3 HVG selection only."""
    adata = sc.read_h5ad(cfg["input_h5ad"])
    if adata.raw is not None:
        adata.X = adata.raw.X.copy()
        adata.raw = None
    gene_col = cfg.get("gene_col", "feature_id")
    gene_names = adata.var[gene_col].astype(str).to_numpy()
    in_vocab = np.asarray([gene in vocab for gene in gene_names], dtype=bool)
    if float(in_vocab.mean()) < float(cfg.get("min_match_frac", 0.5)):
        raise ValueError(f"Only {in_vocab.mean():.3f} of input genes match scGPT vocabulary")
    adata = adata[:, in_vocab].copy()
    adata.X = adata.X.astype(np.float32) if hasattr(adata.X, "astype") else np.asarray(adata.X, dtype=np.float32)
    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=int(cfg.get("n_hvg", 1200)),
        flavor="seurat_v3",
        subset=True,
    )
    preprocessor = Preprocessor(
        use_key="X",
        filter_gene_by_counts=False,
        filter_cell_by_counts=False,
        normalize_total=False,
        log1p=False,
        subset_hvg=False,
        binning=int(cfg.get("n_bins", 51)),
        result_binned_key="X_binned",
    )
    preprocessor(adata, batch_key=None)
    gene_ids = np.asarray(vocab(adata.var[gene_col].astype(str).tolist()), dtype=np.int64)
    return adata, gene_ids


class CellTypeModel(nn.Module):
    def __init__(self, backbone: nn.Module, n_labels: int, hidden_dim: int, dropout: float, permute_gene_order: bool) -> None:
        super().__init__()
        self.backbone = backbone
        self.permute_gene_order = permute_gene_order
        dim = int(backbone.d_model)
        self.classifier = nn.Sequential(
            nn.Linear(dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, n_labels)
        )

    def encode(self, batch: dict[str, torch.Tensor], pad_id: int) -> torch.Tensor:
        genes = batch["genes"]
        values = batch["values"]
        if self.permute_gene_order:
            # Match scFM-Bench's scGPT_forward path: preserve CLS, shuffle
            # non-padding gene tokens independently for each cell.
            permuted_genes = genes.clone()
            permuted_values = values.clone()
            for row in range(genes.shape[0]):
                non_pad = torch.where(genes[row, 1:] != pad_id)[0] + 1
                pad = torch.where(genes[row, 1:] == pad_id)[0] + 1
                order = non_pad[torch.randperm(len(non_pad), device=genes.device)]
                order = torch.cat((order, pad))
                permuted_genes[row, 1:] = genes[row, order]
                permuted_values[row, 1:] = values[row, order]
            genes = permuted_genes
            values = permuted_values
        # Match scGPT's official get_batch_cell_embeddings implementation:
        # it calls _encode directly and reads the CLS state, without invoking
        # auxiliary MVC/MLM decoder heads.
        encoded = self.backbone._encode(
            genes,
            values,
            src_key_padding_mask=genes.eq(pad_id),
            batch_labels=None,
        )
        # The official scGPT cell-embedding helper L2-normalizes each CLS
        # embedding before returning it. Frozen probe heads were trained on
        # that normalized artifact, so preserve the same contract here.
        cell_emb = F.normalize(encoded[:, 0, :], p=2, dim=1)
        return cell_emb

    def forward(self, batch: dict[str, torch.Tensor], pad_id: int) -> torch.Tensor:
        return self.classifier(self.encode(batch, pad_id))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    return p.parse_args()


def load_config(path: Path) -> dict:
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping")
    return data


def load_complete_model(args: SimpleNamespace, vocab, device: torch.device) -> nn.Module:
    """Load the released checkpoint with deterministic attention-name conversion."""
    model = load_model(args, vocab, device)
    checkpoint = torch.load(args.model_dir / "best_model.pt", map_location="cpu", weights_only=True)
    converted = dict(checkpoint)
    for layer in range(len(model.transformer_encoder.layers)):
        prefix = f"transformer_encoder.layers.{layer}.self_attn"
        if f"{prefix}.Wqkv.weight" in converted:
            converted[f"{prefix}.in_proj_weight"] = converted.pop(f"{prefix}.Wqkv.weight")
        if f"{prefix}.Wqkv.bias" in converted:
            converted[f"{prefix}.in_proj_bias"] = converted.pop(f"{prefix}.Wqkv.bias")
    model_keys = model.state_dict()
    compatible = {
        key: value
        for key, value in converted.items()
        if key in model_keys and tuple(value.shape) == tuple(model_keys[key].shape)
    }
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    missing_encoder = [
        key for key in missing
        if key.startswith(("encoder.", "value_encoder.", "transformer_encoder."))
    ]
    if missing_encoder:
        raise RuntimeError(f"scGPT encoder weights were not fully loaded: {missing_encoder[:8]}")
    print(json.dumps({
        "event": "scgpt_checkpoint_loaded",
        "attention_conversion": "Wqkv_to_in_proj",
        "compatible_parameters": len(compatible),
        "missing_parameters": missing,
        "unexpected_parameters": unexpected,
    }), flush=True)
    return model.to(device).eval()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> int:
    cfg = load_config(parse_args().config)
    set_seed(int(cfg.get("seed", 37)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = Path(cfg["model_dir"])
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    vocab = load_vocab(model_dir)
    protocol = cfg.get("preprocess_protocol")
    strict_protocol = protocol in {"scfmbench_hvg", "hvg_only_b"}
    if protocol == "scfmbench_hvg":
        adata, gene_ids = prepare_scfmbench(cfg, vocab)
        token_matrix = adata.layers["X_binned"]
    elif protocol == "hvg_only_b":
        adata, gene_ids = prepare_hvg_only(cfg, vocab)
        token_matrix = adata.layers["X_binned"]
    else:
        adata, gene_ids = prepare_native(cfg, vocab)
        token_matrix = adata.X
    label_col = cfg.get("label_col", "cell_type_ontology_term_id")
    labels_raw = adata.obs[label_col].astype(str).to_numpy()
    names = sorted(set(labels_raw.tolist()))
    label_map = {name: i for i, name in enumerate(names)}
    labels = np.asarray([label_map[x] for x in labels_raw], dtype=np.int64)
    splits = adata.obs[cfg.get("split_col", "split")].astype(str).to_numpy()
    train_idx = np.flatnonzero(splits == cfg.get("train_split", "train"))
    val_idx = np.flatnonzero(splits == cfg.get("val_split", "val"))
    test_idx = np.flatnonzero(splits == cfg.get("test_split", "test"))

    model_args = SimpleNamespace(
        model_dir=model_dir,
        n_bins=int(cfg.get("n_bins", 51)),
        use_fast_transformer=bool(cfg.get("use_fast_transformer", False)),
    )
    model = CellTypeModel(
        load_complete_model(model_args, vocab, device),
        len(names),
        int(cfg.get("hidden_dim", 512)),
        float(cfg.get("dropout", 0.1)),
        bool(cfg.get("permute_gene_order", protocol == "scfmbench_hvg")),
    ).to(device)
    if cfg.get("init_checkpoint"):
        state = torch.load(cfg["init_checkpoint"], map_location="cpu")
        checkpoint_names = state.get("label_names")
        if checkpoint_names is not None and checkpoint_names != names:
            raise ValueError("Stage-1 checkpoint label order does not match the input labels")
        model.classifier.load_state_dict(state.get("classifier_state_dict", state))
    stage = cfg.get("stage", "full_after_head")
    for p in model.backbone.parameters():
        p.requires_grad = stage != "head_only"
    if cfg.get("freeze_gene_embeddings", True):
        model.backbone.encoder.embedding.weight.requires_grad = False
    if cfg.get("max_train_examples"):
        train_idx = train_idx[: int(cfg["max_train_examples"])]
    if cfg.get("max_val_examples"):
        val_idx = val_idx[: int(cfg["max_val_examples"])]
    if cfg.get("max_test_examples"):
        test_idx = test_idx[: int(cfg["max_test_examples"])]
    cache_dir = Path(cfg["token_cache_dir"]) if cfg.get("token_cache_dir") else None

    def collate_processed(examples: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        # ``tokenize_and_pad_batch`` used by the frozen artifact pads the
        # entire dataset to one fixed max length. Batch-local padding changes
        # positional embeddings and therefore cannot reproduce that artifact.
        max_length = int(cfg.get("max_seq_len", cfg.get("n_hvg", 1200) + 1))
        if any(int(example["genes"].shape[0]) > max_length for example in examples):
            raise ValueError("A token sequence exceeds the configured max_seq_len")
        genes = torch.full((len(examples), max_length), int(vocab["<pad>"]), dtype=torch.long)
        values = torch.full((len(examples), max_length), -2.0, dtype=torch.float32)
        for row, example in enumerate(examples):
            length = int(example["genes"].shape[0])
            genes[row, :length] = example["genes"]
            values[row, :length] = example["values"]
        return {"genes": genes, "values": values, "labels": torch.stack([e["labels"] for e in examples])}

    def loader(indices: np.ndarray, shuffle: bool, batch_size: int | None = None) -> DataLoader:
        if cache_dir is not None:
            return DataLoader(
                CachedTokenDataset(cache_dir, labels, indices),
                batch_size=batch_size or int(cfg.get("batch_size", 8)),
                shuffle=shuffle,
                collate_fn=lambda examples: {
                    "genes": torch.stack([example["genes"] for example in examples]),
                    "values": torch.stack([example["values"] for example in examples]),
                    "labels": torch.stack([example["labels"] for example in examples]),
                },
            )
        if strict_protocol:
            return DataLoader(
                ProcessedTokenDataset(token_matrix, gene_ids, labels, indices, int(vocab["<cls>"])),
                batch_size=batch_size or int(cfg.get("batch_size", 8)),
                shuffle=shuffle,
                collate_fn=collate_processed,
            )
        collator = DataCollator(
            do_padding=True,
            pad_token_id=int(vocab["<pad>"]),
            pad_value=-2,
            do_mlm=False,
            do_binning=True,
            max_length=int(cfg.get("max_seq_len", 1200)),
            sampling=bool(cfg.get("sampling", True)),
            keep_first_n_tokens=1,
        )

        def collate(examples: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
            encoded = collator(examples)
            return {
                "genes": encoded["gene"],
                "values": encoded["expr"],
                "labels": torch.stack([example["labels"] for example in examples]),
            }

        return DataLoader(
            NativeTokenDataset(adata.X, gene_ids, labels, indices, int(vocab["<cls>"])),
            batch_size=batch_size or int(cfg.get("batch_size", 8)),
            shuffle=shuffle,
            collate_fn=collate,
        )

    if cfg.get("smoke_only"):
        smoke_idx = train_idx[: int(cfg.get("batch_size", 2))]
        batch = {k: v.to(device) for k, v in next(iter(loader(smoke_idx, False, len(smoke_idx)))).items()}
        with torch.no_grad():
            logits = model(batch, vocab["<pad>"])
        print(json.dumps({"event": "scgpt_native_inference_smoke", "input_shape": list(batch["genes"].shape), "logits_shape": list(logits.shape), "finite": bool(torch.isfinite(logits).all())}))
        return 0

    def evaluate(indices: np.ndarray, batch_size: int) -> tuple[float, float]:
        model.eval()
        pred: list[int] = []
        true: list[int] = []
        with torch.no_grad():
            for batch in loader(indices, False, batch_size):
                batch = {k: v.to(device) for k, v in batch.items()}
                pred.extend(model(batch, vocab["<pad>"]).argmax(1).cpu().tolist())
                true.extend(batch["labels"].cpu().tolist())
        return (
            accuracy_score(true, pred),
            f1_score(true, pred, average="macro", zero_division=0),
        )

    def evaluate_live(
        indices: np.ndarray,
        batch_size: int,
        artifact: np.ndarray | None = None,
        compare_limit: int = 0,
    ) -> tuple[tuple[float, float], dict[str, float] | None]:
        """Evaluate the current forward path and optionally compare embeddings."""
        model.eval()
        pred: list[int] = []
        true: list[int] = []
        cosine_values: list[float] = []
        max_abs_values: list[float] = []
        compared = 0
        with torch.no_grad():
            for batch in loader(indices, False, batch_size):
                batch = {k: v.to(device) for k, v in batch.items()}
                live_embedding = model.encode(batch, vocab["<pad>"])
                logits = model.classifier(live_embedding)
                pred.extend(logits.argmax(1).cpu().tolist())
                true.extend(batch["labels"].cpu().tolist())
                if artifact is not None and compared < compare_limit:
                    count = min(live_embedding.shape[0], compare_limit - compared)
                    reference = torch.as_tensor(
                        np.asarray(artifact[indices[compared : compared + count]], dtype=np.float32),
                        device=device,
                    )
                    live = live_embedding[:count]
                    cosine_values.extend(F.cosine_similarity(live, reference, dim=1).cpu().tolist())
                    max_abs_values.append(float((live - reference).abs().max().cpu()))
                    compared += count
        metrics = (accuracy_score(true, pred), f1_score(true, pred, average="macro", zero_division=0))
        parity = None
        if cosine_values:
            parity = {
                "n": float(len(cosine_values)),
                "mean_cosine": float(np.mean(cosine_values)),
                "min_cosine": float(np.min(cosine_values)),
                "max_abs_difference": float(np.max(max_abs_values)),
            }
        return metrics, parity

    # Stage 2 must validate the live backbone + head path. It must not score
    # the cached frozen artifact again: that is the Stage-1 control and would
    # duplicate both work and reporting. Artifact metadata/parity checks are
    # retained only for head-only diagnostic runs.
    eval_batch_size = int(cfg.get("eval_batch_size", cfg.get("batch_size", 8)))
    artifact_path = cfg.get("frozen_embedding_path")
    live_epoch_zero_val = None
    live_epoch_zero_test = None
    live_parity = None
    if artifact_path and stage == "head_only":
        artifact = None
        compare_limit = int(cfg.get("parity_check_examples", 0))
        if compare_limit > 0:
            artifact = np.load(artifact_path, mmap_mode="r")
        artifact_metadata = pd.read_csv(cfg["frozen_metadata_path"])
        id_col = cfg.get("id_col", "soma_joinid")
        current_ids = adata.obs[id_col].astype(str).to_numpy()
        artifact_ids = artifact_metadata[id_col].astype(str).to_numpy()
        if not np.array_equal(current_ids, artifact_ids):
            raise ValueError("Frozen embedding metadata does not match input cell order")
        if not np.array_equal(
            artifact_metadata[label_col].astype(str).to_numpy(), labels_raw
        ):
            raise ValueError("Frozen embedding labels do not match the input labels")
        if not np.array_equal(
            artifact_metadata[cfg.get("split_col", "split")].astype(str).to_numpy(), splits
        ):
            raise ValueError("Frozen embedding splits do not match the input splits")
        live_epoch_zero_val, val_parity = evaluate_live(val_idx, eval_batch_size, artifact, compare_limit)
        live_epoch_zero_test, test_parity = evaluate_live(test_idx, eval_batch_size, artifact, compare_limit)
        live_parity = {"validation": val_parity, "test": test_parity}
        print(json.dumps({"epoch": 0, "stage": "stage1_live_forward", "val_accuracy": live_epoch_zero_val[0], "val_macro_f1": live_epoch_zero_val[1], "test_accuracy": live_epoch_zero_test[0], "test_macro_f1": live_epoch_zero_test[1], "embedding_parity": live_parity}), flush=True)
        if cfg.get("eval_only", False):
            print(json.dumps({"event": "scgpt_stage1_artifact_eval_complete", "output_dir": str(output_dir)}), flush=True)
            return 0

    # Stage 2 always evaluates the live path, including strict protocols. The
    # strict-protocol guard below applies only to head-only runs without an
    # artifact-backed diagnostic.
    native_epoch_zero_val = None
    native_epoch_zero_test = None
    if stage == "full_after_head":
        live_epoch_zero_val = evaluate(val_idx, eval_batch_size)
        live_epoch_zero_test = evaluate(test_idx, eval_batch_size)
        print(json.dumps({"epoch": 0, "stage": "stage2_live_forward", "val_accuracy": live_epoch_zero_val[0], "val_macro_f1": live_epoch_zero_val[1], "test_accuracy": live_epoch_zero_test[0], "test_macro_f1": live_epoch_zero_test[1]}), flush=True)
    elif live_epoch_zero_val is None and not strict_protocol:
        native_epoch_zero_val = evaluate(val_idx, eval_batch_size)
        native_epoch_zero_test = evaluate(test_idx, eval_batch_size)
        print(json.dumps({"epoch": 0, "stage": "stage1_native_sampling_diagnostic", "val_accuracy": native_epoch_zero_val[0], "val_macro_f1": native_epoch_zero_val[1], "test_accuracy": native_epoch_zero_test[0], "test_macro_f1": native_epoch_zero_test[1]}), flush=True)
    if cfg.get("eval_only", False):
        print(json.dumps({"event": "scgpt_stage1_eval_complete", "output_dir": str(output_dir)}), flush=True)
        return 0

    optimizer = torch.optim.AdamW(
        [{"params": model.classifier.parameters(), "lr": float(cfg.get("head_lr", 1e-4))},
         {"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": float(cfg.get("backbone_lr", 1e-6))}],
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    baseline_val = live_epoch_zero_val or native_epoch_zero_val
    baseline_test = live_epoch_zero_test or native_epoch_zero_test
    if baseline_val is None or baseline_test is None:
        raise RuntimeError("No epoch-0 evaluation is available for Stage-2")
    best = baseline_val[1]
    history = []
    for epoch in range(1, int(cfg.get("epochs", 3)) + 1):
        model.train()
        train_losses: list[float] = []
        for batch in loader(train_idx, True):
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(batch, vocab["<pad>"]), batch["labels"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
        val_accuracy, val_f1 = evaluate(val_idx, eval_batch_size)
        history.append({"epoch": epoch, "train_loss": float(np.mean(train_losses)) if train_losses else 0.0, "val_accuracy": val_accuracy, "val_macro_f1": val_f1})
        print(json.dumps(history[-1]), flush=True)
        if val_f1 > best:
            best = val_f1
            torch.save({"model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "label_names": names, "config": cfg}, output_dir / "best_model.pt")
    final_test_accuracy, final_test_f1 = evaluate(test_idx, eval_batch_size)
    live_metrics_key = "stage2_live_forward" if stage == "full_after_head" else "stage1_live_forward"
    metrics = {
        "config": cfg,
        live_metrics_key: {
            "val_accuracy": live_epoch_zero_val[0],
            "val_macro_f1": live_epoch_zero_val[1],
            "test_accuracy": live_epoch_zero_test[0],
            "test_macro_f1": live_epoch_zero_test[1],
            "embedding_parity": live_parity,
        } if live_epoch_zero_val is not None else None,
        "stage2_history": history,
        "stage2_last_epoch": {
            "test_accuracy": final_test_accuracy,
            "test_macro_f1": final_test_f1,
        },
        "best_val_macro_f1": best,
        "best_checkpoint": str(output_dir / "best_model.pt") if (output_dir / "best_model.pt").exists() else None,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({"event": "scgpt_two_stage_complete", "output_dir": str(output_dir), "best_val_macro_f1": best, "stage2_last_test_macro_f1": final_test_f1}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
