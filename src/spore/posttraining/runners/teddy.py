"""Train a cell-type classification head on TEDDY-G using the 100k cache.

Loads expression from Spore cache shards, tokenizes with TEDDY GeneTokenizer,
and trains a classification head with optional backbone thawing.

Modes: head_only (default), full.

Configuration is a YAML file (optional positional argument) merged with CLI
flag overrides; pure-CLI historical launch invocations remain valid because
every flag keeps its historical default in ``RunConfig``.
"""

from __future__ import annotations

import argparse, importlib.util, json, pickle, random, sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import numpy as np, pandas as pd
import torch, torch.nn.functional as F
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score, f1_score

from spore.artifacts.cache import resolve_shard_metadata
from spore.ontology.aosl import (
    asymmetric_ontology_soft_label_loss,
    build_aosl_artifacts,
    parse_is_a_owl,
)
from spore.ontology.metrics import build_child_matrix, celltype_prediction_metrics
from spore.posttraining.context import ContextTargetStore, build_context_bank
from spore.posttraining.objectives import semantic_branch_loss
from spore.posttraining.selection import normalize_selection_metric
from spore.posttraining.targets import load_sparse_gene_targets, sample_gene_ids


@dataclass
class RunConfig:
    cache_dir: str
    model_dir: str
    dict_dir: str
    output_dir: str
    init_checkpoint: str | None = None
    mode: str = "head_only"
    label_col: str = "cell_type_ontology_term_id"
    id_col: str = "soma_joinid"
    batch_size: int = 16
    epochs: int = 3
    lr: float = 1e-4
    head_lr: float | None = None
    max_length: int = 2048
    seed: int = 37
    device: str = "cuda"
    max_cells: int = 0
    max_train_steps: int | None = None
    class_weights: str = "none"
    head_type: str = "linear"
    head_hidden_dim: int = 512
    dropout: float = 0.1
    gradient_clip_norm: float = 0.0
    log_every_steps: int = 200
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path, nargs="?", help="Optional YAML config; CLI flags override it.")
    p.add_argument("--cache-dir")
    p.add_argument("--model-dir")
    p.add_argument("--dict-dir")
    p.add_argument("--output-dir")
    p.add_argument("--init-checkpoint")
    p.add_argument("--mode", choices=["head_only","full"])
    p.add_argument("--label-col")
    p.add_argument("--id-col")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--head-lr", type=float)
    p.add_argument("--max-length", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--device")
    p.add_argument("--max-cells", type=int)
    p.add_argument("--max-train-steps", type=int)
    p.add_argument("--class-weights", choices=["none", "balanced"])
    p.add_argument("--head-type", choices=["linear", "mlp"])
    p.add_argument("--head-hidden-dim", type=int)
    p.add_argument("--dropout", type=float)
    p.add_argument("--gradient-clip-norm", type=float)
    p.add_argument("--log-every-steps", type=int)
    p.add_argument("--ontology-owl")
    p.add_argument("--selection-metric", choices=["hierarchy_corrected_macro_f1", "strict_macro_f1", "macro_f1"])
    p.add_argument("--loss", choices=["flat_ce", "aosl"])
    p.add_argument("--ontology-beta", type=float)
    p.add_argument("--ontology-tau", type=float)
    p.add_argument("--context-embedding-dir")
    p.add_argument("--context-cell-map")
    p.add_argument("--context-loss", choices=["none", "cosine", "multi_positive", "bank"])
    p.add_argument("--cell-loss-weight", type=float)
    p.add_argument("--context-weight", type=float)
    p.add_argument("--context-temperature", type=float)
    p.add_argument("--context-projector-hidden-dim", type=int)
    p.add_argument("--genept-mode", choices=["none", "joint"])
    p.add_argument("--genept-targets-dir")
    p.add_argument("--genept-lambda-max", type=float)
    p.add_argument("--genept-ramp-ratio", type=float)
    p.add_argument("--genept-batch-size", type=int)
    p.add_argument("--genept-projector-lr-multiplier", type=float)
    p.add_argument("--genept-projector-warmup-ratio", type=float)
    return p.parse_args(argv)


def read_config(path: Path | None, overrides: argparse.Namespace) -> RunConfig:
    data: dict[str, Any] = {}
    if path is not None:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"Expected mapping config in {path}")
        data = loaded
    for key, value in vars(overrides).items():
        if key == "config" or value is None:
            continue
        data[key] = value
    config = RunConfig(**data)
    config.selection_metric = normalize_selection_metric(config.selection_metric)
    return config


class CacheDataset(Dataset):
    """Load expression from cache shards and tokenize with TEDDY tokenizer."""

    def __init__(self, cache_dir: Path, tokenizer, gn2e: dict, max_length: int,
                 label_to_id: dict, label_col: str, splits: list[str], max_cells: int,
                 id_col: str = "soma_joinid", context_targets: ContextTargetStore | None = None):
        from teddy.tokenizer.gene_tokenizer import GeneTokenizer

        cfg = json.loads((cache_dir / "cache_config.json").read_text())
        manifest = pd.read_csv(cache_dir / "manifest.csv")
        gene_ids = (cache_dir / "selected_gene_ids.txt").read_text().splitlines()

        # Map gene IDs to TEDDY token IDs
        self.gene_token_ids = []
        self.gene_indices = []
        for i, gid in enumerate(gene_ids):
            eid = gid
            if eid is not None:
                tid = tokenizer.vocab.get(eid, -1)
                if tid >= 0:
                    self.gene_token_ids.append(tid)
                    self.gene_indices.append(i)

        self.cls_id = tokenizer.cls_token_id
        self.pad_id = tokenizer.pad_token_id
        self.max_len = max_length
        self.keep = max_length - 1
        self.label_col = label_col
        self.label_to_id = label_to_id
        self.context_targets = context_targets

        # Load expression and labels from shards
        self.x_parts = []
        self.y_parts = []
        self.id_parts = []
        n_total = 0
        for shard in cfg["shards"]:
            if shard["split"] not in splits:
                continue
            x = np.load(cache_dir / shard["x"], mmap_mode="r")
            rows = np.load(cache_dir / shard["manifest_rows"], mmap_mode="r")
            n = min(int(shard["n_cells"]), len(x))
            if max_cells > 0 and n_total + n > max_cells:
                n = max_cells - n_total
            if n <= 0:
                break
            x = x[:n]
            sm = resolve_shard_metadata(manifest, str(shard["split"]), shard, rows, n)
            labels = sm[label_col].map(label_to_id).fillna(-1).astype(int).values
            if id_col in sm.columns:
                cell_ids = sm[id_col].astype(str).values
            else:
                cell_ids = np.array([str(i) for i in range(n_total, n_total + n)])
            self.x_parts.append(x[:, self.gene_indices])
            self.y_parts.append(labels)
            self.id_parts.append(cell_ids)
            n_total += n
        self.x = np.concatenate(self.x_parts).astype(np.float32)
        self.y = np.concatenate(self.y_parts)
        self.cell_ids = np.concatenate(self.id_parts)
        valid_labels = int((self.y >= 0).sum())
        print(
            f"Loaded {len(self)} cells, {len(self.gene_token_ids)} genes, "
            f"valid_labels={valid_labels}, splits={splits}",
            flush=True,
        )

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        item: dict[str, Any] = {
            "label": torch.tensor(self.y[idx]),
            "cell_id": str(self.cell_ids[idx]),
        }
        row = self.x[idx]
        vi = np.flatnonzero((np.array(self.gene_token_ids) >= 0) & (row > 0))
        if len(vi) == 0:
            item["input_ids"] = torch.zeros(self.max_len, dtype=torch.long)
            item["attention_mask"] = torch.zeros(self.max_len, dtype=torch.long)
        else:
            if len(vi) > self.keep:
                vi = vi[np.argsort(-row[vi])[:self.keep]]
            else:
                vi = vi[np.argsort(-row[vi])]
            gids = np.array(self.gene_token_ids)[vi].astype(np.int64)
            tids = np.full(self.max_len, self.pad_id, dtype=np.int64)
            mask = np.zeros(self.max_len, dtype=np.int64)
            tids[0] = self.cls_id; mask[0] = 1
            ns = min(len(gids), self.keep)
            tids[1:1+ns] = gids[:ns]; mask[1:1+ns] = 1
            item["input_ids"] = torch.from_numpy(tids)
            item["attention_mask"] = torch.from_numpy(mask)
        if self.context_targets is not None:
            context_id, context_target = self.context_targets.lookup(item["cell_id"])
            item["context_id"] = context_id
            item["context_target"] = context_target
        return item


def make_collator():
    def collate(features: list[dict[str, Any]]) -> dict[str, Any]:
        batch: dict[str, Any] = {
            "input_ids": torch.stack([feature["input_ids"] for feature in features]),
            "attention_mask": torch.stack([feature["attention_mask"] for feature in features]),
            "labels": torch.stack([feature["label"] for feature in features]),
            "cell_ids": [feature["cell_id"] for feature in features],
        }
        if "context_target" in features[0]:
            batch["context_targets"] = torch.tensor(
                np.stack([feature["context_target"] for feature in features]), dtype=torch.float32
            )
            batch["context_ids"] = [feature["context_id"] for feature in features]
        return batch

    return collate


class ClassifierHead(nn.Module):
    def __init__(self, d_model, n_classes, head_type="linear", hidden_dim=512, dropout=0.1):
        super().__init__()
        if head_type == "linear":
            self.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, n_classes))
        elif head_type == "mlp":
            self.fc = nn.Sequential(
                nn.Linear(d_model, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_classes),
            )
        else:
            raise ValueError(f"Unknown head_type {head_type!r}; expected linear or mlp")

    def forward(self, x):
        return self.fc(x)


def build_context_projector(d_model: int, context_dim: int, hidden_dim: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(d_model, hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, context_dim),
    )


def run(config: RunConfig) -> None:
    random.seed(config.seed); np.random.seed(config.seed); torch.manual_seed(config.seed)
    cache_dir = Path(config.cache_dir)
    model_dir = Path(config.model_dir)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load mappings
    with open(Path(config.dict_dir) / "gene_name_id_dict.pkl", "rb") as f:
        gn2e = pickle.load(f)

    # Load TEDDY. The package-local venv usually installs it editable; workers
    # where it is not importable fall back to the checkout layout.
    if "teddy" not in sys.modules and importlib.util.find_spec("teddy") is None:
        package_root = Path(__file__).resolve().parents[4] / "Packages" / "TEDDY"
        if package_root.is_dir() and str(package_root) not in sys.path:
            sys.path.insert(0, str(package_root))
    from teddy.tokenizer.gene_tokenizer import GeneTokenizer
    from teddy.models.teddy_g.model import TeddyGConfig, TeddyGModel

    tokenizer = GeneTokenizer.from_pretrained(str(model_dir))
    tf_config = TeddyGConfig.from_pretrained(str(model_dir))
    if not hasattr(TeddyGModel, "all_tied_weights_keys"):
        TeddyGModel.all_tied_weights_keys = {}
    model = TeddyGModel(tf_config)
    w = model_dir / "model.safetensors"
    if w.exists():
        from safetensors.torch import load_file
        model.load_state_dict(load_file(str(w)), strict=False)

    device = torch.device(config.device)
    model = model.to(device)

    # Build label map from train manifest
    manifest = pd.read_csv(cache_dir / "manifest.csv")
    train_mask = manifest["split"].astype(str) == "train"
    labels = sorted(manifest.loc[train_mask, config.label_col].dropna().unique())
    label_to_id = {l: i for i, l in enumerate(labels)}
    id_to_label = {i: l for i, l in enumerate(labels)}
    n_classes = len(labels)
    print(f"Labels: {n_classes}", flush=True)
    child_matrix = None
    if config.ontology_owl:
        graph, aliases = parse_is_a_owl(Path(config.ontology_owl))
        child_matrix = build_child_matrix(graph, labels, aliases)

    context_targets = None
    context_dim = None
    if config.context_loss != "none":
        if not config.context_embedding_dir or not config.context_cell_map:
            raise ValueError("context_embedding_dir and context_cell_map are required for context loss")
        context_targets = ContextTargetStore(config.context_embedding_dir, config.context_cell_map)
        context_dim = int(context_targets.embeddings.shape[1])
    genept = None
    if config.genept_mode != "none":
        if config.genept_mode != "joint":
            raise ValueError(f"Unknown genept_mode {config.genept_mode!r}; expected none or joint")
        if not config.genept_targets_dir:
            raise ValueError("genept_targets_dir is required when genept_mode is enabled")
        # Sparse targets: (token_ids, targets, mask), token_ids sorted for
        # searchsorted row resolution against the TEDDY embedding table.
        genept = load_sparse_gene_targets(config.genept_targets_dir)
    aosl_targets: torch.Tensor | None = None
    if config.loss == "aosl":
        if not config.ontology_owl:
            raise ValueError("ontology_owl is required when loss=aosl")
        artifacts = build_aosl_artifacts(
            Path(config.ontology_owl),
            labels,
            config.ontology_beta,
            config.ontology_tau,
            output_dir / "ontology_aosl",
        )
        aosl_targets = torch.from_numpy(artifacts["soft_targets"])
    elif config.loss != "flat_ce":
        raise ValueError(f"Unknown loss {config.loss!r}; expected flat_ce or aosl")

    # Create datasets
    train_ds = CacheDataset(cache_dir, tokenizer, gn2e, config.max_length,
                            label_to_id, config.label_col, ["train"], config.max_cells,
                            id_col=config.id_col, context_targets=context_targets)
    val_ds = CacheDataset(cache_dir, tokenizer, gn2e, config.max_length,
                          label_to_id, config.label_col, ["val"], config.max_cells,
                          id_col=config.id_col, context_targets=context_targets)
    test_ds = CacheDataset(cache_dir, tokenizer, gn2e, config.max_length,
                           label_to_id, config.label_col, ["test"], config.max_cells,
                           id_col=config.id_col, context_targets=context_targets)

    context_bank = None
    context_bank_row_by_id = None
    if config.context_loss == "bank":
        train_context_ids = [context_targets.lookup(cell_id)[0] for cell_id in train_ds.cell_ids]
        context_bank, context_bank_row_by_id, bank_checksum = build_context_bank(
            train_context_ids, context_targets, output_dir / "context_bank.json"
        )
        print(f"Context bank: {len(context_bank_row_by_id)} unique contexts, sha256={bank_checksum[:12]}...", flush=True)

    collator = make_collator()
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True,
                              num_workers=0, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False,
                            num_workers=0, collate_fn=collator)
    test_loader = DataLoader(test_ds, batch_size=config.batch_size, shuffle=False,
                             num_workers=0, collate_fn=collator)

    head = ClassifierHead(
        tf_config.d_model,
        n_classes,
        head_type=config.head_type,
        hidden_dim=config.head_hidden_dim,
        dropout=config.dropout,
    ).to(device)
    context_projector = (
        build_context_projector(tf_config.d_model, context_dim, config.context_projector_hidden_dim).to(device)
        if context_dim is not None
        else None
    )
    genept_projector = None
    if genept is not None:
        genept_projector = nn.Linear(tf_config.d_model, int(genept[1].shape[1]), bias=False).to(device)
        nn.init.xavier_uniform_(genept_projector.weight)
    if config.init_checkpoint is not None:
        print(f"Loading init checkpoint: {config.init_checkpoint}", flush=True)
        ckpt = torch.load(config.init_checkpoint, map_location=device)
        ckpt_label_to_id = ckpt.get("label_to_id")
        if ckpt_label_to_id is not None and dict(ckpt_label_to_id) != label_to_id:
            raise ValueError("init checkpoint label_to_id does not match the current training labels")
        model.load_state_dict(ckpt["model"])
        head.load_state_dict(ckpt["head"])
        # Stage-1 checkpoints predate the semantic projectors; they keep their
        # random initialization here.
        fresh = [name for name, module in (("context_projector", context_projector), ("genept_projector", genept_projector)) if module is not None]
        print(f"Init checkpoint report: loaded=[model, head], random_init={fresh}", flush=True)

    # Optimizer. Mirror the Geneformer grouping: the context projector follows
    # the body learning rate, the GenePT projector gets its own multiplied group.
    head_lr = config.head_lr or config.lr
    if config.mode == "full":
        optimizer_groups = [
            {"params": [p for p in model.parameters() if p.requires_grad], "lr": config.lr, "weight_decay": 0.01},
            {"params": [p for p in head.parameters() if p.requires_grad], "lr": head_lr, "weight_decay": 0.01},
        ]
        if context_projector is not None:
            optimizer_groups.append(
                {"params": [p for p in context_projector.parameters() if p.requires_grad], "lr": config.lr, "weight_decay": 0.01}
            )
        if genept_projector is not None:
            optimizer_groups.append(
                {"params": [p for p in genept_projector.parameters() if p.requires_grad], "lr": config.lr * config.genept_projector_lr_multiplier, "weight_decay": 0.01}
            )
        optimizer = torch.optim.AdamW(optimizer_groups)
    else:
        optimizer_groups = [
            {"params": [p for p in head.parameters() if p.requires_grad], "lr": head_lr, "weight_decay": 0.01},
        ]
        if context_projector is not None:
            optimizer_groups.append(
                {"params": [p for p in context_projector.parameters() if p.requires_grad], "lr": head_lr, "weight_decay": 0.01}
            )
        if genept_projector is not None:
            optimizer_groups.append(
                {"params": [p for p in genept_projector.parameters() if p.requires_grad], "lr": config.lr * config.genept_projector_lr_multiplier, "weight_decay": 0.01}
            )
        optimizer = torch.optim.AdamW(optimizer_groups)
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
    total_steps = config.max_train_steps or (len(train_loader) * config.epochs)
    genept_warmup_steps = int(total_steps * config.genept_projector_warmup_ratio) if genept is not None else 0
    genept_ramp_steps = max(1, int(total_steps * config.genept_ramp_ratio)) if genept is not None else 1
    if genept_warmup_steps and config.mode == "full":
        for p in model.parameters():
            p.requires_grad = False
    genept_device = None
    if genept is not None:
        genept_device = tuple(item.to(device) for item in genept)
    context_bank_device = context_bank.to(device) if context_bank is not None else None
    branches_enabled = context_targets is not None or genept is not None

    class_weights = None
    if config.class_weights == "balanced":
        counts = np.bincount(train_ds.y[train_ds.y >= 0], minlength=n_classes)
        counts = np.maximum(counts, 1)
        class_weights = torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float32, device=device)

    def encode(tids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return model(gene_ids=tids, attention_mask=mask)["cell_emb"]

    def evaluate(loader):
        model.eval(); head.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in loader:
                tids, mask = batch["input_ids"].to(device), batch["attention_mask"].to(device)
                batch_labels = batch["labels"]
                valid = batch_labels >= 0
                logits = head(encode(tids, mask))
                preds = logits.argmax(dim=-1).cpu()
                all_preds.extend(preds[valid].tolist())
                all_labels.extend(batch_labels[valid].tolist())
        report = celltype_prediction_metrics(all_labels, all_preds, labels, child_matrix=child_matrix)
        report.update({
            "n": int(len(all_labels)),
            "accuracy": float(accuracy_score(all_labels, all_preds)),
            "macro_f1": float(f1_score(all_labels, all_preds, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(all_labels, all_preds, average="weighted", zero_division=0)),
        })
        return report

    # The hierarchy-corrected selection metric requires an ontology; when none
    # is configured, fall back to strict_macro_f1 instead of failing at selection.
    selection_key = config.selection_metric

    best_val_f1 = -1.0
    history = []
    step = 0
    stop_training = False
    for epoch in range(config.epochs):
        # Train
        model.train() if config.mode == "full" else model.eval()
        head.train()
        if context_projector is not None:
            context_projector.train()
        if genept_projector is not None:
            genept_projector.train()
        total_loss = 0
        for batch in train_loader:
            step += 1
            if genept_warmup_steps and config.mode == "full" and step == genept_warmup_steps + 1:
                for p in model.parameters():
                    p.requires_grad = True
            tids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            batch_labels = batch["labels"].to(device)
            valid = batch_labels >= 0
            if valid.sum() == 0:
                continue
            optimizer.zero_grad()
            branch_logs: dict[str, Any] = {}
            with torch.set_grad_enabled(config.mode == "full"):
                emb = encode(tids, mask)
            if not branches_enabled:
                logits = head(emb)
                loss = F.cross_entropy(logits[valid], batch_labels[valid], weight=class_weights)
            else:
                logits = head(emb)
                if aosl_targets is not None:
                    cell_loss = asymmetric_ontology_soft_label_loss(
                        logits[valid], batch_labels[valid], aosl_targets.to(device), class_weights
                    )
                else:
                    cell_loss = F.cross_entropy(logits[valid], batch_labels[valid], weight=class_weights)
                context_predicted = None
                context_bank_rows = None
                if context_targets is not None:
                    context_predicted = F.normalize(context_projector(emb), dim=-1)
                    if context_bank_row_by_id is not None:
                        context_bank_rows = torch.tensor(
                            [context_bank_row_by_id[context_id] for context_id in batch["context_ids"]],
                            dtype=torch.long,
                            device=device,
                        )
                genept_predicted = None
                genept_target = None
                genept_mask = None
                if genept_device is not None:
                    token_ids, targets_all, target_mask = genept_device
                    sampled = sample_gene_ids(
                        token_ids, target_mask, config.genept_batch_size,
                        generator=torch.Generator(device=device).manual_seed(config.seed + step),
                    )
                    rows = torch.searchsorted(token_ids, sampled)
                    gene_repr = F.embedding(sampled, model.embeddings.weight)
                    genept_predicted = genept_projector(gene_repr)
                    genept_target = targets_all[rows]
                    genept_mask = target_mask[rows]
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
                    genept_mask=genept_mask,
                    genept_lambda_max=config.genept_lambda_max,
                    genept_ramp_steps=genept_ramp_steps,
                    step=step,
                )
            loss.backward()
            if config.gradient_clip_norm and config.gradient_clip_norm > 0:
                trainable = [p for p in list(model.parameters()) + list(head.parameters()) if p.requires_grad]
                if context_projector is not None:
                    trainable += [p for p in context_projector.parameters() if p.requires_grad]
                if genept_projector is not None:
                    trainable += [p for p in genept_projector.parameters() if p.requires_grad]
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=config.gradient_clip_norm)
            optimizer.step()
            total_loss += loss.item()
            if config.log_every_steps > 0 and step % config.log_every_steps == 0:
                branch_note = ""
                if branch_logs:
                    branch_note = (
                        f" cell={branch_logs['cell_loss']:.4f}"
                        f" context={branch_logs['context_loss']}"
                        f" genept={branch_logs['genept_loss']}"
                        f" genept_cos={branch_logs['genept_mean_cosine']}"
                    )
                print(f"epoch={epoch+1} step={step} loss={loss.item():.4f}{branch_note}", flush=True)
            if config.max_train_steps is not None and step >= config.max_train_steps:
                stop_training = True
                break

        # Validate
        val_metrics = evaluate(val_loader)
        if config.selection_metric not in val_metrics:
            selection_key = "strict_macro_f1"
        val_f1 = float(val_metrics[selection_key])
        history.append({"epoch": epoch + 1, "loss": total_loss / max(len(train_loader), 1), "validation": val_metrics})
        print(f"epoch={epoch+1} loss={total_loss/max(len(train_loader),1):.4f} val_f1={val_f1:.4f}", flush=True)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            payload = {"model": model.state_dict(), "head": head.state_dict(),
                       "label_to_id": label_to_id, "config": asdict(config)}
            if context_projector is not None:
                payload["context_projector"] = context_projector.state_dict()
            if genept_projector is not None:
                payload["genept_projector"] = genept_projector.state_dict()
            torch.save(payload, str(output_dir / "best_model.pt"))
        if stop_training:
            break

    print(f"Best val F1: {best_val_f1:.4f}", flush=True)
    if (output_dir / "best_model.pt").exists():
        ckpt = torch.load(output_dir / "best_model.pt", map_location=device)
        model.load_state_dict(ckpt["model"])
        head.load_state_dict(ckpt["head"])
        if context_projector is not None and "context_projector" in ckpt:
            context_projector.load_state_dict(ckpt["context_projector"])
        if genept_projector is not None and "genept_projector" in ckpt:
            genept_projector.load_state_dict(ckpt["genept_projector"])
    val_metrics = evaluate(val_loader)
    test_metrics = evaluate(test_loader)
    def save_predictions(loader, path):
        model.eval(); head.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in loader:
                tids, mask = batch["input_ids"].to(device), batch["attention_mask"].to(device)
                valid = batch["labels"] >= 0
                preds = head(encode(tids, mask)).argmax(dim=-1).cpu()
                all_preds.extend(preds[valid].tolist())
                all_labels.extend(batch["labels"][valid].tolist())
        json.dump(
            [{"label_id": int(true), "pred_id": int(pred)} for true, pred in zip(all_labels, all_preds)],
            open(path, "w"), indent=2,
        )
    save_predictions(val_loader, output_dir / "validation_predictions.json")
    save_predictions(test_loader, output_dir / "test_predictions.json")
    # Save metrics
    json.dump({"best_val_macro_f1": best_val_f1,
               "validation": val_metrics,
               "test": test_metrics,
               "history": history,
               "selection_metric": selection_key,
               "config": asdict(config)},
              open(output_dir / "metrics.json", "w"), indent=2)


def main() -> None:
    args = parse_args()
    run(read_config(args.config, args))


if __name__ == "__main__":
    main()
