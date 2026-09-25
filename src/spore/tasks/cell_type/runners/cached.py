from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from spore.tasks.cell_type.runners.h5ad import (
    DEFAULT_WANDB_BASE_URL,
    DEFAULT_WANDB_PROJECT,
    balanced_class_weights,
    build_model,
    grouped_metrics,
    init_wandb,
    per_label_metrics,
    weighted_f1,
)
from spore.artifacts.gene_embeddings import load_aligned_gene_embeddings
from spore.runtime.run_metadata import experiment_config, write_experiment_config
from spore.tasks.cell_type.expression_training import macro_f1


class ShardDataset(Dataset):
    def __init__(self, cache_dir: Path, shards: list[dict], mmap: bool = True):
        self.cache_dir = cache_dir
        self.shards = shards
        self.mmap = mmap
        self._x_cache: dict[int, np.ndarray] = {}
        self._y_cache: dict[int, np.ndarray] = {}
        lengths = [int(shard["n_cells"]) for shard in shards]
        self.offsets = np.cumsum([0] + lengths)

    def __len__(self) -> int:
        return int(self.offsets[-1])

    def _loc(self, index: int) -> tuple[int, int]:
        shard_idx = int(np.searchsorted(self.offsets, index, side="right") - 1)
        return shard_idx, int(index - self.offsets[shard_idx])

    def _load(self, shard_idx: int) -> tuple[np.ndarray, np.ndarray]:
        if shard_idx not in self._x_cache:
            mmap_mode = "r" if self.mmap else None
            shard = self.shards[shard_idx]
            self._x_cache[shard_idx] = np.load(self.cache_dir / shard["x"], mmap_mode=mmap_mode)
            self._y_cache[shard_idx] = np.load(self.cache_dir / shard["y"], mmap_mode=mmap_mode)
        return self._x_cache[shard_idx], self._y_cache[shard_idx]

    def __getitem__(self, index: int):
        shard_idx, row_idx = self._loc(int(index))
        x, y = self._load(shard_idx)
        return torch.tensor(x[row_idx], dtype=torch.float32), torch.tensor(int(y[row_idx]), dtype=torch.long)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def shards_for_split(cache_config: dict, split: str) -> list[dict]:
    return [shard for shard in cache_config["shards"] if shard["split"] == split]


def train_epoch(model, loader: DataLoader, optimizer, loss_fn, device, epoch: int, log_every_batches: int) -> float:
    model.train()
    losses = []
    for batch_idx, (x, y) in enumerate(loader, start=1):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
        if log_every_batches and (batch_idx == 1 or batch_idx % log_every_batches == 0):
            print(
                json.dumps(
                    {
                        "event": "train_batch",
                        "epoch": epoch,
                        "batch": batch_idx,
                        "total_batches": len(loader),
                        "loss": float(loss.item()),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    return float(np.mean(losses)) if losses else 0.0


def predict(model, loader: DataLoader, device, split_name: str, log_every_batches: int):
    y_true = []
    y_pred = []
    model.eval()
    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(loader, start=1):
            pred = model(x.to(device, non_blocking=True)).argmax(dim=1).cpu().numpy()
            y_true.append(y.numpy())
            y_pred.append(pred)
            if log_every_batches and (batch_idx == 1 or batch_idx % log_every_batches == 0):
                print(
                    json.dumps(
                        {"event": f"{split_name}_batch", "batch": batch_idx, "total_batches": len(loader)},
                        sort_keys=True,
                    ),
                    flush=True,
                )
    return np.concatenate(y_true), np.concatenate(y_pred)


def evaluate(model, loader: DataLoader, device, log_every_batches: int) -> dict:
    truth, pred = predict(model, loader, device, "val", log_every_batches)
    return {
        "accuracy": float((truth == pred).mean()),
        "f1_micro": float((truth == pred).mean()),
        "f1_macro": macro_f1(truth, pred),
        "f1_weighted": weighted_f1(truth, pred),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Spore classifier from a preprocessed SOMA cache.")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--model",
        choices=["expression_mlp", "weighted_sum_esm", "esm2_expression_mlp"],
        default="esm2_expression_mlp",
    )
    parser.add_argument("--embedding-file", type=Path)
    parser.add_argument("--missing-embeddings", choices=["error", "zero"], default="error")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--n-hidden", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--esm-input-mode", choices=["semantic", "concat"], default="semantic")
    parser.add_argument("--class-weights", choices=["balanced", "none"], default="balanced")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--no-mmap", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--log-every-batches", type=int, default=5)
    wandb_group = parser.add_mutually_exclusive_group()
    wandb_group.add_argument("--wandb", action="store_true", dest="wandb", default=True)
    wandb_group.add_argument("--no-wandb", action="store_false", dest="wandb")
    parser.add_argument("--wandb-base-url", default=DEFAULT_WANDB_BASE_URL)
    parser.add_argument("--wandb-project", default=DEFAULT_WANDB_PROJECT)
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-run-name")
    parser.add_argument("--wandb-group")
    parser.add_argument("--wandb-tags")
    parser.add_argument("--wandb-dir", type=Path)
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="online")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    import pandas as pd

    args = parse_args(argv)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_config = read_json(args.cache_dir / "cache_config.json")
    label_names = read_json(args.cache_dir / "label_names.json")
    manifest = pd.read_csv(args.cache_dir / "manifest.csv")
    selected_gene_ids = [
        line.strip()
        for line in (args.cache_dir / "selected_gene_ids.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    train_dataset = ShardDataset(args.cache_dir, shards_for_split(cache_config, "train"), mmap=not args.no_mmap)
    val_dataset = ShardDataset(args.cache_dir, shards_for_split(cache_config, "val"), mmap=not args.no_mmap)
    test_dataset = ShardDataset(args.cache_dir, shards_for_split(cache_config, "test"), mmap=not args.no_mmap)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    esm = None
    embedding_summary = None
    if args.embedding_file is not None:
        aligned = load_aligned_gene_embeddings(args.embedding_file, selected_gene_ids, missing=args.missing_embeddings)
        esm = torch.tensor(aligned.matrix, dtype=torch.float32)
        embedding_summary = {
            "embedding_file": str(args.embedding_file),
            "shape": list(aligned.matrix.shape),
            "matched_genes": len(aligned.matched_gene_ids),
            "missing_genes": len(aligned.missing_gene_ids),
            "coverage": aligned.coverage,
        }

    device = torch.device(args.device)
    model = build_model(args, int(cache_config["n_genes"]), len(label_names), esm).to(device)
    train_y = np.concatenate([np.load(args.cache_dir / shard["y"], mmap_mode="r") for shard in shards_for_split(cache_config, "train")])
    loss_weight = balanced_class_weights(train_y, len(label_names), device) if args.class_weights == "balanced" else None
    loss_fn = torch.nn.CrossEntropyLoss(weight=loss_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    run_config = {
        **vars(args),
        "input_mode": "soma_training_cache",
        "cache": cache_config,
        "n_cells": int(cache_config["n_cells"]),
        "n_genes": int(cache_config["n_genes"]),
        "n_classes": int(len(label_names)),
        "embedding": embedding_summary,
    }
    wandb_run = init_wandb(args, run_config)
    run_config["wandb_run_name"] = args.wandb_run_name
    config_path = args.output_dir / "experiment_config.yaml"
    write_experiment_config(config_path, experiment_config(vars(args), run_config))

    history = []
    best_val = -1.0
    best_path = args.output_dir / f"{args.model}.pt"
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, loss_fn, device, epoch, args.log_every_batches)
        val_metrics = evaluate(model, val_loader, device, args.log_every_batches)
        history.append({"epoch": epoch, "train_loss": train_loss, "val": val_metrics})
        if wandb_run is not None:
            wandb_run.log(
                {
                    "epoch": epoch,
                    "train/loss": train_loss,
                    "val/accuracy": val_metrics["accuracy"],
                    "val/f1_micro": val_metrics["f1_micro"],
                    "val/f1_macro": val_metrics["f1_macro"],
                    "val/f1_weighted": val_metrics["f1_weighted"],
                },
                step=epoch,
            )
        if val_metrics["f1_macro"] > best_val:
            best_val = val_metrics["f1_macro"]
            torch.save(model.state_dict(), best_path)
        print(json.dumps(history[-1], sort_keys=True), flush=True)

    try:
        state_dict = torch.load(best_path, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(best_path, map_location=device)
    model.load_state_dict(state_dict)
    y_true, y_pred = predict(model, test_loader, device, "test", args.log_every_batches)

    test_obs = manifest[manifest["split"].astype(str) == "test"].reset_index(drop=True).copy()
    test_obs["y_true_id"] = y_true
    test_obs["y_pred_id"] = y_pred
    test_obs["y_true"] = [label_names[int(value)] for value in y_true]
    test_obs["y_pred"] = [label_names[int(value)] for value in y_pred]

    detailed_path = args.output_dir / f"{args.model}_detailed_results.csv"
    per_class_path = args.output_dir / f"{args.model}_per_class_metrics.csv"
    overall_path = args.output_dir / f"{args.model}_overall_metrics.csv"
    test_obs.to_csv(detailed_path, index=False)
    pd.DataFrame(per_label_metrics(y_true, y_pred, label_names)).to_csv(per_class_path, index=False)
    grouped_paths = {}
    for column, output_name in {
        "dataset_id": "dataset",
        "assay": "assay",
        "disease": "disease",
        "tissue": "tissue",
        "tissue_general": "tissue_general",
        "donor_id": "donor",
    }.items():
        rows = grouped_metrics(test_obs, column, label_names)
        if rows:
            path = args.output_dir / f"{args.model}_per_{output_name}_metrics.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            grouped_paths[output_name] = str(path)

    test_metrics = {
        "accuracy": float((y_true == y_pred).mean()),
        "f1_micro": float((y_true == y_pred).mean()),
        "f1_macro": macro_f1(y_true, y_pred),
        "f1_weighted": weighted_f1(y_true, y_pred),
    }
    pd.DataFrame([test_metrics]).to_csv(overall_path, index=False)
    metrics = {
        "model": args.model,
        "input_mode": "soma_training_cache",
        "cache_dir": str(args.cache_dir),
        "n_cells": int(cache_config["n_cells"]),
        "n_genes": int(cache_config["n_genes"]),
        "n_classes": int(len(label_names)),
        "split_counts": cache_config["split_counts"],
        "embedding": embedding_summary,
        "history": history,
        "test": test_metrics,
        "checkpoint": str(best_path),
        "experiment_config": str(config_path),
        "overall_metrics": str(overall_path),
        "per_class_metrics": str(per_class_path),
        "detailed_results": str(detailed_path),
        "grouped_metrics": grouped_paths,
        "label_names": label_names,
        "wandb": {
            "enabled": bool(args.wandb and args.wandb_mode != "disabled"),
            "base_url": args.wandb_base_url if args.wandb else None,
            "project": args.wandb_project if args.wandb else None,
            "mode": args.wandb_mode if args.wandb else "disabled",
            "run_id": getattr(wandb_run, "id", None) if wandb_run is not None else None,
            "run_url": getattr(wandb_run, "url", None) if wandb_run is not None else None,
        },
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if wandb_run is not None:
        wandb_run.log(
            {
                "test/accuracy": test_metrics["accuracy"],
                "test/f1_micro": test_metrics["f1_micro"],
                "test/f1_macro": test_metrics["f1_macro"],
                "test/f1_weighted": test_metrics["f1_weighted"],
                "best_val/f1_macro": best_val,
            },
            step=args.epochs,
        )
        wandb_run.summary.update(
            {
                "test_accuracy": test_metrics["accuracy"],
                "test_f1_macro": test_metrics["f1_macro"],
                "test_f1_weighted": test_metrics["f1_weighted"],
                "best_val_f1_macro": best_val,
                "metrics_json": str(args.output_dir / "metrics.json"),
            }
        )
        wandb_run.finish()
    print(json.dumps(test_metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
