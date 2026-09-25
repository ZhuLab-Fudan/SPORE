#!/usr/bin/env python3
"""Evaluate Linear/MLP-1/MLP-2 Cancer readouts on frozen artifacts.

This is the Experiment 2 capacity protocol.  It uses all available training
labels, the same domain-held-out split as the few-shot evaluator, and a fixed
probe family across representation variants.  It does not extract embeddings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import socket
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_cancer_tuning_budget import git_commit  # noqa: E402 - sibling reuse
from evaluate_cancer_fewshot_vrex import load_root, split_train_validation  # noqa: E402


class Readout(nn.Module):
    def __init__(self, dim: int, kind: str) -> None:
        super().__init__()
        hidden = min(512, dim)
        layers: list[nn.Module] = []
        if kind == "linear":
            layers = [nn.Linear(dim, 1)]
        elif kind == "mlp1":
            layers = [nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden, 1)]
        elif kind == "mlp2":
            layers = [nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(0.1),
                      nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden, 1)]
        else:
            raise ValueError(f"unknown probe kind: {kind}")
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(-1)


def _seed(*parts: str, seed: int) -> int:
    digest = hashlib.sha256("\x1f".join(parts).encode()).digest()
    return (seed + int.from_bytes(digest[:4], "little")) % (2**32 - 1)


def _train(train_x: np.ndarray, train_y: np.ndarray, validation_x: np.ndarray, validation_y: np.ndarray,
           test_x: np.ndarray, test_y: np.ndarray,
           kind: str, seed: int, device: torch.device) -> float:
    torch.manual_seed(seed)
    model = Readout(train_x.shape[1], kind).to(device)
    positives = max(1, int((train_y == 1).sum()))
    negatives = max(1, int((train_y == 0).sum()))
    pos_weight = torch.tensor([negatives / positives], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-6)
    loader = DataLoader(TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
                        batch_size=256, shuffle=True, drop_last=False)
    best_validation = -np.inf
    best_state = None
    stale = 0
    for _ in range(80):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss_fn(model(xb.to(device).float()), yb.to(device).float()).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            score = torch.sigmoid(model(torch.from_numpy(validation_x).to(device).float())).cpu().numpy()
        auc = float(roc_auc_score(validation_y, score))
        if auc > best_validation + 1e-8:
            best_validation = auc
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= 12:
                break
    if best_state is None:
        raise RuntimeError("validation never produced a checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        score = torch.sigmoid(model(torch.from_numpy(test_x).to(device).float())).cpu().numpy()
    return float(roc_auc_score(test_y, score))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", action="append", required=True, help="name=embedding-root")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    variants = dict(item.split("=", 1) for item in args.variant)
    data = {name: load_root(Path(root)) for name, root in variants.items()}
    domains = sorted(set.intersection(*(set(key.split("/", 1)[0] for key in records) for records in data.values())))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    rows: list[dict[str, object]] = []
    for name, records in data.items():
        by_domain: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        for key, value in records.items():
            by_domain.setdefault(key.split("/", 1)[0], []).append(value)
        for held_out in domains:
            test_x = np.concatenate([x for x, _ in by_domain[held_out]])
            test_y = np.concatenate([y for _, y in by_domain[held_out]])
            split_records = [
                split_train_validation(by_domain[domain], seed=args.seed, domain=domain, validation_fraction=0.2)
                for domain in domains if domain != held_out
            ]
            train_x = np.concatenate([x for train_records, _ in split_records for x, _ in train_records])
            train_y = np.concatenate([y for train_records, _ in split_records for _, y in train_records])
            validation_x = np.concatenate([x for _, validation_records in split_records for x, _ in validation_records])
            validation_y = np.concatenate([y for _, validation_records in split_records for _, y in validation_records])
            for kind in ("linear", "mlp1", "mlp2"):
                auc = _train(train_x, train_y, validation_x, validation_y, test_x, test_y,
                             kind, _seed(name, held_out, kind, seed=args.seed), device)
                rows.append({"variant": name, "held_out_domain": held_out, "probe_type": kind,
                             "seed": args.seed, "auroc": auc,
                             # Recorded so a run that pairs representations of different
                             # widths can never be read as a clean capacity comparison.
                             "embedding_dim": int(train_x.shape[1])})
                print(name, held_out, kind, auc, flush=True)
    if not rows:
        raise RuntimeError("No capacity results were produced")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output_dir / "cancer_readout_capacity_runs.csv", index=False)
    frame.groupby(["variant", "probe_type"], as_index=False).agg(
        auroc_mean=("auroc", "mean"), auroc_std=("auroc", "std"),
    ).to_csv(args.output_dir / "cancer_readout_capacity_summary.csv", index=False)
    widths = sorted(set(int(value) for value in frame["embedding_dim"]))
    (args.output_dir / "run_manifest.json").write_text(json.dumps({
        "protocol": "Experiment 2 Cancer readout capacity",
        "git_commit": git_commit(),
        "hostname": socket.gethostname(),
        "embedding_widths": widths,
        "width_matched": len(widths) == 1,
        "probe_types": ["linear", "mlp1", "mlp2"],
        "variants": variants, "seed": args.seed,
        "hyperparameters": {"lr": 1e-3, "weight_decay": 1e-6, "dropout": 0.1,
                             "hidden_width": "min(512, embedding_dim)", "max_epochs": 80,
                             "early_stopping_patience": 12, "batch_size": 256,
                             "validation_fraction": 0.2},
        "held_out_domains": domains,
    }, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
