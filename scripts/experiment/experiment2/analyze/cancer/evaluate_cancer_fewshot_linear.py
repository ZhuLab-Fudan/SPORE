#!/usr/bin/env python3
"""Experiment 2 Panel-B matched-width linear-probe few-shot evaluation.

Readout-only probe training on cached 256-dimensional TISCH embeddings
(frozen Geneformer-6L vs SPORE PT, same extraction interface layer).  No
backbone training and no embedding extraction happen here.

The split/fraction/seed protocol mirrors
``evaluate_cancer_fewshot_vrex.py``: leave-one-domain-out over the four
TISCH domains, nested stratified label fractions (the fraction is excluded
from the seed so subsets are nested), per-domain majority downsampling with
seed 42, and a 20% class-stratified inner-validation split on the held-in
domains with validation-only early stopping and best-validation checkpoint
restore.  The probe is the linear ``Readout`` from
``evaluate_cancer_readout_capacity.py`` (a single ``nn.Linear(dim, 1)``),
trained with its documented hyperparameters (AdamW lr=1e-3,
weight_decay=1e-6, BCEWithLogitsLoss with pos_weight, batch 256, max 80
epochs, early-stopping patience 12 on validation AUROC only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_cancer_tuning_budget import git_commit  # noqa: E402 - sibling reuse
from evaluate_cancer_fewshot_vrex import (  # noqa: E402
    FRACTIONS,
    balance_domain,
    load_root,
    select_fraction,
    split_train_validation,
    stable_seed,
)
from evaluate_cancer_readout_capacity import Readout  # noqa: E402


# Historical extraction provenance for the matched-width 256-d pair.  Keyed
# by the exact NAS embedding root so the manifest can attach checkpoint
# identity to whichever roots are passed on the command line.
KNOWN_PROVENANCE = {}


def train_linear(
    train_x: np.ndarray,
    train_y: np.ndarray,
    validation_x: np.ndarray,
    validation_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    *,
    seed: int,
    device: torch.device,
) -> float:
    torch.manual_seed(seed)
    model = Readout(train_x.shape[1], "linear").to(device)
    positives = max(1, int((train_y == 1).sum()))
    negatives = max(1, int((train_y == 0).sum()))
    pos_weight = torch.tensor([negatives / positives], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-6)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
        batch_size=256,
        shuffle=True,
        drop_last=False,
    )
    best_validation = -np.inf
    best_state = None
    stale = 0
    for _epoch in range(80):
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


def hash_embedding_files(root: Path) -> list[dict[str, object]]:
    records = []
    for emb_path in sorted(root.glob("*/*/model_outputs/cell_emb.npy")):
        digest = hashlib.sha256()
        with emb_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        stat = emb_path.stat()
        shape = tuple(int(dim) for dim in np.load(emb_path, mmap_mode="r").shape)
        records.append({
            "path": str(emb_path),
            "sha256": digest.hexdigest(),
            "size_bytes": stat.st_size,
            "mtime": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
            "shape": list(shape),
        })
    if not records:
        raise FileNotFoundError(f"No cell_emb.npy files under {root}")
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", action="append", required=True, help="name=embedding-root")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    variants = dict(item.split("=", 1) for item in args.variant)
    data = {name: load_root(Path(root)) for name, root in variants.items()}
    domains = sorted(
        set.intersection(*(set(key.split("/", 1)[0] for key in records) for records in data.values()))
    )
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    rows: list[dict[str, object]] = []
    for name, records in data.items():
        by_domain: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        for key, value in records.items():
            by_domain.setdefault(key.split("/", 1)[0], []).append(value)
        for held_out in domains:
            test_x = np.concatenate([x for x, _ in by_domain[held_out]])
            test_y = np.concatenate([y for _, y in by_domain[held_out]])
            train_domains = [domain for domain in domains if domain != held_out]
            for fraction in FRACTIONS:
                split_records = [
                    split_train_validation(by_domain[domain], seed=args.seed, domain=domain, validation_fraction=0.2)
                    for domain in train_domains
                ]
                selected = [
                    select_fraction(train_records, fraction, seed=args.seed, domain=domain)
                    for domain, (train_records, _validation_records) in zip(train_domains, split_records, strict=True)
                ]
                balanced = [balance_domain(x, y, seed=42) for x, y in selected]
                train_x = np.concatenate([x for x, _ in balanced])
                train_y = np.concatenate([y for _, y in balanced])
                validation_x = np.concatenate(
                    [x for _train_records, validation_records in split_records for x, _ in validation_records]
                )
                validation_y = np.concatenate(
                    [y for _train_records, validation_records in split_records for _, y in validation_records]
                )
                auc = train_linear(
                    train_x, train_y, validation_x, validation_y, test_x, test_y,
                    seed=stable_seed(name, held_out, str(fraction), seed=args.seed),
                    device=device,
                )
                rows.append({
                    "variant": name,
                    "held_out_domain": held_out,
                    "label_fraction": fraction,
                    "seed": args.seed,
                    "probe": "linear",
                    "auroc": auc,
                    "embedding_dim": int(train_x.shape[1]),
                    "n_train": int(len(train_y)),
                })
                print(name, held_out, fraction, auc, flush=True)
    if not rows:
        raise RuntimeError("No few-shot rows were produced; inspect artifact roots and labels")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output_dir / "cancer_fewshot_linear_runs.csv", index=False)
    frame.groupby(["variant", "label_fraction"], as_index=False).agg(
        auroc_mean=("auroc", "mean"), auroc_std=("auroc", "std"),
    ).to_csv(args.output_dir / "cancer_fewshot_linear_summary.csv", index=False)
    embedding_files = {name: hash_embedding_files(Path(root)) for name, root in variants.items()}
    widths = sorted(
        set(int(file["shape"][1]) for files in embedding_files.values() for file in files)
    )
    (args.output_dir / "run_manifest.json").write_text(json.dumps({
        "protocol": (
            "Experiment 2 Panel-B matched-width linear-probe few-shot evaluation "
            "(readout-only on cached embeddings; no backbone training, no embedding extraction)"
        ),
        "run_date": datetime.now(timezone.utc).date().isoformat(),
        "git_commit": git_commit(),
        "hostname": socket.gethostname(),
        "command": shlex.join(sys.argv),
        "script": str(Path(__file__).resolve()),
        "probe": "linear Readout (nn.Linear(dim, 1)) from evaluate_cancer_readout_capacity.py",
        "variants": variants,
        "variant_provenance": {
            name: KNOWN_PROVENANCE.get(root, {"warning": "root not in KNOWN_PROVENANCE; no checkpoint identity recorded"})
            for name, root in variants.items()
        },
        "embedding_files": embedding_files,
        "embedding_widths": widths,
        "width_matched": len(widths) == 1,
        "fractions": list(FRACTIONS),
        "seed": args.seed,
        "split_spec": {
            "scheme": "leave-one-domain-out",
            "held_out_domains": domains,
            "fraction_selection": "nested stratified per class; fraction excluded from seed",
            "majority_downsampling_seed": 42,
            "validation_fraction": 0.2,
            "validation_split": "class-stratified, held-in domains only",
            "early_stopping": "validation AUROC only; best-validation checkpoint restored",
            "scoring": "AUROC per held-out domain, unweighted mean across domains",
        },
        "hyperparameters": {
            "optimizer": "AdamW",
            "lr": 1e-3,
            "weight_decay": 1e-6,
            "loss": "BCEWithLogitsLoss(pos_weight=negatives/positives)",
            "batch_size": 256,
            "max_epochs": 80,
            "early_stopping_patience": 12,
        },
        "device": str(device),
    }, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
