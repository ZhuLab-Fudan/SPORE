#!/usr/bin/env python3
"""Run the Experiment 2 Cancer few-shot main protocol with the official VREx MLP."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset


FRACTIONS = (0.01, 0.05, 0.10, 0.25, 1.0)


def stable_seed(*parts: str, seed: int) -> int:
    digest = hashlib.sha256("\x1f".join(parts).encode()).digest()
    return (seed + int.from_bytes(digest[:4], "little")) % (2**32 - 1)


def load_root(root: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    if any(root.glob("*.h5ad")):
        import anndata

        gene_lists = sorted((root.parent.parent / "cancerfinder" / "raw_passthrough").glob(
            "*/X/*/gene_list.txt"
        ))
        if not gene_lists:
            raise FileNotFoundError(f"No Cancer-Finder gene_list.txt found for Raw/X root: {root}")
        selected_genes = gene_lists[0].read_text(encoding="utf-8").splitlines()
        if len(selected_genes) != 5000 or len(set(selected_genes)) != 5000:
            raise ValueError(f"Expected one unique 5,000-gene Raw/X list: {gene_lists[0]}")
        if any(path.read_text(encoding="utf-8").splitlines() != selected_genes for path in gene_lists[1:]):
            raise ValueError("Raw/X gene lists differ across held-out domains")

        output = {}
        for h5ad_path in sorted(root.glob("*.h5ad")):
            # Backed sparse slicing does not support this package's scipy stack;
            # load one domain at a time, then retain only the common 5,000 genes.
            adata = anndata.read_h5ad(h5ad_path)
            if "label" not in adata.obs:
                raise KeyError(f"Raw Cancer artifact has no obs['label']: {h5ad_path}")
            labels = pd.to_numeric(adata.obs["label"], errors="coerce").to_numpy()
            keep = np.isfinite(labels)
            missing = sorted(set(selected_genes).difference(adata.var_names))
            if missing:
                raise ValueError(f"{h5ad_path}: {len(missing)} selected genes are missing")
            matrix = adata[:, selected_genes].X
            emb = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)
            if emb.ndim != 2 or emb.shape[0] != len(adata.obs):
                raise ValueError(f"{h5ad_path}: X shape {emb.shape} does not match metadata")
            domain = h5ad_path.stem
            output[f"{domain}/{domain}"] = (
                np.asarray(emb[keep], dtype=np.float32),
                labels[keep].astype(np.float32),
            )
        return output
    output = {}
    for obs_path in sorted(root.glob("*/*/model_outputs/adata_obs.csv")):
        emb_path = obs_path.with_name("cell_emb.npy")
        obs = pd.read_csv(obs_path, index_col=0)
        label_col = next(
            (column for column in ("Celltype (malignancy)", "cell_type") if column in obs),
            None,
        )
        if label_col is None or not emb_path.exists():
            raise KeyError(f"Invalid Cancer artifact: {obs_path}")
        labels = obs[label_col].astype("string").fillna("").str.strip()
        keep = labels != ""
        emb = np.load(emb_path, mmap_mode="r")
        if emb.ndim != 2 or emb.shape[0] != len(obs):
            raise ValueError(f"{emb_path}: shape {emb.shape} does not match metadata")
        dataset_dir = obs_path.parent.parent
        domain = dataset_dir.parent.name
        output[f"{domain}/{dataset_dir.name}"] = (
            np.asarray(emb[keep], dtype=np.float32),
            (labels[keep] == "Malignant cells").to_numpy(dtype=np.float32),
        )
    if not output:
        raise ValueError(f"No complete artifacts under {root}")
    return output


def split_train_validation(
    records: list[tuple[np.ndarray, np.ndarray]], *, seed: int, domain: str, validation_fraction: float
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[tuple[np.ndarray, np.ndarray]]]:
    """Create one fixed, class-stratified validation split per training dataset."""
    train_records = []
    validation_records = []
    for record_index, (x, y) in enumerate(records):
        train_indices = []
        validation_indices = []
        for label in (0.0, 1.0):
            indices = np.flatnonzero(y == label)
            rng = np.random.default_rng(stable_seed(domain, str(record_index), str(label), seed=seed))
            indices = indices[rng.permutation(len(indices))]
            n_validation = max(1, int(np.ceil(len(indices) * validation_fraction)))
            validation_indices.append(indices[:n_validation])
            train_indices.append(indices[n_validation:])
        train_idx = np.concatenate(train_indices)
        validation_idx = np.concatenate(validation_indices)
        train_records.append((x[train_idx], y[train_idx]))
        validation_records.append((x[validation_idx], y[validation_idx]))
    return train_records, validation_records


def select_fraction(
    records: list[tuple[np.ndarray, np.ndarray]], fraction: float, *, seed: int, domain: str
) -> tuple[np.ndarray, np.ndarray]:
    selected = []
    for x, y in records:
        parts = []
        for label in (0.0, 1.0):
            indices = np.flatnonzero(y == label)
            # The fraction is omitted from the seed so all fractions are nested.
            rng = np.random.default_rng(stable_seed(domain, str(label), seed=seed))
            indices = indices[rng.permutation(len(indices))]
            n = len(indices) if fraction == 1.0 else max(1, int(np.ceil(len(indices) * fraction)))
            parts.append(indices[:n])
        idx = np.concatenate(parts)
        selected.append((x[idx], y[idx]))
    return np.concatenate([x for x, _ in selected]), np.concatenate([y for _, y in selected])


def balance_domain(x: np.ndarray, y: np.ndarray, *, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    counts = [int((y == label).sum()) for label in (0.0, 1.0)]
    n = min(counts)
    indices = np.concatenate(
        [rng.permutation(np.flatnonzero(y == label))[:n] for label in (0.0, 1.0)]
    )
    return x[indices], y[indices]


def score_model(algorithm, x: np.ndarray, y: np.ndarray, device: torch.device) -> tuple[float, float]:
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=256)
    scores = []
    with torch.no_grad():
        for xb, _ in loader:
            scores.append(torch.sigmoid(algorithm.predict(xb.to(device).float())).view(-1).cpu().numpy())
    score = np.concatenate(scores)
    return float(roc_auc_score(y, score)), float(f1_score(y, score >= 0.5, average="macro"))


def train_one(
    train_records: list[tuple[np.ndarray, np.ndarray]],
    validation_records: list[tuple[np.ndarray, np.ndarray]],
    test: tuple[np.ndarray, np.ndarray],
    *,
    seed: int,
    device: torch.device,
    bench_root: Path,
) -> tuple[float, float]:
    sys.path.insert(0, str(bench_root / "SequencingCancerFinder"))
    from models import model  # type: ignore
    from utils import opt_utils  # type: ignore

    torch.manual_seed(seed)
    np.random.seed(seed)
    feature_dim = train_records[0][0].shape[1]
    args = SimpleNamespace(
        feature_dim=feature_dim,
        dropout=0.1,
        num_classes=1,
        gpu_id=0,
        anneal_iters=500,
        lam=1.0,
        lr=1e-3,
        lr_decay1=1.0,
        lr_decay2=1.0,
        momentum=0.9,
        weight_decay=1e-6,
        schuse=False,
        max_epoch=80,
        steps_per_epoch=1,
    )
    algorithm = model.VREx(args).to(device)
    optimizer = opt_utils.get_optimizer(algorithm, args)
    best_validation_auc = -np.inf
    best_state = None
    stale = 0
    train_loaders = [
        DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=256, shuffle=True, drop_last=True)
        for x, y in train_records
    ]
    for _epoch in range(args.max_epoch):
        algorithm.train()
        for batches in zip(*train_loaders):
            algorithm.update(list(batches), optimizer, None)
        validation_x = np.concatenate([x for x, _ in validation_records])
        validation_y = np.concatenate([y for _, y in validation_records])
        validation_auc, _ = score_model(algorithm, validation_x, validation_y, device)
        if validation_auc > best_validation_auc + 1e-8:
            best_validation_auc = validation_auc
            best_state = {key: value.detach().cpu().clone() for key, value in algorithm.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= 12:
                break
    if best_state is None:
        raise RuntimeError("validation never produced a checkpoint")
    algorithm.load_state_dict(best_state)
    return score_model(algorithm, test[0], test[1], device)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", action="append", required=True, help="name=embedding-root")
    parser.add_argument("--bench-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    variants = dict(item.split("=", 1) for item in args.variant)
    data = {name: load_root(Path(root)) for name, root in variants.items()}
    domains = sorted(
        set.intersection(
            *(set(key.split("/", 1)[0] for key in records) for records in data.values())
        )
    )
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    results = []
    for name, records in data.items():
        by_domain = {}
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
                validation = [
                    (np.concatenate([x for x, _ in validation_records]), np.concatenate([y for _, y in validation_records]))
                    for _train_records, validation_records in split_records
                ]
                auc, macro_f1 = train_one(
                    balanced,
                    validation,
                    (test_x, test_y),
                    seed=args.seed,
                    device=device,
                    bench_root=args.bench_root,
                )
                results.append({
                    "variant": name,
                    "held_out_domain": held_out,
                    "label_fraction": fraction,
                    "seed": args.seed,
                    "probe": "official_scFM-Bench_VREx_MLP",
                    "auroc": auc,
                    "macro_f1": macro_f1,
                })
                print(name, held_out, fraction, auc, macro_f1, flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs = pd.DataFrame(results)
    if runs.empty:
        raise RuntimeError("No valid few-shot rows were produced; inspect artifact roots and labels")
    runs.to_csv(args.output_dir / "cancer_fewshot_vrex_runs.csv", index=False)
    runs.groupby(["variant", "label_fraction"], as_index=False).agg(
        auroc_mean=("auroc", "mean"), auroc_std=("auroc", "std"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
    ).to_csv(args.output_dir / "cancer_fewshot_vrex_summary.csv", index=False)
    (args.output_dir / "run_manifest_vrex.json").write_text(json.dumps({
        "protocol": "Experiment 2 main few-shot protocol",
        "probe": "official scFM-Bench VREx MLP with validation-only early stopping",
        "variants": variants,
        "fractions": FRACTIONS,
        "seed": args.seed,
        "hyperparameters": {"lr": 1e-3, "dropout": 0.1, "weight_decay": 1e-6, "max_epoch": 80, "batch_size": 256, "validation_fraction": 0.2},
        "held_out_domains": domains,
    }, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
