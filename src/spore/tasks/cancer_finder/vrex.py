"""In-process VREx Cancer-Finder readout with fixed and Optuna-search modes.

Replicates the scFM-Bench ``SequencingCancerFinder`` VREx classifier
(``Packages/scFM-Bench/SequencingCancerFinder``) without its per-trial disk
I/O: compact domain h5ads are loaded once, all tensors stay on GPU, and each
Optuna trial appends a single JSON record. Selection in ``search`` mode uses
an inner validation split of the training domains, never the held-out test
domain. See ``docs/tasks/cancer_finder_hparam_search.md``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from spore.posttraining.pilot_subsets import nested_stratified_order

MID_SIZE = 1024
LAM = 1.0
ANNEAL_ITERS = 500
MOMENTUM = 0.9
BALANCE_SEED = 42
INNER_SPLIT_SEED = 1234
EVAL_BATCH = 16384

UPSTREAM_FIXED = {
    "lr": 1e-3,
    "dropout": 0.1,
    "weight_decay": 1e-6,
    "batch_size": 128,
    "max_epoch": 200,
    "patience": 20,
}

HISTORICAL_FIXED = {
    "lr": 1e-3,
    "dropout": 0.1,
    "weight_decay": 1e-6,
    "batch_size": 256,
    "max_epoch": 80,
    "patience": 12,
}

SEARCH_DISTRIBUTIONS = {
    "lr": ("categorical", [1e-4, 5e-4, 1e-3, 5e-3]),
    "dropout": ("float", [0.1, 0.3, 0.05]),
    "weight_decay": ("categorical", [1e-6, 1e-5]),
    "batch_size": ("categorical", [64, 128, 256]),
}


@dataclass
class VRExConfig:
    lr: float = 1e-3
    dropout: float = 0.1
    weight_decay: float = 1e-6
    batch_size: int = 128
    max_epoch: int = 200
    patience: int = 20
    seed: int = 0


@dataclass
class DomainData:
    name: str
    x: np.ndarray
    y: np.ndarray


def load_domain_data(
    input_dir: Path, embedding_key: str | None, domains: list[str]
) -> dict[str, DomainData]:
    import anndata as ad

    data: dict[str, DomainData] = {}
    for domain in domains:
        path = input_dir / f"{domain}.h5ad"
        if not path.is_file():
            raise FileNotFoundError(f"missing domain input: {path}")
        adata = ad.read_h5ad(path)
        key = embedding_key
        if key is None:
            keys = list(adata.obsm.keys())
            if len(keys) != 1:
                raise ValueError(
                    f"{path} has obsm keys {keys}; pass --embedding-key"
                )
            key = keys[0]
        x = np.asarray(adata.obsm[key], dtype=np.float32)
        y = adata.obs["label"].to_numpy().astype(np.float32)
        if x.shape[0] != y.shape[0]:
            raise ValueError(f"{path}: embedding/label row mismatch")
        data[domain] = DomainData(name=domain, x=x, y=y)
    return data


def balance_indices(y: np.ndarray) -> np.ndarray:
    """Upstream SequencingCancerFinder majority downsampling (seed 42)."""
    rng = np.random.RandomState(BALANCE_SEED)
    num_neg, num_pos = int((y == 0).sum()), int((y == 1).sum())
    if num_neg > num_pos:
        drop = rng.choice(np.where(y == 0)[0], num_neg - num_pos, replace=False)
    elif num_pos > num_neg:
        drop = rng.choice(np.where(y == 1)[0], num_pos - num_neg, replace=False)
    else:
        drop = np.array([], dtype=int)
    return np.setdiff1d(np.arange(len(y)), drop)


def inner_val_indices(y: np.ndarray, frac: float) -> np.ndarray:
    """Fixed stratified inner-validation split of balanced training cells."""
    rng = np.random.RandomState(INNER_SPLIT_SEED)
    parts = []
    for cls in (0.0, 1.0):
        idx = np.where(y == cls)[0]
        idx = idx[rng.permutation(len(idx))]
        n_val = max(1, int(round(len(idx) * frac)))
        parts.append(idx[:n_val])
    return np.sort(np.concatenate(parts))


def _make_model(feature_dim: int, dropout: float):
    import torch
    from torch import nn

    featurizer = nn.Sequential(
        nn.Linear(feature_dim, MID_SIZE),
        nn.ELU(),
        nn.Dropout(dropout),
        nn.Linear(MID_SIZE, MID_SIZE),
        nn.ELU(),
        nn.Dropout(dropout),
    )
    classifier = nn.Linear(MID_SIZE, 1)
    return nn.Sequential(featurizer, classifier)


def _predict_scores(model, x, device) -> np.ndarray:
    import torch

    model.eval()
    scores = []
    with torch.no_grad():
        for start in range(0, x.shape[0], EVAL_BATCH):
            logits = model(x[start : start + EVAL_BATCH].to(device))
            scores.append(torch.sigmoid(logits).view(-1).cpu().numpy())
    model.train()
    return np.concatenate(scores, axis=0)


def _metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        roc_auc_score,
    )

    return {
        "acc": float(accuracy_score(y_true, y_score > 0.5)),
        "auroc": float(roc_auc_score(y_true, y_score)),
        "auprc": float(average_precision_score(y_true, y_score)),
    }


def train_domain_classifier(
    *,
    train_sets: list[tuple[np.ndarray, np.ndarray]],
    stop_set: tuple[np.ndarray, np.ndarray],
    report_set: tuple[np.ndarray, np.ndarray],
    config: VRExConfig,
    device: str,
) -> dict[str, Any]:
    """Train one held-out-domain VREx classifier.

    Early stopping tracks ``stop_set`` AUROC (inner validation in search mode,
    the held-out domain in upstream-parity fixed mode). At the best stopping
    epoch, ``report_set`` metrics and predictions are recorded.
    """
    import torch

    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    device_t = torch.device(device)
    if device_t.type == "cuda":
        generator = torch.Generator(device=device_t).manual_seed(config.seed)
    else:
        generator = torch.Generator().manual_seed(config.seed)
    train_gpu = [
        (
            torch.from_numpy(x).to(device_t),
            torch.from_numpy(y).to(device_t),
        )
        for x, y in train_sets
    ]
    stop_gpu = (
        torch.from_numpy(stop_set[0]).to(device_t),
        stop_set[1],
    )
    report_gpu = torch.from_numpy(report_set[0]).to(device_t)

    model = _make_model(train_sets[0][0].shape[1], config.dropout).to(device_t)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.lr,
        momentum=MOMENTUM,
        weight_decay=config.weight_decay,
        nesterov=True,
    )
    criterion = torch.nn.BCEWithLogitsLoss(reduction="mean")

    best = {"auroc": -1.0}
    best_state = None
    best_report: dict[str, Any] = {}
    early_stop = 0
    update_count = 0
    epochs_run = 0

    for epoch in range(config.max_epoch):
        epochs_run = epoch + 1
        per_domain_batches = []
        for x, _ in train_gpu:
            perm = torch.randperm(
                x.shape[0], generator=generator, device=device_t
            )
            batches = [
                perm[i : i + config.batch_size]
                for i in range(0, x.shape[0], config.batch_size)
            ]
            if batches and len(batches[-1]) < config.batch_size:
                batches = batches[:-1]
            per_domain_batches.append(batches)
        for step in zip(*per_domain_batches):
            penalty_weight = LAM if update_count >= ANNEAL_ITERS else 1.0
            all_x = torch.cat(
                [train_gpu[d][0][idx] for d, idx in enumerate(step)]
            )
            all_logits = model(all_x)
            offset = 0
            losses = []
            for d, idx in enumerate(step):
                n = len(idx)
                logits = all_logits[offset : offset + n]
                offset += n
                losses.append(
                    criterion(logits, train_gpu[d][1][idx].view(-1, 1))
                )
            losses_t = torch.stack(losses)
            mean = losses_t.mean()
            penalty = ((losses_t - mean) ** 2).mean()
            loss = mean + penalty_weight * penalty
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            update_count += 1

        stop_scores = _predict_scores(model, stop_gpu[0], device_t)
        stop_metrics = _metrics(stop_gpu[1], stop_scores)
        if stop_metrics["auroc"] > best["auroc"]:
            best = stop_metrics
            best_state = {
                k: v.detach().clone() for k, v in model.state_dict().items()
            }
            report_scores = _predict_scores(model, report_gpu, device_t)
            best_report = {
                "metrics": _metrics(report_set[1], report_scores),
                "y_true": report_set[1],
                "y_pred": report_scores,
                "best_epoch": epoch,
            }
            early_stop = 0
        else:
            early_stop += 1
        if early_stop > config.patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return {
        "stop_metrics": best,
        "report": best_report,
        "epochs_run": epochs_run,
        "updates": update_count,
    }


def evaluate_all_domains(
    *,
    data: dict[str, DomainData],
    domains: list[str],
    config: VRExConfig,
    device: str,
    inner_val_frac: float,
    early_stop: str,
    seed: int,
) -> dict[str, dict[str, Any]]:
    """Run the leave-one-domain-out protocol for one configuration."""
    results: dict[str, dict[str, Any]] = {}
    for held_out in domains:
        train_sets = []
        inner_val_sets = []
        for domain in domains:
            if domain == held_out:
                continue
            d = data[domain]
            keep = balance_indices(d.y)
            x, y = d.x[keep], d.y[keep]
            if early_stop == "inner_val":
                val_idx = inner_val_indices(y, inner_val_frac)
                mask = np.ones(len(y), dtype=bool)
                mask[val_idx] = False
                inner_val_sets.append((x[val_idx], y[val_idx]))
                x, y = x[mask], y[mask]
            train_sets.append((x, y))
        stop_set = (
            (
                np.concatenate([s[0] for s in inner_val_sets]),
                np.concatenate([s[1] for s in inner_val_sets]),
            )
            if early_stop == "inner_val"
            else (data[held_out].x, data[held_out].y)
        )
        outcome = train_domain_classifier(
            train_sets=train_sets,
            stop_set=stop_set,
            report_set=(data[held_out].x, data[held_out].y),
            config=VRExConfig(**{**asdict(config), "seed": seed}),
            device=device,
        )
        results[held_out] = outcome
    return results


def mean_metric(results: dict[str, dict[str, Any]], group: str, metric: str) -> float:
    vals = []
    for r in results.values():
        block = r["report"]["metrics"] if group == "report" else r["stop_metrics"]
        vals.append(block[metric])
    return float(np.mean(vals))


def write_predictions(output_dir: Path, results: dict[str, dict[str, Any]]) -> None:
    for domain, outcome in results.items():
        report = outcome.get("report") or {}
        if "y_true" not in report:
            continue
        domain_dir = output_dir / domain
        domain_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {"y_true": report["y_true"], "y_pred": report["y_pred"]}
        ).to_csv(domain_dir / "predictions.csv", index=False)


def run_fixed(
    *,
    data: dict[str, DomainData],
    domains: list[str],
    config: VRExConfig,
    device: str,
    output_dir: Path,
    early_stop: str = "test",
    inner_val_frac: float = 0.15,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "fixed_summary.json"
    if summary_path.exists():
        raise FileExistsError(
            f"{summary_path} already exists; choose a new --output-dir"
        )
    results = evaluate_all_domains(
        data=data,
        domains=domains,
        config=config,
        device=device,
        inner_val_frac=inner_val_frac,
        early_stop=early_stop,
        seed=config.seed,
    )
    summary = {
        "mode": "fixed",
        "config": asdict(config),
        "early_stop": early_stop,
        "domains": {
            domain: {
                "test": outcome["report"]["metrics"],
                "stop": outcome["stop_metrics"],
                "best_epoch": outcome["report"].get("best_epoch"),
                "epochs_run": outcome["epochs_run"],
            }
            for domain, outcome in results.items()
        },
        "mean_test_auroc": mean_metric(results, "report", "auroc"),
        "mean_test_auprc": mean_metric(results, "report", "auprc"),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_predictions(output_dir, results)
    return summary


def _suggest(trial, config: VRExConfig) -> VRExConfig:
    params = {
        "lr": trial.suggest_categorical("lr", SEARCH_DISTRIBUTIONS["lr"][1]),
        "dropout": trial.suggest_float(
            "dropout",
            SEARCH_DISTRIBUTIONS["dropout"][1][0],
            SEARCH_DISTRIBUTIONS["dropout"][1][1],
            step=SEARCH_DISTRIBUTIONS["dropout"][1][2],
        ),
        "weight_decay": trial.suggest_categorical(
            "weight_decay", SEARCH_DISTRIBUTIONS["weight_decay"][1]
        ),
        "batch_size": trial.suggest_categorical(
            "batch_size", SEARCH_DISTRIBUTIONS["batch_size"][1]
        ),
    }
    return VRExConfig(**{**asdict(config), **params})


def _optuna_distributions():
    import optuna

    return {
        "lr": optuna.distributions.CategoricalDistribution(
            SEARCH_DISTRIBUTIONS["lr"][1]
        ),
        "dropout": optuna.distributions.FloatDistribution(
            SEARCH_DISTRIBUTIONS["dropout"][1][0],
            SEARCH_DISTRIBUTIONS["dropout"][1][1],
            step=SEARCH_DISTRIBUTIONS["dropout"][1][2],
        ),
        "weight_decay": optuna.distributions.CategoricalDistribution(
            SEARCH_DISTRIBUTIONS["weight_decay"][1]
        ),
        "batch_size": optuna.distributions.CategoricalDistribution(
            SEARCH_DISTRIBUTIONS["batch_size"][1]
        ),
    }


def _load_ledger(out_dir: Path) -> dict[int, dict]:
    records: dict[int, dict] = {}
    for path in sorted(out_dir.glob("trial_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload.get("trial"), int):
            records[payload["trial"]] = payload
    return records


def _write_trials_csv(out_dir: Path, records: dict[int, dict]) -> None:
    rows = []
    for record in records.values():
        row = {k: v for k, v in record.items() if k != "domains"}
        for domain, block in record.get("domains", {}).items():
            row[f"{domain}_val_auroc"] = block["val"]["auroc"]
            row[f"{domain}_test_auroc"] = block["test"]["auroc"]
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_dir / "trials.csv", index=False)


def generate_shared_config_list(
    n_configs: int = 20, seed: int = 42, output: Path | None = None
) -> list[dict]:
    """Deterministic fixed hyperparameter list for the Base-vs-PT shared-trial
    comparison (Experiment 2 accessibility).  Both methods evaluate exactly
    this ordered list, so any prefix k gives a matched budget comparison."""
    rng = np.random.default_rng(seed)
    lr_choices, dropout_range, wd_choices, batch_choices = (
        SEARCH_DISTRIBUTIONS["lr"][1],
        SEARCH_DISTRIBUTIONS["dropout"][1],
        SEARCH_DISTRIBUTIONS["weight_decay"][1],
        SEARCH_DISTRIBUTIONS["batch_size"][1],
    )
    configs: list[dict] = []
    for _ in range(n_configs):
        configs.append(
            {
                "lr": float(lr_choices[int(rng.integers(len(lr_choices)))]),
                "dropout": float(
                    rng.uniform(dropout_range[0], dropout_range[1])
                    // dropout_range[2]
                    * dropout_range[2]
                ),
                "weight_decay": float(wd_choices[int(rng.integers(len(wd_choices)))]),
                "batch_size": int(batch_choices[int(rng.integers(len(batch_choices)))]),
            }
        )
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(configs, indent=2) + "\n", encoding="utf-8")
    return configs


def select_best_shared(records: dict[int, dict], selection: str) -> dict:
    """Best-by-selection over a fixed ordered record ledger (shared H)."""
    key = "mean_test_auroc" if selection == "test" else "mean_val_auroc"
    return max(records.values(), key=lambda record: float(record[key]))


def run_shared_list(
    *,
    data: dict[str, "DomainData"],
    domains: list[str],
    base_config: "VRExConfig",
    device: str,
    output_dir: Path,
    configs: list[dict],
    inner_val_frac: float = 0.15,
    selection: str = "inner_val",
) -> dict[str, Any]:
    """Evaluate a fixed, ordered configuration list (shared H).

    Base and PT representations must be evaluated over the same list in the
    same order; per-prefix maxima then form the matched search-budget curve
    for the accessibility analysis.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    best_path = output_dir / "best.json"
    if best_path.exists():
        raise FileExistsError(
            f"{best_path} already exists; choose a new --output-dir"
        )
    records: dict[int, dict] = {}
    for index, params in enumerate(configs):
        config = VRExConfig(**{**asdict(base_config), **params})
        early_stop = "test" if selection == "test" else "inner_val"
        results = evaluate_all_domains(
            data=data,
            domains=domains,
            config=config,
            device=device,
            inner_val_frac=inner_val_frac,
            early_stop=early_stop,
            seed=base_config.seed,
        )
        record = {
            "trial": index,
            "shared_order": index,
            "lr": config.lr,
            "dropout": config.dropout,
            "weight_decay": config.weight_decay,
            "batch_size": config.batch_size,
            "max_epoch": config.max_epoch,
            "patience": config.patience,
            "seed": config.seed,
            "inner_val_frac": inner_val_frac,
            "selection": selection,
            "early_stop": early_stop,
            "domains": {
                domain: {
                    "val": outcome["stop_metrics"],
                    "test": outcome["report"]["metrics"],
                    "best_epoch": outcome["report"].get("best_epoch"),
                    "epochs_run": outcome["epochs_run"],
                }
                for domain, outcome in results.items()
            },
        }
        record["mean_val_auroc"] = float(
            np.mean([b["val"]["auroc"] for b in record["domains"].values()])
        )
        record["mean_test_auroc"] = float(
            np.mean([b["test"]["auroc"] for b in record["domains"].values()])
        )
        records[index] = record
        (output_dir / f"trial_{index:04d}.json").write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )
    _write_trials_csv(output_dir, records)
    best = select_best_shared(records, selection)
    best_payload = {
        "schema": "spore.cancerfinder-shared-list.v1",
        "selection": selection,
        "n_configs": len(configs),
        "best_order": best["shared_order"],
        "best_config": {
            key: best[key] for key in ("lr", "dropout", "weight_decay", "batch_size")
        },
        "best_mean_val_auroc": best["mean_val_auroc"],
        "best_mean_test_auroc": best["mean_test_auroc"],
    }
    best_path.write_text(json.dumps(best_payload, indent=2) + "\n", encoding="utf-8")
    summary = {
        "mode": "shared_list",
        "n_configs": len(configs),
        "selection": selection,
        "best_order": best["shared_order"],
        "best_mean_val_auroc": best["mean_val_auroc"],
        "best_mean_test_auroc": best["mean_test_auroc"],
    }
    (output_dir / "fixed_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


LABEL_FRACTIONS = (0.01, 0.05, 0.10, 0.25, 1.0)


def nested_label_fraction_indices(
    pool_indices: np.ndarray,
    labels: np.ndarray,
    fraction: float,
    *,
    seed: int,
) -> np.ndarray:
    """Stratified *nested* prefix of the balanced training pool.

    Reuses the canonical ``nested_stratified_order`` primitive (seeded per-label
    shuffle, then label round-robin), so ``fraction=0.01`` is a strict subset of
    every larger fraction for the same pool and seed.  The fraction is
    deliberately absent from the seed; nestedness is what makes the label
    fractions comparable at all.
    """
    if fraction >= 1.0:
        return np.sort(np.asarray(pool_indices, dtype=np.int64))
    order = nested_stratified_order(
        np.asarray(pool_indices, dtype=np.int64),
        [str(int(v)) for v in labels[pool_indices]],
        seed,
    )
    n = max(1, int(round(len(order) * fraction)))
    return np.sort(np.asarray(order[:n], dtype=np.int64))


def balanced_pool_indices(
    y: np.ndarray, inner_val_frac: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Canonical (keep, y_balanced, pool_index, inner_val_index) for one domain.

    Balanced before splitting, so the inner-validation split is computed on the
    full balanced pool and is identical at every label budget.
    """
    keep = balance_indices(y)
    y_balanced = y[keep]
    val_idx = inner_val_indices(y_balanced, inner_val_frac)
    pool_mask = np.ones(len(y_balanced), dtype=bool)
    pool_mask[val_idx] = False
    return keep, y_balanced, np.flatnonzero(pool_mask), val_idx


def held_in_pools(
    *,
    data: dict[str, DomainData],
    domains: list[str],
    held_out: str,
    inner_val_frac: float,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Balanced train pool + fixed inner-validation split for one LODO fold.

    Only domains other than ``held_out`` are returned, so a subset manifest can
    never be drawn from the reporting domain.
    """
    pools: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for domain in domains:
        if domain == held_out:
            continue
        d = data[domain]
        keep, y_balanced, pool_idx, val_idx = balanced_pool_indices(
            d.y, inner_val_frac
        )
        pools[domain] = (d.x[keep], y_balanced, pool_idx, val_idx)
    return pools


def load_domain_labels(input_dir: Path, domains: list[str]) -> dict[str, np.ndarray]:
    """Read only ``obs['label']``; enough to freeze a subset manifest cheaply."""
    import h5py

    labels: dict[str, np.ndarray] = {}
    for domain in domains:
        path = Path(input_dir) / f"{domain}.h5ad"
        if not path.is_file():
            raise FileNotFoundError(f"missing domain input: {path}")
        with h5py.File(path, "r") as handle:
            node = handle["obs"]["label"]
            if isinstance(node, h5py.Group):
                raw = node["categories"][:]
                categories = np.array(
                    [c.decode() if isinstance(c, bytes) else c for c in raw]
                )
                labels[domain] = np.asarray(categories[node["codes"][:]], dtype=np.float32)
            else:
                labels[domain] = np.asarray(node[:], dtype=np.float32)
    return labels


def _index_sha256(values: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(values, dtype=np.int64).tobytes()).hexdigest()


def build_label_fraction_manifest(
    *,
    labels_by_domain: dict[str, np.ndarray],
    domains: list[str],
    fractions: tuple[float, ...] = LABEL_FRACTIONS,
    inner_val_frac: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Deterministic nested label-fraction manifest for every LODO fold.

    Frozen *before* any representation is evaluated: the same index lists are
    applied to every representation, so the comparison is paired by construction.
    """
    manifest: dict[str, Any] = {
        "schema": "spore.cancerfinder-label-fraction-manifest.v1",
        "fractions": list(fractions),
        "seed": seed,
        "inner_val_frac": inner_val_frac,
        "balance_seed": BALANCE_SEED,
        "inner_split_seed": INNER_SPLIT_SEED,
        "nesting": "seeded per-label shuffle + label round-robin prefix",
        "held_out_usage": "held-out domain contributes no labels to any subset",
        "folds": {},
    }
    for held_out in domains:
        pools: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for domain in domains:
            if domain == held_out:
                continue
            _, y_balanced, pool_idx, val_idx = balanced_pool_indices(
                labels_by_domain[domain], inner_val_frac
            )
            pools[domain] = (y_balanced, pool_idx, val_idx)
        fold: dict[str, Any] = {"domains": {}, "fractions": {}}
        for domain, (y_balanced, pool_idx, val_idx) in pools.items():
            fold["domains"][domain] = {
                "n_balanced": int(len(y_balanced)),
                "n_train_pool": int(len(pool_idx)),
                "n_inner_val": int(len(val_idx)),
                "inner_val_index_sha256": _index_sha256(val_idx),
            }
        for fraction in fractions:
            per_domain: dict[str, Any] = {}
            for domain, (y_balanced, pool_idx, _) in pools.items():
                selected = nested_label_fraction_indices(
                    pool_idx, y_balanced, fraction, seed=seed
                )
                per_domain[domain] = {
                    "n_selected": int(len(selected)),
                    "n_class_0": int((y_balanced[selected] == 0).sum()),
                    "n_class_1": int((y_balanced[selected] == 1).sum()),
                    "index_sha256": _index_sha256(selected),
                }
            fold["fractions"][f"{fraction:g}"] = per_domain
        _assert_nested(held_out, pools, fractions, seed)
        manifest["folds"][held_out] = fold
    return manifest


def _assert_nested(held_out, pools, fractions, seed) -> None:
    """Nestedness is the property that makes label budgets comparable."""
    previous: dict[str, np.ndarray] = {}
    for fraction in sorted(fractions):
        for domain, (y_balanced, pool_idx, _) in pools.items():
            selected = nested_label_fraction_indices(
                pool_idx, y_balanced, fraction, seed=seed
            )
            if domain in previous and not np.all(np.isin(previous[domain], selected)):
                raise AssertionError(
                    f"{held_out}/{domain}: fraction {fraction} is not nested "
                    f"inside the previous fraction"
                )
            previous[domain] = selected


def verify_label_fraction_manifest(
    manifest: dict[str, Any],
    *,
    labels_by_domain: dict[str, np.ndarray],
    domains: list[str],
    fractions: tuple[float, ...],
    inner_val_frac: float,
    seed: int,
) -> None:
    """Fail closed if the re-derived subsets differ from the frozen manifest.

    The manifest is what makes the label budgets *paired* across
    representations, so it is only meaningful if every run reproduces it
    exactly. A drift in the seed, the balancing constants, or the nesting rule
    must stop the run rather than silently train a different subset.
    """
    if manifest.get("schema") != "spore.cancerfinder-label-fraction-manifest.v1":
        raise ValueError(f"unexpected manifest schema: {manifest.get('schema')!r}")
    for key, expected in (
        ("seed", seed),
        ("inner_val_frac", inner_val_frac),
        ("balance_seed", BALANCE_SEED),
        ("inner_split_seed", INNER_SPLIT_SEED),
    ):
        if manifest.get(key) != expected:
            raise ValueError(
                f"manifest {key}={manifest.get(key)!r} does not match the "
                f"running code's {expected!r}; the frozen subsets cannot be "
                "reproduced"
            )
    # Every requested fraction must be covered by the frozen manifest. A
    # strict subset is allowed (each budget is defined independently), but a
    # fraction the manifest never froze cannot be verified, so it must not run.
    frozen = {float(f) for f in manifest["fractions"]}
    missing = [float(f) for f in fractions if float(f) not in frozen]
    if missing:
        raise ValueError(
            f"requested fractions {missing} were never frozen in the manifest "
            f"(which holds {sorted(frozen)})"
        )

    for held_out in domains:
        fold = manifest["folds"].get(held_out)
        if fold is None:
            raise ValueError(f"manifest has no fold for held-out domain {held_out}")
        expected_domains = sorted(fold["domains"])
        actual_domains = sorted(d for d in domains if d != held_out)
        if expected_domains != actual_domains:
            raise ValueError(
                f"{held_out}: manifest was built on {expected_domains}, but "
                f"this run trains on {actual_domains}"
            )
        for domain in actual_domains:
            _, y_balanced, pool_idx, val_idx = balanced_pool_indices(
                labels_by_domain[domain], inner_val_frac
            )
            recorded = fold["domains"][domain]
            checks = (
                ("n_balanced", int(len(y_balanced))),
                ("n_train_pool", int(len(pool_idx))),
                ("n_inner_val", int(len(val_idx))),
                ("inner_val_index_sha256", _index_sha256(val_idx)),
            )
            for name, actual in checks:
                if recorded[name] != actual:
                    raise ValueError(
                        f"{held_out}/{domain}: manifest {name}={recorded[name]!r} "
                        f"but re-derived {actual!r}"
                    )
            for fraction in fractions:
                selected = nested_label_fraction_indices(
                    pool_idx, y_balanced, fraction, seed=seed
                )
                recorded = fold["fractions"][f"{fraction:g}"][domain]
                checks = (
                    ("n_selected", int(len(selected))),
                    ("n_class_0", int((y_balanced[selected] == 0).sum())),
                    ("n_class_1", int((y_balanced[selected] == 1).sum())),
                    ("index_sha256", _index_sha256(selected)),
                )
                for name, actual in checks:
                    if recorded[name] != actual:
                        raise ValueError(
                            f"{held_out}/{domain}/f={fraction:g}: manifest "
                            f"{name}={recorded[name]!r} but re-derived {actual!r}"
                        )


def run_label_efficiency(
    *,
    data: dict[str, DomainData],
    domains: list[str],
    contract: VRExConfig,
    device: str,
    output_dir: Path,
    fractions: tuple[float, ...] = LABEL_FRACTIONS,
    inner_val_frac: float = 0.15,
    seed: int = 42,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Held-out-domain AUROC as a function of downstream training-label budget.

    One configuration (``contract``) is used for every fraction and every
    representation - the decoder is never re-tuned per budget, and selection
    stays on the inner validation split.

    ``seed`` is the *training* seed. The *subset* seed is read from the frozen
    manifest instead of the caller, because the manifest is the authority on
    which cells each label budget contains: deriving subsets from any other
    seed would silently train a different subset and break the pairing that
    makes the budgets comparable across representations.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "label_efficiency_summary.json"
    if summary_path.exists():
        raise FileExistsError(
            f"{summary_path} already exists; choose a new --output-dir"
        )
    if manifest_path is None:
        raise ValueError(
            "run_label_efficiency requires --label-fraction-manifest: the "
            "nested subsets must be frozen before the first representation runs"
        )
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"label-fraction manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    subset_seed = int(manifest["seed"])
    verify_label_fraction_manifest(
        manifest,
        labels_by_domain={domain: data[domain].y for domain in domains},
        domains=domains,
        fractions=fractions,
        inner_val_frac=inner_val_frac,
        seed=subset_seed,
    )

    records: list[dict[str, Any]] = []
    for held_out in domains:
        pools = held_in_pools(
            data=data, domains=domains, held_out=held_out, inner_val_frac=inner_val_frac
        )
        stop_set = (
            np.concatenate([pools[d][0][pools[d][3]] for d in pools]),
            np.concatenate([pools[d][1][pools[d][3]] for d in pools]),
        )
        for fraction in fractions:
            train_sets = []
            for domain, (x_balanced, y_balanced, pool_idx, _) in pools.items():
                selected = nested_label_fraction_indices(
                    pool_idx, y_balanced, fraction, seed=subset_seed
                )
                train_sets.append((x_balanced[selected], y_balanced[selected]))
            outcome = train_domain_classifier(
                train_sets=train_sets,
                stop_set=stop_set,
                report_set=(data[held_out].x, data[held_out].y),
                config=contract,
                device=device,
            )
            report = outcome["report"]["metrics"]
            records.append(
                {
                    "held_out_domain": held_out,
                    "label_fraction": float(fraction),
                    "n_train_cells": int(sum(len(s[0]) for s in train_sets)),
                    "n_inner_val_cells": int(len(stop_set[0])),
                    "val_auroc": float(outcome["stop_metrics"]["auroc"]),
                    "test_auroc": float(report["auroc"]),
                    "test_auprc": float(report["auprc"]),
                    "test_acc": float(report["acc"]),
                    "best_epoch": int(outcome["report"].get("best_epoch", -1)),
                    "epochs_run": int(outcome["epochs_run"]),
                }
            )

    frame = pd.DataFrame(records)
    frame.to_csv(output_dir / "label_efficiency_trials.csv", index=False)
    summary = {
        "schema": "spore.cancerfinder-label-efficiency.v1",
        "selection": "inner_val",
        "contract": asdict(contract),
        "fractions": list(fractions),
        "inner_val_frac": inner_val_frac,
        "seed": seed,
        "subset_seed": subset_seed,
        "manifest": str(manifest_path),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "mean_test_auroc": {
            f"{fraction:g}": float(
                frame.loc[frame["label_fraction"] == fraction, "test_auroc"].mean()
            )
            for fraction in fractions
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    frame.to_csv(output_dir / "label_efficiency_curve.csv", index=False)
    return summary


def run_search(
    *,
    data: dict[str, DomainData],
    domains: list[str],
    base_config: VRExConfig,
    device: str,
    output_dir: Path,
    n_trials: int,
    study_seed: int,
    inner_val_frac: float = 0.15,
    resume: bool = False,
    storage: str | None = None,
    study_name: str | None = None,
    worker: bool = False,
    selection: str = "inner_val",
) -> dict[str, Any]:
    """Optuna search. With ``storage`` the study is shared across parallel
    workers (trial numbers come from the storage, so no ledger collisions);
    workers skip ``best.json``/``trials.csv`` and a later ``finalize_search``
    call produces them. Every trial also writes a small predictions npz so the
    selected trial's predictions are available regardless of which worker ran
    it."""
    import optuna

    output_dir.mkdir(parents=True, exist_ok=True)
    best_path = output_dir / "best.json"
    if best_path.exists() and not resume:
        raise FileExistsError(
            f"{best_path} already exists; choose a new --output-dir or --resume"
        )
    records = _load_ledger(output_dir)

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=study_seed),
        storage=storage,
        study_name=study_name if storage else None,
        load_if_exists=bool(storage),
    )
    if records and not storage:
        distributions = _optuna_distributions()
        for number, record in sorted(records.items()):
            if number != len(study.trials):
                raise ValueError(
                    f"non-contiguous Cancer-Finder trial ledger at trial {number}"
                )
            study.add_trial(
                optuna.trial.create_trial(
                    params={k: record[k] for k in distributions},
                    distributions=distributions,
                    value=float(record["mean_val_auroc"]),
                )
            )

    best_predictions: dict[str, dict[str, Any]] = {}

    def objective(trial) -> float:
        config = _suggest(trial, base_config)
        # selection=test reproduces upstream train_opt.py: early stopping and
        # the objective both track the held-out (test) domains.
        early_stop = "test" if selection == "test" else "inner_val"
        results = evaluate_all_domains(
            data=data,
            domains=domains,
            config=config,
            device=device,
            inner_val_frac=inner_val_frac,
            early_stop=early_stop,
            seed=base_config.seed,
        )
        record = {
            "trial": trial.number,
            "lr": config.lr,
            "dropout": config.dropout,
            "weight_decay": config.weight_decay,
            "batch_size": config.batch_size,
            "max_epoch": config.max_epoch,
            "patience": config.patience,
            "seed": config.seed,
            "inner_val_frac": inner_val_frac,
            "selection": selection,
            "early_stop": early_stop,
            "domains": {
                domain: {
                    "val": outcome["stop_metrics"],
                    "test": outcome["report"]["metrics"],
                    "best_epoch": outcome["report"].get("best_epoch"),
                    "epochs_run": outcome["epochs_run"],
                }
                for domain, outcome in results.items()
            },
        }
        record["mean_val_auroc"] = float(
            np.mean([b["val"]["auroc"] for b in record["domains"].values()])
        )
        record["mean_test_auroc"] = float(
            np.mean([b["test"]["auroc"] for b in record["domains"].values()])
        )
        records[trial.number] = record
        (output_dir / f"trial_{trial.number:04d}.json").write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )
        np.savez_compressed(
            output_dir / f"trial_{trial.number:04d}_predictions.npz",
            **{
                f"{domain}_{k}": v
                for domain, outcome in results.items()
                for k, v in {
                    "y_true": outcome["report"]["y_true"],
                    "y_pred": outcome["report"]["y_pred"],
                }.items()
            },
        )
        if not worker:
            _write_trials_csv(output_dir, records)
            completed = [t.value for t in study.trials if t.value is not None]
            if not completed or record["mean_val_auroc"] >= max(completed):
                best_predictions.clear()
                best_predictions.update(results)
        return record["mean_val_auroc"]

    remaining = max(0, n_trials - len(study.trials)) if not storage else n_trials
    study.optimize(objective, n_trials=remaining)

    if worker:
        return {"mode": "search", "worker": True, "trials_this_worker": remaining}

    return finalize_search(
        output_dir=output_dir,
        base_config=base_config,
        study=study,
    )


def finalize_search(
    *,
    output_dir: Path,
    base_config: VRExConfig,
    storage: str | None = None,
    study_name: str | None = None,
    study=None,
) -> dict[str, Any]:
    """Write best.json, trials.csv, and best predictions from the ledger.

    Safe to call after all parallel workers finish; with ``storage`` the
    authoritative trial set is the shared study, matched to ledger records by
    trial number.
    """
    import optuna

    if study is None:
        study = optuna.load_study(
            study_name=study_name, storage=storage
        )
    records = _load_ledger(output_dir)
    _write_trials_csv(output_dir, records)
    best_number = study.best_trial.number
    if best_number not in records:
        raise ValueError(f"best trial {best_number} missing from ledger")
    n_complete = sum(
        1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE
    )
    summary = {
        "mode": "search",
        "selection": records[best_number].get("selection", "inner_val"),
        "n_trials": n_complete,
        "best_trial": best_number,
        "best_mean_val_auroc": float(study.best_value),
        "best_params": study.best_params,
        "best_mean_test_auroc": records[best_number]["mean_test_auroc"],
        "base_config": asdict(base_config),
    }
    # Diagnostic: which trial would upstream-style test selection have picked
    # from the same candidate set? This is reported for comparison only and is
    # never the selection criterion of an inner-val search.
    test_ranked = [
        (n, r) for n, r in records.items() if r.get("mean_test_auroc") is not None
    ]
    if test_ranked:
        test_best_number, test_best = max(
            test_ranked, key=lambda item: item[1]["mean_test_auroc"]
        )
        summary["best_by_test_diagnostic"] = {
            "trial": test_best_number,
            "mean_test_auroc": test_best["mean_test_auroc"],
            "mean_val_auroc": test_best["mean_val_auroc"],
            "params": {
                k: test_best[k]
                for k in ("lr", "dropout", "weight_decay", "batch_size")
            },
        }
    best_path = output_dir / "best.json"
    best_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    npz_path = output_dir / f"trial_{best_number:04d}_predictions.npz"
    npz = np.load(npz_path)
    out = output_dir / "best_predictions"
    domains = sorted({k.rsplit("_y_", 1)[0] for k in npz.files})
    for domain in domains:
        domain_dir = out / domain
        domain_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "y_true": npz[f"{domain}_y_true"],
                "y_pred": npz[f"{domain}_y_pred"],
            }
        ).to_csv(domain_dir / "predictions.csv", index=False)
    return summary
