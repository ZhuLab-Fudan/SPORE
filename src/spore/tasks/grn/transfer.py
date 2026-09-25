"""UGRN/GENELink GRN transfer utilities for frozen gene embeddings.

This module implements the Spore-owned ``Baseline-Emb`` path for the UGRN
benchmark protocol.  It reuses gene-vector CSV artifacts that were already
materialized for Gene-GO/Gene-Tissue evaluation, then trains one shared MLP
translator on a source network/dataset and evaluates transfer to held-out
GENELink datasets.
"""

from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from spore.tasks.gene_function import read_embedding_csv, write_markdown


DATASET_INFO = {
    "hESC": {"species": "human", "folder": "hESC"},
    "hHEP": {"species": "human", "folder": "hHEP"},
    "mDC": {"species": "mouse", "folder": "mDC"},
    "mESC": {"species": "mouse", "folder": "mESC"},
    "mHSC-E": {"species": "mouse", "folder": "mHSC-E"},
    "mHSC-GM": {"species": "mouse", "folder": "mHSC-GM"},
    "mHSC-L": {"species": "mouse", "folder": "mHSC-L"},
}

ALL_EXPERIMENTS = [
    ("STRING", "hESC"),
    ("STRING", "hHEP"),
    ("STRING", "mDC"),
    ("STRING", "mESC"),
    ("STRING", "mHSC-E"),
    ("STRING", "mHSC-GM"),
    ("STRING", "mHSC-L"),
    ("NonSpecific", "hESC"),
    ("NonSpecific", "hHEP"),
    ("NonSpecific", "mDC"),
    ("NonSpecific", "mESC"),
    ("NonSpecific", "mHSC-E"),
    ("NonSpecific", "mHSC-GM"),
    ("NonSpecific", "mHSC-L"),
    ("LOFGOF", "mESC"),
    ("Specific", "hESC"),
    ("Specific", "hHEP"),
    ("Specific", "mDC"),
    ("Specific", "mESC"),
    ("Specific", "mHSC-E"),
    ("Specific", "mHSC-GM"),
    ("Specific", "mHSC-L"),
]

GENELINK_SUBDIR = {
    "STRING": "STRING Dataset",
    "NonSpecific": "Non-Specific Dataset",
    "LOFGOF": "Lofgof Dataset",
    "Specific": "Specific Dataset",
}

DISPLAY_NET = {
    "STRING": "STR",
    "NonSpecific": "NSP",
    "LOFGOF": "L/G",
    "Specific": "SPC",
}

DISPLAY_DATA = {
    "mHSC-E": "mH-E",
    "mHSC-GM": "mH-G",
    "mHSC-L": "mH-L",
}


@dataclass(frozen=True)
class UGRNExperiment:
    network: str
    dataset: str

    @property
    def key(self) -> str:
        return f"{self.network}:{self.dataset}"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_experiments(benchmark: str, dataset: str) -> list[UGRNExperiment]:
    """Select GENELink experiments using UGRN's benchmark/dataset names."""
    benchmark_l = benchmark.strip().lower()
    dataset_l = dataset.strip().lower()
    selected = [
        UGRNExperiment(network, ds)
        for network, ds in ALL_EXPERIMENTS
        if benchmark_l == "all" or network.lower() == benchmark_l
        if dataset_l == "all" or ds.lower() == dataset_l
    ]
    if not selected:
        raise ValueError(f"No UGRN experiments for benchmark={benchmark} dataset={dataset}")
    return selected


def load_gene_id_map(path: Path) -> dict[str, str]:
    """Load a GeneID -> Symbol CSV and return uppercase symbol values."""
    df = pd.read_csv(path, dtype=str)
    required = {"GeneID", "Symbol"}
    if not required <= set(df.columns):
        raise ValueError(f"{path} must contain columns: {sorted(required)}")
    df = df.dropna(subset=["GeneID", "Symbol"])
    return dict(zip(df["GeneID"].astype(str), df["Symbol"].astype(str).str.upper()))


def read_symbol_embeddings(path: Path, gene_id_map: Path | None = None) -> dict[str, np.ndarray]:
    """Read a gene embedding CSV and normalize keys to uppercase symbols.

    FRoGS gene-vector CSVs use Entrez/GeneID keys in column 0. Passing
    ``gene_id_map`` converts those IDs to symbols so the vectors can be joined
    with UGRN TF/Target files.
    """
    raw = read_embedding_csv(path)
    id_to_symbol = load_gene_id_map(gene_id_map) if gene_id_map else {}
    embeddings: dict[str, np.ndarray] = {}
    for key, vec in raw.items():
        symbol = id_to_symbol.get(str(key), str(key)).upper()
        embeddings.setdefault(symbol, vec)
    return embeddings


def get_genelink_label_dir(root: Path, network: str, dataset: str, num_tfs: int) -> Path:
    """Return the local GENELink label directory for one UGRN experiment."""
    if network not in GENELINK_SUBDIR:
        raise ValueError(f"Unknown UGRN network: {network}")
    if dataset not in DATASET_INFO:
        raise ValueError(f"Unknown UGRN dataset: {dataset}")
    path = root / GENELINK_SUBDIR[network] / DATASET_INFO[dataset]["folder"] / f"TFs+{num_tfs}"
    if not path.is_dir():
        raise FileNotFoundError(f"GENELink label dir not found: {path}")
    return path


def _load_id_name_map(path: Path) -> dict[int, str]:
    df = pd.read_csv(path)
    id_column = "index" if "index" in df.columns else None
    if id_column is None:
        id_column = next((c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])), None)
    if id_column is None:
        raise ValueError(f"No numeric id column found in {path}")
    name_column = next(
        (c for c in ("Gene", "TF", "Target", "gene", "tf", "target") if c in df.columns),
        None,
    )
    if name_column is None:
        name_column = next((c for c in df.columns if c != id_column and not c.startswith("Unnamed")), None)
    if name_column is None:
        raise ValueError(f"No gene-name column found in {path}")
    return dict(zip(df[id_column].astype(int), df[name_column].astype(str).str.upper()))


def load_label_pairs(label_dir: Path) -> tuple[np.ndarray, np.ndarray, dict[int, str]]:
    """Load all positive labels from Label.csv and merge TF/target id maps."""
    labels = pd.read_csv(label_dir / "Label.csv")
    tf_col = "TF"
    target_col = "Target"
    if tf_col not in labels.columns or target_col not in labels.columns:
        raise ValueError(f"Expected TF/Target columns in {label_dir / 'Label.csv'}")
    pairs = labels[[tf_col, target_col]].to_numpy(dtype=np.int64)
    y = np.ones(len(pairs), dtype=np.float32)
    id_to_gene = {
        **_load_id_name_map(label_dir / "TF.csv"),
        **_load_id_name_map(label_dir / "Target.csv"),
    }
    return pairs, y, id_to_gene


def build_pairs_with_negatives(
    label_dir: Path,
    seed: int,
    pos_neg_ratio: float,
) -> tuple[np.ndarray, np.ndarray, dict[int, str]]:
    """Build positive and sampled negative TF-target pairs like UGRN loaders."""
    pos_pairs, pos_y, id_to_gene = load_label_pairs(label_dir)
    tf_df = pd.read_csv(label_dir / "TF.csv")
    target_df = pd.read_csv(label_dir / "Target.csv")
    tf_ids = tf_df["index"].astype(int).to_numpy()
    target_ids = target_df["index"].astype(int).to_numpy()

    pos_by_tf: dict[int, set[int]] = {}
    for tf_id, target_id in pos_pairs:
        pos_by_tf.setdefault(int(tf_id), set()).add(int(target_id))

    rng = np.random.default_rng(seed)
    neg_pairs: list[tuple[int, int]] = []
    for tf_id, positives in pos_by_tf.items():
        candidates = np.array(
            [target_id for target_id in target_ids if target_id not in positives and target_id != tf_id],
            dtype=np.int64,
        )
        n_neg = int(len(positives) * pos_neg_ratio)
        if n_neg <= 0 or len(candidates) == 0:
            continue
        if len(candidates) > n_neg:
            candidates = rng.choice(candidates, size=n_neg, replace=False)
        neg_pairs.extend((int(tf_id), int(target_id)) for target_id in candidates)

    if neg_pairs:
        neg_arr = np.asarray(neg_pairs, dtype=np.int64)
        pairs = np.concatenate([pos_pairs, neg_arr], axis=0)
        y = np.concatenate([pos_y, np.zeros(len(neg_arr), dtype=np.float32)], axis=0)
    else:
        pairs = pos_pairs
        y = pos_y

    order = rng.permutation(len(pairs))
    return pairs[order], y[order], id_to_gene


def pair_features(tf_vec: np.ndarray, target_vec: np.ndarray, mode: str) -> np.ndarray:
    """Construct a TF-target feature vector from two gene embeddings."""
    if mode == "sum":
        return tf_vec + target_vec
    if mode == "concat":
        return np.concatenate([tf_vec, target_vec])
    if mode == "concat_absdiff_product":
        return np.concatenate([tf_vec, target_vec, np.abs(tf_vec - target_vec), tf_vec * target_vec])
    raise ValueError(f"Unknown pair feature mode: {mode}")


def build_feature_table(
    label_dir: Path,
    embeddings: dict[str, np.ndarray],
    seed: int,
    pos_neg_ratio: float,
    pair_mode: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build a DataFrame of UGRN pair features for one experiment."""
    pairs, labels, id_to_gene = build_pairs_with_negatives(
        label_dir=label_dir,
        seed=seed,
        pos_neg_ratio=pos_neg_ratio,
    )

    rows: list[np.ndarray] = []
    kept_pairs: list[tuple[int, int]] = []
    kept_labels: list[float] = []
    missing_genes: set[str] = set()
    for (tf_id, target_id), label in zip(pairs, labels):
        tf_gene = id_to_gene.get(int(tf_id), "")
        target_gene = id_to_gene.get(int(target_id), "")
        tf_vec = embeddings.get(tf_gene)
        target_vec = embeddings.get(target_gene)
        if tf_vec is None or target_vec is None:
            if tf_vec is None and tf_gene:
                missing_genes.add(tf_gene)
            if target_vec is None and target_gene:
                missing_genes.add(target_gene)
            continue
        rows.append(pair_features(tf_vec, target_vec, pair_mode))
        kept_pairs.append((int(tf_id), int(target_id)))
        kept_labels.append(float(label))

    if not rows:
        raise ValueError(f"No valid TF-target pairs after embedding join in {label_dir}")

    x = np.stack(rows).astype(np.float32)
    pair_arr = np.asarray(kept_pairs, dtype=np.int64)
    df = pd.DataFrame(x, columns=[f"feat_{i}" for i in range(x.shape[1])])
    df["TF"] = pair_arr[:, 0]
    df["Target"] = pair_arr[:, 1]
    df["Label"] = np.asarray(kept_labels, dtype=np.int64)

    coverage = {
        "label_dir": str(label_dir),
        "input_pairs": int(len(pairs)),
        "kept_pairs": int(len(df)),
        "positive_pairs": int(df["Label"].sum()),
        "negative_pairs": int((df["Label"] == 0).sum()),
        "missing_genes": int(len(missing_genes)),
        "feature_dim": int(x.shape[1]),
    }
    return df, coverage


class UGRNMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_mlp(df: pd.DataFrame, device: torch.device, epochs: int, batch_size: int, seed: int) -> UGRNMLP:
    feature_cols = [c for c in df.columns if c.startswith("feat_")]
    model = UGRNMLP(len(feature_cols)).to(device)
    x = torch.tensor(df[feature_cols].to_numpy(dtype=np.float32), dtype=torch.float32, device=device)
    y = torch.tensor(df["Label"].to_numpy(dtype=np.float32), dtype=torch.float32, device=device).unsqueeze(1)
    loader = DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.BCELoss()
    seed_everything(seed)
    model.train()
    for _ in range(epochs):
        for batch_x, batch_y in loader:
            opt.zero_grad()
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            opt.step()
    return model


def predict(model: UGRNMLP, df: pd.DataFrame, device: torch.device, batch_size: int) -> np.ndarray:
    feature_cols = [c for c in df.columns if c.startswith("feat_")]
    x = torch.tensor(df[feature_cols].to_numpy(dtype=np.float32), dtype=torch.float32)
    loader = DataLoader(TensorDataset(x), batch_size=batch_size, shuffle=False)
    preds: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for (batch_x,) in loader:
            preds.append(model(batch_x.to(device)).cpu().numpy().reshape(-1))
    return np.concatenate(preds)


def safe_metrics(labels: pd.Series | np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    labels_arr = np.asarray(labels)
    if len(np.unique(labels_arr)) < 2:
        return 0.5, 0.0
    return float(roc_auc_score(labels_arr, pred)), float(average_precision_score(labels_arr, pred))


def _read_cached_feature(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _write_feature(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)


def is_eval_experiment(exp: UGRNExperiment, train_source: list[str], eval_scope: str) -> bool:
    """Return whether an experiment belongs to the reported evaluation set."""
    if exp.key in train_source:
        return False
    if eval_scope == "all_non_train":
        return True
    if eval_scope == "paper_non_hesc":
        return exp.dataset != "hESC"
    raise ValueError(f"Unknown UGRN eval_scope: {eval_scope}")


def run_baseline_emb(
    *,
    genelink_root: Path,
    gene_embedding_csv: Path,
    gene_id_map: Path | None,
    output_dir: Path,
    feature_dir: Path,
    model_name: str,
    benchmark: str = "all",
    dataset: str = "all",
    train_source: list[str] | None = None,
    num_tfs: int = 500,
    pair_mode: str = "sum",
    seed: int = 42,
    runs: int = 1,
    epochs: int = 50,
    batch_size: int = 128,
    pos_neg_ratio: float = 1.0,
    train_fraction: float = 1.0,
    eval_scope: str = "all_non_train",
    force_extract: bool = False,
    save_features: bool = True,
    device_name: str | None = None,
) -> dict[str, Any]:
    """Run UGRN Baseline-Emb from a gene embedding CSV."""
    if not 0 < train_fraction <= 1:
        raise ValueError(f"train_fraction must be in (0, 1], got {train_fraction}")
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_dir.mkdir(parents=True, exist_ok=True)
    train_source = train_source or ["STRING:hESC"]
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))

    embeddings = read_symbol_embeddings(gene_embedding_csv, gene_id_map)
    experiments = select_experiments(benchmark, dataset)
    cache: dict[UGRNExperiment, pd.DataFrame] = {}
    coverage_rows: list[dict[str, Any]] = []

    for exp in experiments:
        feature_path = feature_dir / f"{model_name}_{exp.network}_{exp.dataset}_{pair_mode}_features.csv"
        if feature_path.exists() and not force_extract:
            df = _read_cached_feature(feature_path)
            coverage = {
                "model": model_name,
                "network": exp.network,
                "dataset": exp.dataset,
                "feature_path": str(feature_path),
                "loaded_cache": True,
                "kept_pairs": int(len(df)),
                "positive_pairs": int(df["Label"].sum()),
                "negative_pairs": int((df["Label"] == 0).sum()),
                "feature_dim": int(len([c for c in df.columns if c.startswith("feat_")])),
            }
        else:
            label_dir = get_genelink_label_dir(genelink_root, exp.network, exp.dataset, num_tfs)
            df, coverage = build_feature_table(
                label_dir=label_dir,
                embeddings=embeddings,
                seed=seed,
                pos_neg_ratio=pos_neg_ratio,
                pair_mode=pair_mode,
            )
            coverage.update(
                {
                    "model": model_name,
                    "network": exp.network,
                    "dataset": exp.dataset,
                    "feature_path": str(feature_path),
                    "loaded_cache": False,
                }
            )
            if save_features:
                _write_feature(df, feature_path)
        cache[exp] = df
        coverage_rows.append(coverage)

    train_exps = [exp for exp in cache if exp.key in train_source]
    if not train_exps:
        raise ValueError(f"No training datasets matched train_source={train_source}")
    train_df = pd.concat([cache[exp] for exp in train_exps], ignore_index=True)
    if train_fraction < 1.0:
        sampled: list[pd.DataFrame] = []
        for label in (0, 1):
            label_df = train_df[train_df["Label"] == label]
            if label_df.empty:
                raise ValueError(f"training source has no label={label} rows")
            n_rows = max(1, int(np.ceil(len(label_df) * train_fraction)))
            rng = np.random.default_rng(seed + label)
            selected = rng.choice(len(label_df), size=min(n_rows, len(label_df)), replace=False)
            sampled.append(label_df.iloc[np.sort(selected)])
        train_df = pd.concat(sampled, ignore_index=True)

    rows: list[dict[str, Any]] = []
    for run_idx in range(runs):
        run_seed = seed + run_idx
        seed_everything(run_seed)
        model = train_mlp(train_df, device=device, epochs=epochs, batch_size=batch_size, seed=run_seed)
        for exp, df in cache.items():
            if exp in train_exps:
                auroc, aupr = 0.0, 0.0
            else:
                pred = predict(model, df, device=device, batch_size=batch_size)
                auroc, aupr = safe_metrics(df["Label"], pred)
            rows.append(
                {
                    "model": model_name,
                    "network": exp.network,
                    "dataset": exp.dataset,
                    "run": run_idx,
                    "seed": run_seed,
                    "train_source": ",".join(train_source),
                    "pair_mode": pair_mode,
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "feature_dim": len([c for c in df.columns if c.startswith("feat_")]),
                    "n_pairs": len(df),
                    "test_auroc": auroc,
                    "test_aupr": aupr,
                }
            )

    runs_df = pd.DataFrame(rows)
    summary = (
        runs_df.groupby(["model", "network", "dataset", "train_source", "pair_mode"], as_index=False)
        .agg(
            runs=("run", "count"),
            epochs=("epochs", "first"),
            feature_dim=("feature_dim", "first"),
            n_pairs=("n_pairs", "first"),
            mean_test_auroc=("test_auroc", "mean"),
            std_test_auroc=("test_auroc", "std"),
            mean_test_aupr=("test_aupr", "mean"),
            std_test_aupr=("test_aupr", "std"),
        )
        .sort_values(["network", "dataset", "model"])
    )
    summary["net"] = summary["network"].map(DISPLAY_NET).fillna(summary["network"])
    summary["data"] = summary["dataset"].map(DISPLAY_DATA).fillna(summary["dataset"])

    eval_keys = {
        exp.key
        for exp in cache
        if is_eval_experiment(exp, train_source=train_source, eval_scope=eval_scope)
    }
    test_mask = summary.apply(lambda row: f"{row['network']}:{row['dataset']}" in eval_keys, axis=1)
    test_avg = {
        "model": model_name,
        "network": "-",
        "dataset": "Test Avg",
        "train_source": ",".join(train_source),
        "pair_mode": pair_mode,
        "runs": runs,
        "epochs": epochs,
        "feature_dim": int(summary["feature_dim"].iloc[0]),
        "n_pairs": int(summary.loc[test_mask, "n_pairs"].sum()),
        "mean_test_auroc": float(summary.loc[test_mask, "mean_test_auroc"].mean()),
        "std_test_auroc": float(summary.loc[test_mask, "mean_test_auroc"].std()),
        "mean_test_aupr": float(summary.loc[test_mask, "mean_test_aupr"].mean()),
        "std_test_aupr": float(summary.loc[test_mask, "mean_test_aupr"].std()),
        "net": "-",
        "data": "Test Avg",
    }
    summary = pd.concat([summary, pd.DataFrame([test_avg])], ignore_index=True)

    runs_path = output_dir / f"ugrn_baseline_emb_{model_name}_runs.csv"
    summary_path = output_dir / f"ugrn_baseline_emb_{model_name}_summary.csv"
    coverage_path = output_dir / f"ugrn_baseline_emb_{model_name}_coverage.csv"
    markdown_path = output_dir / f"ugrn_baseline_emb_{model_name}_summary.md"
    manifest_path = output_dir / f"ugrn_baseline_emb_{model_name}_manifest.json"
    runs_df.to_csv(runs_path, index=False)
    summary.to_csv(summary_path, index=False)
    pd.DataFrame(coverage_rows).to_csv(coverage_path, index=False)
    write_markdown(summary, markdown_path)

    manifest = {
        "task": "ugrn_baseline_emb",
        "model": model_name,
        "genelink_root": str(genelink_root),
        "gene_embedding_csv": str(gene_embedding_csv),
        "gene_id_map": str(gene_id_map) if gene_id_map else None,
        "benchmark": benchmark,
        "dataset": dataset,
        "train_source": train_source,
        "num_tfs": num_tfs,
        "pair_mode": pair_mode,
        "seed": seed,
        "runs": runs,
        "epochs": epochs,
        "batch_size": batch_size,
        "pos_neg_ratio": pos_neg_ratio,
        "train_fraction": train_fraction,
        "eval_scope": eval_scope,
        "eval_experiments": sorted(eval_keys),
        "outputs": {
            "runs": str(runs_path),
            "summary": str(summary_path),
            "coverage": str(coverage_path),
            "markdown": str(markdown_path),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def write_compact_grn_matrix(summary_files: list[Path], output_csv: Path, output_md: Path) -> pd.DataFrame:
    """Collect UGRN Baseline-Emb Test Avg rows into one compact table."""
    rows = []
    for path in summary_files:
        df = pd.read_csv(path)
        test_avg = df[df["dataset"] == "Test Avg"]
        for _, row in test_avg.iterrows():
            rows.append(
                {
                    "method": row["model"],
                    "protocol": "UGRN Baseline-Emb",
                    "train_source": row["train_source"],
                    "pair_mode": row["pair_mode"],
                    "runs": int(row["runs"]),
                    "epochs": int(row["epochs"]),
                    "mean_test_auroc": float(row["mean_test_auroc"]),
                    "mean_test_aupr": float(row["mean_test_aupr"]),
                    "source": str(path),
                }
            )
    compact = pd.DataFrame(rows).sort_values("method")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    compact.to_csv(output_csv, index=False)
    write_markdown(compact, output_md)
    return compact


def write_detailed_grn_matrix(
    summary_files: list[Path],
    output_csv: Path,
    output_md: Path,
    eval_scope: str = "paper_non_hesc",
) -> pd.DataFrame:
    """Collect paper-style NET x DATA rows from UGRN Baseline-Emb summaries."""
    rows = []
    for path in summary_files:
        df = pd.read_csv(path)
        df = df[df["dataset"] != "Test Avg"].copy()
        for _, row in df.iterrows():
            exp = UGRNExperiment(str(row["network"]), str(row["dataset"]))
            train_source = str(row["train_source"]).split(",")
            if not is_eval_experiment(exp, train_source=train_source, eval_scope=eval_scope):
                continue
            rows.append(
                {
                    "method": row["model"],
                    "net": row.get("net", DISPLAY_NET.get(exp.network, exp.network)),
                    "data": row.get("data", DISPLAY_DATA.get(exp.dataset, exp.dataset)),
                    "network": exp.network,
                    "dataset": exp.dataset,
                    "train_source": row["train_source"],
                    "pair_mode": row["pair_mode"],
                    "runs": int(row["runs"]),
                    "epochs": int(row["epochs"]),
                    "mean_test_auroc": float(row["mean_test_auroc"]),
                    "mean_test_aupr": float(row["mean_test_aupr"]),
                    "source": str(path),
                }
            )
    detailed = pd.DataFrame(rows)
    if not detailed.empty:
        detailed = detailed.sort_values(["method", "network", "dataset"])
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    detailed.to_csv(output_csv, index=False)
    write_markdown(detailed, output_md)
    return detailed
