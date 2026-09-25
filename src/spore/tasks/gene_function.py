"""Shared utilities for the scFM-Bench FRoGS gene-level tasks.

This module centralises the data loading, label handling, and lightweight
random-forest evaluation that was originally duplicated between
``scripts/benchmark/run_frogs_gene_tasks.py`` and ad hoc notebooks.  It is
intentionally small: heavy model code (e.g. the upstream FRoGS MLP demo) stays
in its own environment-specific script and is invoked via launch YAMLs.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score


def read_embedding_csv(path: Path) -> dict[str, np.ndarray]:
    """Read a FRoGS-style gene embedding CSV into a gene-id -> vector map."""
    embeddings: dict[str, np.ndarray] = {}
    with path.open(newline="") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if len(row) < 2:
                continue
            embeddings[str(row[0])] = np.asarray(row[1:], dtype=np.float32)
    return embeddings


def load_go_labels(path: Path) -> dict[str, set[str]]:
    """Load FRoGS GO/pathway labels from Fig.1b.csv, dropping the 'Other' class."""
    df = pd.read_csv(path).dropna(subset=["GeneID", "Pathway"])
    labels: dict[str, set[str]] = defaultdict(set)
    for _, row in df.iterrows():
        label = str(row["Pathway"])
        if label == "Other":
            continue
        gene_id = str(int(row["GeneID"])) if isinstance(row["GeneID"], float) else str(row["GeneID"])
        labels[label].add(gene_id)
    return dict(labels)


def load_tissue_labels(path: Path) -> dict[str, set[str]]:
    """Load FRoGS tissue-specific gene lists and remove genes shared by any two tissues."""
    labels: dict[str, set[str]] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        tissue, *genes = line.strip().split(",")
        labels[tissue] = set(genes)

    common: set[str] = set()
    tissues = list(labels)
    for i, left in enumerate(tissues):
        for right in tissues[i + 1 :]:
            common.update(labels[left].intersection(labels[right]))
    return {tissue: genes - common for tissue, genes in labels.items()}


def build_xy(
    label_to_genes: dict[str, set[str]], embeddings: dict[str, np.ndarray]
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Build (X, y, coverage) arrays from label map and gene embeddings."""
    x_rows: list[np.ndarray] = []
    y_rows: list[str] = []
    coverage: dict[str, int] = {}

    for label in sorted(label_to_genes):
        genes = sorted(label_to_genes[label])
        matched = [gene for gene in genes if gene in embeddings]
        coverage[label] = len(matched)
        for gene in matched:
            x_rows.append(embeddings[gene])
            y_rows.append(label)

    if not x_rows:
        raise ValueError("No genes overlapped between task labels and embedding file")
    return np.stack(x_rows), np.asarray(y_rows), coverage


def random_split(n: int, seed: int, train_frac: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    """Return a deterministic train/test index split."""
    rng = np.random.default_rng(seed)
    indices = np.arange(n)
    rng.shuffle(indices)
    split = int(train_frac * n)
    return indices[:split], indices[split:]


def run_rf(x: np.ndarray, y: np.ndarray, seed: int, n_jobs: int = -1) -> tuple[float, float]:
    """Train a small random forest and return (accuracy, macro_f1)."""
    train_idx, test_idx = random_split(len(x), seed)
    clf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=seed, n_jobs=n_jobs)
    clf.fit(x[train_idx], y[train_idx])
    pred = clf.predict(x[test_idx])
    return (
        float(accuracy_score(y[test_idx], pred)),
        float(f1_score(y[test_idx], pred, average="macro", zero_division=0)),
    )


def model_name_from_file(path: Path) -> str:
    """Infer a short model name from a FRoGS embedding filename."""
    stem = path.stem
    if stem.startswith("gene_vec_"):
        stem = stem[len("gene_vec_") :]
    parts = stem.rsplit("_", 1)
    if len(parts) == 2 and parts[1].isdigit():
        stem = parts[0]
    return stem


def write_markdown(df: pd.DataFrame, path: Path) -> None:
    """Write a DataFrame as a Git-friendly Markdown table."""
    columns = list(df.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in df.iterrows():
        values = []
        for column in columns:
            value = row[column]
            if isinstance(value, float):
                values.append(f"{value:.6g}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    path.write_text("\n".join(lines) + "\n")


def run_frogs_rf(
    frogs_root: Path,
    gene_emb_dir: Path,
    output_dir: Path,
    seeds: list[int],
    n_jobs: int = -1,
    include_models: set[str] | None = None,
) -> dict[str, Any]:
    """Run the FRoGS GO and tissue RF tasks and write the standard outputs.

    Returns a manifest dict describing the generated files.  This is the
    canonical entry point used by ``scripts/benchmark/run_frogs_gene_tasks.py``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks = {
        "go": load_go_labels(frogs_root / "data" / "Fig.1b.csv"),
        "tissue": load_tissue_labels(frogs_root / "data" / "tissue_specific.txt"),
    }

    rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    embedding_files = []
    for emb_file in sorted(gene_emb_dir.glob("gene_vec_*.csv")):
        model = model_name_from_file(emb_file)
        if include_models is not None and model not in include_models:
            continue
        embedding_files.append(emb_file)
        embeddings = read_embedding_csv(emb_file)
        for task, label_to_genes in tasks.items():
            x, y, coverage = build_xy(label_to_genes, embeddings)
            for label, matched in coverage.items():
                coverage_rows.append(
                    {
                        "task": task,
                        "model": model,
                        "label": label,
                        "matched_genes": matched,
                        "total_genes_after_task_filter": len(label_to_genes[label]),
                    }
                )
            for seed in seeds:
                acc, macro_f1 = run_rf(x, y, seed, n_jobs=n_jobs)
                rows.append(
                    {
                        "task": task,
                        "model": model,
                        "classifier": "random_forest_depth5",
                        "seed": seed,
                        "n_genes": len(x),
                        "n_classes": len(set(y)),
                        "embedding_dim": x.shape[1],
                        "accuracy": acc,
                        "macro_f1": macro_f1,
                    }
                )

    metrics = pd.DataFrame(rows)
    summary = (
        metrics.groupby(["task", "model", "classifier"], as_index=False)
        .agg(
            n_runs=("seed", "count"),
            n_genes=("n_genes", "first"),
            n_classes=("n_classes", "first"),
            embedding_dim=("embedding_dim", "first"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
        )
        .sort_values(["task", "model"])
    )

    metrics.to_csv(output_dir / "scfm_bench_frogs_gene_tasks_runs.csv", index=False)
    summary.to_csv(output_dir / "scfm_bench_frogs_gene_tasks_summary.csv", index=False)
    pd.DataFrame(coverage_rows).to_csv(output_dir / "scfm_bench_frogs_gene_tasks_coverage.csv", index=False)
    write_markdown(summary, output_dir / "scfm_bench_frogs_gene_tasks_summary.md")

    manifest = {
        "tasks": sorted(tasks),
        "embedding_files": [str(path) for path in embedding_files],
        "seeds": seeds,
        "classifier": "RandomForestClassifier(n_estimators=100, max_depth=5)",
        "outputs": {
            "runs": str(output_dir / "scfm_bench_frogs_gene_tasks_runs.csv"),
            "summary": str(output_dir / "scfm_bench_frogs_gene_tasks_summary.csv"),
            "coverage": str(output_dir / "scfm_bench_frogs_gene_tasks_coverage.csv"),
        },
    }
    (output_dir / "scfm_bench_frogs_gene_tasks_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
