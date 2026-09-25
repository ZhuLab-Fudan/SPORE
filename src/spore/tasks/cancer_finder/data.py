"""Shared Cancer-Finder utilities.

Extracted from ``scripts/benchmark/prepare_tisch_cancerfinder_inputs.py``.
Builds compact h5ad files for scFM-Bench's SequencingCancerFinder from Spore
TISCH embedding artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def make_label(values: pd.Series, malignant_value: str) -> pd.Series:
    """Binarize malignancy labels (1 = malignant, 0 = other)."""
    normalized = values.astype(str).str.strip()
    return (normalized == malignant_value).astype("int8")


def load_dataset_artifact(
    dataset_dir: Path,
    embedding_key: str,
    label_col: str,
    malignant_value: str,
):
    """Load one TISCH dataset's embedding + obs, returning a compact AnnData."""
    import anndata as ad
    from scipy import sparse

    obs_path = dataset_dir / "model_outputs" / "adata_obs.csv"
    emb_path = dataset_dir / "model_outputs" / "cell_emb.npy"
    if not obs_path.exists() or not emb_path.exists():
        raise FileNotFoundError(
            f"Missing obs or embedding artifact under {dataset_dir}"
        )

    obs = pd.read_csv(obs_path, index_col=0)
    emb = np.load(emb_path)
    if emb.shape[0] != obs.shape[0]:
        raise ValueError(
            f"Row mismatch for {dataset_dir}: "
            f"obs={obs.shape[0]} emb={emb.shape[0]}"
        )
    if label_col not in obs:
        raise KeyError(f"{label_col!r} not found in {obs_path}")

    obs = pd.DataFrame(
        {
            "label": make_label(obs[label_col], malignant_value),
            "source_dataset": dataset_dir.name,
            "tisch_domain": dataset_dir.parent.name,
            "malignancy_label": obs[label_col].astype(str),
        },
        index=obs.index.astype(str),
    )

    x = sparse.csr_matrix((obs.shape[0], 1), dtype=np.float32)
    var = pd.DataFrame(index=["dummy_gene"])
    out = ad.AnnData(X=x, obs=obs, var=var)
    out.obsm[embedding_key] = emb.astype(np.float32, copy=False)
    return out


def prepare_cancerfinder_inputs(
    *,
    embedding_root: Path,
    output_dir: Path,
    embedding_key: str,
    label_col: str = "Celltype (malignancy)",
    malignant_value: str = "Malignant cells",
) -> dict[str, Any]:
    """Build one compact h5ad per TISCH tissue domain.

    Returns a report dict mapping domain names to per-domain stats.
    """
    import anndata as ad

    output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "embedding_root": str(embedding_root),
        "output_dir": str(output_dir),
        "embedding_key": embedding_key,
        "domains": {},
    }

    for domain_dir in sorted(
        p for p in embedding_root.iterdir() if p.is_dir()
    ):
        datasets = [
            p
            for p in sorted(domain_dir.iterdir())
            if (p / "model_outputs" / "cell_emb.npy").exists()
        ]
        if not datasets:
            continue
        adatas = [
            load_dataset_artifact(
                p, embedding_key, label_col, malignant_value
            )
            for p in datasets
        ]
        combined = ad.concat(
            adatas, join="outer", merge="first", index_unique=None
        )
        out_path = output_dir / f"{domain_dir.name}.h5ad"
        combined.write_h5ad(out_path, compression="gzip")
        report["domains"][domain_dir.name] = {
            "path": str(out_path),
            "n_cells": int(combined.n_obs),
            "embedding_dim": int(
                combined.obsm[embedding_key].shape[1]
            ),
            "label_counts": (
                combined.obs["label"]
                .value_counts()
                .sort_index()
                .astype(int)
                .to_dict()
            ),
            "datasets": [p.name for p in datasets],
        }

    report_path = output_dir / "prepare_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
