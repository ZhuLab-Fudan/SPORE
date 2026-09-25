"""Shared helpers for writing benchmark embedding artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def resolve_cell_embedding_files(output_dir: Path) -> tuple[Path, Path]:
    """Resolve a cell artifact's current or legacy file layout.

    The canonical layout is under ``model_outputs``. Root-level files are
    retained as a compatibility path for older SporeBench artifacts.
    """
    candidates = (
        (output_dir / "model_outputs" / "cell_emb.npy", output_dir / "model_outputs" / "adata_obs.csv"),
        (output_dir / "embeddings.npy", output_dir / "metadata.csv"),
    )
    for embeddings, metadata in candidates:
        if embeddings.is_file() and metadata.is_file():
            return embeddings, metadata
    expected = ", ".join(f"{embeddings} + {metadata}" for embeddings, metadata in candidates)
    raise FileNotFoundError(f"cell embedding artifact is incomplete; expected one of: {expected}")


def validate_cell_embedding_files(embeddings_path: Path, metadata_path: Path) -> dict[str, Any]:
    """Validate shape and row alignment without loading embeddings fully."""
    embeddings = np.load(embeddings_path, mmap_mode="r")
    if embeddings.ndim != 2:
        raise ValueError(f"cell embeddings must be a 2D array: {embeddings_path}")
    metadata = pd.read_csv(metadata_path)
    if len(embeddings) != len(metadata):
        raise ValueError(
            f"cell artifact rows differ: embeddings={len(embeddings)}, metadata={len(metadata)}"
        )
    return {
        "embeddings": str(embeddings_path),
        "metadata": str(metadata_path),
        "n_cells": int(len(embeddings)),
        "embedding_dim": int(embeddings.shape[1]),
        "metadata_columns": list(metadata.columns),
    }


def write_cell_embedding_artifact(
    output_dir: Path,
    embeddings: np.ndarray,
    metadata: pd.DataFrame,
    report: dict[str, Any],
    *,
    write_root_copies: bool = True,
    config_name: str = "embedding_config.json",
) -> dict[str, Any]:
    """Write the standard Spore cell-embedding artifact layout.

    The canonical downstream layout is ``model_outputs/cell_emb.npy`` plus
    ``model_outputs/adata_obs.csv``.  Some older SporeBench probes also expect
    root-level ``embeddings.npy`` and ``metadata.csv``; keep those optional so
    callers can preserve historical behavior exactly.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    model_output = output_dir / "model_outputs"
    model_output.mkdir(parents=True, exist_ok=True)

    embeddings = np.asarray(embeddings, dtype=np.float32)
    np.save(model_output / "cell_emb.npy", embeddings)
    metadata.to_csv(model_output / "adata_obs.csv", index=False)

    report.update(
        {
            "n_cells": int(embeddings.shape[0]),
            "embedding_dim": int(embeddings.shape[1]) if embeddings.ndim == 2 else None,
            "embedding_file": str(model_output / "cell_emb.npy"),
            "metadata_csv": str(model_output / "adata_obs.csv"),
        }
    )
    if write_root_copies:
        np.save(output_dir / "embeddings.npy", embeddings)
        metadata.to_csv(output_dir / "metadata.csv", index=False)
        report.update(
            {
                "root_embedding_file": str(output_dir / "embeddings.npy"),
                "root_metadata_csv": str(output_dir / "metadata.csv"),
            }
        )

    (output_dir / config_name).write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report
