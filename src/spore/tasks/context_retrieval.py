"""Context retrieval: bank validation and frozen-embedding projector utilities."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_context_bank(embedding_dir: str | Path) -> tuple[np.ndarray, list[dict[str, Any]]]:
    root = Path(embedding_dir)
    matrix = np.load(root / "context_embeddings.npy", mmap_mode="r")
    index = json.loads((root / "context_embedding_index.json").read_text())
    if matrix.ndim != 2 or matrix.shape[0] != len(index):
        raise ValueError("context matrix and index have inconsistent shapes")
    if len({str(row["context_id"]) for row in index}) != len(index):
        raise ValueError("context index contains duplicate context_id values")
    return matrix, index


def validate_context_alignment(
    embedding_dir: str | Path,
    cell_map_path: str | Path,
    metadata_path: str | Path | None = None,
) -> dict[str, Any]:
    matrix, index = load_context_bank(embedding_dir)
    cell_map = pd.read_csv(cell_map_path, dtype={"soma_joinid": str})
    required = {"soma_joinid", "joint_context_id"}
    missing = sorted(required.difference(cell_map.columns))
    if missing:
        raise ValueError(f"cell context map is missing columns: {missing}")
    if cell_map["soma_joinid"].duplicated().any():
        raise ValueError("cell context map contains duplicate soma_joinid values")
    index_ids = {str(row["context_id"]) for row in index}
    unknown = sorted(set(cell_map["joint_context_id"].astype(str)) - index_ids)
    if unknown:
        raise ValueError(f"cell map references {len(unknown)} unknown context ids")
    norms = np.linalg.norm(np.asarray(matrix[:], dtype=np.float32), axis=1)
    if not np.all(np.isfinite(norms)) or np.any(norms < 0.99) or np.any(norms > 1.01):
        raise ValueError("context embeddings are not finite unit-normalized vectors")
    result: dict[str, Any] = {
        "embedding_dir": str(Path(embedding_dir).resolve()),
        "cell_map": str(Path(cell_map_path).resolve()),
        "n_contexts": len(index),
        "embedding_shape": list(matrix.shape),
        "n_cells": len(cell_map),
        "n_unique_cell_contexts": int(cell_map["joint_context_id"].nunique()),
        "context_embedding_sha256": sha256_file(Path(embedding_dir) / "context_embeddings.npy"),
        "cell_map_sha256": sha256_file(cell_map_path),
        "status": "valid",
    }
    if metadata_path is not None:
        metadata = pd.read_csv(metadata_path, dtype={"soma_joinid": str})
        if "soma_joinid" not in metadata.columns:
            raise ValueError("metadata is missing soma_joinid")
        metadata_ids = set(metadata["soma_joinid"])
        map_ids = set(cell_map["soma_joinid"])
        result["metadata_n_cells"] = len(metadata)
        result["metadata_map_intersection"] = len(metadata_ids & map_ids)
        result["metadata_map_missing"] = len(metadata_ids - map_ids)
        if metadata_ids != map_ids:
            raise ValueError("metadata and cell context map do not cover the same cells")
    return result


class FrozenContextDataset(Dataset[tuple[torch.Tensor, torch.Tensor, str]]):
    """Rows from a frozen cell embedding matrix and deduplicated targets."""

    def __init__(self, embeddings, metadata, cell_map, target_matrix, target_rows, split):
        split_rows = metadata.index[metadata["split"].astype(str) == split].to_numpy()
        if len(split_rows) == 0:
            raise ValueError(f"no rows found for split {split!r}")
        map_by_cell = cell_map.set_index("soma_joinid")["joint_context_id"].astype(str)
        context_ids = [map_by_cell.get(str(metadata.iloc[row]["soma_joinid"])) for row in split_rows]
        if any(value is None for value in context_ids):
            raise ValueError(f"{split} metadata contains cells absent from context map")
        self.embeddings, self.rows, self.targets = embeddings, split_rows, target_matrix
        self.target_rows, self.context_ids = target_rows, [str(value) for value in context_ids]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = int(self.rows[index])
        context_id = self.context_ids[index]
        return (torch.from_numpy(np.asarray(self.embeddings[row], dtype=np.float32)),
                torch.from_numpy(np.asarray(self.targets[self.target_rows[context_id]], dtype=np.float32)),
                context_id)


class ContextProjector(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, output_dim))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.normalize(self.network(inputs), dim=-1)
