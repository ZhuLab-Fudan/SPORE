"""Deterministic, nested subset helpers for development-only post-training."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np


def nested_stratified_order(indices: np.ndarray, labels: list[str], seed: int) -> list[int]:
    """Return a seeded, label-round-robin ordering of global row indices."""
    if len(indices) != len(labels):
        raise ValueError("indices and labels must have the same length")
    queues: dict[str, list[int]] = defaultdict(list)
    for index, label in zip(indices.tolist(), labels, strict=True):
        queues[str(label)].append(int(index))
    rng = random.Random(seed)
    for values in queues.values():
        rng.shuffle(values)
    ordered_labels = sorted(queues, key=lambda label: (len(queues[label]), label))
    result: list[int] = []
    while ordered_labels:
        remaining: list[str] = []
        for label in ordered_labels:
            if queues[label]:
                result.append(queues[label].pop())
            if queues[label]:
                remaining.append(label)
        ordered_labels = remaining
    return result


def load_subset_indices(
    manifest_path: str | Path,
    key: str,
    *,
    source_n_obs: int,
) -> np.ndarray:
    """Load and validate one index list from a development subset manifest."""
    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if int(manifest["source_n_obs"]) != int(source_n_obs):
        raise ValueError(
            f"Subset manifest n_obs={manifest['source_n_obs']} does not match input n_obs={source_n_obs}"
        )
    subset = manifest.get("subsets", {}).get(key)
    if not isinstance(subset, dict) or "indices" not in subset:
        raise KeyError(f"Subset key {key!r} is absent from {path}")
    indices_path = Path(str(subset["indices"]))
    if not indices_path.is_absolute():
        indices_path = path.parent / indices_path
    values = np.asarray(json.loads(indices_path.read_text(encoding="utf-8")), dtype=np.int64)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError(f"Subset {key!r} must contain a non-empty one-dimensional index list")
    if values.min() < 0 or values.max() >= source_n_obs:
        raise ValueError(f"Subset {key!r} contains indices outside the source dataset")
    return values
