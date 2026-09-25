"""Helpers for Spore cache shard metadata."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def resolve_shard_metadata(
    manifest: pd.DataFrame,
    split: str,
    shard: dict[str, Any],
    rows: np.ndarray,
    n_take: int,
) -> pd.DataFrame:
    """Resolve shard row indices from old split-local or newer global caches."""

    scope = str(shard.get("manifest_row_scope", "")).lower()
    if scope == "global":
        return manifest.iloc[rows[:n_take]].copy()

    split_manifest = manifest[manifest["split"].astype(str) == str(split)].reset_index(drop=True)
    if scope == "split_local":
        return split_manifest.iloc[rows[:n_take]].copy()

    if len(rows) and int(rows.max()) < len(split_manifest):
        return split_manifest.iloc[rows[:n_take]].copy()

    return manifest.iloc[rows[:n_take]].copy()
