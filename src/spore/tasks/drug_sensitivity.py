"""Shared drug-sensitivity artifact contract for the SCAD upstream readout.

Model-native scripts remain responsible for extracting Source/Target cell
embeddings. This module owns the stable four-drug vocabulary and the common
artifact-completeness check used by queue planners and collectors.
"""

from __future__ import annotations

from pathlib import Path


SCAD_DRUGS = ("Etoposide", "NVP-TAE684", "PLX4720_451Lu", "Sorafenib")
SCAD_SIDES = ("Source", "Target")


def required_embedding_paths(embedding_root: Path) -> dict[tuple[str, str], Path]:
    """Return the canonical native SCAD embedding artifact for each drug/side."""

    return {
        (drug, side): embedding_root / drug / side / "model_outputs" / "cell_emb.npy"
        for drug in SCAD_DRUGS
        for side in SCAD_SIDES
    }


def missing_embedding_paths(embedding_root: Path) -> list[Path]:
    """List missing native SCAD artifacts without interpreting their contents."""

    return [path for path in required_embedding_paths(embedding_root).values() if not path.is_file()]


def validate_embedding_root(embedding_root: Path) -> None:
    """Raise a concise error unless all four-drug Source/Target artifacts exist."""

    missing = missing_embedding_paths(embedding_root)
    if missing:
        rendered = "\n".join(f"- {path}" for path in missing)
        raise FileNotFoundError(
            f"Incomplete SCAD embedding root {embedding_root}; missing:\n{rendered}"
        )
