"""Path helpers shared by thin benchmark CLIs."""

from __future__ import annotations

from pathlib import Path


def find_repo_root(start: Path | None = None) -> Path:
    """Find the Spore repository root from a script or nested path."""
    current = (start or Path.cwd()).resolve()
    candidates = [current, *current.parents] if current.is_dir() else [current.parent, *current.parents]
    for parent in candidates:
        if (parent / "pyproject.toml").exists() and (parent / "src" / "spore").exists():
            return parent
    raise RuntimeError(f"Could not locate Spore repo root from {current}")
