"""Versioned task-protocol references for checkpoint evaluation suites."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from spore.runtime.config import load_mapping
from spore.runtime.task_catalog import E1_TASKS


SCHEMA = "spore.task-protocol-set.v1"


def _repo_root_from_protocol(path: Path) -> Path:
    """Find the repository root for a protocol stored under ``src/config``."""

    resolved = path.resolve()
    for parent in resolved.parents:
        if (parent / "src" / "config").is_dir() and (parent / "scripts").is_dir():
            return parent
    raise ValueError(f"{path}: unable to locate repository root")


def load_task_protocol_set(path: Path) -> dict[str, Any]:
    """Load task-contract references without resolving machine/runtime state."""

    value = load_mapping(path)
    if value.get("schema") != SCHEMA:
        raise ValueError(f"{path}: schema must be {SCHEMA}")
    if not isinstance(value.get("id"), str) or not value["id"]:
        raise ValueError(f"{path}: missing id")
    tasks = value.get("tasks")
    if not isinstance(tasks, Mapping) or set(tasks) != set(E1_TASKS):
        raise ValueError(f"{path}: tasks must declare every canonical E1 task exactly once")
    root = _repo_root_from_protocol(path)
    for task, contract in tasks.items():
        if not isinstance(contract, Mapping):
            raise ValueError(f"{path}: tasks.{task} must be a mapping")
        for key in ("collector",):
            reference = contract.get(key)
            if not isinstance(reference, str) or not reference or Path(reference).is_absolute():
                raise ValueError(f"{path}: tasks.{task}.{key} must be a repository-relative path")
            if not (root / reference).is_file():
                raise ValueError(f"{path}: tasks.{task}.{key} does not exist: {reference}")
        artifacts = contract.get("required_artifacts")
        if not isinstance(artifacts, list) or not artifacts or not all(isinstance(item, str) and item for item in artifacts):
            raise ValueError(f"{path}: tasks.{task}.required_artifacts must be a non-empty string list")
    return value
