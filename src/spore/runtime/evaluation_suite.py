"""Versioned evaluation-suite declarations for public checkpoint evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from spore.runtime.config import load_mapping
from spore.runtime.evaluation_protocols import load_task_protocol_set
from spore.runtime.task_catalog import E1_TASKS


SCHEMA = "spore.evaluation-suite.v1"


def load_evaluation_suite(path: Path) -> dict[str, Any]:
    """Load a declarative suite without resolving any machine-specific state."""

    value = load_mapping(path)
    if value.get("schema") != SCHEMA:
        raise ValueError(f"{path}: schema must be {SCHEMA}")
    if not value.get("id"):
        raise ValueError(f"{path}: missing suite id")
    protocol_ref = value.get("task_protocols_config")
    if not isinstance(protocol_ref, str) or not protocol_ref:
        raise ValueError(f"{path}: task_protocols_config must be a relative config path")
    protocols = load_task_protocol_set((path.parent / protocol_ref).resolve())
    if protocols.get("suite_id") != value["id"]:
        raise ValueError(f"{path}: task protocol suite_id must match suite id")
    task_order = value.get("task_order")
    if not isinstance(task_order, list) or tuple(task_order) != E1_TASKS:
        raise ValueError(f"{path}: task_order must be the canonical E1 task order")
    metadata = value.get("task_metadata", {})
    if not isinstance(metadata, Mapping):
        raise ValueError(f"{path}: task_metadata must be a mapping when supplied")
    for task, record in metadata.items():
        if task not in E1_TASKS or not isinstance(record, Mapping) or not record.get("display_name"):
            raise ValueError(
                f"{path}: task_metadata entries require a canonical task ID and display_name"
            )
    profiles = value.get("profiles")
    if not isinstance(profiles, Mapping) or not profiles:
        raise ValueError(f"{path}: profiles must be a non-empty mapping")
    for name, profile in profiles.items():
        if not isinstance(profile, Mapping):
            raise ValueError(f"{path}: profiles.{name} must be a mapping")
        tasks = profile.get("tasks")
        if not isinstance(tasks, list) or not tasks:
            raise ValueError(f"{path}: profiles.{name}.tasks must be a non-empty list")
        unknown = set(tasks) - set(E1_TASKS)
        if unknown or len(set(tasks)) != len(tasks):
            raise ValueError(f"{path}: profiles.{name}.tasks must be unique E1 tasks")
    return value


def suite_tasks(suite: Mapping[str, Any], profile: str) -> tuple[str, ...]:
    profiles = suite["profiles"]
    selected = profiles.get(profile)
    if not isinstance(selected, Mapping):
        raise ValueError(
            f"unknown suite profile {profile!r}; choose from {', '.join(sorted(profiles))}"
        )
    return tuple(str(task) for task in selected["tasks"])
