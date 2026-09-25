"""Composition helpers for scientific configs and machine profiles.

This module only resolves configuration. It must not define scientific
preprocessing, losses, metrics, or split behavior.
"""

from __future__ import annotations

import copy
import warnings
from pathlib import Path
from string import Template
from typing import Any, Mapping

import yaml


def resolve_config_path(path: Path, root: Path | None = None) -> Path:
    """Resolve active paths, with a read-only fallback for archived launches."""

    candidate = path if path.is_absolute() or root is None else root / path
    if candidate.is_file():
        return candidate
    parts = candidate.parts
    marker = ("src", "config", "launch")
    for index in range(len(parts) - len(marker) + 1):
        if tuple(parts[index : index + len(marker)]) != marker:
            continue
        archived = Path(*parts[: index + 2], "archive", "launch", *parts[index + 3 :])
        if archived.is_file():
            warnings.warn(
                f"legacy launch path {candidate} resolved to archived provenance {archived}",
                FutureWarning,
                stacklevel=2,
            )
            return archived
    return candidate


def load_mapping(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return value


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Return a recursive merge without mutating either input."""

    result = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def expand_templates(value: Any, variables: Mapping[str, Any]) -> Any:
    """Expand ``${NAME}`` recursively while preserving non-string values."""

    strings = {str(key): str(item) for key, item in variables.items()}
    if isinstance(value, str):
        resolved = value
        for _ in range(len(strings) + 2):
            expanded = Template(resolved).safe_substitute(strings)
            if expanded == resolved:
                return expanded
            resolved = expanded
        raise ValueError(f"template expansion did not converge: {value}")
    if isinstance(value, list):
        return [expand_templates(item, strings) for item in value]
    if isinstance(value, dict):
        return {key: expand_templates(item, strings) for key, item in value.items()}
    return value


def load_machine_profile(path: Path) -> dict[str, Any]:
    profile = load_mapping(path)
    env = profile.get("env", {}) or {}
    if not isinstance(env, dict):
        raise ValueError(f"{path}: env must be a mapping")
    profile["env"] = expand_templates(env, env)
    return expand_templates(profile, profile["env"])


def compose_scientific_config(
    base_path: Path,
    overrides: Mapping[str, Any],
    machine_profile: Mapping[str, Any],
    *,
    run_id: str,
    resume: str | None = None,
    resume_key: str = "init_checkpoint",
) -> dict[str, Any]:
    """Resolve a backbone config against one machine without changing semantics."""

    config = deep_merge(load_mapping(base_path), overrides)
    variables = {**machine_profile.get("env", {}), "RUN_ID": run_id}
    config = expand_templates(config, variables)
    if resume is not None:
        config[resume_key] = expand_templates(resume, variables)
    return config


def dump_yaml(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(dict(value), sort_keys=False), encoding="utf-8")
