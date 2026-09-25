"""Strict machine-independent post-training recipes and runtime composition."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
import re
from pathlib import Path

from spore.runtime.config import deep_merge, expand_templates, load_mapping

SCIENTIFIC_SCHEMA = "spore.posttraining-recipe.v2"


def load_recipe(path: Path, chain: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Resolve scientific inheritance only; machine/run settings stay separate."""
    path = path.resolve()
    if path in chain:
        raise ValueError(f"cyclic scientific recipe inheritance: {path}")
    spec = load_mapping(path)
    parent = spec.pop("extends", None)
    if parent is not None:
        if not isinstance(parent, str):
            raise ValueError("extends must name a scientific YAML file")
        spec = deep_merge(load_recipe(path.parent / parent, (*chain, path)), spec)
    validate_recipe(spec)
    return spec


EXECUTION_KEYS = frozenset({
    "machine", "machine_profile", "ssh_host", "gpu", "device", "python",
    "env", "workdir", "run_id", "tmux_session", "output_dir", "output_root",
    "log", "time_log", "resource_log", "resource_interval_seconds", "command",
    "stage_files", "init_checkpoint",
})


def _leaves(value: Any, prefix: str = ""):
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield from _leaves(item, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _leaves(item, f"{prefix}[{index}]")
    else:
        yield prefix, value


def validate_recipe(spec: Mapping[str, Any]) -> None:
    if spec.get("schema") != SCIENTIFIC_SCHEMA:
        raise ValueError(f"schema must be {SCIENTIFIC_SCHEMA}")
    unknown = set(spec) - {"schema", "recipe_id", "method", "parameters", "initialization", "assets"}
    if unknown:
        raise ValueError(f"unsupported recipe fields: {sorted(unknown)}")
    if not isinstance(spec.get("recipe_id"), str) or not spec["recipe_id"].strip():
        raise ValueError("recipe_id must be a nonempty string")
    if spec.get("method") not in {"geneformer", "uce", "transcriptformer", "sccello", "teddy"}:
        raise ValueError("unsupported post-training method")
    assets = spec.get("assets", {})
    if not isinstance(assets, dict) or any(not isinstance(k, str) or not isinstance(v, str) or not v for k, v in assets.items()):
        raise ValueError("assets must map binding names to nonempty artifact identities")
    params = spec.get("parameters")
    if not isinstance(params, dict) or not params:
        raise ValueError("parameters must be a nonempty mapping")
    for path, value in _leaves(params):
        if any(part in EXECUTION_KEYS for part in re.split(r"[.\[\]]", path)):
            raise ValueError(f"parameters.{path} belongs in execution settings")
        if isinstance(value, str) and value.startswith(("/", "~/")):
            raise ValueError(f"parameters.{path} must use a machine-profile asset binding")
        if isinstance(value, str) and "RUN_ID" in value:
            raise ValueError(f"parameters.{path} must not depend on run identity")
        if isinstance(value, str):
            bindings = re.findall(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", value)
            if any(binding not in assets for binding in bindings):
                raise ValueError(f"parameters.{path} contains a binding without a declared asset identity")
    init = spec.get("initialization", {})
    if not isinstance(init, dict) or set(init) - {"require_explicit_checkpoint"}:
        raise ValueError("initialization supports only require_explicit_checkpoint")
    if "require_explicit_checkpoint" in init and not isinstance(init["require_explicit_checkpoint"], bool):
        raise ValueError("require_explicit_checkpoint must be boolean")


def resolve_recipe(
    spec: Mapping[str, Any], profile: Mapping[str, Any], *,
    run_output_dir: str, resume: str | None,
) -> dict[str, Any]:
    validate_recipe(spec)
    if spec.get("initialization", {}).get("require_explicit_checkpoint") and not resume:
        raise ValueError("this recipe requires --resume with a reviewed Stage-1 checkpoint")
    for binding, identity in spec.get("assets", {}).items():
        if profile.get("asset_ids", {}).get(binding) != identity:
            raise ValueError(f"machine profile must bind asset identity {binding}={identity}")
    bindings = {**profile.get("env", {}), **profile.get("asset_paths", {})}
    config = expand_templates(dict(spec["parameters"]), bindings)
    config["output_dir"] = run_output_dir
    if resume:
        config["init_checkpoint"] = expand_templates(resume, bindings)
    for path, value in _leaves(config):
        if isinstance(value, str) and re.search(r"\$(?:\{|[A-Za-z_])", value):
            raise ValueError(f"unresolved machine-profile binding at {path}: {value}")
    return config
