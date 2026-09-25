from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


def make_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): make_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [make_jsonable(item) for item in value]
    return value


def slug(value: object, fallback: str = "run") -> str:
    text = str(value) if value is not None else fallback
    text = re.sub(r"[^A-Za-z0-9_.-]+", "-", text).strip("-")
    return text or fallback


def stem_from_config(config: dict[str, Any]) -> str:
    for key in ["manifest", "h5ad"]:
        value = config.get(key)
        if value:
            return Path(str(value)).stem
    return slug(config.get("input_mode", "spore"))


def default_run_name(config: dict[str, Any]) -> str:
    parts = [
        slug(config.get("input_mode", "spore")),
        slug(stem_from_config(config)),
        slug(config.get("model", "model")),
    ]
    if config.get("split_strategy"):
        parts.append(slug(config["split_strategy"]))
    if config.get("epochs") is not None:
        parts.append(f"e{config['epochs']}")
    if config.get("seed") is not None:
        parts.append(f"s{config['seed']}")
    return "_".join(parts)


def experiment_config(args_dict: dict[str, Any], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    config = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "args": make_jsonable(args_dict),
    }
    if extra:
        config.update(make_jsonable(extra))
    return config


def write_experiment_config(path: Path, config: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=True), encoding="utf-8")
