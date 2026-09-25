from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from spore.tasks.cell_type.runners import soma, cached


SECTION_PREFIXES = {
    "data": "",
    "model": "",
    "training": "",
    "optimizer": "",
    "runtime": "",
    "output": "",
    "wandb": "wandb_",
    "cache": "",
}


def normalize_key(key: str) -> str:
    return key.replace("_", "-")


def flatten_config(config: Mapping[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in config.items():
        if key in {"command", "description", "notes"}:
            continue
        if key in SECTION_PREFIXES and isinstance(value, Mapping):
            prefix = SECTION_PREFIXES[key]
            for nested_key, nested_value in value.items():
                if key == "wandb" and nested_key in {"wandb", "enabled"}:
                    flat["wandb"] = nested_value
                else:
                    flat[f"{prefix}{nested_key}"] = nested_value
        else:
            flat[key] = value
    return flat


def config_to_argv(config: Mapping[str, Any]) -> list[str]:
    flat = flatten_config(config)
    argv: list[str] = []
    for key, value in flat.items():
        if value is None:
            continue
        cli_key = normalize_key(key)
        if isinstance(value, bool):
            if cli_key == "wandb":
                argv.append("--wandb" if value else "--no-wandb")
            elif value:
                argv.append(f"--{cli_key}")
            continue
        if isinstance(value, list):
            value = ",".join(str(item) for item in value)
        argv.extend([f"--{cli_key}", str(value)])
    return argv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a Spore training job from a YAML config.")
    parser.add_argument("config", type=Path, help="Path to a Spore experiment YAML file.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved training argv without starting training.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not isinstance(config, Mapping):
        raise SystemExit(f"config must be a YAML mapping: {args.config}")
    command = config.get("command", "spore cell-type train-soma")
    if command not in {"spore cell-type train-soma", "spore cell-type train-cache"}:
        raise SystemExit(f"unsupported command in {args.config}: {command}")
    argv = config_to_argv(config)
    if args.dry_run:
        print(command + " " + " ".join(argv))
        return 0
    if command == "spore cell-type train-cache":
        return cached.main(argv)
    return soma.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
