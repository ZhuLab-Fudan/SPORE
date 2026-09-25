"""Top-level Spore command-line interface."""

from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Sequence

from .evaluate import configure_parser as configure_evaluate
from .posttrain import configure_parser as configure_posttrain
from .config import configure_parser as configure_config

# One installed executable; specialized parsers are loaded only when selected.
DELEGATED_COMMANDS = {
    ("artifacts", "align"): "spore.cli.align_embeddings",
    ("artifacts", "contract"): "spore.cli.contracts",
    ("artifacts", "evaluate"): "spore.cli.artifact_evaluation",
    ("cell-type", "train-cache"): "spore.tasks.cell_type.runners.cached",
    ("cell-type", "train-h5ad"): "spore.tasks.cell_type.runners.h5ad",
    ("cell-type", "train-soma"): "spore.tasks.cell_type.runners.soma",
    ("cell-type", "train-config"): "spore.cli.train_from_config",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="spore")
    commands = parser.add_subparsers(dest="command", required=True)
    configure_config(commands.add_parser("config", help="inspect scientific and execution configuration"))
    configure_posttrain(commands.add_parser("posttrain", help="compose and launch backbone post-training"))
    configure_evaluate(commands.add_parser("evaluate", help="materialize and run checkpoint evaluation"))
    for group in sorted({key[0] for key in DELEGATED_COMMANDS}):
        nested = commands.add_parser(group).add_subparsers(dest="operation", required=True)
        for command_group, operation in DELEGATED_COMMANDS:
            if command_group == group:
                nested.add_parser(operation, help=f"{group} {operation}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    values = list(sys.argv[1:] if argv is None else argv)
    module_name = DELEGATED_COMMANDS.get(tuple(values[:2]))
    if module_name is not None:
        previous = sys.argv
        try:
            sys.argv = ["spore " + " ".join(values[:2]), *values[2:]]
            return int(importlib.import_module(module_name).main() or 0)
        finally:
            sys.argv = previous
    args = build_parser().parse_args(values)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
