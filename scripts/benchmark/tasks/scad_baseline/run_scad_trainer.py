#!/usr/bin/env python3
"""Run the unmodified upstream SCAD trainer with a checkpoint-write policy.

The upstream trainer writes the same fold checkpoint after *every* epoch.  The
strict hyperparameter protocol needs its metrics and the final fold model, not
the intermediate overwritten copies.  This wrapper leaves the upstream source
tree untouched and suppresses only those redundant writes when requested.
"""

from __future__ import annotations

import argparse
import runpy
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trainer", type=Path, required=True)
    parser.add_argument(
        "--checkpoint-policy",
        choices=("all_epochs", "final_only", "none"),
        default="all_epochs",
        help="all_epochs reproduces upstream behavior; final_only saves once per fold.",
    )
    parser.add_argument(
        "trainer_args",
        nargs=argparse.REMAINDER,
        help="Arguments passed verbatim to the upstream trainer; prefix with --.",
    )
    args = parser.parse_args()
    if args.trainer_args[:1] == ["--"]:
        args.trainer_args = args.trainer_args[1:]
    return args


def epochs_from_args(trainer_args: list[str]) -> int:
    for index, value in enumerate(trainer_args[:-1]):
        if value == "-ep":
            epochs = int(trainer_args[index + 1])
            if epochs < 1:
                raise ValueError("-ep must be positive")
            return epochs
    raise ValueError("final_only requires the upstream trainer's -ep argument")


def install_checkpoint_policy(policy: str, epochs: int | None) -> None:
    if policy == "all_epochs":
        return

    import os
    import shutil
    import tempfile

    import torch

    original_save = torch.save
    writes_by_path: dict[str, int] = defaultdict(int)

    def nas_safe_save(obj: Any, f: Any, *args: Any, **kwargs: Any) -> None:
        # torch.save's zip writer uses random-access seeks; the NAS mount has
        # repeatedly corrupted such streams ("unexpected pos 64 vs 0").  Stage
        # through a local temp file and move onto the NAS afterwards.
        if isinstance(f, (str, os.PathLike)) and Path(f).is_absolute():
            fd, tmp = tempfile.mkstemp(prefix="scad_ckpt_", suffix=".pt", dir="/tmp")
            os.close(fd)
            try:
                original_save(obj, tmp, *args, **kwargs)
                # NAS overwrite-in-place silently yields 0-byte stale reads;
                # unlink the target first (verified against config.json).
                try:
                    os.unlink(str(f))
                except FileNotFoundError:
                    pass
                shutil.move(tmp, f)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
        else:
            original_save(obj, f, *args, **kwargs)

    def save_with_policy(obj: Any, f: Any, *args: Any, **kwargs: Any) -> None:
        if policy == "none":
            return
        path = str(f)
        writes_by_path[path] += 1
        # SCAD saves exactly one checkpoint per epoch and fold to the same
        # filename.  Retain the final epoch's state for each fold.
        if writes_by_path[path] % int(epochs) == 0:
            nas_safe_save(obj, f, *args, **kwargs)

    torch.save = save_with_policy


def main() -> int:
    args = parse_args()
    trainer = args.trainer.resolve()
    if not trainer.is_file():
        raise FileNotFoundError(trainer)
    epochs = epochs_from_args(args.trainer_args) if args.checkpoint_policy == "final_only" else None
    install_checkpoint_policy(args.checkpoint_policy, epochs)
    sys.argv = [str(trainer), *args.trainer_args]
    runpy.run_path(str(trainer), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
