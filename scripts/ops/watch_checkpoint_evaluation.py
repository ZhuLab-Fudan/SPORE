#!/usr/bin/env python3
"""Advance one checkpoint-evaluation plan until it completes or fails.

Run this process from a machine-local tmux worker.  The watcher delegates
launching and sentinel reconciliation to ``dispatch_checkpoint_evaluation``;
it never retries failed jobs automatically.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def load_state(plan_path: Path) -> dict:
    state_path = plan_path.with_name("state.json")
    source = state_path if state_path.is_file() else plan_path
    return json.loads(source.read_text(encoding="utf-8"))


def terminal_status(state: dict) -> int | None:
    statuses = {str(job["status"]) for job in state["jobs"]}
    if statuses == {"completed"}:
        return 0
    if statuses <= {"completed", "failed", "blocked"}:
        return 1
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--pool", required=True, choices=("geneformer", "large_gpu"))
    parser.add_argument("--gpu", required=True, type=int)
    parser.add_argument("--poll-seconds", type=int, default=60)
    args = parser.parse_args()
    if args.poll_seconds < 1:
        raise ValueError("--poll-seconds must be positive")

    root = Path(__file__).resolve().parents[2]
    plan = args.plan.resolve()
    dispatch = root / "scripts/ops/dispatch_checkpoint_evaluation.py"
    while True:
        result = subprocess.run(
            [
                sys.executable,
                str(dispatch),
                str(plan),
                "--pool",
                args.pool,
                "--gpu",
                str(args.gpu),
                "--execute",
            ],
            cwd=root,
            check=False,
        )
        if result.returncode:
            return result.returncode
        outcome = terminal_status(load_state(plan))
        if outcome is not None:
            print("evaluation plan completed" if outcome == 0 else "evaluation plan stopped after failure")
            return outcome
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
