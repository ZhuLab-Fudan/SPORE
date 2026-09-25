#!/usr/bin/env python3
"""Write a checkpoint-local ledger for completed evaluation task artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from spore.runtime.evaluation_collection import collect_artifact_ledger


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _latest_state(plan_path: Path, plan: dict) -> dict:
    state_path = plan_path.with_name("state.json")
    if not state_path.is_file():
        return plan
    state = _read(state_path)
    saved = {job.get("id"): job for job in state.get("jobs", [])}
    for job in plan.get("jobs", []):
        if job.get("id") in saved:
            job.update(saved[job["id"]])
    return plan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()

    plan_path = args.plan.resolve()
    ledger = collect_artifact_ledger(_latest_state(plan_path, _read(plan_path)), plan_path)
    output = args.output or plan_path.with_name("artifacts.json")
    if not ledger["complete"] and not args.allow_partial:
        missing = [item["task"] for item in ledger["tasks"] if item["status"] != "available"]
        print("collection blocked; incomplete tasks: " + ", ".join(missing))
        return 3
    output.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
