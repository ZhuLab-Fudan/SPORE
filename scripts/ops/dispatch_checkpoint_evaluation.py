#!/usr/bin/env python3
"""Dispatch one dependency-aware checkpoint-evaluation job.

The dispatcher is intentionally conservative: it launches at most one pending
job per invocation and requires an explicit completion sentinel.  Run it from
a per-GPU tmux worker or scheduler after reviewing the generated plan.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from spore.runtime.config import resolve_config_path


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def remote_exists(machine: str, path: str) -> bool:
    if machine in {"localhost", "127.0.0.1"}:
        return Path(path).is_file()
    result = subprocess.run(["ssh", machine, "test", "-f", path], check=False)
    return result.returncode == 0


def session_exists(machine: str, session: str) -> bool:
    command = ["tmux", "has-session", "-t", session]
    if machine in {"localhost", "127.0.0.1"}:
        return subprocess.run(command, check=False).returncode == 0
    return subprocess.run(["ssh", machine, *command], check=False).returncode == 0


def load_launch(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"launch YAML is not a mapping: {path}")
    return value


def reconcile(plan: dict[str, Any], root: Path) -> None:
    for job in plan["jobs"]:
        sentinel = job.get("completion_sentinel")
        if sentinel and remote_exists(job["machine"], sentinel):
            job["status"] = "completed"
            job["completed_at"] = now()
            job.pop("failure_reason", None)
        elif job["status"] == "running" and not session_exists(job["machine"], job["tmux_session"]):
            job["status"] = "failed"
            job["failed_at"] = now()
            job["failure_reason"] = "tmux session exited before completion sentinel"


def runnable(job: dict[str, Any], jobs: dict[str, dict[str, Any]]) -> bool:
    return job["status"] == "pending" and all(
        jobs[dependency]["status"] == "completed" for dependency in job.get("depends_on", [])
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--pool", required=True, choices=("geneformer", "large_gpu"))
    parser.add_argument("--gpu", required=True, type=int)
    parser.add_argument("--execute", action="store_true", help="launch one runnable job")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    plan_path = args.plan.resolve()
    plan = read_json(plan_path)
    state_path = plan_path.with_name("state.json")
    if state_path.exists():
        state = read_json(state_path)
        for current, saved in zip(plan["jobs"], state.get("jobs", [])):
            if current["id"] == saved.get("id"):
                current.update({k: v for k, v in saved.items() if k != "id"})

    # Reconcile before honoring retries: a previously launched tmux job may
    # have exited since the last dispatcher invocation.  Retrying first would
    # miss that transition and require a second manual invocation.
    reconcile(plan, plan_path.parent)
    # Persist reconciliation even for a plan-only dispatch.  Collection must
    # be able to trust completion sentinels without requiring a subsequent
    # launch merely to serialize the updated state.
    write_json(state_path, plan)
    jobs = {job["id"]: job for job in plan["jobs"]}
    if args.retry_failed:
        for job in plan["jobs"]:
            if job["status"] in {"failed", "blocked"} and job["pool"] == args.pool:
                job["status"] = "pending"
                job.pop("failure_reason", None)
    jobs = {job["id"]: job for job in plan["jobs"]}
    candidates = [job for job in plan["jobs"] if job["pool"] == args.pool and runnable(job, jobs)]
    if not candidates:
        write_json(state_path, plan)
        print("No runnable job for this pool")
        return 0

    job = candidates[0]
    launch_path = resolve_config_path(Path(job["launch_yaml"]), root)
    launch = load_launch(launch_path)
    if int(launch["gpu"]) != args.gpu:
        raise SystemExit(
            f"job {job['id']} is pinned to GPU {launch['gpu']}, not requested GPU {args.gpu}"
        )
    if not job.get("completion_sentinel"):
        raise SystemExit(f"job {job['id']} has no completion_sentinel; refusing to launch")

    print(f"next={job['id']} machine={job['machine']} gpu={args.gpu} execute={args.execute}")
    if args.execute:
        # Persist intent before launching remotely.  A control-plane timeout can
        # otherwise leave a successfully created tmux session marked pending,
        # making a later dispatcher invocation start a second writer in the
        # same output directory.
        job["status"] = "running"
        job["started_at"] = now()
        job["attempt"] = int(job.get("attempt", 0)) + 1
        write_json(state_path, plan)
        try:
            subprocess.run(
                ["uv", "run", "python", "scripts/ops/launch_from_yaml.py", str(launch_path)],
                check=True,
            )
        except subprocess.CalledProcessError:
            job["status"] = "failed"
            job["failed_at"] = now()
            job["failure_reason"] = "launcher exited before remote session confirmation"
            write_json(state_path, plan)
            raise
        print(f"started={job['id']}")
    else:
        print("dry-run: add --execute to launch")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
