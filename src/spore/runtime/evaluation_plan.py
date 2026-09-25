"""Reusable validation and planning for checkpoint evaluation manifests."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from spore.runtime.task_catalog import E1_TASKS, METHOD_POOLS
from .config import load_mapping, resolve_config_path


def enabled_jobs(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    jobs = manifest.get("jobs")
    if jobs is not None:
        return [dict(job) for job in jobs]
    return [dict(task) for task in manifest.get("tasks", []) if task.get("enabled", True)]


def task_slots(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    slots = manifest.get("tasks", [])
    return [dict(slot) for slot in slots] if isinstance(slots, list) else []


def validate_evaluation_manifest(manifest: Mapping[str, Any], root: Path) -> list[str]:
    errors: list[str] = []
    for key in ("checkpoint_id", "method", "checkpoint_path"):
        if not manifest.get(key):
            errors.append(f"missing manifest key: {key}")
    method = str(manifest.get("method", ""))
    if method not in METHOD_POOLS:
        errors.append(f"unsupported method {method!r}; add its pool contract first")
    jobs = enabled_jobs(manifest)
    if not jobs and not isinstance(manifest.get("tasks"), list):
        errors.append("jobs or enabled tasks must be a non-empty list")
        return errors
    workers = manifest.get("workers", [])
    if workers and (
        not isinstance(workers, list)
        or any(not isinstance(worker, dict) or not worker.get("machine") for worker in workers)
    ):
        errors.append("workers must be mappings with machine and gpu")
    worker_keys = {
        (str(worker.get("machine")), int(worker.get("gpu")))
        for worker in workers
        if isinstance(worker, dict) and worker.get("machine") and worker.get("gpu") is not None
    }
    seen: set[str] = set()
    for index, job in enumerate(jobs):
        job_id = str(job.get("id", ""))
        if not job_id:
            errors.append(f"jobs[{index}] is missing id")
        elif job_id in seen:
            errors.append(f"duplicate job id: {job_id}")
        seen.add(job_id)
        launch_yaml = job.get("launch_yaml")
        if not launch_yaml:
            errors.append(f"{job_id or index}: missing launch_yaml")
        elif not resolve_config_path(Path(str(launch_yaml)), root).resolve().is_file():
            errors.append(f"{job_id or index}: launch YAML not found: {launch_yaml}")
        for key in ("tmux_session", "completion_sentinel"):
            if not job.get(key):
                errors.append(f"{job_id or index}: missing {key}")
        if not job.get("machine") and not workers:
            errors.append(f"{job_id or index}: missing machine and no workers are declared")
        if job.get("gpu") is not None and job.get("machine") and workers:
            try:
                if (str(job["machine"]), int(job["gpu"])) not in worker_keys:
                    errors.append(f"{job_id or index}: machine/gpu is not in workers")
            except (TypeError, ValueError):
                errors.append(f"{job_id or index}: gpu must be an integer")
        pool = str(job.get("pool", ""))
        if pool not in {"geneformer", "large_gpu"}:
            errors.append(f"{job_id or index}: pool must be geneformer or large_gpu")
        elif method in METHOD_POOLS and pool != METHOD_POOLS[method]:
            errors.append(f"{job_id or index}: method {method} must use pool {METHOD_POOLS[method]}, got {pool}")
    for job in jobs:
        for dependency in job.get("depends_on", []) or []:
            if dependency not in seen:
                errors.append(f"{job.get('id', '<unknown>')}: unknown dependency {dependency}")
    for slot in task_slots(manifest):
        if slot.get("resolution") == "produced_by_job" and slot.get("produced_by") not in seen:
            errors.append(f"{slot.get('id', '<unknown>')}: unknown producer {slot.get('produced_by')}")
    return errors


def resolved_artifact_tasks(manifest: Mapping[str, Any], configured_jobs: set[str]) -> set[str]:
    resolved: set[str] = set()
    for slot in task_slots(manifest):
        resolution = slot.get("resolution")
        if resolution in {"existing_artifact", "frozen_vocabulary_invariant"} and slot.get("source"):
            resolved.add(str(slot["id"]))
        elif resolution == "produced_by_job" and slot.get("produced_by") in configured_jobs:
            resolved.add(str(slot["id"]))
    return resolved


def build_evaluation_plan(manifest: Mapping[str, Any], manifest_path: Path, root: Path) -> dict[str, Any]:
    workers = [
        {"machine": str(worker["machine"]), "gpu": int(worker["gpu"])}
        for worker in manifest.get("workers", [])
    ]
    jobs = []
    for index, job in enumerate(enabled_jobs(manifest)):
        launch_path = resolve_config_path(Path(str(job["launch_yaml"])), root).resolve()
        launch_config = load_mapping(launch_path)
        worker = workers[index % len(workers)] if workers else {}
        machine = str(job.get("machine") or launch_config.get("machine") or worker.get("machine", ""))
        raw_gpu = job.get("gpu") if job.get("gpu") is not None else launch_config.get("gpu", worker.get("gpu"))
        jobs.append({
            "id": str(job["id"]), "pool": str(job["pool"]),
            "launch_yaml": str(launch_path),
            "machine": machine, "gpu": int(raw_gpu) if raw_gpu is not None else None,
            "tmux_session": str(job.get("tmux_session", "")),
            "completion_sentinel": job.get("completion_sentinel"),
            "depends_on": list(job.get("depends_on", []) or []),
            "status": "pending", "retry_count": 0,
        })
    requested = list(manifest.get("required_tasks", E1_TASKS))
    configured_jobs = {job["id"] for job in jobs}
    resolved = resolved_artifact_tasks(manifest, configured_jobs)
    covered = configured_jobs | resolved
    return {
        "schema": "spore.checkpoint-evaluation-plan.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "manifest": str(manifest_path.resolve()),
        "checkpoint_id": str(manifest["checkpoint_id"]), "method": str(manifest["method"]),
        "checkpoint_path": str(manifest["checkpoint_path"]), "workers": workers,
        "jobs": jobs, "task_slots": task_slots(manifest),
        "coverage": {
            "requested": requested,
            "configured": [task for task in requested if task in covered],
            "resolved_artifacts": sorted(resolved),
            "auxiliary_jobs": sorted(configured_jobs - set(requested)),
            "missing": [task for task in requested if task not in covered],
        },
        "collector": manifest.get("collector", {"machine": "localhost", "command": ["uv", "run", "python", "scripts/results/collect_baseline_task_matrix.py"]}),
        "execution_policy": {"skip_statuses": ["completed"], "retry_statuses": ["failed", "blocked"], "never_overwrite_outputs": True},
    }


def render_plan_markdown(plan: Mapping[str, Any]) -> str:
    lines = [
        f"# Checkpoint evaluation plan: `{plan['checkpoint_id']}`", "",
        f"- Method: `{plan['method']}`", f"- Checkpoint: `{plan['checkpoint_path']}`",
        "- Status: `pending` (planning only; no job was launched)",
        f"- Coverage: `{len(plan['coverage']['configured'])}/{len(plan['coverage']['requested'])}` requested tasks configured", "",
        "| Job | Pool | Dependencies | Assigned worker | Launch YAML | Status |",
        "|---|---|---|---|---|---|",
    ]
    for job in plan["jobs"]:
        dependencies = ", ".join(job["depends_on"]) or "-"
        lines.append(f"| `{job['id']}` | `{job['pool']}` | {dependencies} | `{job['machine']} / GPU {job['gpu']}` | `{job['launch_yaml']}` | pending |")
    if plan["coverage"]["missing"]:
        lines.extend(["", "## Missing task slots", ""])
        lines.extend(f"- `{task}`" for task in plan["coverage"]["missing"])
    return "\n".join(lines) + "\n"
