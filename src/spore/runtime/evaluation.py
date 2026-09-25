"""Checkpoint-evaluation manifest filtering and artifact reuse contracts."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable, Mapping

from spore.runtime.task_catalog import E1_TASKS
from .config import load_mapping

TASK_ALIASES = {
    "cancer": "cancer_finder",
    "scad": "drug_sensitivity",
    "drug": "drug_sensitivity",
    "gene_go": "frogs_go",
    "go": "frogs_go",
    "gene_tissue": "frogs_tissue",
    "tissue": "frogs_tissue",
    "scib": "scib_lite",
}
EMBEDDING_SCHEMA = "spore.embedding-artifacts.v1"


def normalize_tasks(
    values: Iterable[str], *, allowed_tasks: Iterable[str] = E1_TASKS
) -> tuple[str, ...]:
    allowed = tuple(allowed_tasks)
    tasks: list[str] = []
    for value in values:
        task = TASK_ALIASES.get(value.strip(), value.strip())
        if task not in allowed:
            raise ValueError(f"unknown suite task {value!r}; choose from {', '.join(allowed)}")
        if task not in tasks:
            tasks.append(task)
    return tuple(tasks)


def _dependencies(jobs: list[dict[str, Any]], selected: set[str]) -> set[str]:
    by_id = {str(job["id"]): job for job in jobs}
    closure = set(selected)
    pending = list(selected)
    while pending:
        job = by_id.get(pending.pop())
        if not job:
            continue
        for dependency in job.get("depends_on", []) or []:
            if dependency not in closure:
                closure.add(str(dependency))
                pending.append(str(dependency))
    return closure


def load_embedding_resolutions(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    manifest = load_mapping(path)
    if manifest.get("schema") != EMBEDDING_SCHEMA:
        raise ValueError(f"{path}: schema must be {EMBEDDING_SCHEMA}")
    values = manifest.get("resolves_jobs", {})
    if not isinstance(values, Mapping):
        raise ValueError(f"{path}: resolves_jobs must be a mapping")
    resolved: dict[str, dict[str, Any]] = {}
    for job_id, record in values.items():
        if not isinstance(record, Mapping) or not record.get("completion_sentinel"):
            raise ValueError(f"{path}: resolves_jobs.{job_id} requires completion_sentinel")
        sentinel = Path(str(record["completion_sentinel"]))
        if not sentinel.is_file():
            raise FileNotFoundError(f"declared embedding artifact is missing: {sentinel}")
        resolved[str(job_id)] = dict(record)
    return resolved


def filter_evaluation_manifest(
    manifest: Mapping[str, Any],
    tasks: Iterable[str],
    *,
    embedding_resolutions: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Select E1 endpoints plus dependencies, optionally reusing exports."""

    selected_tasks = set(normalize_tasks(tasks))
    result = copy.deepcopy(dict(manifest))
    jobs = [dict(job) for job in result.get("jobs", [])]
    available = {str(job.get("id")) for job in jobs}
    available.update(str(slot.get("id")) for slot in result.get("tasks", []))
    missing = selected_tasks - available
    if missing:
        raise ValueError(
            "evaluation bundle does not provide requested task(s): "
            + ", ".join(sorted(missing))
        )
    target_job_ids = {task for task in selected_tasks if any(job.get("id") == task for job in jobs)}
    target_job_ids.update(
        str(slot["produced_by"])
        for slot in result.get("tasks", [])
        if slot.get("id") in selected_tasks
        and slot.get("resolution") == "produced_by_job"
        and slot.get("produced_by")
    )
    keep = _dependencies(jobs, target_job_ids)
    resolutions = dict(embedding_resolutions or {})
    by_id = {str(job["id"]): job for job in jobs}
    for job_id, record in resolutions.items():
        if job_id not in by_id:
            raise ValueError(f"embedding manifest resolves unknown job: {job_id}")
        expected = str(by_id[job_id].get("completion_sentinel", ""))
        supplied = str(record.get("completion_sentinel", ""))
        if supplied != expected:
            raise ValueError(
                f"embedding sentinel for {job_id} does not match the evaluation bundle: "
                f"{supplied!r} != {expected!r}"
            )
    keep -= set(resolutions)
    filtered = []
    for job in jobs:
        if job.get("id") not in keep:
            continue
        job["depends_on"] = [dep for dep in job.get("depends_on", []) or [] if dep in keep]
        filtered.append(job)
    result["jobs"] = filtered
    result["required_tasks"] = [task for task in E1_TASKS if task in selected_tasks]
    result["tasks"] = [
        slot for slot in result.get("tasks", []) if slot.get("id") in selected_tasks
    ]
    if resolutions:
        result["reused_artifacts"] = resolutions
    return result
