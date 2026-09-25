"""Materialize checkpoint-local evaluation artifact provenance."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


def _jobs(plan: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {str(job["id"]): job for job in plan.get("jobs", [])}


def collect_artifact_ledger(plan: Mapping[str, Any], plan_path: Path) -> dict[str, Any]:
    """Build a task-level artifact ledger without parsing or promoting metrics."""

    jobs = _jobs(plan)
    records = []
    for slot in plan.get("task_slots", []):
        task = str(slot["id"])
        resolution = str(slot.get("resolution", "job"))
        producer = str(slot.get("produced_by", task))
        source = slot.get("source")
        status = "missing"
        if resolution in {"existing_artifact", "frozen_vocabulary_invariant"}:
            status = "available" if source and Path(str(source)).is_file() else "missing"
        elif producer in jobs:
            job = jobs[producer]
            # The job sentinel is resolved during planning, while task-slot
            # source strings may retain portable ${SPORE_NAS} placeholders.
            # Prefer the resolved sentinel in the final provenance ledger.
            source = job.get("completion_sentinel") or source
            status = "available" if job.get("status") == "completed" else str(job.get("status", "pending"))
        records.append({
            "task": task,
            "resolution": resolution,
            "producer": producer if producer != task or producer in jobs else None,
            "status": status,
            "source": source,
        })
    return {
        "schema": "spore.checkpoint-evaluation-artifacts.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint_id": plan.get("checkpoint_id"),
        "method": plan.get("method"),
        "checkpoint_path": plan.get("checkpoint_path"),
        "plan": str(plan_path.resolve()),
        "tasks": records,
        "complete": all(record["status"] == "available" for record in records),
    }
