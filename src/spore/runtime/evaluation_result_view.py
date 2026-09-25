"""Read-only bridges from checkpoint artifact ledgers to paper result views."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from spore.runtime.config import load_mapping
from spore.runtime.evaluation_suite import load_evaluation_suite, suite_tasks
from spore.runtime.evaluation_protocols import load_task_protocol_set


SCHEMA = "spore.evaluation-result-view.v1"
REPORT_SCHEMA = "spore.evaluation-result-view-report.v1"
LEDGER_SCHEMA = "spore.checkpoint-evaluation-artifacts.v1"


def _repo_root_from_view(path: Path) -> Path:
    """Find the repository root for the canonical scientific-view layout."""

    resolved = path.resolve()
    for parent in (resolved.parent, *resolved.parents):
        if (parent / "src" / "config").is_dir() and (parent / "results").is_dir():
            return parent
    raise ValueError(f"{path}: unable to locate repository root")


def load_evaluation_result_view(path: Path) -> dict[str, Any]:
    """Load an immutable-science coverage view without reading result values."""

    value = load_mapping(path)
    if value.get("schema") != SCHEMA:
        raise ValueError(f"{path}: schema must be {SCHEMA}")
    if not value.get("id"):
        raise ValueError(f"{path}: missing id")
    profile = value.get("suite_profile")
    if not isinstance(profile, str) or not profile:
        raise ValueError(f"{path}: suite_profile must be a non-empty string")
    suite_ref = value.get("suite_config")
    if not isinstance(suite_ref, str) or not suite_ref:
        raise ValueError(f"{path}: suite_config must be a relative config path")
    suite_path = (path.parent / suite_ref).resolve()
    suite_tasks(load_evaluation_suite(suite_path), profile)
    sources = value.get("evidence_sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError(f"{path}: evidence_sources must be a non-empty list")
    source_ids: set[str] = set()
    for source in sources:
        if not isinstance(source, Mapping):
            raise ValueError(f"{path}: every evidence source must be a mapping")
        source_id = source.get("id")
        if not isinstance(source_id, str) or not source_id or source_id in source_ids:
            raise ValueError(f"{path}: evidence source IDs must be unique non-empty strings")
        if not isinstance(source.get("role"), str) or not isinstance(source.get("path"), str):
            raise ValueError(f"{path}: evidence sources require role and path")
        source_ids.add(source_id)
    if not isinstance(value.get("promotion_rule"), str) or not value["promotion_rule"]:
        raise ValueError(f"{path}: promotion_rule must be a non-empty string")
    return value


def _paper_ledger_binding(
    view: Mapping[str, Any], sources: list[dict[str, Any]], repo_root: Path
) -> dict[str, Any]:
    """Expose the paper-ledger selection state without making a promotion call."""

    source = next((item for item in sources if item["role"] == "curated_paper_selection"), None)
    if source is None or not source["present"]:
        return {
            "object_id": view.get("paper_object"),
            "found": False,
            "selection_binding": "not_inspected",
            "reason": "configured paper ledger is unavailable",
        }
    ledger = load_mapping(repo_root / source["path"])
    wanted = view.get("paper_object")
    object_record: Mapping[str, Any] | None = None
    for experiment in ledger.get("experiments", {}).values():
        if not isinstance(experiment, Mapping):
            continue
        for candidate in experiment.get("objects", []):
            if isinstance(candidate, Mapping) and candidate.get("id") == wanted:
                object_record = candidate
                break
        if object_record is not None:
            break
    if object_record is None:
        return {
            "object_id": wanted,
            "found": False,
            "selection_binding": "not_declared",
            "reason": "configured paper object ID is absent from the paper ledger",
        }
    selection = object_record.get("paper_selection")
    explicit_keys = ("selected_checkpoint", "selected_checkpoints", "checkpoint_manifest")
    has_binding = isinstance(selection, Mapping) and any(selection.get(key) for key in explicit_keys)
    return {
        "object_id": wanted,
        "found": True,
        "status": object_record.get("status"),
        "selection_binding": "declared" if has_binding else "not_declared",
        "reason": (
            "paper ledger has an explicit checkpoint binding"
            if has_binding
            else "paper ledger may state a selection rule, but no explicit checkpoint binding is encoded"
        ),
    }


def build_evaluation_result_view_report(
    ledger: Mapping[str, Any],
    ledger_path: Path,
    view: Mapping[str, Any],
    view_path: Path,
) -> dict[str, Any]:
    """Report coverage and source presence; never infer metric or paper validity."""

    if ledger.get("schema") != LEDGER_SCHEMA:
        raise ValueError(f"{ledger_path}: schema must be {LEDGER_SCHEMA}")
    suite_path = (view_path.parent / str(view["suite_config"])).resolve()
    suite = load_evaluation_suite(suite_path)
    protocol_path = (suite_path.parent / str(suite["task_protocols_config"])).resolve()
    protocols = load_task_protocol_set(protocol_path)
    required = suite_tasks(suite, str(view["suite_profile"]))
    tasks = ledger.get("tasks")
    if not isinstance(tasks, list):
        raise ValueError(f"{ledger_path}: tasks must be a list")
    by_task: dict[str, Mapping[str, Any]] = {}
    for record in tasks:
        if not isinstance(record, Mapping) or not isinstance(record.get("task"), str):
            raise ValueError(f"{ledger_path}: every task record must have a task ID")
        if record["task"] in by_task:
            raise ValueError(f"{ledger_path}: duplicate task record {record['task']!r}")
        by_task[record["task"]] = record

    task_coverage = []
    for task in required:
        record = by_task.get(task)
        status = str(record.get("status", "missing")) if record else "not_requested"
        task_coverage.append({
            "task": task,
            "display_name": suite.get("task_metadata", {}).get(task, {}).get("display_name", task),
            "status": status,
            "artifact_available": status == "available",
            "source": record.get("source") if record else None,
            "required_artifacts": protocols["tasks"][task]["required_artifacts"],
            "documentation": protocols["tasks"][task]["documentation"],
            "collector": protocols["tasks"][task]["collector"],
        })
    repo_root = _repo_root_from_view(view_path)
    sources = []
    for source in view["evidence_sources"]:
        relative = Path(str(source["path"]))
        if relative.is_absolute():
            raise ValueError(f"{view_path}: scientific result-view source paths must be repository-relative")
        sources.append({
            "id": source["id"],
            "role": source["role"],
            "path": str(relative),
            "present": (repo_root / relative).is_file(),
            **({"generator": source["generator"]} if source.get("generator") else {}),
        })
    complete = all(record["artifact_available"] for record in task_coverage)
    return {
        "schema": REPORT_SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "view": {"id": view["id"], "source": str(view_path.resolve())},
        "checkpoint": {
            "id": ledger.get("checkpoint_id"),
            "method": ledger.get("method"),
            "path": ledger.get("checkpoint_path"),
            "artifact_ledger": str(ledger_path.resolve()),
        },
        "suite": {
            "id": suite["id"],
            "profile": view["suite_profile"],
            "source": str(suite_path),
            "task_protocols": {"id": protocols["id"], "source": str(protocol_path)},
        },
        "task_coverage": task_coverage,
        # Availability comes from the checkpoint evaluation plan's completion
        # sentinels. This report deliberately does not parse a metric/summary
        # to prove every declared artifact kind; task collectors own that gate.
        "task_slot_coverage_complete": complete,
        "artifact_contract_verification": "not_inspected",
        "evidence_sources": sources,
        "paper_ledger_binding": _paper_ledger_binding(view, sources, repo_root),
        "paper_promotion": {
            "eligible": False,
            "status": "human_review_required",
            "reason": view["promotion_rule"],
        },
    }
