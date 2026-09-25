"""Materialize post-training recipes, execution plans and provenance."""

from __future__ import annotations

import json
import hashlib
import re
import subprocess
from pathlib import Path
from typing import Any

from spore.runtime.config import (
    compose_scientific_config,
    dump_yaml,
    load_machine_profile,
    load_mapping,
)
from spore.runtime.scientific import SCIENTIFIC_SCHEMA, load_recipe, resolve_recipe

METHOD_RUNNERS = {
    "geneformer": ("module", "spore.posttraining.runners.geneformer"),
    "uce": ("module", "spore.posttraining.runners.uce"),
    "transcriptformer": ("module", "spore.posttraining.runners.transcriptformer"),
    "sccello": ("module", "spore.posttraining.runners.sccello"),
    "teddy": ("module", "spore.posttraining.runners.teddy"),
}
METHOD_PYTHONS = {
    "geneformer": "GENEFORMER_PYTHON",
    "uce": "UCE_PYTHON",
    "transcriptformer": "TF_PYTHON",
    "sccello": "SCCELLO_PYTHON",
    "teddy": "TEDDY_PYTHON",
}
SCHEMA = "spore.posttraining-run.v1"


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _resolve_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _git_provenance(root: Path) -> tuple[str | None, bool | None]:
    """Return Git revision/dirty state when this source tree has Git metadata."""
    if not (root / ".git").exists():
        return None, None
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False
    )
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=False
    )
    if revision.returncode or status.returncode:
        return None, None
    return revision.stdout.strip() or None, bool(status.stdout.strip())


def materialize_posttrain_run(
    scientific_path: Path,
    *,
    resume: str | None = None,
    run_id_override: str | None = None,
    machine_profile_override: Path | None = None,
    machine_override: str | None = None,
    gpu_override: int | None = None,
    output_root: Path | None = None,
    run_output_dir: str | None = None,
) -> dict[str, Path | dict[str, Any]]:
    root = repo_root()
    spec = load_mapping(scientific_path)
    is_recipe = spec.get("schema") == SCIENTIFIC_SCHEMA
    if not is_recipe and spec.get("schema") != SCHEMA:
        raise ValueError(f"{scientific_path}: schema must be {SCHEMA} or {SCIENTIFIC_SCHEMA}")
    if is_recipe:
        spec = load_recipe(scientific_path)
        if machine_profile_override is None or gpu_override is None or not run_output_dir:
            raise ValueError("v2 recipes require --machine-profile, --gpu, and --run-output-dir")
    method = str(spec.get("method", ""))
    if method not in METHOD_RUNNERS:
        raise ValueError(f"unsupported method {method!r}")
    run_id = run_id_override or str(spec.get("run_id", ""))
    if not run_id:
        raise ValueError("provide --run-id (v1 may supply it in the config)")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ValueError("run_id must contain only letters, numbers, underscores, dots, or hyphens")
    if spec.get("require_resume") and not resume:
        raise ValueError("this config requires --resume with a reviewed native Stage-1 checkpoint; its inherited head is retired")
    base_path = None if is_recipe else _resolve_path(root, str(spec.get("base_config", "")))
    if base_path is not None and not base_path.is_file():
        raise FileNotFoundError(f"base_config not found: {base_path}")
    profile_path = (
        machine_profile_override
        if machine_profile_override is not None
        else _resolve_path(root, str(spec.get("machine_profile", "")))
    )
    if not profile_path.is_absolute():
        profile_path = root / profile_path
    if not profile_path.is_file():
        raise FileNotFoundError(f"machine_profile not found: {profile_path}")
    profile = load_machine_profile(profile_path)
    machine = machine_override or str(spec.get("machine", profile.get("ssh_host", "")))
    if not machine:
        raise ValueError("machine is missing from scientific config and profile")
    gpu = gpu_override if gpu_override is not None else int(spec.get("gpu", 0))
    if gpu < 0:
        raise ValueError("gpu must be nonnegative")
    if is_recipe:
        config = resolve_recipe(spec, profile, run_output_dir=run_output_dir, resume=resume)
    else:
        config = compose_scientific_config(
            base_path, spec.get("overrides", {}) or {}, profile,
            run_id=run_id, resume=resume,
            resume_key=str(spec.get("resume_key", "init_checkpoint")),
        )
        if run_output_dir is not None:
            config["output_dir"] = run_output_dir
    python_key = METHOD_PYTHONS[method]
    env = dict(profile.get("env", {}))
    for key in (python_key, "SPORE_ROOT"):
        if key not in env:
            raise ValueError(f"{profile_path}: env.{key} is required for {method}")
    if not config.get("output_dir"):
        raise ValueError("output_dir is required")
    profile_label = str(profile_path.relative_to(root)) if profile_path.is_relative_to(root) else str(profile_path)
    run_dir = output_root or root / "results" / "runs" / "posttraining" / run_id
    resolved_config = run_dir / "resolved_config.yaml"

    remote_config = f"/tmp/spore_{run_id}_resolved_config.yaml"
    runner_kind, runner_value = METHOD_RUNNERS[method]
    runner_argument = "--runner-module" if runner_kind == "module" else "--runner"
    launch = {
        "schema": "spore.resolved-launch.v1",
        "run_id": run_id,
        "machine": machine,
        "ssh_host": str(profile.get("ssh_host", machine)),
        "machine_profile": profile_label,
        "gpu": gpu,
        "tmux_session": str(spec.get("tmux_session", f"spore_{run_id}"))[:70],
        "workdir": env["SPORE_ROOT"],
        "python": env[python_key],
        "env": env,
        "stage_files": [{"local": str(resolved_config), "remote": remote_config}],
        "command": [
            "scripts/ops/run_posttrain_with_manifest.py",
            "--method", method,
            "--run-id", run_id,
            "--config", remote_config,
            runner_argument, runner_value,
            "--scientific-config", str(scientific_path),
            "--machine-profile", profile_label,
        ],
        "log": str(config["output_dir"]) + "/run.log",
        "time_log": str(config["output_dir"]) + "/resources.time.txt",
        "resource_log": str(config["output_dir"]) + "/resources.gpu.csv",
        "resource_interval_seconds": int(spec.get("resource_interval_seconds", 30)),
    }
    launch_path = run_dir / "resolved_launch.yaml"
    receipt_path = run_dir / "materialization.json"
    if is_recipe:
        remote_receipt = f"/tmp/spore_{run_id}_materialization.json"
        launch["stage_files"].append({"local": str(receipt_path), "remote": remote_receipt})
        launch["command"].extend(["--materialization", remote_receipt])
        # Planning and execution may repeat the same request. A changed plan
        # must use a new run identity/directory rather than overwrite receipts.
        for path, value in ((resolved_config, config), (launch_path, launch)):
            if path.exists() and load_mapping(path) != value:
                raise FileExistsError(f"refusing to replace a different plan at {path}; use a new --run-id/--output-dir")
    dump_yaml(resolved_config, config)
    dump_yaml(launch_path, launch)
    revision, dirty = _git_provenance(root)
    record = {
        "schema": "spore.posttraining-materialization.v1",
        "scientific_config": str(scientific_path.resolve()),
        "base_config": str(base_path) if base_path else None,
        "machine_profile": str(profile_path),
        "resolved_config": str(resolved_config),
        "resolved_launch": str(launch_path),
        "checkpoint_manifest": str(config["output_dir"]) + "/checkpoint_manifest.yaml",
        "recipe_id": spec.get("recipe_id"),
        "scientific_sha256": hashlib.sha256(scientific_path.read_bytes()).hexdigest(),
        "base_sha256": hashlib.sha256(base_path.read_bytes()).hexdigest() if base_path else None,
        "machine_profile_sha256": hashlib.sha256(profile_path.read_bytes()).hexdigest(),
        "resolved_sha256": hashlib.sha256(resolved_config.read_bytes()).hexdigest(),
        "execution_overrides": {"run_id": run_id, "gpu": gpu, "machine": machine, "resume": resume, "output_dir": config["output_dir"]},
        "code_revision": revision,
        "code_worktree_dirty": dirty,
        "scientific_snapshot": spec,
    }
    if is_recipe and receipt_path.exists():
        previous = json.loads(receipt_path.read_text(encoding="utf-8"))
        if previous != record:
            raise FileExistsError(f"provenance changed at {receipt_path}; use a new --run-id/--output-dir")
    receipt_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return {"record": record, "launch": launch, "launch_path": launch_path, "config": config}
