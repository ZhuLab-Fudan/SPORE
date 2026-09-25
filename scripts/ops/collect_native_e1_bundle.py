#!/usr/bin/env python3
"""Collect a completed native UCE/TF-Sapiens E1 bundle into one ledger.

This collector intentionally writes a checkpoint-local result record rather
than selecting or overwriting a row in the paper-facing matrix. It accepts only
the reviewed native bundle schema emitted by ``materialize_native_e1_bundle``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from string import Template
from typing import Any

import yaml


def load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected YAML mapping: {path}")
    return payload


def profile_env(profile_path: Path) -> tuple[dict[str, str], str]:
    profile = load_yaml(profile_path)
    env = {str(key): str(value) for key, value in (profile.get("env") or {}).items()}
    for _ in range(len(env) + 1):
        expanded = {key: Template(value).safe_substitute(env) for key, value in env.items()}
        if expanded == env:
            return env, str(profile.get("ssh_host", "localhost"))
        env = expanded
    raise ValueError(f"unresolved machine profile environment: {profile_path}")


def expand(value: str, env: dict[str, str]) -> str:
    result = Template(value).safe_substitute(env)
    if "${" in result:
        raise ValueError(f"unresolved path: {value}")
    return result


def read_json(path: str, ssh_host: str) -> dict[str, Any]:
    local = Path(path)
    if local.is_file():
        return json.loads(local.read_text(encoding="utf-8"))
    result = subprocess.run(["ssh", ssh_host, "cat", path], check=False, capture_output=True, text=True)
    if result.returncode:
        raise FileNotFoundError(path)
    return json.loads(result.stdout)


def nested(payload: dict[str, Any], *keys: str) -> Any:
    value: Any = payload
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def task_slot(manifest: dict[str, Any], task_id: str) -> dict[str, Any]:
    return next(slot for slot in manifest["tasks"] if slot["id"] == task_id)


def cancer_metrics(root: str, ssh_host: str) -> dict[str, Any]:
    """Read the reviewed in-process VREx fixed-decoder summary."""
    return read_json(f"{root}/fixed_summary.json", ssh_host)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    manifest_path = args.manifest.resolve()
    manifest = load_yaml(manifest_path)
    if manifest.get("schema") != "spore.native-e1-bundle.v1":
        raise ValueError("collector accepts only spore.native-e1-bundle.v1 manifests")
    env, ssh_host = profile_env((Path.cwd() / manifest["machine_profile"]).resolve())
    paths = {key: expand(value, env) for key, value in manifest["paths"].items()}
    task_ids = {str(slot["id"]) for slot in manifest["tasks"]}
    job_ids = {str(job["id"]) for job in manifest["jobs"]}
    cell = (
        read_json(str(task_slot(manifest, "cell_type")["source"]), ssh_host)
        if "cell_type" in task_ids
        else None
    )
    ontology = read_json(f"{paths['ontology']}/metrics.json", ssh_host) if "ontology" in job_ids else None
    scib = read_json(f"{paths['scib']}/metrics.json", ssh_host) if "scib_lite" in job_ids else None
    scad = read_json(f"{paths['scad_paired']}/SCAD_EVALUATION_COMPLETE.json", ssh_host) if "drug_sensitivity" in job_ids else None
    cancer = cancer_metrics(paths["cancer"], ssh_host) if "cancer_finder" in job_ids else None
    gene = {
        slot["id"]: {"value": slot["value"], "source": slot["source"], "resolution": slot["resolution"]}
        for slot in manifest["tasks"]
        if slot["id"] in {"frogs_go", "frogs_tissue", "ugrn"}
    }
    record = {
        "schema": "spore.native-e1-ledger.v1",
        "checkpoint_id": manifest["checkpoint_id"],
        "method": manifest["method"],
        "checkpoint_path": manifest["checkpoint_path"],
        "cell_type": cell.get("test", cell) if "cell_type" in task_ids else None,
        "ontology": (nested(ontology, "comparisons", "cell_ontology_shortest_path") or ontology) if ontology else None,
        "scib_lite": scib,
        "cancer_finder": cancer,
        "drug_sensitivity": scad,
        "frozen_gene_vocabulary_endpoints": gene,
        "promotion": "not_promoted; select a representative PT checkpoint explicitly before updating the main matrix",
    }
    output = args.output or manifest_path.with_name("e1_metrics.json")
    output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
