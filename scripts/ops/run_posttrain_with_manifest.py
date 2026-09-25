#!/usr/bin/env python3
"""Run a reviewed native post-training adapter and emit its checkpoint manifest."""

from __future__ import annotations

import argparse
import json
import hashlib
import subprocess
import sys
from pathlib import Path

# A few long-lived worker checkouts retain a historical top-level ``spore/``
# package.  This launcher is the boundary for all future scientific configs,
# so make the maintained src-layout package unambiguous before importing it.
REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) in sys.path:
    sys.path.remove(str(SRC_ROOT))
sys.path.insert(0, str(SRC_ROOT))

from spore.runtime.checkpoint_manifest import build_checkpoint_manifest, write_checkpoint_manifest
from spore.runtime.config import dump_yaml, load_mapping


def resolved_output_dir(method: str, config: dict[str, object]) -> Path:
    output = Path(str(config["output_dir"]))
    if method == "geneformer":
        suffix = f"seed{int(config.get('seed', 13))}"
        if output.name != suffix and not output.name.endswith(suffix):
            candidate = output.parent / f"{output.name}_{suffix}"
            if candidate.exists() or not output.exists():
                return candidate
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=("geneformer", "uce", "transcriptformer", "sccello", "teddy"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--config", type=Path, required=True)
    runner_group = parser.add_mutually_exclusive_group(required=True)
    runner_group.add_argument("--runner", type=Path, help="historical native script path")
    runner_group.add_argument("--runner-module", help="installed canonical Python module")
    parser.add_argument("--scientific-config")
    parser.add_argument("--machine-profile")
    parser.add_argument("--materialization", type=Path, help="staged immutable configuration provenance")
    parser.add_argument(
        "--finalize-existing-export",
        action="store_true",
        help="Validate and register a completed export-only artifact without rerunning its encoder.",
    )
    args = parser.parse_args()
    config = load_mapping(args.config)
    receipt = None
    if args.materialization is not None:
        receipt = json.loads(args.materialization.read_text(encoding="utf-8"))
        if hashlib.sha256(args.config.read_bytes()).hexdigest() != receipt.get("resolved_sha256"):
            raise ValueError("staged training config does not match its materialization receipt")
        existing_receipt = resolved_output_dir(args.method, config) / "materialization.json"
        if existing_receipt.exists() and json.loads(existing_receipt.read_text(encoding="utf-8")) != receipt:
            raise FileExistsError(f"output belongs to a different run receipt: {existing_receipt}")
    # A module runner requires the external venv to install Spore editable;
    # this is the canonical path for UCE/TF. Script runners remain only for
    # native packages that have not yet completed that environment migration.
    is_embedding_export = config.get("mode") in {"export_frozen_embeddings", "export_embeddings"} or config.get(
        "stage"
    ) == "export_embeddings"
    if args.finalize_existing_export:
        if not is_embedding_export:
            raise ValueError("--finalize-existing-export requires an export_embeddings configuration")
    else:
        if args.runner_module:
            command = [sys.executable, "-m", args.runner_module, str(args.config)]
        else:
            runner = args.runner.resolve()
            command = [sys.executable, str(runner), str(args.config)]
        result = subprocess.run(
            command,
            check=False,
            cwd=args.config.resolve().parent,
        )
        if result.returncode != 0:
            return result.returncode
    output = resolved_output_dir(args.method, config)
    if receipt is not None:
        output.mkdir(parents=True, exist_ok=True)
        receipt_path = output / "materialization.json"
        if receipt_path.exists() and json.loads(receipt_path.read_text(encoding="utf-8")) != receipt:
            raise FileExistsError(f"refusing to overwrite run provenance: {receipt_path}")
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    # A deterministic frozen native export is the first half of an expensive
    # encoder's Stage 1.  It intentionally has no trainable checkpoint: a
    # shared validation-selected probe is trained from this artifact next.
    # Keep its provenance self-describing instead of pretending it is a
    # post-trained checkpoint merely to pass through the common launcher.
    if is_embedding_export:
        provenance_path = output / "embedding_config.json"
        if not provenance_path.is_file():
            raise FileNotFoundError(
                f"native export exited successfully but is missing {provenance_path}"
            )
        archived_config = output / "resolved_training_config.yaml"
        dump_yaml(archived_config, config)
        embedding_manifest = {
            "schema": "spore.native-embedding-artifact.v1",
            "run_id": args.run_id,
            "method": args.method,
            "scientific_config": args.scientific_config,
            "machine_profile": args.machine_profile,
            "resolved_config": str(archived_config),
            "provenance": json.loads(provenance_path.read_text(encoding="utf-8")),
        }
        manifest_path = output / "embedding_artifact_manifest.yaml"
        dump_yaml(manifest_path, embedding_manifest)
        print(f"embedding artifact manifest: {manifest_path}")
        return 0
    checkpoint = output / "best_model.pt"
    metrics = output / "metrics.json"
    if not checkpoint.is_file() or not metrics.is_file():
        raise FileNotFoundError(
            f"training exited successfully but required artifacts are missing: {checkpoint}, {metrics}"
        )
    archived_config = output / "resolved_training_config.yaml"
    dump_yaml(archived_config, config)
    manifest = build_checkpoint_manifest(
        run_id=args.run_id,
        method=args.method,
        config={**config, "output_dir": str(output)},
        selected_checkpoint=str(checkpoint),
        scientific_config=args.scientific_config,
        resolved_config=str(archived_config),
        machine_profile=args.machine_profile,
    )
    write_checkpoint_manifest(output / "checkpoint_manifest.yaml", manifest)
    print(f"checkpoint manifest: {output / 'checkpoint_manifest.yaml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
