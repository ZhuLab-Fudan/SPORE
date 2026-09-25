"""Unified checkpoint evaluation command."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from spore.runtime.checkpoint_manifest import load_checkpoint_manifest
from spore.runtime.config import dump_yaml, load_mapping
from spore.runtime.evaluation import (
    filter_evaluation_manifest,
    load_embedding_resolutions,
    normalize_tasks,
)
from spore.runtime.evaluation_suite import load_evaluation_suite, suite_tasks
from spore.runtime.evaluation_result_view import (
    build_evaluation_result_view_report,
    load_evaluation_result_view,
)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def default_suite_path() -> Path:
    return repo_root() / "src/config/scientific/suites/e1_reusable_transfer_v1.yaml"


def default_result_view_path() -> Path:
    return repo_root() / "src/config/scientific/views/e1_table1_coverage_v1.yaml"


def _tasks(args: argparse.Namespace, suite: dict) -> tuple[str, ...]:
    if args.tasks:
        return normalize_tasks(
            (part for value in args.tasks for part in value.split(",")),
            allowed_tasks=suite["task_order"],
        )
    return suite_tasks(suite, args.suite_profile)


def _materialize_native_bundle(
    checkpoint_path: Path,
    manifest: dict,
    output_dir: Path,
    args: argparse.Namespace,
) -> Path:
    method = str(manifest["method"])
    evaluation = manifest.get("evaluation", {})
    profile = args.machine_profile or manifest.get("provenance", {}).get("machine_profile")
    base_config = evaluation.get("base_config") or manifest.get("provenance", {}).get("resolved_config")
    cell_metrics = evaluation.get("celltype_metrics") or manifest.get("artifacts", {}).get("metrics")
    frozen = evaluation.get("frozen_gene_metrics")
    suite = load_evaluation_suite(args.suite_config)
    requested_tasks = set(_tasks(args, suite))
    required = {
        "machine_profile": profile,
        "base_config": base_config,
        "celltype_metrics": cell_metrics,
    }
    if not manifest["trainable_parameters"].get("gene_embeddings"):
        required["frozen_gene_metrics"] = frozen
    missing = [name for name, value in required.items() if not value]
    if missing:
        raise ValueError("checkpoint manifest cannot materialize E1; missing " + ", ".join(missing))
    command = [
        sys.executable,
        str(repo_root() / "scripts/ops/materialize_native_e1_bundle.py"),
        "--method", method,
        "--checkpoint-id", str(manifest["run_id"]),
        "--checkpoint", str(checkpoint_path),
        "--base-config", str(base_config),
        "--machine", args.machine or "local",
        "--machine-profile", str(profile),
        "--gpu", str(args.gpu if args.gpu is not None else 0),
        "--output-dir", str(output_dir / "bundle"),
        "--celltype-metrics", str(cell_metrics),
        "--gene-vocabulary-status", (
            "updated" if manifest["trainable_parameters"].get("gene_embeddings") else "frozen"
        ),
    ]
    if args.suite_profile == "full_e1" or requested_tasks & {"scib_lite", "ontology"}:
        command.extend(["--suite", "full_e1"])
    if "drug_sensitivity" in requested_tasks:
        requested_mode = args.scad_mode
        scad = evaluation.get("scad", {})
        if requested_mode == "auto":
            requested_mode = str(scad.get("default_protocol", ""))
        if requested_mode not in {"paired_frozen_decoder", "strict_validation_search"}:
            raise ValueError(
                "Drug Sensitivity requires an explicit SCAD policy. Set "
                "evaluation.scad.default_protocol or pass --scad-mode."
            )
        command.extend(["--scad-mode", requested_mode])
        if requested_mode == "paired_frozen_decoder":
            params_root = args.scad_frozen_params_root or scad.get("frozen_params_root")
            frozen_method = args.scad_frozen_method or scad.get("frozen_method")
            if not params_root or not frozen_method:
                raise ValueError(
                    "paired PT SCAD requires evaluation.scad.frozen_params_root and "
                    "evaluation.scad.frozen_method, or the corresponding CLI overrides."
                )
            params_filename = args.scad_frozen_params_filename or scad.get("params_filename", "best.json")
            command.extend([
                "--scad-frozen-params-root", str(params_root),
                "--scad-frozen-method", str(frozen_method),
                "--scad-frozen-params-filename", str(params_filename),
            ])
    if frozen:
        command.extend(["--frozen-gene-metrics", str(frozen)])
    if manifest["trainable_parameters"].get("gene_embeddings"):
        genept_targets = manifest.get("resources", {}).get("genept_targets")
        if not genept_targets:
            raise ValueError(
                "updated gene vocabulary requires resources.genept_targets for "
                "the reviewed token-to-symbol export adapter"
            )
        command.extend(["--genept-targets-dir", str(genept_targets)])
    subprocess.run(command, check=True, cwd=repo_root())
    return output_dir / "bundle" / "manifest.yaml"


def _materialize_geneformer_bundle(
    checkpoint_path: Path,
    manifest: dict,
    output_dir: Path,
    args: argparse.Namespace,
) -> Path:
    profile = args.machine_profile or manifest.get("provenance", {}).get("machine_profile")
    cell_metrics = manifest.get("evaluation", {}).get("celltype_metrics") or manifest.get("artifacts", {}).get("metrics")
    if not profile or not cell_metrics:
        raise ValueError("Geneformer E1 materialization requires machine profile and cell-type metrics")
    command = [
        sys.executable,
        str(repo_root() / "scripts/ops/materialize_geneformer_e1_bundle.py"),
        "--checkpoint-id", str(manifest["run_id"]),
        "--checkpoint", str(checkpoint_path),
        "--machine", args.machine or "local",
        "--machine-profile", str(profile),
        "--gpu", str(args.gpu if args.gpu is not None else 0),
        "--output-dir", str(output_dir / "bundle"),
        "--celltype-metrics", str(cell_metrics),
    ]
    subprocess.run(command, check=True, cwd=repo_root())
    return output_dir / "bundle" / "manifest.yaml"


def materialize_evaluation(args: argparse.Namespace) -> tuple[Path, Path]:
    root = repo_root()
    suite = load_evaluation_suite(args.suite_config)
    checkpoint_manifest = load_checkpoint_manifest(args.checkpoint_manifest)
    output_dir = args.output_dir or root / "results" / "runs" / "evaluation" / str(checkpoint_manifest["run_id"])
    output_dir.mkdir(parents=True, exist_ok=True)
    explicit = args.evaluation_manifest or checkpoint_manifest.get("evaluation", {}).get("manifest")
    if explicit:
        bundle_manifest_path = Path(str(explicit))
        if not bundle_manifest_path.is_absolute():
            bundle_manifest_path = root / bundle_manifest_path
    elif checkpoint_manifest["method"] in {"uce", "transcriptformer"}:
        bundle_manifest_path = _materialize_native_bundle(
            Path(str(checkpoint_manifest["selected_checkpoint"])), checkpoint_manifest, output_dir, args
        )
    elif checkpoint_manifest["method"] == "geneformer":
        bundle_manifest_path = _materialize_geneformer_bundle(
            Path(str(checkpoint_manifest["selected_checkpoint"])), checkpoint_manifest, output_dir, args
        )
    else:
        raise ValueError(f"unsupported checkpoint method: {checkpoint_manifest['method']}")
    bundle = load_mapping(bundle_manifest_path)
    filtered = filter_evaluation_manifest(
        bundle,
        _tasks(args, suite),
        embedding_resolutions=load_embedding_resolutions(args.from_embeddings),
    )
    filtered["evaluation_suite"] = {
        "schema": suite["schema"],
        "id": suite["id"],
        "source": str(args.suite_config),
        "profile": args.suite_profile,
    }
    selected_manifest = output_dir / "evaluation_manifest.yaml"
    dump_yaml(selected_manifest, filtered)
    return selected_manifest, output_dir


def run_command(args: argparse.Namespace) -> int:
    manifest, output_dir = materialize_evaluation(args)
    planner = [
        sys.executable,
        str(repo_root() / "scripts/ops/plan_checkpoint_evaluation.py"),
        str(manifest),
        "--output-dir", str(output_dir),
    ]
    result = subprocess.run(planner, check=False, cwd=repo_root())
    if result.returncode:
        return result.returncode
    plan = output_dir / "plan.json"
    if args.collect:
        command = [sys.executable, str(repo_root() / "scripts/results/collect_checkpoint_artifacts.py"), str(plan)]
        if args.allow_partial:
            command.append("--allow-partial")
        return subprocess.run(command, check=False, cwd=repo_root()).returncode
    if args.execute:
        if args.gpu is None:
            raise ValueError("--execute requires --gpu")
        checkpoint = load_checkpoint_manifest(args.checkpoint_manifest)
        pool = "geneformer" if checkpoint["method"] == "geneformer" else "large_gpu"
        script = (
            repo_root() / "scripts/ops/watch_checkpoint_evaluation.py"
            if args.watch
            else repo_root() / "scripts/ops/dispatch_checkpoint_evaluation.py"
        )
        command = [
            sys.executable,
            str(script),
            str(plan), "--pool", pool, "--gpu", str(args.gpu), "--execute",
        ]
        if args.watch:
            command.pop()  # The watcher always dispatches executable jobs itself.
            command.extend(["--poll-seconds", str(args.poll_seconds)])
        elif args.retry_failed:
            command.append("--retry-failed")
        return subprocess.run(command, check=False, cwd=repo_root()).returncode
    print(f"plan-only: {plan}")
    print("add --execute --gpu N to dispatch one runnable task, or --collect to collect")
    return 0


def status_command(args: argparse.Namespace) -> int:
    """Inspect a collected ledger against the scientific E1 coverage contract."""

    ledger_path = args.artifact_ledger.resolve()
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    view_path = args.view_config.resolve()
    report = build_evaluation_result_view_report(
        ledger, ledger_path, load_evaluation_result_view(view_path), view_path
    )
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        print(f"Wrote {args.output}")
    else:
        print(rendered, end="")
    return 0


def configure_parser(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="evaluate_command", required=True)
    run = commands.add_parser("run", help="materialize, plan, dispatch, or collect an evaluation")
    run.add_argument("checkpoint_manifest", type=Path)
    run.add_argument("--suite", choices=("e1",), default="e1")
    run.add_argument(
        "--suite-config", type=Path, default=default_suite_path(),
        help="versioned E1 task-coverage contract; default is the canonical scientific suite",
    )
    run.add_argument(
        "--suite-profile", default="table1_screening",
        help="named task subset declared by --suite-config (default: table1_screening)",
    )
    run.add_argument("--tasks", action="append", help="comma-separated E1 task names or aliases")
    run.add_argument(
        "--scad-mode",
        choices=("auto", "paired_frozen_decoder", "strict_validation_search"),
        default="auto",
        help="SCAD protocol; auto reads evaluation.scad from the checkpoint manifest.",
    )
    run.add_argument("--scad-frozen-params-root")
    run.add_argument("--scad-frozen-method")
    run.add_argument("--scad-frozen-params-filename")
    run.add_argument("--from-embeddings", type=Path, help="verified spore.embedding-artifacts.v1 manifest")
    run.add_argument("--evaluation-manifest", type=Path, help="explicit reviewed legacy evaluation manifest")
    run.add_argument("--machine")
    run.add_argument("--machine-profile")
    run.add_argument("--gpu", type=int)
    run.add_argument("--output-dir", type=Path)
    run.add_argument("--plan-only", action="store_true", help="materialize and plan without launching (default)")
    run.add_argument("--dry-run", action="store_true", help="alias for --plan-only")
    run.add_argument("--execute", action="store_true", help="dispatch one runnable task")
    run.add_argument(
        "--watch",
        action="store_true",
        help="continue dispatching this plan until every task completes or one fails",
    )
    run.add_argument("--poll-seconds", type=int, default=60, help="watcher polling interval")
    run.add_argument(
        "--retry-failed",
        action="store_true",
        help="reconcile exited workers and retry a failed task in the selected pool",
    )
    run.add_argument("--collect", action="store_true", help="materialize a checkpoint-local task artifact ledger")
    run.add_argument("--allow-partial", action="store_true")
    run.set_defaults(handler=run_command)

    status = commands.add_parser(
        "status",
        help="inspect task-artifact coverage and paper-source presence without promoting results",
    )
    status.add_argument("artifact_ledger", type=Path)
    status.add_argument(
        "--view-config", type=Path, default=default_result_view_path(),
        help="versioned scientific coverage view (default: canonical E1 Table-1 coverage)",
    )
    status.add_argument("--output", type=Path, help="optional JSON report path")
    status.set_defaults(handler=status_command)
