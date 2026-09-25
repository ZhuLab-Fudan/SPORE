#!/usr/bin/env python3
"""Materialize reviewed UCE or TF-Sapiens E1 evaluation YAMLs for a checkpoint.

This generator is intentionally narrow.  It reuses the native per-method
exporters and downstream task scripts, changing only checkpoint identity,
machine placement, and isolated output roots.  It does not normalize inputs,
construct vocabularies, or reinterpret frozen gene-vocabulary endpoints.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from string import Template
from typing import Any

import yaml


E1_TASKS = (
    "cell_type",
    "scib_lite",
    "ontology",
    "cancer_finder",
    "drug_sensitivity",
    "frogs_go",
    "frogs_tissue",
    "ugrn",
)

# The full historical E1 bundle is preserved for explicit requests.  The
# default development screen deliberately excludes embedding organization
# endpoints and does not silently start a costly SCAD hyperparameter search.
TABLE1_SCREENING_TASKS = (
    "cell_type",
    "cancer_finder",
    "drug_sensitivity",
    "frogs_go",
    "frogs_tissue",
    "ugrn",
)

ORGANIZATION_CONFIG_NAMES = (
    "aida_prepare",
    "pancreas_prepare",
    "ontology_export",
    "ontology",
    "scib_lite_export",
    "scib_lite",
)
ORGANIZATION_JOB_IDS = frozenset(ORGANIZATION_CONFIG_NAMES)
SCAD_DRUGS = ("Sorafenib", "NVP-TAE684", "PLX4720_451Lu", "Etoposide")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("uce", "transcriptformer"), required=True)
    parser.add_argument("--checkpoint-id", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--machine", default="local")
    parser.add_argument(
        "--machine-profile",
        type=Path,
        default=Path("src/config/machines/zhlab4090d.yaml"),
    )
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument(
        "--suite",
        choices=("table1_screening", "full_e1"),
        default="table1_screening",
        help=(
            "table1_screening is the only active E1 suite; full_e1 is retained "
            "as a rejected historical compatibility name."
        ),
    )
    parser.add_argument(
        "--tisch-dataset",
        help=(
            "Optional relative TISCH dataset stem (without _ensembl.h5ad) for a generated "
            "single-domain Cancer export shard. The shard shares the checkpoint-local "
            "TISCH root and never writes the global extraction sentinel."
        ),
    )
    parser.add_argument(
        "--tisch-output-root",
        help=(
            "Optional existing checkpoint-local TISCH root to share for a single-domain shard; "
            "only valid together with --tisch-dataset."
        ),
    )
    parser.add_argument(
        "--scad-mode",
        choices=("blocked", "paired_frozen_decoder", "strict_validation_search"),
        default="blocked",
        help=(
            "Fail closed by default. paired_frozen_decoder requires a verified "
            "frozen best.json ledger; strict_validation_search is only for a "
            "declared frozen-backbone search."
        ),
    )
    parser.add_argument("--scad-frozen-params-root", type=Path)
    parser.add_argument("--scad-frozen-method")
    parser.add_argument("--scad-frozen-params-filename", default="best.json")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Generated run-artifact directory (default: results/runs/evaluation/<checkpoint-id>/bundle).",
    )
    parser.add_argument(
        "--celltype-metrics",
        type=Path,
        required=True,
        help="Training-run metrics.json for the same checkpoint; cell type is not re-trained.",
    )
    parser.add_argument(
        "--frozen-gene-metrics",
        type=Path,
        help="Frozen Gene-GO/Gene-Tissue/UGRN result ledger, required only when the gene vocabulary is frozen.",
    )
    parser.add_argument(
        "--gene-vocabulary-status",
        choices=("frozen", "updated"),
        default="frozen",
        help="Use updated only when a reviewed method-specific gene-task adapter is available.",
    )
    parser.add_argument(
        "--genept-targets-dir",
        type=Path,
        help=(
            "Required for an updated TF-Sapiens vocabulary. The directory must "
            "contain the reviewed token_ids.npy/token_symbols.json GenePT map."
        ),
    )
    return parser.parse_args()


def yaml_text(value: dict[str, Any]) -> str:
    return yaml.safe_dump(value, sort_keys=False, allow_unicode=False)


def load_profile_env(profile_path: Path) -> dict[str, str]:
    """Resolve the small environment vocabulary needed by queue sentinels.

    Launch YAMLs intentionally retain ``${...}`` references so one YAML can be
    used on a reviewed machine profile.  Queue sentinels are different: the
    dispatcher calls ``ssh <host> test -f <path>`` and therefore needs a
    concrete remote path before dispatch.  Resolve only profile environment
    variables here; this is not a second configuration system.
    """
    profile = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    if not isinstance(profile, dict) or not isinstance(profile.get("env"), dict):
        raise ValueError(f"machine profile has no env mapping: {profile_path}")
    resolved = {str(key): str(value) for key, value in profile["env"].items()}
    for _ in range(len(resolved) + 1):
        expanded = {
            key: Template(value).safe_substitute(resolved)
            for key, value in resolved.items()
        }
        if expanded == resolved:
            return resolved
        resolved = expanded
    raise ValueError(f"could not resolve machine profile environment: {profile_path}")


def require_profile_capability(profile_path: Path, capability: str) -> None:
    """Fail before materialization when a task's asset contract is unavailable."""
    profile = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    capabilities = profile.get("capabilities", {}) if isinstance(profile, dict) else {}
    if capabilities.get(capability) is False:
        raise ValueError(
            f"{profile_path} declares {capability}: false; this E1 bundle needs that asset access"
        )


def concrete_sentinel(path: str, profile_env: dict[str, str]) -> str:
    value = Template(path).safe_substitute(profile_env)
    if "${" in value:
        raise ValueError(f"unresolved queue sentinel path: {path}")
    return value


def frozen_gene_snapshot(path: Path, method: str) -> dict[str, str]:
    """Snapshot the declared frozen baseline row for later bundle collection."""
    display_method = "TF-Sapiens" if method == "transcriptformer" else method.upper()
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    row = next(
        (
            candidate
            for candidate in rows
            if candidate.get("method") == display_method and candidate.get("setting") == "frozen"
        ),
        None,
    )
    if row is None:
        raise ValueError(
            f"could not find the frozen {display_method} row in {path}; "
            "pass the reviewed baseline matrix, not a partial result table"
        )
    return {
        key: str(row.get(key, ""))
        for key in ("gene_go", "gene_tissue", "ugrn")
    }


def launch_base(args: argparse.Namespace, run_id: str, suffix: str) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "machine": args.machine,
        "machine_profile": str(args.machine_profile),
        "gpu": str(args.gpu),
        # Put the role first: long checkpoint IDs otherwise truncate distinct
        # export/readout sessions to the same tmux name.
        "tmux_session": f"e1_{suffix}_{args.checkpoint_id}"[:70],
        "workdir": "${SPORE_ROOT}",
        "python": "/bin/bash",
        "env": {
            # Machine profiles provide SPORE_ROOT/SPORE_SRC/SPORE_NAS. Do not
            # redeclare a profile key as a self-reference here: that would
            # shadow the concrete profile value during Template expansion.
            "BENCH_ROOT": "${SPORE_NAS}/results/scfm_bench",
            "CHECKPOINT": str(args.checkpoint),
            "BASE_CONFIG": str(args.base_config),
            "CHECKPOINT_ID": args.checkpoint_id,
        },
    }


def add_logs(cfg: dict[str, Any], suffix: str) -> dict[str, Any]:
    run_id = cfg["run_id"]
    cfg.update(
        log=f"${{SPORE_NAS}}/results/scfm_bench/logs/{run_id}.log",
        time_log=f"${{SPORE_NAS}}/results/scfm_bench/logs/resources/{run_id}.time.txt",
        resource_log=f"${{SPORE_NAS}}/results/scfm_bench/logs/resources/{run_id}.gpu.csv",
        resource_interval_seconds=30,
    )
    return cfg


def native_paths(method: str, checkpoint_id: str) -> dict[str, str]:
    root = f"${{SPORE_NAS}}/results/scfm_bench/{method}/{checkpoint_id}"
    return {
        "root": root,
        "tisch": f"{root}/tisch",
        "scad": f"{root}/scad",
        "scad_paired": f"{root}/scad_paired_frozen_decoder",
        "aida": f"{root}/aida",
        "pancreas": f"{root}/pancreas_scib",
        # The in-process VREx task owns a flat domain/predictions.csv layout.
        # Keep it checkpoint-local with its upstream native exports instead of
        # preserving the retired SequencingCancerFinder wrapper hierarchy.
        "cancer": f"{root}/cancer_finder",
        "cancer_inputs": f"{root}/cancer_finder_inputs",
        "scib": f"${{SPORE_NAS}}/results/scfm_bench/spore_scib_lite/{method}/{checkpoint_id}",
        "ontology": f"${{SPORE_NAS}}/results/scfm_bench/scgraph_ontology/{method}/{checkpoint_id}",
        "scad_search": f"${{SPORE_NAS}}/results/scfm_bench/scad_strict_hparam_selection_v3/{method}_{checkpoint_id}",
        "gene_embeddings": f"${{SPORE_NAS}}/results/scfm_bench/frogs_gene_embs/{method}/{checkpoint_id}",
        "frogs": f"${{SPORE_NAS}}/results/scfm_bench/frogs/{method}/{checkpoint_id}",
        "ugrn": f"${{SPORE_NAS}}/ugrn/results/{method}_{checkpoint_id}",
        "ugrn_features": f"${{SPORE_NAS}}/ugrn/features/{method}_{checkpoint_id}",
    }


def updated_gene_model_name(method: str, checkpoint_id: str) -> str:
    """Return the stable model stem shared by gene-vector downstream tasks."""
    return f"{method}_{checkpoint_id}"


def build_updated_gene_tasks(
    args: argparse.Namespace, paths: dict[str, str]
) -> dict[str, dict[str, Any]]:
    """Create real gene-task jobs for a post-training run with updated tokens.

    Only TF-Sapiens is supported today because it has an audited token-to-symbol
    map from GenePT preparation. Other updated vocabularies remain rejected
    instead of receiving copied frozen gene results.
    """
    if args.method != "transcriptformer":
        raise ValueError(
            "No reviewed updated-vocabulary gene-task adapter exists for "
            f"{args.method}; refusing to copy frozen Gene-GO/Gene-Tissue/UGRN values."
        )
    if args.genept_targets_dir is None:
        raise ValueError("--genept-targets-dir is required for updated TF-Sapiens vocabularies")

    prefix = f"e1_{args.method}_{args.checkpoint_id}"
    model_name = updated_gene_model_name(args.method, args.checkpoint_id)
    gene_csv = f"{paths['gene_embeddings']}/gene_vec_{model_name}.csv"
    report = f"{paths['gene_embeddings']}/extraction_report.json"
    configs: dict[str, dict[str, Any]] = {}

    export = launch_base(args, f"{prefix}_gene_export", "geneexport")
    export["python"] = "${TF_PYTHON}"
    export["env"].update(
        GENE_EMBEDDING_ROOT=paths["gene_embeddings"],
        GENEPT_TARGETS_DIR=str(args.genept_targets_dir),
        GENE_MODEL_NAME=model_name,
    )
    export["command"] = [
        "scripts/benchmark/tasks/frogs/extract_gene_embeddings.py",
        "--weights-root", "${SPORE_NAS}/baseline_weights",
        "--output-dir", "${GENE_EMBEDDING_ROOT}",
        "--models", "transcriptformer_pt",
        "--transcriptformer-posttrain-checkpoint", "${CHECKPOINT}",
        "--transcriptformer-genept-targets", "${GENEPT_TARGETS_DIR}",
        "--transcriptformer-output-name", "${GENE_MODEL_NAME}",
        "--report", report,
    ]
    export["notes"] = (
        "Exports the trainable TF-Sapiens vocabulary from the exact PT checkpoint; "
        "never substitutes frozen static ESM vectors."
    )
    configs["gene_embedding_export"] = add_logs(export, "geneexport")

    frogs = launch_base(args, f"{prefix}_frogs", "frogs")
    frogs["python"] = "${SPORE_ROOT}/.venv/bin/python"
    frogs["env"].update(GENE_EMBEDDING_ROOT=paths["gene_embeddings"], GENE_MODEL_NAME=model_name)
    frogs["command"] = [
        "scripts/benchmark/tasks/frogs/run_gene_tasks.py",
        "--frogs-root", "Packages/scFM-Bench/FRoGS",
        "--gene-emb-dir", "${GENE_EMBEDDING_ROOT}",
        "--output-dir", paths["frogs"],
        "--include-model", "${GENE_MODEL_NAME}",
        "--seeds", "0", "1", "2", "3", "4",
    ]
    frogs["notes"] = "Shared fixed RF Gene-GO/Gene-Tissue readout for the exported PT token vectors."
    configs["frogs"] = add_logs(frogs, "frogs")

    ugrn = launch_base(args, f"{prefix}_ugrn", "ugrn")
    ugrn["python"] = "${SPORE_ROOT}/.venv/bin/python"
    ugrn["env"].update(GENE_MODEL_NAME=model_name, GENE_EMBEDDING_CSV=gene_csv)
    ugrn["command"] = [
        "scripts/benchmark/tasks/grn/run_ugrn_baseline_emb.py",
        "--genelink-root", "${SPORE_NAS}/ugrn/Benchmark_Dataset",
        "--gene-embedding-csv", "${GENE_EMBEDDING_CSV}",
        "--gene-id-map", "Packages/scFM-Bench/FRoGS/data/gene_id2symbol.csv",
        "--model-name", "${GENE_MODEL_NAME}",
        "--output-dir", paths["ugrn"],
        "--feature-dir", paths["ugrn_features"],
        "--benchmark", "all",
        "--dataset", "all",
        "--train-source", "STRING:hESC",
        "--runs", "1",
        "--epochs", "50",
        "--batch-size", "128",
        "--pair-mode", "sum",
        "--pos-neg-ratio", "1.0",
        "--eval-scope", "paper_non_hesc",
        "--no-save-features",
        "--device", "cuda",
    ]
    ugrn["notes"] = "Paper-aligned UGRN Baseline-Emb from the exact updated TF-Sapiens vocabulary."
    configs["ugrn"] = add_logs(ugrn, "ugrn")
    return configs


def build_native_exports(args: argparse.Namespace, paths: dict[str, str]) -> dict[str, dict[str, Any]]:
    method = args.method
    package_var = "UCE_PYTHON" if method == "uce" else "TF_PYTHON"
    prefix = f"e1_{method}_{args.checkpoint_id}"
    configs: dict[str, dict[str, Any]] = {}

    tisch = launch_base(args, f"{prefix}_tisch_export", "tisch")
    tisch["env"].update(PYTHON_BIN=f"${{{package_var}}}", OUTPUT_ROOT=paths["tisch"])
    if args.tisch_dataset:
        if method != "transcriptformer":
            raise ValueError("--tisch-dataset shard generation is currently reviewed only for transcriptformer")
        if args.tisch_output_root is None:
            raise ValueError("--tisch-output-root is required for a shared TISCH shard")
        tisch["env"]["TISCH_DATASET"] = args.tisch_dataset
        tisch["env"]["OUTPUT_ROOT"] = args.tisch_output_root
        tisch["command"] = ["scripts/benchmark/transcriptformer/cancer_finder/run_posttrain_tisch_shard.sh"]
        tisch["notes"] = (
            "Native single-domain TISCH export shard; shares the checkpoint-local output root "
            "with the primary queue and intentionally does not write TISCH_EXTRACTION_COMPLETE.json."
        )
    else:
        tisch["command"] = [f"scripts/benchmark/{method}/cancer_finder/run_posttrain_tisch.sh"]
        tisch["notes"] = "Native TISCH export; only the PT checkpoint and isolated output root vary."
    configs["cancer_finder_export"] = add_logs(tisch, "tisch")

    cancer = launch_base(args, f"{prefix}_cancer_finder", "cancer")
    cancer["env"].update(
        EMBEDDING_ROOT=paths["tisch"],
        TISCH_INPUT_ROOT="${BENCH_ROOT}/transcriptformer_inputs/tisch" if method == "transcriptformer" else "${BENCH_ROOT}/tisch_h5ad",
        INPUT_DIR=paths["cancer_inputs"],
        INPUT_FEATURES="UCE" if method == "uce" else "TF-Sapiens",
        OUTPUT_ROOT=paths["cancer"],
        LOG_PREFIX=f"cancerfinder_{method}_{args.checkpoint_id}",
        PYTHON_BIN="${SPORE_ROOT}/.venv/bin/python",
        # The reviewed fixed VREx implementation is in src/spore and runs in
        # the maintained project environment; scFM-Bench has no supported
        # standalone virtualenv on all worker machines.
        VREX_PYTHON="${SPORE_ROOT}/.venv/bin/python",
        GENE_NUM="1280" if method == "uce" else "2048",
    )
    cancer["command"] = [
        "-c",
        "set -euo pipefail; "
        'while [[ "$(find "$EMBEDDING_ROOT" -type f -path \'*/model_outputs/cell_emb.npy\' 2>/dev/null | wc -l)" -lt 10 ]]; do sleep 60; done; '
        '"$PYTHON_BIN" "$SPORE_ROOT/scripts/benchmark/tasks/cancer_finder/prepare_tisch_inputs.py" '
        '--embedding-root "$EMBEDDING_ROOT" --input-root "$TISCH_INPUT_ROOT" --output-dir "$INPUT_DIR" '
        '--embedding-key "$INPUT_FEATURES" --label-col "Celltype (malignancy)" '
        '--malignant-value "Malignant cells" --report "$INPUT_DIR/prepare_report.json"; '
        '"$VREX_PYTHON" "$SPORE_ROOT/scripts/benchmark/tasks/cancer_finder/run_vrex_hparam.py" '
        '--input-dir "$INPUT_DIR" --output-dir "$OUTPUT_ROOT" '
        '--embedding-key "$INPUT_FEATURES" --mode fixed --preset historical --device cuda:0',
    ]
    cancer["notes"] = (
        "Wait for ten native TISCH artifacts, prepare compact inputs once, then run the "
        "reviewed GPU-resident in-process VREx fixed-decoder contract. Do not use the "
        "legacy SequencingCancerFinder train.py wrapper."
    )
    configs["cancer_finder"] = add_logs(cancer, "cancer")

    if args.scad_mode == "blocked":
        return configs

    scad = launch_base(args, f"{prefix}_scad_export", "scad")
    scad["env"].update(PYTHON_BIN=f"${{{package_var}}}", OUTPUT_ROOT=paths["scad"])
    if method == "uce":
        scad["env"].update(WORK_ROOT="${BENCH_ROOT}/uce_work/scad")
    scad["command"] = [f"scripts/benchmark/{method}/scad/run_posttrain_native_batch.sh"]
    scad["notes"] = "Native four-drug Source/Target export; preserves the model-specific input contract."
    configs["drug_sensitivity_export"] = add_logs(scad, "scad")

    if args.scad_mode == "paired_frozen_decoder":
        if args.scad_frozen_params_root is None or not args.scad_frozen_method:
            raise ValueError(
                "paired_frozen_decoder requires --scad-frozen-params-root and --scad-frozen-method"
            )
        paired_names: list[str] = []
        for drug in SCAD_DRUGS:
            slug = drug.lower().replace("-", "_")
            name = f"drug_sensitivity_{slug}"
            paired = launch_base(args, f"{prefix}_scad_paired_{slug}", f"scad{slug}")
            paired["env"].update(
                # Geneformer venv is the reviewed SCAD readout environment on
                # workers: it carries numpy/pandas/sklearn and Optuna.  The
                # package-local scFM-Bench venv is intentionally not assumed
                # to be complete on every worker.
                PYTHON_BIN="${SPORE_ROOT}/Packages/Geneformer/.venv/bin/python",
                SCAD_ROOT="${SPORE_ROOT}/Packages/scFM-Bench/DrugSensitivity",
                METHOD=f"{method}_{args.checkpoint_id}",
                UPSTREAM_SOFTWARE=f"{method}_{args.checkpoint_id}",
                EMB_ROOT=paths["scad"],
                CKPT_NAME=args.checkpoint_id,
                PARAMS_ROOT=str(args.scad_frozen_params_root),
                FROZEN_METHOD=args.scad_frozen_method,
                PARAMS_FILENAME=args.scad_frozen_params_filename,
                OUTPUT_ROOT=paths["scad_paired"],
            )
            paired["command"] = [
                "-c",
                f'bash "$SPORE_ROOT/scripts/benchmark/tasks/scad_baseline/run_frozen_decoder_transfer.sh" "{drug}"',
            ]
            paired["notes"] = (
                "Paired PT SCAD readout using the explicitly declared frozen "
                "backbone's validation-selected per-drug decoder."
            )
            configs[name] = add_logs(paired, f"scad{slug}")
            paired_names.append(name)

        collect = launch_base(args, f"{prefix}_scad_paired_collect", "scadcollect")
        collect["env"].update(PAIRED_ROOT=paths["scad_paired"])
        collect["command"] = [
            "-c",
            '"$SPORE_ROOT/.venv/bin/python" "$SPORE_ROOT/scripts/ops/write_scad_paired_completion_sentinel.py" '
            '--input-root "$PAIRED_ROOT" --output "$PAIRED_ROOT/SCAD_EVALUATION_COMPLETE.json"',
        ]
        collect["notes"] = "Collect four successful paired SCAD results into one macro-AUC sentinel."
        configs["drug_sensitivity"] = add_logs(collect, "scadcollect")
        return configs

    strict = launch_base(args, f"{prefix}_scad_strict", "scadstrict")
    strict["env"].update(
        # The scFM-Bench checkout does not provide a complete runtime on every
        # worker (some mirrors contain the package directory but an empty
        # .venv).  The reviewed strict readout only needs numpy/pandas/
        # sklearn/Optuna, which are supplied by the machine profile's
        # explicitly validated SCAD runtime.  Refer to the profile variable
        # so generated YAML remains portable and does not silently select an
        # empty or incomplete package venv.
        PYTHON_BIN="${SCAD_PYTHON}",
        SEARCH_PYTHON="${SCAD_PYTHON}",
        EMB_ROOT=paths["scad"],
        CKPT_NAME=args.checkpoint_id,
        UPSTREAM_SOFTWARE=f"{method}_{args.checkpoint_id}",
        OUTPUT_ROOT="${SPORE_NAS}/results/scfm_bench/scad_strict_hparam_selection_v3",
        LOG_ROOT="${SPORE_NAS}/results/scfm_bench/logs/scad_strict_hparam_selection_v3",
        N_TRIALS="25",
        SELECTION_METRIC="val_auc",
    )
    strict["command"] = [
        "-c",
        "set -euo pipefail; "
        'while [[ "$(find "$EMB_ROOT" -type f -path \'*/model_outputs/cell_emb.npy\' 2>/dev/null | wc -l)" -lt 8 ]]; do sleep 60; done; '
        'bash "$SPORE_ROOT/scripts/benchmark/tasks/scad_baseline/run_strict_hparam_method_batch.sh" '
        f"{method}_{args.checkpoint_id} {args.checkpoint_id}; "
        '"${SPORE_ROOT}/.venv/bin/python" "$SPORE_ROOT/scripts/ops/write_scad_completion_sentinel.py" '
        f'--results-root "$OUTPUT_ROOT" --method "{method}_{args.checkpoint_id}" '
        f'--output "${{SPORE_NAS}}/results/scfm_bench/scad_strict_hparam_selection_v3/'
        f"{method}_{args.checkpoint_id}/SCAD_EVALUATION_COMPLETE.json\"",
    ]
    strict["notes"] = "Formal SCAD: four drugs x 25 trials, selected only by validation AUC."
    configs["drug_sensitivity"] = add_logs(strict, "scadstrict")
    return configs


def build_organization_exports(
    args: argparse.Namespace, paths: dict[str, str]
) -> dict[str, dict[str, Any]]:
    """Materialize reviewed AIDA and pancreas export/readout paths.

    UCE needs its native sentence-preparation artifact before a PT checkpoint
    can be forwarded; TF-Sapiens uses its recorded raw/prepared h5ad contract.
    The model-specific exporter remains authoritative in both cases.
    """
    method = args.method
    prefix = f"e1_{method}_{args.checkpoint_id}"
    raw_root = "${SPORE_NAS}/scfm_bench_zenodo_17054467_extracted/data/datasets"
    aida_raw = f"{raw_root}/AIDA_v2_new.h5ad"
    pancreas_raw = f"{raw_root}/pancreas_scib.h5ad"
    configs: dict[str, dict[str, Any]] = {}

    def native_export(name: str, input_h5ad: str, output_dir: str, extra: list[str]) -> dict[str, Any]:
        cfg = launch_base(args, f"{prefix}_{name}_export", name)
        cfg["python"] = "${UCE_PYTHON}" if method == "uce" else "${TF_PYTHON}"
        exporter_module = {
            "uce": "spore.backbones.extraction.uce_posttrain",
            "transcriptformer": "spore.backbones.extraction.transcriptformer_posttrain",
        }[method]
        cfg["command"] = [
            "-m",
            exporter_module,
            "--config", "${BASE_CONFIG}",
            "--input-h5ad", input_h5ad,
            "--output-dir", output_dir,
            "--posttrain-checkpoint", "${CHECKPOINT}",
            *extra,
        ]
        cfg["env"].update(OUTPUT_DIR=output_dir)
        return add_logs(cfg, name)

    if method == "uce":
        for name, source, work in (
            ("aida", aida_raw, f"{paths['root']}/aida_work"),
            ("pancreas", pancreas_raw, f"{paths['root']}/pancreas_work"),
        ):
            prep = launch_base(args, f"{prefix}_{name}_prepare", f"{name}prep")
            prep["env"].update(UCE_ROOT="${SPORE_ROOT}/Packages/UCE", PYTHON_BIN="${UCE_PYTHON}")
            prep["command"] = [
                f"scripts/benchmark/uce/extract/run_sporebench_artifact.sh",
                source,
                f"{work}/frozen_preparation_artifact",
                work,
                "8",
            ]
            prep["notes"] = "Native UCE preparation prerequisite; its frozen embedding side-product is isolated and never collected as PT evidence."
            configs[f"{name}_prepare"] = add_logs(prep, f"{name}prep")
        configs["ontology_export"] = native_export(
            "aida", f"{paths['root']}/aida_work/input_gene_symbols_uce_adata.h5ad", paths["aida"],
            ["--work-dir", f"{paths['root']}/aida_work"],
        )
        configs["scib_lite_export"] = native_export(
            "pancreas", f"{paths['root']}/pancreas_work/input_gene_symbols_uce_adata.h5ad", paths["pancreas"],
            ["--work-dir", f"{paths['root']}/pancreas_work"],
        )
    else:
        configs["ontology_export"] = native_export(
            "aida", aida_raw, paths["aida"], ["--gene-col-name", "feature_id"],
        )
        configs["scib_lite_export"] = native_export(
            "pancreas", "${BENCH_ROOT}/transcriptformer_inputs/pancreas_scib_ensembl.h5ad", paths["pancreas"],
            ["--gene-col-name", "feature_id"],
        )

    ontology = launch_base(args, f"{prefix}_ontology", "ontology")
    ontology["python"] = "${SPORE_ROOT}/.venv/bin/python"
    ontology["command"] = [
        "scripts/benchmark/tasks/ontology/run_preservation.py",
        "--adata", aida_raw,
        "--embedding-file", f"{paths['aida']}/model_outputs/cell_emb.npy",
        "--metadata-csv", f"{paths['aida']}/model_outputs/adata_obs.csv",
        "--output-dir", paths["ontology"],
        "--dataset-name", "AIDA_v2_new",
        "--model-name", f"{method}-{args.checkpoint_id}",
        "--count-reference-csv", "${SPORE_ROOT}/Packages/scFM-Bench/scGraph/reference_graph/AIDA_v2_new/concensus_df_count.csv",
        "--pca-reference-csv", "${SPORE_ROOT}/Packages/scFM-Bench/scGraph/reference_graph/AIDA_v2_new/concensus_df_pca.csv",
        "--cl-owl", "${SPORE_NAS}/assets/scfm_bench/cell_taxonomy/cl.owl",
        "--celltype-relationship-json", "${SPORE_NAS}/assets/scfm_bench/cell_taxonomy/celltype_relationship.json",
        "--method-variant", "spore_cl_dag_shortest_path",
    ]
    configs["ontology"] = add_logs(ontology, "ontology")

    scib = launch_base(args, f"{prefix}_scib_lite", "scib")
    scib["python"] = "${SPORE_ROOT}/.venv/bin/python"
    scib["command"] = [
        "scripts/benchmark/tasks/scib_lite/run_embedding.py",
        "--adata", pancreas_raw,
        "--embedding-file", f"{paths['pancreas']}/model_outputs/cell_emb.npy",
        "--metadata-csv", f"{paths['pancreas']}/model_outputs/adata_obs.csv",
        "--output-dir", paths["scib"],
        "--dataset-name", "pancreas_scib",
        "--model-name", f"{method}-{args.checkpoint_id}",
    ]
    configs["scib_lite"] = add_logs(scib, "scib")
    return configs


def scad_job_entries(
    args: argparse.Namespace,
    configs: dict[str, dict[str, Any]],
    written: dict[str, Path],
    paths: dict[str, str],
    sentinel: Any,
    rel: Any,
) -> list[dict[str, Any]]:
    """Return only the reviewed SCAD dependency graph for this bundle."""
    if args.scad_mode == "blocked":
        return []
    entries = [{
        "id": "drug_sensitivity_export",
        "pool": "large_gpu",
        "launch_yaml": rel(written["drug_sensitivity_export"]),
        "machine": args.machine,
        "gpu": args.gpu,
        "tmux_session": configs["drug_sensitivity_export"]["tmux_session"],
        "completion_sentinel": sentinel(f"{paths['scad']}/Sorafenib/Target/model_outputs/cell_emb.npy"),
    }]
    if args.scad_mode == "strict_validation_search":
        entries.append({
            "id": "drug_sensitivity",
            "pool": "large_gpu",
            "launch_yaml": rel(written["drug_sensitivity"]),
            "machine": args.machine,
            "gpu": args.gpu,
            "tmux_session": configs["drug_sensitivity"]["tmux_session"],
            "completion_sentinel": sentinel(f"{paths['scad_search']}/SCAD_EVALUATION_COMPLETE.json"),
            "depends_on": ["drug_sensitivity_export"],
        })
        return entries

    paired_ids: list[str] = []
    for drug in SCAD_DRUGS:
        slug = drug.lower().replace("-", "_")
        name = f"drug_sensitivity_{slug}"
        paired_ids.append(name)
        entries.append({
            "id": name,
            "pool": "large_gpu",
            "launch_yaml": rel(written[name]),
            "machine": args.machine,
            "gpu": args.gpu,
            "tmux_session": configs[name]["tmux_session"],
            "completion_sentinel": sentinel(f"{paths['scad_paired']}/{drug}/result.json"),
            "depends_on": ["drug_sensitivity_export"],
        })
    entries.append({
        "id": "drug_sensitivity",
        "pool": "large_gpu",
        "launch_yaml": rel(written["drug_sensitivity"]),
        "machine": args.machine,
        "gpu": args.gpu,
        "tmux_session": configs["drug_sensitivity"]["tmux_session"],
        "completion_sentinel": sentinel(f"{paths['scad_paired']}/SCAD_EVALUATION_COMPLETE.json"),
        "depends_on": paired_ids,
    })
    return entries


def write_bundle(args: argparse.Namespace) -> Path:
    if args.suite == "full_e1":
        raise ValueError(
            "full_e1 is retired: scIB-lite and embedding Ontology are excluded "
            "from E1 and cannot be materialized or scheduled"
        )
    output_dir = args.output_dir or Path("results/runs/evaluation") / args.checkpoint_id / "bundle"
    output_dir.mkdir(parents=True, exist_ok=True)
    # TISCH source h5ads, native exports, and fixed-decoder results are all
    # NAS-backed.  A worker such as local must first receive a reviewed
    # compact staged bundle rather than being handed this native path.
    require_profile_capability(args.machine_profile, "nas")
    paths = native_paths(args.method, args.checkpoint_id)
    profile_env = load_profile_env(args.machine_profile)
    if args.scad_mode != "blocked" and not profile_env.get("SCAD_PYTHON"):
        raise ValueError(
            f"{args.machine_profile} must declare a validated SCAD_PYTHON runtime "
            "before a Drug Sensitivity bundle can be materialized"
        )
    sentinel = lambda value: concrete_sentinel(value, profile_env)
    configs = build_native_exports(args, paths)
    # Build these descriptors so the historical full-E1 manifest remains
    # structurally identical. They are removed from a screening bundle below.
    configs.update(build_organization_exports(args, paths))
    gene_snapshot: dict[str, str] | None = None
    if args.gene_vocabulary_status == "frozen":
        if args.frozen_gene_metrics is None:
            raise ValueError("--frozen-gene-metrics is required for a frozen gene vocabulary")
        gene_snapshot = frozen_gene_snapshot(args.frozen_gene_metrics, args.method)
    else:
        configs.update(build_updated_gene_tasks(args, paths))
    written: dict[str, Path] = {}
    for name, config in configs.items():
        path = output_dir / f"{name}.yaml"
        path.write_text(yaml_text(config), encoding="utf-8")
        written[name] = path

    rel = lambda path: str(path.relative_to(Path.cwd())) if path.is_relative_to(Path.cwd()) else str(path)
    required_tasks = list(E1_TASKS if args.suite == "full_e1" else TABLE1_SCREENING_TASKS)
    if args.scad_mode == "blocked":
        required_tasks.remove("drug_sensitivity")

    manifest = {
        "schema": "spore.native-e1-bundle.v1",
        "checkpoint_id": args.checkpoint_id,
        "method": args.method,
        "checkpoint_path": str(args.checkpoint),
        "machine_profile": str(args.machine_profile),
        "machine": args.machine,
        "suite": args.suite,
        "required_tasks": required_tasks,
        "tasks": [
            {
                "id": "cell_type",
                "resolution": "existing_artifact",
                "source": str(args.celltype_metrics),
                "notes": "Training metrics and compact predictions are the checkpoint's cell-type endpoint; no second head is trained.",
            },
            *(
                [{
                    "id": "drug_sensitivity",
                    "resolution": "produced_by_job",
                    "produced_by": "drug_sensitivity",
                    "source": f"{paths['scad_paired']}/SCAD_EVALUATION_COMPLETE.json",
                    "notes": "Paired frozen-decoder transfer; exact frozen best.json sources are retained per drug.",
                }]
                if args.scad_mode == "paired_frozen_decoder"
                else []
            ),
            *(
                [
                    {
                        "id": "frogs_go",
                        "resolution": "frozen_vocabulary_invariant",
                        "source": str(args.frozen_gene_metrics),
                        "value": gene_snapshot["gene_go"],
                    },
                    {
                        "id": "frogs_tissue",
                        "resolution": "frozen_vocabulary_invariant",
                        "source": str(args.frozen_gene_metrics),
                        "value": gene_snapshot["gene_tissue"],
                    },
                    {
                        "id": "ugrn",
                        "resolution": "frozen_vocabulary_invariant",
                        "source": str(args.frozen_gene_metrics),
                        "value": gene_snapshot["ugrn"],
                    },
                ]
                if gene_snapshot is not None
                else [
                    {
                        "id": "frogs_go",
                        "resolution": "produced_by_job",
                        "produced_by": "frogs",
                        "source": f"{paths['frogs']}/scfm_bench_frogs_gene_tasks_summary.csv",
                    },
                    {
                        "id": "frogs_tissue",
                        "resolution": "produced_by_job",
                        "produced_by": "frogs",
                        "source": f"{paths['frogs']}/scfm_bench_frogs_gene_tasks_summary.csv",
                    },
                    {
                        "id": "ugrn",
                        "resolution": "produced_by_job",
                        "produced_by": "ugrn",
                        "source": f"{paths['ugrn']}/ugrn_baseline_emb_{updated_gene_model_name(args.method, args.checkpoint_id)}_summary.csv",
                    },
                ]
            ),
        ],
        "jobs": [
            {
                "id": "cancer_finder_export",
                "pool": "large_gpu",
                "launch_yaml": rel(written["cancer_finder_export"]),
                "machine": args.machine,
                "gpu": args.gpu,
                "tmux_session": configs["cancer_finder_export"]["tmux_session"],
                "completion_sentinel": sentinel(f"{paths['tisch']}/TISCH_EXTRACTION_COMPLETE.json"),
            },
            {
                "id": "cancer_finder",
                "pool": "large_gpu",
                "launch_yaml": rel(written["cancer_finder"]),
                "machine": args.machine,
                "gpu": args.gpu,
                "tmux_session": configs["cancer_finder"]["tmux_session"],
                "completion_sentinel": sentinel(f"{paths['cancer']}/fixed_summary.json"),
                "depends_on": ["cancer_finder_export"],
            },
            *scad_job_entries(args, configs, written, paths, sentinel, rel),
            *(
                []
                if gene_snapshot is not None
                else [
                    {
                        "id": "gene_embedding_export",
                        "pool": "large_gpu",
                        "launch_yaml": rel(written["gene_embedding_export"]),
                        "machine": args.machine,
                        "gpu": args.gpu,
                        "tmux_session": configs["gene_embedding_export"]["tmux_session"],
                        "completion_sentinel": sentinel(
                            f"{paths['gene_embeddings']}/gene_vec_{updated_gene_model_name(args.method, args.checkpoint_id)}.csv"
                        ),
                    },
                    {
                        "id": "frogs",
                        "pool": "large_gpu",
                        "launch_yaml": rel(written["frogs"]),
                        "machine": args.machine,
                        "gpu": args.gpu,
                        "tmux_session": configs["frogs"]["tmux_session"],
                        "completion_sentinel": sentinel(
                            f"{paths['frogs']}/scfm_bench_frogs_gene_tasks_summary.csv"
                        ),
                        "depends_on": ["gene_embedding_export"],
                    },
                    {
                        "id": "ugrn",
                        "pool": "large_gpu",
                        "launch_yaml": rel(written["ugrn"]),
                        "machine": args.machine,
                        "gpu": args.gpu,
                        "tmux_session": configs["ugrn"]["tmux_session"],
                        "completion_sentinel": sentinel(
                            f"{paths['ugrn']}/ugrn_baseline_emb_{updated_gene_model_name(args.method, args.checkpoint_id)}_manifest.json"
                        ),
                        "depends_on": ["gene_embedding_export"],
                    },
                ]
            ),
            *(
                [
                    {
                        "id": "aida_prepare",
                        "pool": "large_gpu",
                        "launch_yaml": rel(written["aida_prepare"]),
                        "machine": args.machine,
                        "gpu": args.gpu,
                        "tmux_session": configs["aida_prepare"]["tmux_session"],
                        "completion_sentinel": sentinel(f"{paths['root']}/aida_work/input_gene_symbols_uce_adata.h5ad"),
                    },
                    {
                        "id": "pancreas_prepare",
                        "pool": "large_gpu",
                        "launch_yaml": rel(written["pancreas_prepare"]),
                        "machine": args.machine,
                        "gpu": args.gpu,
                        "tmux_session": configs["pancreas_prepare"]["tmux_session"],
                        "completion_sentinel": sentinel(f"{paths['root']}/pancreas_work/input_gene_symbols_uce_adata.h5ad"),
                    },
                ]
                if args.method == "uce"
                else []
            ),
            {
                "id": "ontology_export",
                "pool": "large_gpu",
                "launch_yaml": rel(written["ontology_export"]),
                "machine": args.machine,
                "gpu": args.gpu,
                "tmux_session": configs["ontology_export"]["tmux_session"],
                "completion_sentinel": sentinel(f"{paths['aida']}/model_outputs/cell_emb.npy"),
                "depends_on": ["aida_prepare"] if args.method == "uce" else [],
            },
            {
                "id": "ontology",
                "pool": "large_gpu",
                "launch_yaml": rel(written["ontology"]),
                "machine": args.machine,
                "gpu": args.gpu,
                "tmux_session": configs["ontology"]["tmux_session"],
                "completion_sentinel": sentinel(f"{paths['ontology']}/metrics.json"),
                "depends_on": ["ontology_export"],
            },
            {
                "id": "scib_lite_export",
                "pool": "large_gpu",
                "launch_yaml": rel(written["scib_lite_export"]),
                "machine": args.machine,
                "gpu": args.gpu,
                "tmux_session": configs["scib_lite_export"]["tmux_session"],
                "completion_sentinel": sentinel(f"{paths['pancreas']}/model_outputs/cell_emb.npy"),
                "depends_on": ["pancreas_prepare"] if args.method == "uce" else [],
            },
            {
                "id": "scib_lite",
                "pool": "large_gpu",
                "launch_yaml": rel(written["scib_lite"]),
                "machine": args.machine,
                "gpu": args.gpu,
                "tmux_session": configs["scib_lite"]["tmux_session"],
                "completion_sentinel": sentinel(f"{paths['scib']}/metrics.json"),
                "depends_on": ["scib_lite_export"],
            },
        ],
        "paths": paths,
        "collector": {
            "machine": "localhost",
            "command": [
                "uv",
                "run",
                "python",
                "scripts/ops/collect_native_e1_bundle.py",
                str(output_dir / "manifest.yaml"),
            ],
            "notes": "Write a checkpoint-specific E1 ledger; promotion to the representative matrix remains explicit.",
        },
    }
    if args.suite != "full_e1":
        manifest["jobs"] = [
            job for job in manifest["jobs"] if job["id"] not in ORGANIZATION_JOB_IDS
        ]
        for name in ORGANIZATION_CONFIG_NAMES:
            path = written.get(name)
            if path is not None:
                path.unlink()
        # Do not leave retired organization paths in an active manifest: the
        # scheduler and audit tools should see only the six E1 task contract.
        for key in ("aida", "pancreas", "scib", "ontology"):
            manifest["paths"].pop(key, None)
    manifest_path = output_dir / "manifest.yaml"
    manifest_path.write_text(yaml_text(manifest), encoding="utf-8")
    return manifest_path


def main() -> int:
    args = parse_args()
    manifest = write_bundle(args)
    print(f"Wrote {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
