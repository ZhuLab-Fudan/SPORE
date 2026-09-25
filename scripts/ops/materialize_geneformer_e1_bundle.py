#!/usr/bin/env python3
"""Materialize the reviewed Geneformer E1 adapters for one checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path
from string import Template
from typing import Any

from spore.runtime.task_catalog import E1_TASKS
from spore.runtime.config import dump_yaml, load_machine_profile


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-id", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--machine", default="local")
    parser.add_argument("--machine-profile", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--celltype-metrics", type=Path, required=True)
    return parser.parse_args()


def expand(path: str, env: dict[str, str]) -> str:
    value = Template(path).safe_substitute(env)
    if "${" in value:
        raise ValueError(f"unresolved sentinel path: {path}")
    return value


def main() -> int:
    args = parse_args()
    profile = load_machine_profile(args.machine_profile)
    env = {str(key): str(value) for key, value in profile["env"].items()}
    root = "${SPORE_ROOT}"
    nas = "${SPORE_NAS}"
    run = args.checkpoint_id
    checkpoint_dir = str(args.checkpoint.parent)
    artifact_root = f"{nas}/results/scfm_bench/geneformer/{run}"
    hf_dir = f"{artifact_root}/hf_model"
    tisch = f"{artifact_root}/tisch"
    scad = f"{artifact_root}/scad"
    aida = f"{artifact_root}/aida"
    pancreas = f"{artifact_root}/pancreas_scib"
    cancer = f"{nas}/results/scfm_bench/cancerfinder/geneformer/{run}"
    ontology = f"{nas}/results/scfm_bench/scgraph_ontology/geneformer/{run}"
    scib = f"{nas}/results/scfm_bench/spore_scib_lite/geneformer/{run}"
    gene_vectors = f"{nas}/results/raw/scfm_bench/frogs_geneformer_{run}"
    gene_results = f"{nas}/results/scfm_bench/frogs/geneformer_{run}"
    ugrn = f"{nas}/ugrn/results/ugrn_baseline_emb_geneformer_{run}"
    strict = f"{nas}/results/scfm_bench/scad_strict_hparam_selection_v3/geneformer_{run}"
    raw = f"{nas}/scfm_bench_zenodo_17054467_extracted/data/datasets"
    weights = f"{nas}/scfm_bench_zenodo_17054467_extracted/data/weights"

    def launch(name: str, python: str, command: list[str], extra_env: dict[str, str] | None = None) -> dict[str, Any]:
        run_id = f"e1_geneformer_{run}_{name}"
        config = {
            "run_id": run_id,
            "machine": args.machine,
            "machine_profile": str(args.machine_profile),
            "gpu": args.gpu,
            "tmux_session": run_id[:70],
            "workdir": root,
            "python": python,
            "env": {**(extra_env or {})},
            "command": command,
            "log": f"{nas}/results/scfm_bench/logs/{run_id}.log",
            "time_log": f"{nas}/results/scfm_bench/logs/resources/{run_id}.time.txt",
            "resource_log": f"{nas}/results/scfm_bench/logs/resources/{run_id}.gpu.csv",
            "resource_interval_seconds": 30,
        }
        return config

    configs: dict[str, dict[str, Any]] = {}
    configs["convert"] = launch(
        "convert", "${GENEFORMER_PYTHON}",
        ["scripts/benchmark/geneformer/posttrain/convert_checkpoint.py", "--checkpoint-dir", checkpoint_dir, "--output-dir", hf_dir, "--device", "cpu"],
    )
    configs["cancer_finder_export"] = launch(
        "cancer_export", "/bin/bash", ["scripts/benchmark/geneformer/evaluate/export_checkpoint_tisch.sh"],
        {"CHECKPOINT_DIR": checkpoint_dir, "HF_DIR": hf_dir, "OUTPUT_ROOT": tisch, "SKIP_CONVERSION": "1", "MODEL_VERSION": "V1", "MODEL_NAME": "Geneformer-V1-10M"},
    )
    configs["cancer_finder"] = launch(
        "cancer", "/bin/bash", ["scripts/benchmark/geneformer/evaluate/run_checkpoint_cancerfinder.sh"],
        {"EMBEDDING_ROOT": tisch, "INPUT_DIR": f"{nas}/results/scfm_bench/cancerfinder_inputs/geneformer/{run}", "OUTPUT_ROOT": cancer, "INPUT_FEATURES": "Geneformer", "GENE_NUM": "256", "GPU_ID": str(args.gpu), "PYTHON_BIN": "${SPORE_PYTHON}"},
    )
    configs["drug_sensitivity_export"] = launch(
        "scad_export", "/bin/bash", ["scripts/benchmark/geneformer/evaluate/export_checkpoint_scad.sh"],
        {"CHECKPOINT_DIR": checkpoint_dir, "HF_DIR": hf_dir, "OUTPUT_ROOT": scad, "SKIP_CONVERSION": "1", "DICT_DIR": f"{weights}/Geneformer/dicts", "NATIVE_ROOT": f"{root}/Packages/scFM-Bench/DrugSensitivity/data/native_inputs", "MODEL_VERSION": "V1", "MODEL_NAME": "Geneformer-V1-10M"},
    )
    configs["drug_sensitivity"] = launch(
        "scad_strict", "/bin/bash",
        ["-c", "set -euo pipefail; " + f"bash \"$SPORE_ROOT/scripts/benchmark/tasks/scad_baseline/run_strict_hparam_method_batch.sh\" geneformer_{run} {run}; " + f"\"$SPORE_ROOT/.venv/bin/python\" \"$SPORE_ROOT/scripts/ops/write_scad_completion_sentinel.py\" --results-root \"$OUTPUT_ROOT\" --method geneformer_{run} --output \"$OUTPUT_ROOT/geneformer_{run}/SCAD_EVALUATION_COMPLETE.json\""],
        {"PYTHON_BIN": f"{root}/Packages/scFM-Bench/.venv/bin/python", "SEARCH_PYTHON": f"{root}/Packages/scFM-Bench/.venv/bin/python", "EMB_ROOT": scad, "CKPT_NAME": run, "UPSTREAM_SOFTWARE": f"geneformer_{run}", "OUTPUT_ROOT": f"{nas}/results/scfm_bench/scad_strict_hparam_selection_v3", "LOG_ROOT": f"{nas}/results/scfm_bench/logs/scad_strict_hparam_selection_v3", "N_TRIALS": "25", "SELECTION_METRIC": "val_auc"},
    )

    def organization_export(name: str, adata: str, output: str, dataset: str, label: str, batch: str, gene_col: str = "") -> dict[str, Any]:
        command = ["-m", "spore.backbones.extraction.geneformer_h5ad", "--adata", adata, "--model-dir", hf_dir, "--dict-dir", f"{weights}/Geneformer/dicts", "--output-dir", output, "--dataset-name", dataset, "--layer-key", "counts", "--label-col", label, "--batch-col", batch, "--batch-size", "24", "--nproc", "4", "--device", "cuda:0", "--model-version", "V1", "--model-name", "Geneformer-V1-10M"]
        if gene_col:
            command.extend(["--gene-col", gene_col])
        return launch(name, "${GENEFORMER_PYTHON}", command)

    configs["ontology_export"] = organization_export("aida_export", f"{raw}/AIDA_v2_new.h5ad", aida, "AIDA_v2_new", "cell_type", "donor_id", "feature_name")
    configs["ontology"] = launch(
        "ontology", "${SPORE_PYTHON}",
        ["scripts/benchmark/tasks/ontology/run_preservation.py", "--adata", f"{raw}/AIDA_v2_new.h5ad", "--embedding-file", f"{aida}/model_outputs/cell_emb.npy", "--metadata-csv", f"{aida}/model_outputs/adata_obs.csv", "--output-dir", ontology, "--dataset-name", "AIDA_v2_new", "--model-name", f"geneformer-{run}", "--count-reference-csv", "Packages/scFM-Bench/scGraph/reference_graph/AIDA_v2_new/concensus_df_count.csv", "--pca-reference-csv", "Packages/scFM-Bench/scGraph/reference_graph/AIDA_v2_new/concensus_df_pca.csv", "--cl-owl", f"{nas}/assets/scfm_bench/cell_taxonomy/cl.owl", "--celltype-relationship-json", f"{nas}/assets/scfm_bench/cell_taxonomy/celltype_relationship.json", "--method-variant", "spore_cl_dag_shortest_path"],
    )
    configs["scib_lite_export"] = organization_export("pancreas_export", f"{raw}/pancreas_scib.h5ad", pancreas, "pancreas_scib", "celltype", "batch")
    configs["scib_lite"] = launch(
        "scib", "${SPORE_PYTHON}",
        ["scripts/benchmark/tasks/scib_lite/run_embedding.py", "--adata", f"{raw}/pancreas_scib.h5ad", "--embedding-file", f"{pancreas}/model_outputs/cell_emb.npy", "--metadata-csv", f"{pancreas}/model_outputs/adata_obs.csv", "--output-dir", scib, "--dataset-name", "pancreas_scib", "--model-name", f"geneformer-{run}"],
    )
    configs["gene_tasks"] = launch(
        "gene_tasks", "/bin/bash", ["scripts/benchmark/geneformer/evaluate/run_checkpoint_gene_tasks.sh"],
        {"MODEL_DIR": hf_dir, "DICT_DIR": f"{weights}/Geneformer/dicts", "GENE_EMB_DIR": gene_vectors, "TASK_OUTPUT_DIR": gene_results, "MODEL_NAME": f"geneformer_{run}", "WEIGHTS_ROOT": weights, "GENE_MAP": "Packages/scFM-Bench/FRoGS/data/gene_id2symbol.csv", "SEED": "37", "N_JOBS": "8", "SPORE_PYTHON": "${SPORE_PYTHON}"},
    )
    configs["ugrn"] = launch(
        "ugrn", "/bin/bash", ["scripts/benchmark/geneformer/evaluate/run_checkpoint_ugrn.sh"],
        {"PYTHON_BIN": "${UGRN_PYTHON}", "GENE_CSV": f"{gene_vectors}/gene_vec_geneformer_{run}_256.csv", "GENELINK_ROOT": f"{nas}/ugrn/Benchmark_Dataset", "GENE_MAP": "Packages/scFM-Bench/FRoGS/data/gene_id2symbol.csv", "OUTPUT_DIR": ugrn, "FEATURE_DIR": f"{nas}/ugrn/features/ugrn_baseline_emb_geneformer_{run}", "MODEL_NAME": f"geneformer_{run}", "DEVICE": "cuda", "EPOCHS": "50", "RUNS": "1", "BATCH_SIZE": "128", "EVAL_SCOPE": "paper_non_hesc"},
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name, config in configs.items():
        path = args.output_dir / f"{name}.yaml"
        dump_yaml(path, config)
        paths[name] = path
    rel = lambda path: str(path.relative_to(Path.cwd())) if path.is_relative_to(Path.cwd()) else str(path)
    sentinel = lambda value: expand(value, env)

    def job(name: str, completion: str, dependencies: list[str] | None = None) -> dict[str, Any]:
        return {"id": name, "pool": "geneformer", "launch_yaml": rel(paths[name]), "machine": args.machine, "gpu": args.gpu, "tmux_session": configs[name]["tmux_session"], "completion_sentinel": sentinel(completion), "depends_on": dependencies or []}

    manifest = {
        "schema": "spore.geneformer-e1-bundle.v1",
        "checkpoint_id": run,
        "method": "geneformer",
        "checkpoint_path": str(args.checkpoint),
        "machine_profile": str(args.machine_profile),
        "required_tasks": list(E1_TASKS),
        "tasks": [
            {"id": "cell_type", "resolution": "existing_artifact", "source": str(args.celltype_metrics)},
            {"id": "frogs_tissue", "resolution": "produced_by_job", "produced_by": "frogs_go", "source": f"{gene_results}/scfm_bench_frogs_gene_tasks_manifest.json", "notes": "Produced by the shared Gene-GO/Gene-Tissue readout job."},
        ],
        "jobs": [
            job("convert", f"{hf_dir}/model.safetensors"),
            job("cancer_finder_export", f"{tisch}/TISCH_EXTRACTION_COMPLETE.json", ["convert"]),
            job("cancer_finder", f"{cancer}/Eye/Geneformer/dropout_0.1_decay_1e-06/predictions.csv", ["cancer_finder_export"]),
            job("drug_sensitivity_export", f"{scad}/Sorafenib/Target/model_outputs/cell_emb.npy", ["convert"]),
            job("drug_sensitivity", f"{strict}/SCAD_EVALUATION_COMPLETE.json", ["drug_sensitivity_export"]),
            job("ontology_export", f"{aida}/model_outputs/cell_emb.npy", ["convert"]),
            job("ontology", f"{ontology}/metrics.json", ["ontology_export"]),
            job("scib_lite_export", f"{pancreas}/model_outputs/cell_emb.npy", ["convert"]),
            job("scib_lite", f"{scib}/metrics.json", ["scib_lite_export"]),
            {**job("gene_tasks", f"{gene_results}/scfm_bench_frogs_gene_tasks_manifest.json", ["convert"]), "id": "frogs_go"},
            job("ugrn", f"{ugrn}/ugrn_baseline_emb_geneformer_{run}_manifest.json", ["frogs_go"]),
        ],
        "collector": {"machine": "localhost", "command": ["uv", "run", "python", "scripts/results/collect_posttrain_vs_frozen.py"], "notes": "Checkpoint-local artifacts are authoritative; representative-row promotion remains explicit."},
    }
    manifest_path = args.output_dir / "manifest.yaml"
    dump_yaml(manifest_path, manifest)
    print(f"Wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
