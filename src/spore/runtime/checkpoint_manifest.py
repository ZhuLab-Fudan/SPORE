"""Self-describing post-training checkpoint manifests."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import yaml

from .config import load_mapping

CHECKPOINT_SCHEMA = "spore.posttraining-checkpoint.v1"
SUPPORTED_METHODS = {"geneformer", "uce", "transcriptformer", "sccello", "teddy"}


def _objective(config: Mapping[str, Any], name: str) -> dict[str, Any]:
    if name == "cell":
        kind = str(config.get("loss", "flat_ce"))
        return {
            "enabled": True,
            "type": kind,
            "weight": float(config.get("cell_loss_weight", 1.0)),
        }
    if name == "context":
        kind = str(config.get("context_loss", "none"))
        return {
            "enabled": kind != "none",
            "type": kind,
            "weight": float(config.get("context_weight", 0.0)),
        }
    kind = str(config.get("genept_mode", "none"))
    return {
        "enabled": kind != "none",
        "type": kind,
        "weight": float(config.get("genept_lambda", config.get("genept_lambda_max", 0.0))),
    }


def _input_contract(method: str, config: Mapping[str, Any]) -> dict[str, Any]:
    if method == "geneformer":
        return {
            "gene_identifier": "Geneformer token dictionary",
            "count_scale": "rank-value tokenized upstream artifact",
            "normalization": "Geneformer tokenizer contract; no runtime expression normalization",
        }
    if method == "uce":
        return {
            "gene_identifier": "UCE token/species vocabulary",
            "count_scale": "native UCE sentence artifact",
            "normalization": "UCE-native preparation; no extra normalize/log1p in post-training",
        }
    if method == "sccello":
        return {
            "gene_identifier": "scCello token vocabulary (Geneformer-shared)",
            "count_scale": "rank-value tokenized upstream artifact",
            "normalization": "Geneformer tokenizer contract; no runtime expression normalization",
        }
    if method == "teddy":
        return {
            "gene_identifier": "TEDDY GeneTokenizer Ensembl vocabulary",
            "count_scale": "norm-log1p float16 cache shards",
            "normalization": "Spore cache contract; donor-stratified splitfix shards, no runtime renormalization",
        }
    return {
        "gene_identifier": str(config.get("gene_col_name", "feature_id")),
        "count_scale": "raw counts" if config.get("use_raw") else "configured AnnData layer",
        "normalization": (
            f"TranscriptFormer native scale-{config.get('normalize_to_scale', 10000)} and internal log1p"
        ),
    }


def _base_checkpoint(method: str, config: Mapping[str, Any]) -> str:
    key = {
        "geneformer": "pretrained_path",
        "uce": "model_checkpoint",
        "transcriptformer": "checkpoint_dir",
        "sccello": "model_dir",
        "teddy": "model_dir",
    }[method]
    return str(config.get(key, ""))


def build_checkpoint_manifest(
    *,
    run_id: str,
    method: str,
    config: Mapping[str, Any],
    selected_checkpoint: str,
    scientific_config: str | None = None,
    resolved_config: str | None = None,
    machine_profile: str | None = None,
) -> dict[str, Any]:
    """Build a checkpoint manifest from the exact resolved training config."""

    if method not in SUPPORTED_METHODS:
        raise ValueError(f"unsupported post-training method: {method}")
    output_dir = str(config.get("output_dir", ""))
    artifacts = {
        "checkpoint": selected_checkpoint,
        "label_map": f"{output_dir}/label_map.json",
        "predictions": f"{output_dir}/test_predictions.json",
        "metrics": f"{output_dir}/metrics.json",
    }
    manifest = {
        "schema": CHECKPOINT_SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "method": method,
        "base_checkpoint": _base_checkpoint(method, config),
        "stage1_checkpoint": str(config.get("init_checkpoint", "")) or None,
        "selected_checkpoint": selected_checkpoint,
        "objectives": {
            name: _objective(config, name) for name in ("cell", "context", "gene")
        },
        "input_contract": _input_contract(method, config),
        "training": {
            "stage": str(config.get("stage", config.get("mode", ""))),
            "seed": int(config.get("seed", 0)),
            "backbone_lr": config.get("backbone_lr", config.get("lr")),
            "head_lr": config.get("head_lr", config.get("lr")),
            "epochs": config.get("epochs"),
            "max_steps": config.get("max_train_steps"),
            "selection_metric": str(config.get("selection_metric", "")),
        },
        "resources": {
            "ontology": config.get("ontology_owl"),
            "context_embeddings": config.get("context_embedding_dir"),
            "context_cell_map": config.get("context_cell_map"),
            "genept_targets": config.get("genept_targets_dir"),
        },
        "trainable_parameters": {
            "backbone": str(config.get("stage", config.get("mode", ""))) not in {"head_only"},
            "gene_embeddings": not bool(config.get("freeze_gene_embeddings", True)),
        },
        "artifacts": artifacts,
        "provenance": {
            "scientific_config": scientific_config,
            "resolved_config": resolved_config,
            "machine_profile": machine_profile,
        },
        "evaluation": {
            "suite": "e1",
            "base_config": resolved_config,
            "celltype_metrics": artifacts["metrics"],
            "frozen_gene_metrics": "results/tables/baseline_downstream_task_matrix.csv",
            # A manifest created by post-training is necessarily a PT artifact.
            # The actual frozen decoder source is intentionally nullable: a
            # worker must provide a reviewed per-backbone ledger rather than
            # infer one from the checkpoint name.
            "scad": {
                "checkpoint_role": "posttrained",
                "default_protocol": "paired_frozen_decoder",
                "frozen_params_root": config.get("scad_frozen_params_root"),
                "frozen_method": config.get("scad_frozen_method", method),
                "params_filename": config.get("scad_frozen_params_filename", "best.json"),
            },
        },
    }
    errors = validate_checkpoint_manifest(manifest)
    if errors:
        raise ValueError("invalid checkpoint manifest: " + "; ".join(errors))
    return manifest


def validate_checkpoint_manifest(manifest: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    if manifest.get("schema") != CHECKPOINT_SCHEMA:
        errors.append(f"schema must be {CHECKPOINT_SCHEMA}")
    for key in ("run_id", "method", "base_checkpoint", "selected_checkpoint"):
        if not manifest.get(key):
            errors.append(f"missing {key}")
    if manifest.get("method") not in SUPPORTED_METHODS:
        errors.append(f"unsupported method: {manifest.get('method')!r}")
    for section in (
        "objectives",
        "input_contract",
        "training",
        "resources",
        "trainable_parameters",
        "artifacts",
        "provenance",
    ):
        if not isinstance(manifest.get(section), Mapping):
            errors.append(f"{section} must be a mapping")
    objectives = manifest.get("objectives", {})
    if isinstance(objectives, Mapping):
        for name in ("cell", "context", "gene"):
            if not isinstance(objectives.get(name), Mapping):
                errors.append(f"objectives.{name} must be a mapping")
    return errors


def load_checkpoint_manifest(path: Path) -> dict[str, Any]:
    manifest = load_mapping(path)
    errors = validate_checkpoint_manifest(manifest)
    if errors:
        raise ValueError(f"{path}: " + "; ".join(errors))
    return manifest


def write_checkpoint_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    errors = validate_checkpoint_manifest(manifest)
    if errors:
        raise ValueError("invalid checkpoint manifest: " + "; ".join(errors))
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".json":
        path.write_text(json.dumps(dict(manifest), indent=2) + "\n", encoding="utf-8")
    else:
        path.write_text(yaml.safe_dump(dict(manifest), sort_keys=False), encoding="utf-8")
