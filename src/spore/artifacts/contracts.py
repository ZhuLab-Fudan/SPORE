from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


REQUIRED_TOP_LEVEL_KEYS = [
    "benchmark",
    "data",
    "features",
    "splits",
    "method",
    "artifacts",
    "metrics",
]


@dataclass(frozen=True)
class FileCheck:
    path: str
    exists: bool
    size_bytes: int | None
    sha256: str | None


def load_contract(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"benchmark contract must be a YAML mapping: {path}")
    return data


def write_contract(path: Path, contract: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(contract, sort_keys=False), encoding="utf-8")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def check_file(path: Path, hash_files: bool = False) -> FileCheck:
    if not path.exists():
        return FileCheck(str(path), False, None, None)
    size = path.stat().st_size
    return FileCheck(str(path), True, size, sha256_file(path) if hash_files else None)


def _collect_paths(value: Any) -> list[str]:
    paths: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"path", "manifest", "gene_order", "label_map", "predictions", "embeddings", "metrics_json"}:
                if isinstance(item, str) and item:
                    paths.append(item)
            elif key in {"train", "validation", "val", "test", "holdout", "metadata"}:
                if isinstance(item, str) and item:
                    paths.append(item)
                else:
                    paths.extend(_collect_paths(item))
            else:
                paths.extend(_collect_paths(item))
    elif isinstance(value, list):
        for item in value:
            paths.extend(_collect_paths(item))
    return paths


def referenced_paths(contract: dict[str, Any]) -> list[str]:
    seen: set[str] = set()
    paths: list[str] = []
    for item in _collect_paths(contract):
        if item not in seen:
            seen.add(item)
            paths.append(item)
    return paths


def validate_contract(contract: dict[str, Any], base_dir: Path | None = None, hash_files: bool = False) -> dict[str, Any]:
    missing_keys = [key for key in REQUIRED_TOP_LEVEL_KEYS if key not in contract]
    file_checks = []
    root = base_dir or Path.cwd()
    for raw_path in referenced_paths(contract):
        path = Path(raw_path)
        if not path.is_absolute():
            path = root / path
        file_checks.append(check_file(path, hash_files))
    missing_files = [item.path for item in file_checks if not item.exists]
    return {
        "valid": not missing_keys and not missing_files,
        "missing_keys": missing_keys,
        "missing_files": missing_files,
        "files": [
            {
                "path": item.path,
                "exists": item.exists,
                "size_bytes": item.size_bytes,
                "sha256": item.sha256,
            }
            for item in file_checks
        ],
    }


def template_contract(
    name: str,
    benchmark_version: str,
    manifest: str,
    output_dir: str,
    method_name: str,
    protocol: str,
) -> dict[str, Any]:
    return {
        "benchmark": {
            "name": name,
            "version": benchmark_version,
            "track": "rna_annotation",
            "protocol": protocol,
            "description": "SporeBench v0 contract placeholder. Replace paths before running.",
        },
        "data": {
            "source": "CELLxGENE Census LTS 2025-11-08",
            "organism": "Homo sapiens",
            "manifest": manifest,
            "label_column": "cell_type_ontology_term_id",
            "id_columns": ["soma_joinid", "dataset_id", "donor_id"],
            "holdout_policy": "dataset_or_donor_held_out",
        },
        "features": {
            "expression_layer": "X['normalized'] + log1p",
            "gene_order": None,
            "input_gene_space": "feature_id",
            "normalization": "precomputed_or_cached",
        },
        "splits": {
            "strategy": "dataset_held_out",
            "train": None,
            "validation": None,
            "test": None,
        },
        "method": {
            "name": method_name,
            "family": "external_baseline_or_spore",
            "target_labels_used": "source_only",
            "target_cells_used": False,
            "backbone_updated": False,
            "checkpoint": None,
            "checkpoint_sha256": None,
            "package": None,
            "env": None,
        },
        "artifacts": {
            "output_dir": output_dir,
            "predictions": f"{output_dir}/predictions.parquet",
            "embeddings": f"{output_dir}/embeddings.npy",
            "metadata": f"{output_dir}/metadata.parquet",
            "metrics_json": f"{output_dir}/metrics.json",
        },
        "metrics": {
            "required": [
                "accuracy",
                "macro_f1",
                "weighted_f1",
                "balanced_accuracy",
                "per_class_f1",
            ],
            "optional": [
                "ontology_distance",
                "retrieval_consistency",
                "scib_bio_conservation",
                "scib_batch_correction",
                "perturbation_retention",
            ],
        },
    }
