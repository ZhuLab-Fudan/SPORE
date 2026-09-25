#!/usr/bin/env python3
"""Measure biological and technical accessibility in CELLxGENE embeddings.

The analysis uses one metadata-defined cell pool for every representation.
Cells are matched across assays within exact biological strata
``(cell_type_ontology_term_id, tissue_general, disease)``. Linear probes then
use dataset-disjoint folds to measure two distinct endpoints:

* Cell Ontology prediction: cross-dataset biological accessibility.
* Assay prediction: residual, cross-dataset technical accessibility after
  biological matching.

The endpoints are deliberately reported separately. Dataset identity is not
treated as a pure nuisance variable because a dataset can encode real biology.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


BIOLOGICAL_STRATA = [
    "cell_type_ontology_term_id",
    "tissue_general",
    "disease",
]
REQUIRED_METADATA = {
    "soma_joinid",
    "dataset_id",
    "assay",
    "cell_type_ontology_term_id",
    "tissue_general",
    "disease",
    "split",
}


def _embedding_path(value: str) -> Path:
    path = Path(value)
    if path.is_dir():
        for candidate in (
            path / "embeddings.npy",
            path / "model_outputs" / "cell_emb.npy",
        ):
            if candidate.is_file():
                return candidate
    if path.is_file():
        return path
    raise FileNotFoundError(path)


def _metadata_sidecar(path: Path) -> Path | None:
    candidates = [
        path.parent / "metadata.csv",
        path.parent / "adata_obs.csv",
        path.parent.parent / "metadata.csv",
    ]
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def _load_metadata(path: Path, split: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    full = pd.read_csv(path)
    missing = REQUIRED_METADATA - set(full.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    full = full.copy()
    full["embedding_row"] = np.arange(len(full), dtype=np.int64)
    for column in REQUIRED_METADATA - {"split"}:
        full[column] = full[column].astype("string")
    selected = full[full["split"].astype(str).eq(split)].copy()
    selected = selected.dropna(subset=list(REQUIRED_METADATA - {"split"}))
    if selected.empty:
        raise ValueError(f"{path}: no complete rows for split={split!r}")
    if full["soma_joinid"].dropna().duplicated().any():
        raise ValueError(f"{path}: duplicate soma_joinid values")
    return selected.reset_index(drop=True), full


def _eligible_assays(
    metadata: pd.DataFrame,
    *,
    min_cells: int,
    min_datasets: int,
) -> list[str]:
    counts = metadata.groupby("assay").agg(
        n_cells=("soma_joinid", "size"),
        n_datasets=("dataset_id", "nunique"),
    )
    keep = counts[
        counts["n_cells"].ge(min_cells)
        & counts["n_datasets"].ge(min_datasets)
    ]
    assays = sorted(keep.index.astype(str))
    if len(assays) < 2:
        raise ValueError("fewer than two assays satisfy coverage thresholds")
    return assays


def _matched_cell_pool(
    metadata: pd.DataFrame,
    *,
    assays: list[str],
    max_per_stratum_assay: int,
    seed: int,
) -> pd.DataFrame:
    frame = metadata[metadata["assay"].astype(str).isin(assays)].copy()
    rng = np.random.default_rng(seed)
    selected: list[np.ndarray] = []
    for _, stratum in frame.groupby(BIOLOGICAL_STRATA, sort=True, dropna=False):
        counts = stratum.groupby("assay").size()
        if len(counts) < 2:
            continue
        n = min(int(counts.min()), max_per_stratum_assay)
        if n < 2:
            continue
        for assay in sorted(counts.index.astype(str)):
            candidates = stratum.index[stratum["assay"].astype(str).eq(assay)].to_numpy()
            selected.append(rng.choice(candidates, size=n, replace=False))
    if not selected:
        raise ValueError("no biological stratum contains at least two eligible assays")
    result = frame.loc[np.sort(np.concatenate(selected))].copy()
    result = result.sort_values("soma_joinid").reset_index(drop=True)
    if result["soma_joinid"].duplicated().any():
        raise ValueError("matched pool contains duplicate soma_joinid values")
    return result


def _target_pool(
    metadata: pd.DataFrame,
    *,
    target: str,
    folds: int,
    min_cells_per_class: int,
) -> pd.DataFrame:
    coverage = metadata.groupby(target).agg(
        n_cells=("soma_joinid", "size"),
        n_datasets=("dataset_id", "nunique"),
    )
    labels = coverage[
        coverage["n_cells"].ge(min_cells_per_class)
        & coverage["n_datasets"].ge(folds)
    ].index
    result = metadata[metadata[target].isin(labels)].copy().reset_index(drop=True)
    if result[target].nunique() < 2:
        raise ValueError(f"{target}: fewer than two classes remain after coverage filtering")
    if result["dataset_id"].nunique() < folds:
        raise ValueError(f"{target}: fewer datasets than folds={folds}")
    return result


def _variant_rows(
    path: Path,
    *,
    full_metadata: pd.DataFrame,
    selected_metadata: pd.DataFrame,
) -> tuple[np.ndarray, dict[str, object]]:
    embedding = np.load(path, mmap_mode="r")
    if embedding.ndim != 2 or embedding.shape[0] != len(full_metadata):
        raise ValueError(
            f"{path}: embedding shape {embedding.shape} does not match "
            f"metadata rows={len(full_metadata)}"
        )
    full_ids = full_metadata["soma_joinid"].astype(str)
    sidecar = _metadata_sidecar(path)
    order_check = "metadata_row_order_assumed"
    if sidecar is not None and "soma_joinid" in pd.read_csv(sidecar, nrows=0).columns:
        sidecar_ids = pd.read_csv(sidecar, usecols=["soma_joinid"])["soma_joinid"].astype(str)
        if len(sidecar_ids) != len(embedding) or set(sidecar_ids) != set(full_ids):
            raise ValueError(f"{path}: sidecar soma_joinid coverage mismatch")
        row_by_id = {value: index for index, value in enumerate(sidecar_ids)}
        order_check = (
            "soma_joinid_order_match"
            if np.array_equal(sidecar_ids.to_numpy(), full_ids.to_numpy())
            else "soma_joinid_set_match_reordered"
        )
        rows = np.fromiter(
            (row_by_id[value] for value in selected_metadata["soma_joinid"].astype(str)),
            dtype=np.int64,
            count=len(selected_metadata),
        )
    else:
        full_row_by_id = {
            value: int(row)
            for value, row in zip(
                full_ids,
                full_metadata["embedding_row"],
                strict=True,
            )
        }
        rows = np.fromiter(
            (full_row_by_id[value] for value in selected_metadata["soma_joinid"].astype(str)),
            dtype=np.int64,
            count=len(selected_metadata),
        )
    return np.asarray(embedding[rows], dtype=np.float32), {
        "path": str(path),
        "shape": list(embedding.shape),
        "dtype": str(embedding.dtype),
        "metadata_sidecar": str(sidecar) if sidecar else None,
        "order_check": order_check,
    }


def _probe(
    x: np.ndarray,
    metadata: pd.DataFrame,
    *,
    target: str,
    endpoint: str,
    folds: int,
    seed: int,
    variant: str,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    y = metadata[target].astype(str).to_numpy()
    groups = metadata["dataset_id"].astype(str).to_numpy()
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    rows: list[dict[str, object]] = []
    predictions: list[dict[str, object]] = []
    for fold, (train, test) in enumerate(splitter.split(x, y, groups), start=1):
        train_labels = set(y[train])
        evaluable = np.asarray([label in train_labels for label in y[test]])
        eval_test = test[evaluable]
        if len(eval_test) == 0:
            raise ValueError(f"{endpoint} fold {fold}: no test labels occur in training")
        model = make_pipeline(
            StandardScaler(),
            LinearSVC(C=1.0, dual="auto", max_iter=10_000),
        )
        model.fit(x[train], y[train])
        prediction = model.predict(x[eval_test])
        truth = y[eval_test]
        labels = sorted(set(truth))
        balanced_accuracy = float(
            recall_score(
                truth,
                prediction,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        )
        chance = 1.0 / len(labels)
        adjusted_balanced_accuracy = (
            (balanced_accuracy - chance) / (1.0 - chance)
            if len(labels) > 1
            else 0.0
        )
        rows.append(
            {
                "variant": variant,
                "endpoint": endpoint,
                "target": target,
                "fold": fold,
                "macro_f1": float(
                    f1_score(truth, prediction, labels=labels, average="macro", zero_division=0)
                ),
                "balanced_accuracy": balanced_accuracy,
                "adjusted_balanced_accuracy": adjusted_balanced_accuracy,
                "n_train": int(len(train)),
                "n_test": int(len(test)),
                "n_evaluable_test": int(len(eval_test)),
                "test_coverage": float(len(eval_test) / len(test)),
                "n_classes_train": int(len(train_labels)),
                "n_classes_evaluated": int(len(labels)),
                "n_train_datasets": int(len(set(groups[train]))),
                "n_test_datasets": int(len(set(groups[test]))),
            }
        )
        for row_index, label, pred in zip(eval_test, truth, prediction, strict=True):
            predictions.append(
                {
                    "variant": variant,
                    "endpoint": endpoint,
                    "target": target,
                    "cell_id": str(metadata.iloc[row_index]["soma_joinid"]),
                    "dataset_id": str(metadata.iloc[row_index]["dataset_id"]),
                    "split": f"dataset_disjoint_cv_test_fold_{fold}",
                    "fold": fold,
                    "label_id": str(label),
                    "pred_id": str(pred),
                }
            )
    return rows, predictions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--variant", action="append", required=True, help="name=embedding.npy or artifact directory")
    parser.add_argument("--split", default="test")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-per-stratum-assay", type=int, default=100)
    parser.add_argument("--min-assay-cells", type=int, default=100)
    parser.add_argument("--min-assay-datasets", type=int, default=5)
    parser.add_argument("--min-biology-class-cells", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.folds < 2:
        parser.error("--folds must be at least 2")
    if args.max_per_stratum_assay < 2:
        parser.error("--max-per-stratum-assay must be at least 2")

    split_metadata, full_metadata = _load_metadata(args.metadata, args.split)
    assays = _eligible_assays(
        split_metadata,
        min_cells=args.min_assay_cells,
        min_datasets=args.min_assay_datasets,
    )
    matched = _matched_cell_pool(
        split_metadata,
        assays=assays,
        max_per_stratum_assay=args.max_per_stratum_assay,
        seed=args.seed,
    )
    endpoint_metadata = {
        "biology_cell_ontology": _target_pool(
            matched,
            target="cell_type_ontology_term_id",
            folds=args.folds,
            min_cells_per_class=args.min_biology_class_cells,
        ),
        "technical_assay": _target_pool(
            matched,
            target="assay",
            folds=args.folds,
            min_cells_per_class=args.min_assay_cells,
        ),
    }
    endpoint_targets = {
        "biology_cell_ontology": "cell_type_ontology_term_id",
        "technical_assay": "assay",
    }

    variants = dict(item.split("=", 1) for item in args.variant)
    fold_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    variant_info: dict[str, dict[str, object]] = {}
    for name, raw_path in variants.items():
        path = _embedding_path(raw_path)
        info: dict[str, object] | None = None
        for endpoint, metadata in endpoint_metadata.items():
            print(f"[signal-partition] variant={name} endpoint={endpoint}", flush=True)
            x, current_info = _variant_rows(
                path,
                full_metadata=full_metadata,
                selected_metadata=metadata,
            )
            if info is None:
                info = current_info
            current_folds, current_predictions = _probe(
                x,
                metadata,
                target=endpoint_targets[endpoint],
                endpoint=endpoint,
                folds=args.folds,
                seed=args.seed,
                variant=name,
            )
            fold_rows.extend(current_folds)
            prediction_rows.extend(current_predictions)
        assert info is not None
        variant_info[name] = info

    folds = pd.DataFrame(fold_rows)
    summary = (
        folds.groupby(["variant", "endpoint", "target"], as_index=False)
        .agg(
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            balanced_accuracy_std=("balanced_accuracy", "std"),
            adjusted_balanced_accuracy_mean=("adjusted_balanced_accuracy", "mean"),
            adjusted_balanced_accuracy_std=("adjusted_balanced_accuracy", "std"),
            test_coverage_mean=("test_coverage", "mean"),
            n_folds=("fold", "size"),
        )
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fold_path = args.output_dir / "cellxgene_signal_partition_folds.csv"
    summary_path = args.output_dir / "cellxgene_signal_partition_summary.csv"
    prediction_path = args.output_dir / "cellxgene_signal_partition_predictions.csv"
    matched_path = args.output_dir / "cellxgene_signal_partition_matched_cells.csv"
    folds.to_csv(fold_path, index=False)
    summary.to_csv(summary_path, index=False)
    pd.DataFrame(prediction_rows).to_csv(prediction_path, index=False)
    matched[
        ["soma_joinid", "dataset_id", "assay", *BIOLOGICAL_STRATA]
    ].to_csv(matched_path, index=False)
    pool_ids = "\n".join(matched["soma_joinid"].astype(str))
    manifest = {
        "protocol": "CELLxGENE biological-versus-technical accessibility audit",
        "interpretation": {
            "biology_cell_ontology": "higher is better; dataset-disjoint linear accessibility",
            "technical_assay": "lower is better; assay accessibility after exact biological matching and dataset-disjoint splitting",
            "dataset_id": "cross-validation group, not treated as a pure nuisance label",
            "composite_score": None,
        },
        "metadata": str(args.metadata),
        "split": args.split,
        "biological_matching_strata": BIOLOGICAL_STRATA,
        "eligible_assays": assays,
        "matched_pool_cells": int(len(matched)),
        "matched_pool_datasets": int(matched["dataset_id"].nunique()),
        "matched_pool_sha256": hashlib.sha256(pool_ids.encode("utf-8")).hexdigest(),
        "endpoint_cells": {name: int(len(frame)) for name, frame in endpoint_metadata.items()},
        "endpoint_classes": {
            name: int(frame[endpoint_targets[name]].nunique())
            for name, frame in endpoint_metadata.items()
        },
        "folds": args.folds,
        "seed": args.seed,
        "max_per_stratum_assay": args.max_per_stratum_assay,
        "min_assay_cells": args.min_assay_cells,
        "min_assay_datasets": args.min_assay_datasets,
        "min_biology_class_cells": args.min_biology_class_cells,
        "estimator": "StandardScaler + LinearSVC(C=1.0, dual=auto)",
        "cross_validation": "StratifiedGroupKFold grouped by dataset_id",
        "prediction_schema": [
            "variant",
            "endpoint",
            "target",
            "cell_id",
            "dataset_id",
            "split",
            "fold",
            "label_id",
            "pred_id",
        ],
        "label_spaces": {
            "biology_cell_ontology": "CELLxGENE cell_type_ontology_term_id; exact-label probe; no hierarchy substitution",
            "technical_assay": "CELLxGENE assay label",
        },
        "variants": variant_info,
        "outputs": {
            "folds": str(fold_path),
            "summary": str(summary_path),
            "predictions": str(prediction_path),
            "matched_cells": str(matched_path),
        },
    }
    (args.output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
