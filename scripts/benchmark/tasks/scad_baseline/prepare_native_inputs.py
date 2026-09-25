#!/usr/bin/env python3
"""Prepare native-expression SCAD inputs for scFM embedding extraction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import pandas as pd
from scipy.sparse import csr_matrix


DRUG_TO_TARGET_FILE = {
    "NVP-TAE684": "scrna_ccle_combined.tsv",
    "Sorafenib": "scrna_ccle_combined.tsv",
    "Etoposide": "GSE149215_exprs.Etoposide_PC9.tsv",
    "PLX4720_451Lu": "GSE108383_exprs_PLX4720_451Lu.tsv",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--drug",
        action="append",
        choices=sorted(DRUG_TO_TARGET_FILE),
        help="Drug to prepare. May be passed multiple times. Defaults to all four drugs.",
    )
    parser.add_argument(
        "--split-norm-dir",
        type=Path,
        default=Path("Packages/scFM-Bench/data/Drug_Sensitivity/data/split_norm"),
    )
    parser.add_argument(
        "--raw-source-csv",
        type=Path,
        default=Path("Packages/scFM-Bench/DrugSensitivity/data/original/gdsc_rma_raw.csv"),
    )
    parser.add_argument(
        "--raw-target-dir",
        type=Path,
        default=Path("Packages/scFM-Bench/DrugSensitivity/data/gene_count_matrix"),
    )
    parser.add_argument(
        "--hgnc-tsv",
        type=Path,
        default=Path("Packages/scFoundation/SCAD/data/processing/HGNC_symbol_all_genes.tsv"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("Packages/scFM-Bench/DrugSensitivity/data/native_inputs"),
    )
    return parser.parse_args()


def load_entrez_to_symbol(path: Path) -> dict[str, str]:
    hgnc = pd.read_csv(path, sep="\t", dtype=str, low_memory=False)
    valid = hgnc["NCBI Gene ID"].notna() & hgnc["Approved symbol"].notna()
    return dict(zip(hgnc.loc[valid, "NCBI Gene ID"], hgnc.loc[valid, "Approved symbol"]))


def map_feature_columns(columns: pd.Index, mapping: dict[str, str]) -> list[str]:
    mapped = []
    for column in columns.astype(str):
        symbol = mapping.get(column)
        if symbol is None:
            symbol = mapping.get(f"{column}.0")
        mapped.append(symbol or column)
    return mapped


def load_target_matrix(
    path: Path,
    mapping: dict[str, str],
    expected_cells: pd.Index,
) -> pd.DataFrame:
    raw = pd.read_csv(path, sep="\t", index_col=0, dtype=str)
    raw.index = raw.index.astype(str)
    raw.columns = raw.columns.astype(str)
    expected = set(expected_cells.astype(str))
    index_matches = len(expected.intersection(raw.index))
    column_matches = len(expected.intersection(raw.columns))

    if index_matches >= column_matches:
        cells_by_genes = raw.apply(pd.to_numeric, errors="coerce").fillna(0.0)
        symbols = pd.Index(map_feature_columns(cells_by_genes.columns, mapping))
        cells_by_genes.columns = symbols
    else:
        symbols = pd.Index(map_feature_columns(raw.index, mapping))
        raw.index = symbols
        cells_by_genes = raw.T.apply(pd.to_numeric, errors="coerce").fillna(0.0)

    if cells_by_genes.columns.has_duplicates:
        cells_by_genes = cells_by_genes.T.groupby(level=0).mean().T
    cells_by_genes.index = cells_by_genes.index.astype(str)
    cells_by_genes.columns = cells_by_genes.columns.astype(str)
    return cells_by_genes


def write_h5ad(path: Path, frame: pd.DataFrame) -> None:
    adata = ad.AnnData(
        X=csr_matrix(frame.to_numpy(dtype="float32", copy=False)),
        obs=pd.DataFrame(index=frame.index.astype(str)),
        var=pd.DataFrame(index=frame.columns.astype(str)),
    )
    adata.layers["counts"] = adata.X.copy()
    path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(path)


def prepare_drug(
    drug: str,
    split_norm_dir: Path,
    source_expr: pd.DataFrame,
    raw_target_dir: Path,
    output_root: Path,
    mapping: dict[str, str],
) -> dict[str, object]:
    source_z = pd.read_csv(split_norm_dir / f"Source_exprs_resp_z.{drug}.tsv", sep="\t", index_col=0)
    target_z = pd.read_csv(split_norm_dir / f"Target_expr_resp_z.{drug}.tsv", sep="\t", index_col=0)

    source_labels = source_z.iloc[:, :2].copy()
    target_labels = target_z.iloc[:, :1].copy()
    source_labels.index = source_labels.index.astype(str)
    target_labels.index = target_labels.index.astype(str)
    source_symbols = map_feature_columns(source_z.columns[2:], mapping)
    target_symbols = map_feature_columns(target_z.columns[1:], mapping)

    source_feature_names = [symbol for symbol in source_symbols if symbol in source_expr.columns]
    target_matrix = load_target_matrix(
        raw_target_dir / DRUG_TO_TARGET_FILE[drug],
        mapping,
        target_z.index.astype(str),
    )
    target_feature_names = [symbol for symbol in target_symbols if symbol in target_matrix.columns]

    source_features = source_expr.loc[source_z.index.astype(str), source_feature_names]
    target_features = target_matrix.loc[target_z.index.astype(str), target_feature_names]
    source_features.index = source_features.index.astype(str)
    target_features.index = target_features.index.astype(str)

    out_dir = output_root / drug
    out_dir.mkdir(parents=True, exist_ok=True)
    source_tsv = out_dir / f"Source_{drug}.tsv"
    target_tsv = out_dir / f"Target_{drug}.tsv"
    source_h5ad = out_dir / f"Source_{drug}.h5ad"
    target_h5ad = out_dir / f"Target_{drug}.h5ad"

    pd.concat([source_labels, source_features], axis=1).to_csv(source_tsv, sep="\t")
    pd.concat([target_labels, target_features], axis=1).to_csv(target_tsv, sep="\t")
    write_h5ad(source_h5ad, source_features)
    write_h5ad(target_h5ad, target_features)

    report = {
        "drug": drug,
        "source_cells": int(source_features.shape[0]),
        "target_cells": int(target_features.shape[0]),
        "source_genes": int(source_features.shape[1]),
        "target_genes": int(target_features.shape[1]),
        "source_tsv": str(source_tsv),
        "target_tsv": str(target_tsv),
        "source_h5ad": str(source_h5ad),
        "target_h5ad": str(target_h5ad),
    }
    (out_dir / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    args = parse_args()
    drugs = args.drug or sorted(DRUG_TO_TARGET_FILE)
    mapping = load_entrez_to_symbol(args.hgnc_tsv)
    source_expr = pd.read_csv(args.raw_source_csv, index_col=0)
    source_expr.index = source_expr.index.astype(str)
    source_expr.columns = source_expr.columns.astype(str)

    reports = [
        prepare_drug(
            drug,
            args.split_norm_dir,
            source_expr,
            args.raw_target_dir,
            args.output_root,
            mapping,
        )
        for drug in drugs
    ]
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "manifest.json").write_text(
        json.dumps(reports, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(reports, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
