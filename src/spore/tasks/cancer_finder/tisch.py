"""TISCH preprocessing utilities for scFM-Bench Cancer-Finder inputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import anndata as ad
import h5py
import pandas as pd
from scipy.sparse import csr_matrix


def decode_array(values) -> list[str]:
    """Decode HDF5 byte arrays to strings."""
    return [item.decode("utf-8") if isinstance(item, bytes) else str(item) for item in values]


def convert_tisch_expression_file(
    expression_file: Path,
    source_root: Path,
    output_root: Path,
) -> dict[str, Any]:
    """Convert one TISCH raw HDF5 expression file to h5ad."""
    tissue = expression_file.parent.name
    dataset = expression_file.name.removesuffix("_expression.h5")
    metadata_file = expression_file.with_name(f"{dataset}_CellMetainfo_table.tsv")
    if not metadata_file.exists():
        raise FileNotFoundError(f"metadata file not found for {expression_file}: {metadata_file}")

    with h5py.File(expression_file, "r") as handle:
        data = handle["matrix/data"][:]
        barcodes = decode_array(handle["matrix/barcodes"][:])
        gene_ids = decode_array(handle["matrix/features/id"][:])
        gene_names = decode_array(handle["matrix/features/name"][:])
        indices = handle["matrix/indices"][:]
        indptr = handle["matrix/indptr"][:]
        shape = tuple(int(item) for item in handle["matrix/shape"][:])

    obs = pd.read_csv(metadata_file, sep="\t")
    if "Cell" not in obs.columns:
        raise ValueError(f"metadata file lacks Cell column: {metadata_file}")
    obs = obs.set_index("Cell")
    obs = obs.reindex(barcodes)
    if obs.isna().all(axis=None):
        raise ValueError(f"metadata did not align to barcodes for {expression_file}")
    obs["dataset"] = dataset
    obs["tissue"] = tissue
    obs["tumor"] = dataset.split("_")[0]

    if len(shape) != 2:
        raise ValueError(f"unexpected matrix shape in {expression_file}: {shape}")
    n_genes, n_cells = shape
    x = csr_matrix((data, indices, indptr), shape=(n_cells, n_genes))
    if x.shape[0] != len(barcodes):
        raise ValueError(
            f"barcode count mismatch for {expression_file}: "
            f"matrix rows={x.shape[0]}, barcodes={len(barcodes)}"
        )
    if x.shape[1] != len(gene_ids):
        raise ValueError(
            f"gene count mismatch for {expression_file}: "
            f"matrix columns={x.shape[1]}, genes={len(gene_ids)}"
        )
    var = pd.DataFrame(index=gene_ids)
    var["gene_symbols"] = gene_names
    var["feature_id"] = gene_ids
    adata = ad.AnnData(X=x, obs=obs, var=var)
    adata.layers["counts"] = adata.X.copy()

    output = output_root / tissue / f"{dataset}.h5ad"
    output.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(output)
    return {
        "dataset": dataset,
        "tissue": tissue,
        "source": str(expression_file),
        "metadata": str(metadata_file),
        "output": str(output),
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
    }


def preprocess_tisch_raw(
    *,
    source_root: Path,
    output_root: Path,
    report_path: Path,
) -> dict[str, Any]:
    """Convert all TISCH raw HDF5 expression files under a root."""
    files = sorted(source_root.glob("*/*_expression.h5"))
    if not files:
        raise FileNotFoundError(f"no *_expression.h5 files found under {source_root}")
    rows = [
        convert_tisch_expression_file(path, source_root, output_root)
        for path in files
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "source_root": str(source_root),
        "output_root": str(output_root),
        "n_datasets": len(rows),
        "total_cells": sum(int(row["n_cells"]) for row in rows),
        "datasets": rows,
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report
