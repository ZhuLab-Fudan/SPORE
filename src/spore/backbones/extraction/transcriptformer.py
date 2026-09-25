"""Input preparation helpers for frozen TranscriptFormer benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def prepare_symbol_mapped_h5ad(
    input_path: Path,
    output_path: Path,
    hgnc_tsv: Path,
    assay_value: str = "unknown",
) -> dict[str, object]:
    import anndata as ad
    import pandas as pd

    hgnc = pd.read_csv(hgnc_tsv, sep="\t", dtype=str, low_memory=False)
    approved = hgnc.loc[
        hgnc["symbol"].notna() & hgnc["ensembl_gene_id"].notna(),
        ["symbol", "ensembl_gene_id"],
    ].drop_duplicates("symbol", keep="first")
    symbol_to_ensembl = dict(zip(approved["symbol"], approved["ensembl_gene_id"]))

    adata = ad.read_h5ad(input_path)
    mapped = pd.Series(adata.var_names, index=adata.var_names).map(symbol_to_ensembl)
    keep = mapped.notna() & ~mapped.duplicated(keep="first")
    prepared = adata[:, keep.to_numpy()].copy()
    prepared.var["ensembl_id"] = mapped.loc[keep].to_numpy()
    if "assay" not in prepared.obs:
        prepared.obs["assay"] = assay_value
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prepared.write_h5ad(output_path)

    report = {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "hgnc_tsv": str(hgnc_tsv),
        "n_cells": int(prepared.n_obs),
        "n_genes_input": int(adata.n_vars),
        "n_genes_mapped_unique": int(prepared.n_vars),
        "gene_coverage": float(prepared.n_vars / adata.n_vars),
        "gene_col_name": "ensembl_id",
        "assay_value": assay_value,
    }
    output_path.with_suffix(".mapping.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def export_embeddings(
    input_path: Path,
    output_dir: Path,
    embedding_key: str = "embeddings",
) -> dict[str, object]:
    import anndata as ad

    adata = ad.read_h5ad(input_path)
    if embedding_key not in adata.obsm:
        raise KeyError(
            f"{embedding_key!r} not found; available keys: {list(adata.obsm.keys())}"
        )
    embedding = np.asarray(adata.obsm[embedding_key], dtype=np.float32)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_output = output_dir / "model_outputs"
    model_output.mkdir(parents=True, exist_ok=True)
    embedding_file = model_output / "cell_emb.npy"
    metadata_file = model_output / "adata_obs.csv"
    np.save(embedding_file, embedding)
    metadata = adata.obs.copy()
    metadata.insert(0, "adata_order", adata.obs_names.astype(str))
    metadata.to_csv(metadata_file, index=False)
    report = {
        "input_path": str(input_path),
        "embedding_key": embedding_key,
        "n_cells": int(embedding.shape[0]),
        "embedding_dim": int(embedding.shape[1]),
        "embedding_file": str(embedding_file),
        "metadata_csv": str(metadata_file),
    }
    (output_dir / "embedding_config.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hgnc-tsv", type=Path, required=True)
    parser.add_argument("--assay-value", default="unknown")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print(
        json.dumps(
            prepare_symbol_mapped_h5ad(
                args.input, args.output, args.hgnc_tsv, args.assay_value
            ),
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
