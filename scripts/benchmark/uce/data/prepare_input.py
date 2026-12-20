#!/usr/bin/env python3
"""Prepare an AnnData file for UCE, which expects gene symbols as var_names."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-h5ad", type=Path, required=True)
    parser.add_argument("--output-h5ad", type=Path, required=True)
    parser.add_argument("--gene-symbol-column", default="feature_name")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    adata = ad.read_h5ad(args.input_h5ad)
    if args.gene_symbol_column in adata.var:
        symbols = adata.var[args.gene_symbol_column].astype(str)
        symbol_source = f"var[{args.gene_symbol_column!r}]"
    else:
        symbols = adata.var_names.to_series(index=adata.var_names).astype(str)
        symbol_source = "var_names"
    keep = symbols.notna() & (symbols.str.len() > 0) & ~symbols.duplicated(keep="first")
    prepared = adata[:, keep.to_numpy()].copy()
    prepared.var["spore_original_var_name"] = prepared.var_names.astype(str)
    prepared.var_names = symbols.loc[keep].to_numpy()
    prepared.var_names_make_unique()
    args.output_h5ad.parent.mkdir(parents=True, exist_ok=True)
    prepared.write_h5ad(args.output_h5ad)
    report = {
        "input_h5ad": str(args.input_h5ad),
        "output_h5ad": str(args.output_h5ad),
        "gene_symbol_column": args.gene_symbol_column,
        "symbol_source": symbol_source,
        "n_cells": int(prepared.n_obs),
        "n_genes_input": int(adata.n_vars),
        "n_genes_symbol_unique": int(prepared.n_vars),
        "gene_coverage": float(prepared.n_vars / adata.n_vars),
    }
    args.output_h5ad.with_suffix(".mapping.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
