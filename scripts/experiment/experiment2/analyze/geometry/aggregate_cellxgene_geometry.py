#!/usr/bin/env python3
"""Aggregate CELLxGENE geometry without treating pairs as independent cells."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr


def _rho(frame: pd.DataFrame) -> float | None:
    grouped = frame.groupby(
        ["ontology_id_a", "ontology_id_b", "ontology_distance"],
        as_index=False,
    )["cosine_similarity"].mean()
    if len(grouped) < 2 or grouped["cosine_similarity"].nunique() < 2:
        return None
    if grouped["ontology_distance"].nunique() < 2:
        return None
    value = spearmanr(
        grouped["cosine_similarity"], -grouped["ontology_distance"]
    ).statistic
    return float(value) if pd.notna(value) else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunksize", type=int, default=250_000)
    args = parser.parse_args()

    required = {
        "tissue_general",
        "ontology_id_a",
        "ontology_id_b",
        "ontology_distance",
        "pair_kind",
        "variant",
        "cosine_similarity",
    }
    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(args.input, chunksize=args.chunksize):
        missing = required - set(chunk.columns)
        if missing:
            raise ValueError(f"{args.input}: missing columns {sorted(missing)}")
        chunks.append(chunk[list(required)].copy())
    if not chunks:
        raise ValueError(f"No rows found in {args.input}")
    pairs = pd.concat(chunks, ignore_index=True)
    pairs["tissue_general"] = pairs["tissue_general"].fillna("__missing__").astype(str)

    rows: list[dict[str, object]] = []
    for variant, variant_frame in pairs.groupby("variant", sort=False):
        cross = variant_frame[variant_frame["pair_kind"].eq("cross_dataset")]
        same = variant_frame[variant_frame["pair_kind"].eq("same_dataset")]

        rho_by_tissue = [
            value
            for _, tissue_frame in cross.groupby("tissue_general", sort=False)
            if (value := _rho(tissue_frame)) is not None
        ]

        # Dataset gap is conditional on the same biological stratum
        # (tissue_general, cell ontology label). Cross-label pairs belong to
        # the ontology-organization endpoint, not the dataset-shortcut test.
        same = same[same["ontology_id_a"].eq(same["ontology_id_b"])]
        cross_same_label = cross[cross["ontology_id_a"].eq(cross["ontology_id_b"])]
        same_means = same.groupby("tissue_general")["cosine_similarity"].mean()
        cross_means = cross_same_label.groupby("tissue_general")["cosine_similarity"].mean()
        matched = same_means.index.intersection(cross_means.index)
        gaps = (same_means.loc[matched] - cross_means.loc[matched]).tolist()
        rows.append(
            {
                "variant": variant,
                "rho_ontology_cross_macro_tissue": (
                    float(sum(rho_by_tissue) / len(rho_by_tissue))
                    if rho_by_tissue
                    else None
                ),
                "n_tissue_strata_with_rho": len(rho_by_tissue),
                "dataset_gap_macro_tissue": float(sum(gaps) / len(gaps)) if gaps else None,
                "n_matched_tissue_strata": len(gaps),
                "same_dataset_similarity_macro_tissue": (
                    float(same_means.loc[matched].mean()) if len(matched) else None
                ),
                "cross_dataset_similarity_macro_tissue": (
                    float(cross_means.loc[matched].mean()) if len(matched) else None
                ),
                "n_rows": len(variant_frame),
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(args.output, index=False)
    manifest = args.output.with_name(args.output.stem + "_manifest.json")
    manifest.write_text(
        json.dumps(
            {
                "protocol": "ontology pairs averaged within tissue_general strata; dataset gap restricted to matched cell ontology labels",
                "input": str(args.input),
                "chunksize": args.chunksize,
                "rows": int(len(pairs)),
                "output": str(args.output),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(result.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
