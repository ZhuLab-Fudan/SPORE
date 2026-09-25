"""Shared split-validation utilities for benchmark artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def read_split(path: Path, id_column: str, split_column: str) -> pd.DataFrame:
    """Read a metadata split assignment with duplicate-ID validation."""
    df = pd.read_csv(path, usecols=[id_column, split_column])
    df[id_column] = df[id_column].astype(str)
    df[split_column] = df[split_column].astype(str)
    if df[id_column].duplicated().any():
        dupes = int(df[id_column].duplicated().sum())
        raise ValueError(f"{path} has duplicated {id_column} values: {dupes}")
    return df


def compare_splits(
    reference: pd.DataFrame,
    candidate: pd.DataFrame,
    id_column: str,
    split_column: str,
) -> dict[str, Any]:
    """Compare two split assignments by shared IDs and split labels."""
    merged = reference.merge(
        candidate,
        on=id_column,
        how="outer",
        suffixes=("_reference", "_candidate"),
        indicator=True,
    )
    missing_in_candidate = merged["_merge"].eq("left_only")
    extra_in_candidate = merged["_merge"].eq("right_only")
    shared = merged["_merge"].eq("both")
    mismatch = shared & (
        merged[f"{split_column}_reference"].astype(str)
        != merged[f"{split_column}_candidate"].astype(str)
    )
    return {
        "reference_rows": int(len(reference)),
        "candidate_rows": int(len(candidate)),
        "shared_ids": int(shared.sum()),
        "missing_in_candidate": int(missing_in_candidate.sum()),
        "extra_in_candidate": int(extra_in_candidate.sum()),
        "split_mismatches": int(mismatch.sum()),
        "ok": bool(
            missing_in_candidate.sum() == 0
            and extra_in_candidate.sum() == 0
            and mismatch.sum() == 0
        ),
        "first_missing_in_candidate": merged.loc[missing_in_candidate, id_column].head(10).tolist(),
        "first_extra_in_candidate": merged.loc[extra_in_candidate, id_column].head(10).tolist(),
        "first_split_mismatches": merged.loc[
            mismatch,
            [id_column, f"{split_column}_reference", f"{split_column}_candidate"],
        ]
        .head(10)
        .to_dict(orient="records"),
    }


def write_split_validation_md(report: dict[str, Any], path: Path) -> None:
    """Write split-validation report as markdown."""
    lines = [
        "# Shared Split Validation",
        "",
        f"Reference: `{report['reference']}`",
        "",
        "| Candidate | Rows | Shared IDs | Missing | Extra | Split mismatches | OK |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in report["candidates"]:
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{row['path']}`",
                    str(row["candidate_rows"]),
                    str(row["shared_ids"]),
                    str(row["missing_in_candidate"]),
                    str(row["extra_in_candidate"]),
                    str(row["split_mismatches"]),
                    str(row["ok"]),
                ]
            )
            + " |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate_shared_splits(
    *,
    reference_path: Path,
    candidate_paths: list[Path],
    id_column: str = "soma_joinid",
    split_column: str = "split",
    output_json: Path | None = None,
    output_md: Path | None = None,
) -> dict[str, Any]:
    """Validate that candidate metadata files match a reference split."""
    reference = read_split(reference_path, id_column, split_column)
    report: dict[str, Any] = {
        "reference": str(reference_path),
        "id_column": id_column,
        "split_column": split_column,
        "candidates": [],
    }
    for candidate_path in candidate_paths:
        candidate = read_split(candidate_path, id_column, split_column)
        row = compare_splits(reference, candidate, id_column, split_column)
        row["path"] = str(candidate_path)
        report["candidates"].append(row)

    if output_json:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if output_md:
        write_split_validation_md(report, output_md)
    return report
