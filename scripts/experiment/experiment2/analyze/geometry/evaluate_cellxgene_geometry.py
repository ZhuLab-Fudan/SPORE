#!/usr/bin/env python3
"""Evaluate ontology geometry and conditional dataset gap on CELLxGENE pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denominator = max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12)
    return float(np.dot(a, b) / denominator)


def _embedding_path(value: str) -> Path:
    path = Path(value)
    if path.is_dir():
        for candidate in (path / "embeddings.npy", path / "model_outputs" / "cell_emb.npy"):
            if candidate.is_file():
                return candidate
    if path.is_file():
        return path
    raise FileNotFoundError(path)


def _metadata_sidecar(path: Path) -> Path | None:
    candidates = [path.parent / "metadata.csv", path.parent / "adata_obs.csv", path.parent.parent / "metadata.csv"]
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--variant", action="append", required=True, help="name=embedding.npy or artifact directory")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    metadata = pd.read_csv(args.metadata)
    pairs = pd.read_csv(args.pairs)
    required = {
        "soma_joinid_a", "soma_joinid_b", "ontology_id_a", "ontology_id_b",
        "ontology_distance", "pair_kind", "tissue_general",
    }
    missing = required - set(pairs.columns)
    if missing:
        raise ValueError(f"{args.pairs}: missing columns {sorted(missing)}")
    metadata_ids = metadata["soma_joinid"].astype(str)
    if not set(pairs["soma_joinid_a"].astype(str)).issubset(set(metadata_ids)):
        raise ValueError("pair manifest refers to unknown soma_joinid_a")
    if not set(pairs["soma_joinid_b"].astype(str)).issubset(set(metadata_ids)):
        raise ValueError("pair manifest refers to unknown soma_joinid_b")
    rows: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    for item in args.variant:
        name, raw_path = item.split("=", 1)
        path = _embedding_path(raw_path)
        embedding = np.load(path, mmap_mode="r")
        if embedding.ndim != 2 or embedding.shape[0] != len(metadata):
            raise ValueError(f"{name}: embedding shape {embedding.shape} does not match metadata rows {len(metadata)}")
        sidecar = _metadata_sidecar(path)
        if sidecar is not None and "soma_joinid" in pd.read_csv(sidecar, nrows=0).columns:
            sidecar_ids = pd.read_csv(sidecar, usecols=["soma_joinid"])["soma_joinid"].astype(str)
            if len(sidecar_ids) != len(embedding) or set(sidecar_ids) != set(metadata_ids):
                raise ValueError(f"{name}: embedding sidecar does not cover the metadata soma_joinid set")
            row_by_id = {value: index for index, value in enumerate(sidecar_ids)}
        else:
            row_by_id = {value: index for index, value in enumerate(metadata_ids)}
        detail = pairs.copy()
        detail["variant"] = name
        detail["cosine_similarity"] = [
            _cosine(embedding[row_by_id[str(a)]], embedding[row_by_id[str(b)]])
            for a, b in zip(detail["soma_joinid_a"], detail["soma_joinid_b"], strict=True)
        ]
        rows.extend(detail.to_dict("records"))
        cross = detail[detail["pair_kind"] == "cross_dataset"]
        grouped = cross.groupby(["ontology_id_a", "ontology_id_b", "ontology_distance"], as_index=False).agg(
            cross_dataset_cosine=("cosine_similarity", "mean"), n_pairs=("cosine_similarity", "size"))
        rho = (
            float(spearmanr(grouped["cross_dataset_cosine"], -grouped["ontology_distance"]).statistic)
            if len(grouped) >= 2
            and grouped["cross_dataset_cosine"].nunique() >= 2
            and grouped["ontology_distance"].nunique() >= 2
            else None
        )
        same_score = detail.loc[detail["pair_kind"] == "same_dataset", "cosine_similarity"]
        cross_score = cross["cosine_similarity"]
        summaries.append({
            "variant": name, "rho_ontology_cross": rho,
            "same_dataset_similarity": float(same_score.mean()) if len(same_score) else None,
            "cross_dataset_similarity": float(cross_score.mean()) if len(cross_score) else None,
            "dataset_gap": float(same_score.mean() - cross_score.mean()) if len(same_score) and len(cross_score) else None,
        })
    if not rows:
        raise RuntimeError("No geometry scores were produced")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_dir / "cellxgene_geometry_pair_scores.csv", index=False)
    pd.DataFrame(summaries).to_csv(args.output_dir / "cellxgene_geometry_summary.csv", index=False)
    (args.output_dir / "run_manifest.json").write_text(json.dumps({
        "protocol": "Experiment 2 CELLxGENE ontology geometry and conditional dataset gap",
        "metadata": str(args.metadata), "pairs": str(args.pairs),
        "pair_manifest_shared": True, "variants": dict(item.split("=", 1) for item in args.variant),
    }, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
