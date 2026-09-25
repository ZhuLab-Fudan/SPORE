"""Attention/GRN overlap analysis utilities."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def top_genes(
    attn: dict[str, Any],
    condition: str,
    tf_name: str,
    setting: str,
    topk: int,
) -> tuple[list[str], list[float]]:
    """Return the top attention-ranked genes for one perturbation condition."""
    gene_names = np.asarray(attn["gene_names"])
    tf_idx = np.where(gene_names == tf_name)[0]
    if len(tf_idx) != 1:
        raise ValueError(f"Expected one {tf_name} in gene_names, found {len(tf_idx)}")
    tf_idx = int(tf_idx[0])
    control = attn["ctrl"][:, tf_idx]
    perturbed = attn[condition][:, tf_idx]
    if setting == "difference":
        scores = perturbed - control
    elif setting == "control":
        scores = control
    else:
        scores = perturbed
    indices = np.argpartition(scores, -topk)[-topk:]
    order = np.argsort(scores[indices])[::-1]
    ordered = indices[order]
    return (
        list(gene_names[ordered]) + [tf_name],
        [float(scores[i]) for i in ordered] + [float("nan")],
    )


def score_overlap(targets: pd.DataFrame, genes: list[str]) -> tuple[dict[str, int], int, int]:
    """Score overlap with ranked ChIP-Atlas targets."""
    target_genes = list(targets["Target_genes"].astype(str).values)
    gene_to_rank = {gene: rank for rank, gene in enumerate(target_genes)}
    total_targets = len(target_genes)
    scores: dict[str, int] = {}
    for gene in set(genes).intersection(gene_to_rank):
        percentile = gene_to_rank[gene] / total_targets
        if percentile < 0.2:
            scores[gene] = 5
        elif percentile < 0.4:
            scores[gene] = 4
        elif percentile < 0.6:
            scores[gene] = 3
        elif percentile < 0.8:
            scores[gene] = 2
        else:
            scores[gene] = 1
    return scores, sum(scores.values()), len(scores)


def write_grn_markdown(summary: dict[str, Any], path: Path) -> None:
    """Write a compact markdown summary table."""
    lines = [
        "| model | condition | setting | top20_overlap | top20_rank_score | top100_overlap | top100_rank_score |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in summary["conditions"]:
        lines.append(
            "| {model} | {condition} | {setting} | {top20_overlap} | {top20_rank_score} | {top100_overlap} | {top100_rank_score} |".format(
                model=summary["model"],
                condition=row["condition"],
                setting=summary["setting"],
                top20_overlap=row["top20"]["overlap_count"],
                top20_rank_score=row["top20"]["rank_score"],
                top100_overlap=row["top100"]["overlap_count"],
                top100_rank_score=row["top100"]["rank_score"],
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze_attention_grn_overlap(
    *,
    attention_pkl: Path,
    target_tsv: Path,
    model: str,
    tf: str = "BHLHE40",
    setting: str = "difference",
    output_dir: Path = Path("results/tables"),
) -> dict[str, Any]:
    """Analyze attention outputs against ranked target genes and write tables."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with attention_pkl.open("rb") as handle:
        attn = pickle.load(handle)
    targets = pd.read_csv(target_tsv, sep="\t")

    rows = []
    summary: dict[str, Any] = {
        "model": model,
        "tf": tf,
        "setting": setting,
        "attention_pkl": str(attention_pkl),
        "target_tsv": str(target_tsv),
        "conditions": [],
    }
    metadata_keys = {"gene_ids", "gene_names", "ctrl"}
    for condition in sorted(key for key in attn if key not in metadata_keys):
        condition_summary: dict[str, Any] = {"condition": condition}
        for topk in [20, 100]:
            genes, scores = top_genes(attn, condition, tf, setting, topk)
            overlap_scores, rank_score, overlap_count = score_overlap(targets, genes[:-1])
            condition_summary[f"top{topk}"] = {
                "genes": genes,
                "attention_scores": scores,
                "overlap_scores": overlap_scores,
                "rank_score": rank_score,
                "overlap_count": overlap_count,
            }
            for rank, (gene, attention_score) in enumerate(zip(genes, scores), start=1):
                rows.append(
                    {
                        "model": model,
                        "condition": condition,
                        "setting": setting,
                        "topk": topk,
                        "rank": rank,
                        "gene": gene,
                        "attention_score": attention_score,
                        "chip_atlas_overlap": gene in overlap_scores,
                        "chip_atlas_rank_score": overlap_scores.get(gene, 0),
                    }
                )
        summary["conditions"].append(condition_summary)

    prefix = f"scfm_bench_attention_grn_{model.lower()}_{tf.lower()}_{setting}"
    pd.DataFrame(rows).to_csv(output_dir / f"{prefix}_top_genes.csv", index=False)
    (output_dir / f"{prefix}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    write_grn_markdown(summary, output_dir / f"{prefix}_summary.md")
    return {
        "conditions": len(summary["conditions"]),
        "output_prefix": str(output_dir / prefix),
    }
