#!/usr/bin/env python3
"""Build the final E3 positive case and metric-boundary companion.

This is a post-lock analysis of committed per-cell predictions. It performs no
training, inference, checkpoint access, or candidate reselection.
"""

from __future__ import annotations

import json
import sys
import argparse
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import binomtest, pearsonr, spearmanr

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from e3_case_lib import id2name, ontology_context  # noqa: E402
from spore.ontology.metrics import ancestor_closure  # noqa: E402

NEURO_ROOT = REPO / "results/runs/experiment3/neuro_case_study_20260918"
LBCL_ROOT = REPO / "results/runs/experiment3/cell_case_study_20260918/lbcl"
OUT_ROOT = REPO / "results/runs/experiment3/e3_final_case_studies_20260921"
FIG_ROOT = REPO / "results/figures/experiment3"
TABLE_ROOT = REPO / "results/tables/experiment3"

SEED = 20260921
N_BOOTSTRAP = 10_000
N_PERMUTATION = 10_000

# ---------------------------------------------------------------------------
# STYLE — every visual token lives in this block. To restyle a figure for the
# paper, edit values here (or the per-panel geometry constants in the
# draw_* functions) and re-run the script; numbers are never affected.
# ---------------------------------------------------------------------------
SURFACE = "#ffffff"
INK = "#161616"
INK_SECONDARY = "#5a5a5a"
GRID = "#dddddd"

# Ontology-relation palette (colorblind-safe). Semantics: the two hAcc-
# accepted classes are greens (exact = dark, more specific = light), the
# coarsening class is blue, off-branch classes are warm (sibling = mustard,
# unrelated = orange).
EXACT = "#238b45"
DESCENDANT = "#74c476"
ANCESTOR = "#377eb8"
SIBLING = "#e6ab02"
UNRELATED = "#d95f02"

RELATION_ORDER = ["exact", "descendant", "ancestor", "sibling", "unrelated"]
RELATION_COLORS = {
    "exact": EXACT,
    "descendant": DESCENDANT,
    "ancestor": ANCESTOR,
    "sibling": SIBLING,
    "unrelated": UNRELATED,
}
# Relations drawn with white in-bar labels (dark fills); the rest use INK.
RELATIONS_DARK_FILL = {"exact", "ancestor", "unrelated"}

# UMAP display style. The 2-D layouts are precomputed and stored as untracked
# staging binaries; this script only plots them.
# - neuro: staged by stage_e3_neuro_case_umap.py (PCA-50 + z-score, then UMAP
#   euclidean, n_neighbors=30, min_dist=0.1, seed 42)
# - LBCL: staged inside run_e3_cell_case_study.py gate G9 (UMAP cosine,
#   n_neighbors=30, min_dist=0.1, seed 42, raw embeddings)
UMAP_LAYOUT_NPZ_NEURO = NEURO_ROOT / "gate" / "umap_layout.npz"
UMAP_LAYOUT_NPZ_LBCL = LBCL_ROOT / "gate" / "umap_layout.npz"
UMAP_POINT_SIZE = 9
UMAP_POINT_ALPHA = 0.85
UMAP_STUDY_CMAP = "tab20"

# LBCL branch (lineage) display names for the per-branch breakdown bars.
LBCL_BRANCH_LABELS = {
    "CL:0000738": "Immune",
    "CL:0000115": "Endothelial",
    "CL:0000187": "Muscle",
    "CL:0002320": "Connective",
}
RELATION_LABELS = {
    "exact": "Exact",
    "descendant": "More specific",
    "ancestor": "Less specific",
    "sibling": "Sibling",
    "unrelated": "Unrelated",
}

COMPARTMENT_ORDER = [
    "excitatory",
    "inhibitory",
    "astrocytic",
    "microglial",
    "oligodendroglial",
]
COMPARTMENT_COLORS = {
    "excitatory": "#3b6fb6",
    "inhibitory": "#2a9d8f",
    "astrocytic": "#cc79a7",
    "microglial": "#8c6d31",
    "oligodendroglial": "#7f7f7f",
    "other": "#bdbdbd",
}
COMPARTMENT_LABELS = {
    "excitatory": "Excitatory",
    "inhibitory": "Inhibitory",
    "astrocytic": "Astrocytic",
    "microglial": "Microglial",
    "oligodendroglial": "Oligodendroglial",
    "other": "Other / specificity lost",
}

PAIR_SPECS = [
    ("BA17 (V1)", "BA9"),
    ("BA17 (V1)", "BA10"),
]

TISSUE_CONFLICTING_DESCENDANTS = {
    "cardiac blood vessel endothelial cell": "cardiac",
    "endothelial cell of respiratory system lymphatic vessel": "respiratory",
    "Kupffer cell": "liver",
    "alveolar macrophage": "lung",
    "microglial cell": "central nervous system",
    "enteric smooth muscle cell": "gastrointestinal tract",
}


def configure_plotting() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "DejaVu Sans",
            "font.size": 6.5,
            "axes.titlesize": 7,
            "axes.labelsize": 6.2,
            "xtick.labelsize": 5.5,
            "ytick.labelsize": 5.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def dataframe_to_markdown(
    frame: pd.DataFrame, float_digits: int | None = None
) -> str:
    def render_value(value) -> str:
        if pd.isna(value):
            return ""
        if float_digits is not None and isinstance(value, (float, np.floating)):
            return f"{float(value):.{float_digits}f}"
        return str(value)

    headers = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(render_value(value) for value in row) + " |")
    return "\n".join(lines)


def biological_compartment(cl_id: str, graph) -> str:
    closure = ancestor_closure(graph, cl_id)
    oligodendroglial = ("CL:0000128", "CL:0002453")
    if cl_id in oligodendroglial or any(anchor in closure for anchor in oligodendroglial):
        return "oligodendroglial"
    anchors = (
        ("excitatory", "CL:0000679"),
        ("inhibitory", "CL:0000099"),
        ("astrocytic", "CL:0000127"),
        ("microglial", "CL:0000129"),
    )
    for compartment, anchor in anchors:
        if anchor in closure:
            return compartment
    return "other"


def rowwise_pearson(reference: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    reference_centered = reference - reference.mean()
    candidates_centered = candidates - candidates.mean(axis=1, keepdims=True)
    numerator = candidates_centered @ reference_centered
    denominator = np.linalg.norm(reference_centered) * np.linalg.norm(
        candidates_centered, axis=1
    )
    result = np.full(len(candidates), np.nan, dtype=float)
    valid = denominator > 0
    result[valid] = numerator[valid] / denominator[valid]
    return result


def relation_counts(frame: pd.DataFrame) -> dict[str, int]:
    counts = frame["relation"].value_counts().to_dict()
    return {relation: int(counts.get(relation, 0)) for relation in RELATION_ORDER}


def donor_delta_matrix(
    frame: pd.DataFrame,
    region_a: str,
    region_b: str,
    source: str,
    donors: list[str],
) -> np.ndarray:
    matrix = []
    column = f"{source}_compartment"
    for donor in donors:
        donor_frame = frame[frame["donor_id"] == donor]
        region_a_frame = donor_frame[donor_frame["fine_region"] == region_a]
        region_b_frame = donor_frame[donor_frame["fine_region"] == region_b]
        matrix.append(
            [
                float(region_a_frame[column].eq(compartment).mean())
                - float(region_b_frame[column].eq(compartment).mean())
                for compartment in COMPARTMENT_ORDER
            ]
        )
    return np.asarray(matrix, dtype=float)


def compartment_pair_analysis(
    frame: pd.DataFrame,
    region_a: str,
    region_b: str,
    rng: np.random.Generator,
) -> tuple[dict, pd.DataFrame]:
    pair_frame = frame[frame["fine_region"].isin([region_a, region_b])].copy()
    donors_a = set(pair_frame.loc[pair_frame["fine_region"] == region_a, "donor_id"])
    donors_b = set(pair_frame.loc[pair_frame["fine_region"] == region_b, "donor_id"])
    donors = sorted(donors_a & donors_b)
    study_delta = donor_delta_matrix(pair_frame, region_a, region_b, "study", donors)
    spore_delta = donor_delta_matrix(pair_frame, region_a, region_b, "spore", donors)
    study_mean = study_delta.mean(axis=0)
    spore_mean = spore_delta.mean(axis=0)
    observed_pearson = float(pearsonr(study_mean, spore_mean).statistic)
    observed_spearman = float(spearmanr(study_mean, spore_mean).statistic)
    observed_mae = float(np.mean(np.abs(study_mean - spore_mean)))

    bootstrap_indices = rng.integers(
        0, len(donors), size=(N_BOOTSTRAP, len(donors))
    )
    bootstrap_study = study_delta[bootstrap_indices].mean(axis=1)
    bootstrap_spore = spore_delta[bootstrap_indices].mean(axis=1)
    bootstrap_pearson = np.asarray(
        [
            pearsonr(reference, prediction).statistic
            if np.std(reference) > 0 and np.std(prediction) > 0
            else np.nan
            for reference, prediction in zip(bootstrap_study, bootstrap_spore)
        ]
    )
    bootstrap_mae = np.mean(np.abs(bootstrap_study - bootstrap_spore), axis=1)

    permuted_spore_sum = np.zeros((N_PERMUTATION, len(COMPARTMENT_ORDER)))
    all_compartments = COMPARTMENT_ORDER + ["other"]
    for donor in donors:
        donor_frame = pair_frame[pair_frame["donor_id"] == donor]
        group_counts = np.asarray(
            [
                donor_frame["spore_compartment"].eq(compartment).sum()
                for compartment in all_compartments
            ],
            dtype=int,
        )
        n_region_a = int(donor_frame["fine_region"].eq(region_a).sum())
        n_region_b = int(donor_frame["fine_region"].eq(region_b).sum())
        draws_a = rng.multivariate_hypergeometric(
            group_counts, n_region_a, size=N_PERMUTATION
        )
        draws_b = group_counts - draws_a
        permuted_spore_sum += (
            draws_a[:, : len(COMPARTMENT_ORDER)] / n_region_a
            - draws_b[:, : len(COMPARTMENT_ORDER)] / n_region_b
        )
    permuted_spore_mean = permuted_spore_sum / len(donors)
    permutation_pearson = rowwise_pearson(study_mean, permuted_spore_mean)
    permutation_p = float(
        (1 + np.sum(permutation_pearson >= observed_pearson))
        / (N_PERMUTATION + 1)
    )

    nonzero = (study_delta != 0.0) & (spore_delta != 0.0)
    sign_agree = np.sign(study_delta[nonzero]) == np.sign(spore_delta[nonzero])
    sign_successes = int(sign_agree.sum())
    sign_total = int(sign_agree.size)
    sign_interval = binomtest(sign_successes, sign_total).proportion_ci(
        confidence_level=0.95, method="wilson"
    )

    pair_name = f"{region_a}-{region_b}"
    rows = []
    for donor_index, donor in enumerate(donors):
        donor_frame = pair_frame[pair_frame["donor_id"] == donor]
        n_region_a = int(donor_frame["fine_region"].eq(region_a).sum())
        n_region_b = int(donor_frame["fine_region"].eq(region_b).sum())
        for compartment_index, compartment in enumerate(COMPARTMENT_ORDER):
            rows.append(
                {
                    "region_pair": pair_name,
                    "donor": donor,
                    "compartment": compartment,
                    "study_delta": float(study_delta[donor_index, compartment_index]),
                    "spore_delta": float(spore_delta[donor_index, compartment_index]),
                    "n_region_a": n_region_a,
                    "n_region_b": n_region_b,
                }
            )
    delta_table = pd.DataFrame(rows)

    compartment_rows = []
    for compartment_index, compartment in enumerate(COMPARTMENT_ORDER):
        study_boot = bootstrap_study[:, compartment_index]
        spore_boot = bootstrap_spore[:, compartment_index]
        compartment_rows.append(
            {
                "compartment": compartment,
                "study_mean_delta": float(study_mean[compartment_index]),
                "spore_mean_delta": float(spore_mean[compartment_index]),
                "study_ci_low": float(np.percentile(study_boot, 2.5)),
                "study_ci_high": float(np.percentile(study_boot, 97.5)),
                "spore_ci_low": float(np.percentile(spore_boot, 2.5)),
                "spore_ci_high": float(np.percentile(spore_boot, 97.5)),
            }
        )

    summary = {
        "region_pair": pair_name,
        "region_a": region_a,
        "region_b": region_b,
        "paired_donors": donors,
        "n_paired_donors": len(donors),
        "paired_region_cells": int(len(pair_frame[pair_frame["donor_id"].isin(donors)])),
        "pearson": observed_pearson,
        "pearson_bootstrap_ci": [
            float(np.nanpercentile(bootstrap_pearson, 2.5)),
            float(np.nanpercentile(bootstrap_pearson, 97.5)),
        ],
        "spearman": observed_spearman,
        "mae": observed_mae,
        "mae_bootstrap_ci": [
            float(np.percentile(bootstrap_mae, 2.5)),
            float(np.percentile(bootstrap_mae, 97.5)),
        ],
        "permutation_p": permutation_p,
        "permutation_null_ci": [
            float(np.nanpercentile(permutation_pearson, 2.5)),
            float(np.nanpercentile(permutation_pearson, 97.5)),
        ],
        "sign_agreement": float(sign_successes / sign_total),
        "sign_agreement_n": sign_total,
        "sign_agreement_ci": [float(sign_interval.low), float(sign_interval.high)],
        "compartments": compartment_rows,
    }
    return summary, delta_table


def neuro_analysis() -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    context = ontology_context()
    frame = pd.read_csv(
        NEURO_ROOT / "neuro_per_cell_classifications.csv",
        dtype={"soma_joinid": str, "donor_id": str},
    )
    frame["study_compartment"] = frame["true_cl_id"].map(
        lambda cl_id: biological_compartment(cl_id, context["graph"])
    )
    frame["spore_compartment"] = frame["pred_cl_id"].map(
        lambda cl_id: biological_compartment(cl_id, context["graph"])
    )
    fine_frame = frame.dropna(subset=["fine_region"]).copy()
    rng = np.random.default_rng(SEED)
    pair_summaries = []
    pair_tables = []
    for region_a, region_b in PAIR_SPECS:
        summary, table = compartment_pair_analysis(
            fine_frame, region_a, region_b, rng
        )
        pair_summaries.append(summary)
        pair_tables.append(table)
    delta_table = pd.concat(pair_tables, ignore_index=True)

    full_counts = relation_counts(frame)
    fine_counts = relation_counts(fine_frame)
    summary = {
        "status": "post-lock robustness extension; no retraining or re-inference",
        "source": str(NEURO_ROOT.relative_to(REPO)),
        "locked_sample": {
            "n_cells": int(len(frame)),
            "n_donors": int(frame["donor_id"].nunique()),
            "relation_counts": full_counts,
            "strict_accuracy": full_counts["exact"] / len(frame),
            "descendant_compatible_accuracy": (
                full_counts["exact"] + full_counts["descendant"]
            )
            / len(frame),
        },
        "fine_region_subset": {
            "n_cells": int(len(fine_frame)),
            "n_donors": int(fine_frame["donor_id"].nunique()),
            "region_counts": {
                region: int(count)
                for region, count in fine_frame["fine_region"].value_counts().items()
            },
            "relation_counts": fine_counts,
            "strict_accuracy": fine_counts["exact"] / len(fine_frame),
            "descendant_compatible_accuracy": (
                fine_counts["exact"] + fine_counts["descendant"]
            )
            / len(fine_frame),
            "predicted_other_fraction": float(
                fine_frame["spore_compartment"].eq("other").mean()
            ),
        },
        "compartment_definition": {
            "primary": COMPARTMENT_ORDER,
            "other": "Predictions not assignable to the five prespecified biological compartments",
            "oligodendroglial": "Cell Ontology oligodendrocyte and OPC branches combined for biological composition analysis",
        },
        "bootstrap": {"replicates": N_BOOTSTRAP, "unit": "paired donor"},
        "permutation": {
            "replicates": N_PERMUTATION,
            "seed": SEED,
            "null": "shuffle SPORE compartment labels across the two regions within each paired donor while preserving donor label totals and region sizes",
        },
        "paired_region_contrasts": pair_summaries,
    }

    compartment_table = (
        fine_frame.groupby(
            ["fine_region", "study_compartment", "spore_compartment"],
            observed=True,
        )
        .size()
        .rename("n")
        .reset_index()
    )
    return summary, delta_table, compartment_table


def lbcl_analysis() -> tuple[dict, pd.DataFrame]:
    names = id2name()
    frame = pd.read_csv(LBCL_ROOT / "per_cell_classifications.csv")
    frame["true_name"] = frame["canonical_true"].map(names).fillna(frame["canonical_true"])
    frame["pred_name"] = frame["canonical_pred"].map(names).fillna(frame["canonical_pred"])
    transitions = (
        frame.groupby(["true_name", "pred_name", "kind"], observed=True)
        .size()
        .rename("n")
        .reset_index()
        .sort_values("n", ascending=False)
    )
    transitions["context_flag"] = "not adjudicated"
    transitions["conflicting_anatomy"] = ""
    for predicted_name, anatomy in TISSUE_CONFLICTING_DESCENDANTS.items():
        mask = transitions["pred_name"].eq(predicted_name) & transitions["kind"].eq(
            "descendant"
        )
        transitions.loc[mask, "context_flag"] = "explicit tissue-context conflict"
        transitions.loc[mask, "conflicting_anatomy"] = anatomy

    relation_count = Counter(frame["kind"])
    conflicting = transitions[
        transitions["context_flag"].eq("explicit tissue-context conflict")
    ]
    conflicting_count = int(conflicting["n"].sum())
    descendant_count = int(relation_count["descendant"])
    summary = {
        "status": "post-lock limitation audit; no retraining or re-inference",
        "source": str(LBCL_ROOT.relative_to(REPO)),
        "n_cells": int(len(frame)),
        "relation_counts": {
            relation: int(relation_count.get(relation, 0))
            for relation in RELATION_ORDER
        },
        "hacc": float(
            (relation_count["exact"] + relation_count["descendant"]) / len(frame)
        ),
        "descendant_count": descendant_count,
        "explicit_tissue_context_conflict_count": conflicting_count,
        "explicit_tissue_context_conflict_fraction_of_descendants": float(
            conflicting_count / descendant_count
        ),
        "rule": "Conservative name-based lower bound: descendant labels with an explicit organ-restricted modifier incompatible with lymph-node tissue",
        "conflicting_descendants": conflicting[
            ["true_name", "pred_name", "n", "conflicting_anatomy"]
        ].to_dict(orient="records"),
        "marker_panel_disposition": {
            "status": "excluded from final candidate",
            "reason": "The old color scale normalized the selected seven marker genes by their own subtotal rather than whole-library counts; two comparison rows had n=1.",
        },
    }
    return summary, transitions


def draw_relation_panel(axis, neuro_summary: dict) -> None:
    axis.set_title("A. Annotation fidelity", loc="left", pad=5)
    rows = [
        ("Full lock", neuro_summary["locked_sample"]),
        ("Fine-area", neuro_summary["fine_region_subset"]),
    ]
    for row_index, (label, metrics) in enumerate(rows):
        counts = metrics["relation_counts"]
        total = sum(counts.values())
        left = 0.0
        for relation in RELATION_ORDER:
            fraction = counts[relation] / total
            axis.barh(
                row_index,
                fraction,
                left=left,
                height=0.46,
                color=RELATION_COLORS[relation],
                edgecolor="white",
                linewidth=0.5,
            )
            if fraction >= 0.075:
                axis.text(
                    left + fraction / 2,
                    row_index,
                    f"{100 * fraction:.0f}%",
                    ha="center",
                    va="center",
                    color="white" if relation in RELATIONS_DARK_FILL else INK,
                    fontsize=7,
                )
            left += fraction
    axis.set_yticks([0, 1], [row[0] for row in rows])
    axis.tick_params(axis="y", labelsize=5.2, pad=1)
    axis.invert_yaxis()
    axis.set_xlim(0, 1)
    axis.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25", "50", "75", "100"])
    axis.set_xlabel("fraction of nuclei (%)")
    axis.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    handles = [
        Line2D([0], [0], marker="s", linestyle="", color=RELATION_COLORS[relation], markersize=6)
        for relation in RELATION_ORDER
    ]
    axis.legend(
        handles,
        [RELATION_LABELS[relation] for relation in RELATION_ORDER],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.34),
        ncol=3,
        frameon=False,
        fontsize=6.5,
        columnspacing=0.9,
        handletextpad=0.3,
    )
    axis.text(
        0.0,
        1.32,
        "Fine-area strict 0.727; compatible 0.817",
        transform=axis.transAxes,
        fontsize=7.2,
        color=INK_SECONDARY,
        va="top",
    )


def draw_contrast_panel(
    axis,
    pair_summary: dict,
    delta_table: pd.DataFrame,
    panel: str,
    *,
    show_statistics: bool = True,
) -> None:
    region_pair = pair_summary["region_pair"]
    pair_rows = delta_table[delta_table["region_pair"] == region_pair]
    axis.set_title(
        f"{panel}. Donor-paired BA17–{pair_summary['region_b']}",
        loc="left",
        pad=3,
        fontsize=6.7,
    )
    all_values = []
    for compartment in COMPARTMENT_ORDER:
        rows = pair_rows[pair_rows["compartment"] == compartment]
        color = COMPARTMENT_COLORS[compartment]
        axis.scatter(
            rows["study_delta"],
            rows["spore_delta"],
            s=12,
            color=color,
            alpha=0.22,
            linewidths=0,
            zorder=2,
        )
        compartment_summary = next(
            item
            for item in pair_summary["compartments"]
            if item["compartment"] == compartment
        )
        x_value = compartment_summary["study_mean_delta"]
        y_value = compartment_summary["spore_mean_delta"]
        x_error = np.asarray(
            [
                [x_value - compartment_summary["study_ci_low"]],
                [compartment_summary["study_ci_high"] - x_value],
            ]
        )
        y_error = np.asarray(
            [
                [y_value - compartment_summary["spore_ci_low"]],
                [compartment_summary["spore_ci_high"] - y_value],
            ]
        )
        axis.errorbar(
            x_value,
            y_value,
            xerr=x_error,
            yerr=y_error,
            fmt="o",
            ms=5.5,
            color=color,
            ecolor=color,
            elinewidth=0.9,
            capsize=2,
            mec="white",
            mew=0.6,
            zorder=4,
        )
        all_values.extend(rows["study_delta"].tolist())
        all_values.extend(rows["spore_delta"].tolist())
    limit = max(0.08, float(np.max(np.abs(all_values))) * 1.14)
    axis.plot([-limit, limit], [-limit, limit], ls="--", lw=0.8, color="#777777", zorder=1)
    axis.axhline(0, color=GRID, lw=0.6, zorder=0)
    axis.axvline(0, color=GRID, lw=0.6, zorder=0)
    axis.set_xlim(-limit, limit)
    axis.set_ylim(-limit, limit)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("Reference mean Δ fraction")
    axis.set_ylabel("SPORE mean Δ fraction")
    if show_statistics:
        pearson_low, pearson_high = pair_summary["pearson_bootstrap_ci"]
        axis.text(
            0.03,
            0.97,
            f"{pair_summary['n_paired_donors']} paired donors\n"
            f"r={pair_summary['pearson']:.2f} (95% CI {pearson_low:.2f}–{pearson_high:.2f})\n"
            f"MAE={pair_summary['mae']:.3f}; perm. p={pair_summary['permutation_p']:.4f}",
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=5.5,
            linespacing=1.05,
            bbox={"boxstyle": "round,pad=0.20", "fc": "white", "ec": "#cccccc", "lw": 0.6},
        )


def short_study_label(cl_id: str, max_length: int = 16) -> str:
    raw = id2name().get(cl_id, cl_id)
    short = (
        raw.replace("glutamatergic cortical neuron", "")
        .replace("glutamatergic neuron", "EN")
        .replace("GABAergic interneuron", "IN")
        .replace("caudal ganglionic eminence derived interneuron", "CGE")
        .replace("oligodendrocyte precursor cell", "OPC")
        .replace("oligodendrocyte", "Oligo")
        .replace("microglial cell", "Microglia")
    )
    short = " ".join(short.split()) or raw
    return short if len(short) <= max_length else short[: max_length - 1] + "…"


def style_umap_axis(axis, title: str) -> None:
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_aspect("equal")
    axis.set_title(title, loc="left", pad=2, fontsize=6.2)
    for spine in ("top", "right", "bottom", "left"):
        axis.spines[spine].set_visible(True)
        axis.spines[spine].set_color(INK_SECONDARY)
        axis.spines[spine].set_linewidth(0.8)


def draw_umap_panels(
    figure,
    grid_row,
    *,
    npz_path: Path,
    cells: pd.DataFrame,
    cl_column: str,
    relation_column: str,
    group_column: str,
    group_order: list[str] | None,
    panel_letters: tuple[str, str],
    label_max_length: int = 16,
    study_legend_ncol: int = 3,
) -> None:
    """Two UMAP panels: study reference labels | ontology relation.

    The 2-D layout is precomputed (see the STYLE block); it is illustrative
    context only, never quantitative evidence. Each panel carries its own
    titled legend directly beneath its scatter. Study labels are ordered by
    `group_column` (explicit `group_order`, or descending group size when
    None; unassigned cells last), then by descending size within a group.
    """
    if not npz_path.exists():
        raise SystemExit(f"{npz_path} missing -- re-stage it (see STYLE block)")
    npz = np.load(npz_path, allow_pickle=True)
    layout = np.asarray(npz["layout"])
    order_map = {str(sid): index for index, sid in enumerate(npz["cell_order"])}
    pos = np.stack([layout[order_map[sid]] for sid in cells["soma_joinid"]])
    assert len(pos) == len(cells), f"UMAP covers {len(pos)} cells, want {len(cells)}"

    host = figure.add_subplot(grid_row)
    host.set_axis_off()
    sub = grid_row.subgridspec(
        2,
        2,
        height_ratios=[1.0, 0.34],
        hspace=0.02,
        wspace=0.08,
    )
    axis_study = figure.add_subplot(sub[0, 0])
    axis_relation = figure.add_subplot(sub[0, 1])
    axis_study_legend = figure.add_subplot(sub[1, 0])
    axis_study_legend.set_axis_off()
    axis_relation_legend = figure.add_subplot(sub[1, 1])
    axis_relation_legend.set_axis_off()

    if group_order is None:
        group_order = [
            group
            for group, _ in sorted(
                cells.groupby(group_column, dropna=True).size().items(),
                key=lambda kv: -kv[1],
            )
        ]
    keys = []
    for group in group_order + [None]:
        subframe = (
            cells[cells[group_column].isna()]
            if group is None
            else cells[cells[group_column] == group]
        )
        keys += [
            cl_id
            for cl_id, _ in sorted(
                subframe.groupby(cl_column).size().items(), key=lambda kv: -kv[1]
            )
        ]
    palette = plt.get_cmap(UMAP_STUDY_CMAP).colors
    study_colors = {cl_id: palette[i % 20] for i, cl_id in enumerate(keys)}
    axis_study.scatter(
        pos[:, 0],
        pos[:, 1],
        s=UMAP_POINT_SIZE,
        c=[study_colors[cl_id] for cl_id in cells[cl_column]],
        alpha=UMAP_POINT_ALPHA,
        linewidths=0,
        rasterized=True,
    )
    style_umap_axis(axis_study, f"{panel_letters[0]}. Study reference labels")

    for relation in ("descendant", "ancestor", "sibling", "exact", "unrelated"):
        mask = (cells[relation_column] == relation).to_numpy()
        axis_relation.scatter(
            pos[mask, 0],
            pos[mask, 1],
            s=UMAP_POINT_SIZE,
            color=RELATION_COLORS[relation],
            alpha=UMAP_POINT_ALPHA,
            linewidths=0,
            rasterized=True,
        )
    style_umap_axis(
        axis_relation, f"{panel_letters[1]}. SPORE prediction relation to reference"
    )

    from matplotlib.legend import Legend

    study_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markersize=4,
            markerfacecolor=study_colors[cl_id],
            markeredgecolor="none",
        )
        for cl_id in keys
    ]
    study_legend = Legend(
        axis_study_legend,
        study_handles,
        [short_study_label(cl_id, label_max_length) for cl_id in keys],
        title="Reference cell types",
        loc="upper center",
        ncol=study_legend_ncol,
        fontsize=5.6,
        title_fontsize=6.3,
        markerscale=0.8,
        handletextpad=0.15,
        labelspacing=0.24,
        columnspacing=0.7,
        borderaxespad=0.1,
        frameon=False,
    )
    axis_study_legend.add_artist(study_legend)

    counts = cells[relation_column].value_counts()
    relation_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markersize=4,
            markerfacecolor=RELATION_COLORS[relation],
            markeredgecolor="none",
        )
        for relation in RELATION_ORDER
    ]
    relation_legend = Legend(
        axis_relation_legend,
        relation_handles,
        [
            f"{RELATION_LABELS[relation]} (n={int(counts.get(relation, 0))})"
            for relation in RELATION_ORDER
        ],
        title="Ontology relation",
        loc="upper center",
        ncol=2,
        fontsize=5.6,
        title_fontsize=6.3,
        handletextpad=0.15,
        labelspacing=0.4,
        columnspacing=0.8,
        borderaxespad=0.1,
        frameon=False,
    )
    axis_relation_legend.add_artist(relation_legend)


def render_neuro_audit_figure(neuro_summary: dict, delta_table: pd.DataFrame) -> None:
    figure = plt.figure(figsize=(6.9, 7.8))
    grid = figure.add_gridspec(
        3,
        2,
        height_ratios=[0.62, 1.08, 1.18],
        hspace=0.54,
        wspace=0.34,
        left=0.07,
        right=0.98,
        top=0.97,
        bottom=0.06,
    )
    cells = pd.read_csv(
        NEURO_ROOT / "neuro_per_cell_classifications.csv",
        dtype={"soma_joinid": str},
    )
    graph = ontology_context()["graph"]
    cells["study_compartment"] = cells["true_cl_id"].map(
        lambda cl_id: biological_compartment(cl_id, graph)
    )
    cells["spore_compartment"] = cells["pred_cl_id"].map(
        lambda cl_id: biological_compartment(cl_id, graph)
    )
    fidelity_grid = grid[0, :].subgridspec(
        1,
        3,
        width_ratios=[0.17, 0.66, 0.17],
    )
    draw_relation_panel(figure.add_subplot(fidelity_grid[0, 1]), neuro_summary)

    umap_grid = grid[1, :].subgridspec(
        2,
        2,
        height_ratios=[1.0, 0.16],
        hspace=0.03,
        wspace=0.14,
    )
    positions = _umap_positions(cells)
    draw_single_compartment_umap(
        figure.add_subplot(umap_grid[0, 0]),
        positions,
        cells,
        "study_compartment",
        "B",
        "Study reference",
    )
    draw_single_compartment_umap(
        figure.add_subplot(umap_grid[0, 1]),
        positions,
        cells,
        "spore_compartment",
        "C",
        "SPORE predicted",
    )
    legend_axis = figure.add_subplot(umap_grid[1, :])
    legend_axis.set_axis_off()
    legend_axis.legend(
        [
            Line2D(
                [0],
                [0],
                marker="s",
                linestyle="",
                color=COMPARTMENT_COLORS[compartment],
                markersize=5,
            )
            for compartment in COMPARTMENT_ORDER
        ],
        [COMPARTMENT_LABELS[compartment] for compartment in COMPARTMENT_ORDER],
        title="Biological compartment (B, C)",
        loc="upper center",
        ncol=5,
        frameon=False,
        fontsize=6.0,
        title_fontsize=6.4,
        columnspacing=0.9,
        handletextpad=0.2,
    )
    draw_contrast_panel(
        figure.add_subplot(grid[2, 0]),
        neuro_summary["paired_region_contrasts"][0],
        delta_table,
        "D",
    )
    draw_contrast_panel(
        figure.add_subplot(grid[2, 1]),
        neuro_summary["paired_region_contrasts"][1],
        delta_table,
        "E",
    )
    output = FIG_ROOT / "e3_neuro_paired_region_case_audit_20260921"
    figure.savefig(output.with_suffix(".pdf"), dpi=300)
    figure.savefig(output.with_suffix(".png"), dpi=300)
    plt.close(figure)


def _umap_positions(cells: pd.DataFrame) -> np.ndarray:
    if not UMAP_LAYOUT_NPZ_NEURO.exists():
        raise SystemExit(f"{UMAP_LAYOUT_NPZ_NEURO} missing -- re-stage it (see STYLE block)")
    npz = np.load(UMAP_LAYOUT_NPZ_NEURO, allow_pickle=True)
    layout = np.asarray(npz["layout"])
    order_map = {str(sid): index for index, sid in enumerate(npz["cell_order"])}
    positions = np.stack([layout[order_map[sid]] for sid in cells["soma_joinid"]])
    assert len(positions) == len(cells), f"UMAP covers {len(positions)} cells, want {len(cells)}"
    return positions


def draw_subset_fidelity_panel(
    axis,
    cells: pd.DataFrame,
    neuro_summary: dict,
    panel_label: str = "B",
    *,
    show_counts: bool = True,
    show_legend: bool = True,
) -> None:
    subset = cells[cells["fine_region"].notna()].copy()
    rows = [("Overall", subset)] + [
        (
            COMPARTMENT_LABELS[compartment],
            subset[subset["study_compartment"].eq(compartment)],
        )
        for compartment in COMPARTMENT_ORDER
    ]
    axis.set_title(
        f"{panel_label}. Annotation fidelity in regional subset",
        loc="left",
        pad=2,
        fontsize=6.5,
    )
    for row_index, (_, row_frame) in enumerate(rows):
        counts = relation_counts(row_frame)
        total = max(len(row_frame), 1)
        left = 0.0
        for relation in RELATION_ORDER:
            fraction = counts[relation] / total
            axis.barh(
                row_index,
                fraction,
                left=left,
                height=0.64,
                color=RELATION_COLORS[relation],
                edgecolor="white",
                linewidth=0.35,
            )
            if fraction >= 0.18:
                axis.text(
                    left + fraction / 2,
                    row_index,
                    f"{100 * fraction:.0f}%",
                    ha="center",
                    va="center",
                    color="white" if relation in RELATIONS_DARK_FILL else INK,
                    fontsize=4.8,
                )
            left += fraction
    axis.set_yticks(
        np.arange(len(rows)),
        [
            f"{label} ({len(row_frame)})" if show_counts else label.replace("Oligodendroglial", "Oligo-glial")
            for label, row_frame in rows
        ],
    )
    axis.invert_yaxis()
    axis.set_xlim(0, 1)
    axis.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25", "50", "75", "100"])
    axis.set_xlabel("fraction of nuclei (%)", labelpad=1)
    axis.grid(axis="x", color=GRID, lw=0.45, zorder=0)
    axis.tick_params(axis="y", labelsize=4.8, pad=1)
    handles = [
        Line2D(
            [0],
            [0],
            marker="s",
            linestyle="",
            color=RELATION_COLORS[relation],
            markersize=4,
        )
        for relation in RELATION_ORDER
    ]
    if show_legend:
        axis.legend(
            handles,
            [RELATION_LABELS[relation] for relation in RELATION_ORDER],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.28),
            ncol=3,
            frameon=False,
            fontsize=4.7,
            columnspacing=0.6,
            handletextpad=0.15,
        )


def draw_regional_composition_panel(
    axis,
    cells: pd.DataFrame,
    panel_label: str = "B",
    *,
    show_legend: bool = True,
) -> None:
    axis.set_title(
        f"{panel_label}. Reference vs. SPORE regional composition",
        loc="left",
        pad=3,
        fontsize=6.5,
    )
    subset = cells[cells["fine_region"].notna()].copy()
    region_order = ["BA17 (V1)", "BA9", "BA10"]
    row_specs = []
    row_positions = []
    for region_index, region in enumerate(region_order):
        region_frame = subset[subset["fine_region"].eq(region)]
        display_region = "BA17" if region == "BA17 (V1)" else region
        row_specs.extend(
            [
                (f"{display_region} ref.", region_frame, "study_compartment"),
                ("SPORE", region_frame, "spore_compartment"),
            ]
        )
        group_start = region_index * 1.35
        row_positions.extend([group_start, group_start + 0.34])
    for row_position, (_, region_frame, column) in zip(row_positions, row_specs):
        counts = region_frame[column].value_counts().to_dict()
        total = max(len(region_frame), 1)
        left = 0.0
        for compartment in COMPARTMENT_ORDER:
            fraction = counts.get(compartment, 0) / total
            axis.barh(
                row_position,
                fraction,
                left=left,
                height=0.34,
                color=COMPARTMENT_COLORS[compartment],
                edgecolor="white",
                linewidth=0.35,
            )
            left += fraction
    axis.set_yticks(
        row_positions,
        [label for label, _, _ in row_specs],
    )
    axis.set_ylim(-0.24, row_positions[-1] + 0.58)
    axis.invert_yaxis()
    axis.set_xlim(0, 1)
    axis.set_xticks([0, 0.5, 1.0], ["0", "50", "100"])
    axis.set_xlabel("fraction of nuclei (%)", labelpad=1)
    axis.grid(axis="x", color=GRID, lw=0.45, zorder=0)
    axis.tick_params(axis="y", labelsize=4.8, pad=1)
    handles = [
        Line2D(
            [0],
            [0],
            marker="s",
            linestyle="",
            color=COMPARTMENT_COLORS[compartment],
            markersize=4,
        )
        for compartment in COMPARTMENT_ORDER
    ]
    if show_legend:
        axis.legend(
            handles,
            [COMPARTMENT_LABELS[compartment] for compartment in COMPARTMENT_ORDER],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.28),
            ncol=2,
            frameon=False,
            fontsize=4.6,
            columnspacing=0.5,
            handletextpad=0.15,
        )


def draw_single_compartment_umap(
    axis,
    positions: np.ndarray,
    cells: pd.DataFrame,
    column: str,
    panel_label: str,
    title: str,
) -> None:
    for compartment in COMPARTMENT_ORDER:
        mask = cells[column].eq(compartment).to_numpy()
        if mask.any():
            axis.scatter(
                positions[mask, 0],
                positions[mask, 1],
                s=UMAP_POINT_SIZE,
                color=COMPARTMENT_COLORS[compartment],
                alpha=UMAP_POINT_ALPHA,
                linewidths=0,
                rasterized=True,
            )
    style_umap_axis(axis, f"{panel_label}. {title}")


def draw_relation_umap(
    axis,
    positions: np.ndarray,
    cells: pd.DataFrame,
    panel_label: str,
) -> None:
    for relation in ("descendant", "ancestor", "sibling", "exact", "unrelated"):
        mask = cells["relation"].eq(relation).to_numpy()
        axis.scatter(
            positions[mask, 0],
            positions[mask, 1],
            s=UMAP_POINT_SIZE,
            color=RELATION_COLORS[relation],
            alpha=UMAP_POINT_ALPHA,
            linewidths=0,
            rasterized=True,
        )
    style_umap_axis(axis, f"{panel_label}. Ontology relation")


def draw_compact_contrast_panel(
    axis,
    pair_summary: dict,
    delta_table: pd.DataFrame,
    panel_label: str,
    title: str,
    *,
    show_ylabel: bool,
) -> None:
    draw_contrast_panel(
        axis,
        pair_summary,
        delta_table,
        panel_label,
        show_statistics=False,
    )
    axis.set_title(f"{panel_label}. {title}", loc="left", pad=3, fontsize=6.2)
    axis.set_xlabel("Reference Δ fraction", fontsize=5.2)
    axis.set_ylabel("SPORE Δ fraction" if show_ylabel else "", fontsize=5.2)
    axis.tick_params(labelsize=4.8)


def render_neuro_final_figure(
    neuro_summary: dict,
    delta_table: pd.DataFrame,
) -> None:
    cells = pd.read_csv(
        NEURO_ROOT / "neuro_per_cell_classifications.csv",
        dtype={"soma_joinid": str, "donor_id": str},
    )
    graph = ontology_context()["graph"]
    cells["study_compartment"] = cells["true_cl_id"].map(
        lambda cl_id: biological_compartment(cl_id, graph)
    )
    cells["spore_compartment"] = cells["pred_cl_id"].map(
        lambda cl_id: biological_compartment(cl_id, graph)
    )
    positions = _umap_positions(cells)
    figure = plt.figure(figsize=(5.5, 3.2))
    grid = figure.add_gridspec(
        2,
        4,
        width_ratios=[1.15, 1.15, 1.0, 1.0],
        hspace=0.78,
        wspace=0.48,
        left=0.10,
        right=0.975,
        top=0.94,
        bottom=0.10,
    )
    draw_single_compartment_umap(
        figure.add_subplot(grid[0, 0]),
        positions,
        cells,
        "spore_compartment",
        "A",
        "SPORE annotation",
    )
    draw_relation_umap(
        figure.add_subplot(grid[0, 1]),
        positions,
        cells,
        "B",
    )
    draw_subset_fidelity_panel(
        figure.add_subplot(grid[0, 2:4]),
        cells,
        neuro_summary,
        panel_label="C",
        show_counts=False,
        show_legend=False,
    )
    draw_regional_composition_panel(
        figure.add_subplot(grid[1, 0:2]),
        cells,
        panel_label="D",
        show_legend=False,
    )
    draw_compact_contrast_panel(
        figure.add_subplot(grid[1, 2]),
        neuro_summary["paired_region_contrasts"][0],
        delta_table,
        "E",
        "BA17–BA9",
        show_ylabel=True,
    )
    draw_compact_contrast_panel(
        figure.add_subplot(grid[1, 3]),
        neuro_summary["paired_region_contrasts"][1],
        delta_table,
        "F",
        "BA17–BA10",
        show_ylabel=False,
    )
    compartment_handles = [
        Line2D(
            [0],
            [0],
            marker="s",
            linestyle="",
            color=COMPARTMENT_COLORS[compartment],
            markersize=4,
        )
        for compartment in COMPARTMENT_ORDER
    ]
    relation_handles = [
        Line2D(
            [0],
            [0],
            marker="s",
            linestyle="",
            color=RELATION_COLORS[relation],
            markersize=4,
        )
        for relation in RELATION_ORDER
    ]
    figure.legend(
        compartment_handles,
        [COMPARTMENT_LABELS[compartment] for compartment in COMPARTMENT_ORDER],
        title="Biological compartment (A, D)",
        loc="center",
        bbox_to_anchor=(0.29, 0.50),
        ncol=3,
        frameon=False,
        fontsize=4.5,
        title_fontsize=4.8,
        columnspacing=0.6,
        handletextpad=0.15,
    )
    figure.legend(
        relation_handles,
        [RELATION_LABELS[relation] for relation in RELATION_ORDER],
        title="Ontology relation (B, C)",
        loc="center",
        bbox_to_anchor=(0.74, 0.50),
        ncol=3,
        frameon=False,
        fontsize=4.5,
        title_fontsize=4.8,
        columnspacing=0.6,
        handletextpad=0.15,
    )
    output = FIG_ROOT / "e3_neuro_paired_region_case_20260921"
    figure.savefig(output.with_suffix(".pdf"), dpi=300)
    figure.savefig(output.with_suffix(".png"), dpi=300)
    plt.close(figure)


def render_lbcl_figure(lbcl_summary: dict) -> None:
    lbcl_cells = pd.read_csv(
        LBCL_ROOT / "per_cell_classifications.csv", dtype={"soma_joinid": str}
    )
    figure = plt.figure(figsize=(6.9, 6.0))
    grid = figure.add_gridspec(
        2,
        1,
        height_ratios=[1.35, 0.62],
        hspace=0.52,
        left=0.03,
        right=0.98,
        top=0.94,
        bottom=0.17,
    )

    draw_umap_panels(
        figure,
        grid[0],
        npz_path=UMAP_LAYOUT_NPZ_LBCL,
        cells=lbcl_cells,
        cl_column="true_cl",
        relation_column="kind",
        group_column="branch",
        group_order=None,
        panel_letters=("A", "B"),
        label_max_length=24,
        study_legend_ncol=2,
    )

    axis_c = figure.add_subplot(grid[1].subgridspec(1, 3, width_ratios=[0.17, 0.66, 0.17])[0, 1])
    axis_c.set_title(
        "C. Ontology relationship of direct predictions", loc="left", pad=5
    )
    branch_rows = []
    for branch_id, subframe in lbcl_cells.groupby("branch"):
        branch_counts = subframe["kind"].value_counts().to_dict()
        branch_rows.append(
            (
                LBCL_BRANCH_LABELS.get(branch_id, id2name().get(branch_id, branch_id)),
                len(subframe),
                {r: int(branch_counts.get(r, 0)) for r in RELATION_ORDER},
            )
        )
    branch_rows.sort(key=lambda row: -row[1])
    overall = lbcl_cells["kind"].value_counts().to_dict()
    rows = [
        (
            "Overall",
            len(lbcl_cells),
            {r: int(overall.get(r, 0)) for r in RELATION_ORDER},
        )
    ] + branch_rows
    for row_index, (label, n_cells, counts) in enumerate(rows):
        total = sum(counts.values()) or 1
        left = 0.0
        for relation in RELATION_ORDER:
            fraction = counts[relation] / total
            axis_c.barh(
                row_index,
                fraction,
                left=left,
                height=0.6,
                color=RELATION_COLORS[relation],
                edgecolor="white",
                linewidth=0.5,
            )
            if fraction >= 0.08:
                axis_c.text(
                    left + fraction / 2,
                    row_index,
                    f"{100 * fraction:.0f}%",
                    ha="center",
                    va="center",
                    color="white" if relation in RELATIONS_DARK_FILL else INK,
                    fontsize=6.2,
                )
            left += fraction
    axis_c.set_yticks(
        range(len(rows)), [f"{label} (n={n:,})" for label, n, _ in rows]
    )
    axis_c.invert_yaxis()
    axis_c.set_xlim(0, 1)
    axis_c.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25", "50", "75", "100"])
    axis_c.set_xlabel("fraction of nuclei (%)")
    axis_c.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    axis_c.tick_params(axis="y", labelsize=6.8)
    handles = [
        Line2D([0], [0], marker="s", linestyle="", color=RELATION_COLORS[relation], markersize=6)
        for relation in RELATION_ORDER
    ]
    axis_c.legend(
        handles,
        [RELATION_LABELS[relation] for relation in RELATION_ORDER],
        title="Ontology relation",
        loc="upper center",
        bbox_to_anchor=(0.5, -0.40),
        ncol=3,
        frameon=False,
        fontsize=6.3,
        title_fontsize=6.6,
        columnspacing=0.9,
        handletextpad=0.3,
    )

    output = FIG_ROOT / "e3_lbcl_metric_boundary_20260921"
    figure.savefig(output.with_suffix(".pdf"), dpi=300)
    figure.savefig(output.with_suffix(".png"), dpi=300)
    plt.close(figure)


def write_tables(
    neuro_summary: dict,
    delta_table: pd.DataFrame,
    compartment_table: pd.DataFrame,
    lbcl_summary: dict,
    transitions: pd.DataFrame,
) -> None:
    pair_rows = []
    for pair in neuro_summary["paired_region_contrasts"]:
        pair_rows.append(
            {
                "region_pair": pair["region_pair"],
                "paired_donors": pair["n_paired_donors"],
                "paired_region_cells": pair["paired_region_cells"],
                "pearson": pair["pearson"],
                "pearson_ci_low": pair["pearson_bootstrap_ci"][0],
                "pearson_ci_high": pair["pearson_bootstrap_ci"][1],
                "spearman": pair["spearman"],
                "mae": pair["mae"],
                "mae_ci_low": pair["mae_bootstrap_ci"][0],
                "mae_ci_high": pair["mae_bootstrap_ci"][1],
                "sign_agreement": pair["sign_agreement"],
                "sign_agreement_ci_low": pair["sign_agreement_ci"][0],
                "sign_agreement_ci_high": pair["sign_agreement_ci"][1],
                "permutation_p": pair["permutation_p"],
            }
        )
    pair_table = pd.DataFrame(pair_rows)
    pair_table.to_csv(
        TABLE_ROOT / "e3_neuro_paired_region_case_20260921.csv", index=False
    )
    delta_table.to_csv(OUT_ROOT / "neuro_donor_compartment_deltas.csv", index=False)
    compartment_table.to_csv(
        OUT_ROOT / "neuro_region_compartment_crosswalk.csv", index=False
    )
    neuro_markdown = [
        "# E3 final neuro case — donor-paired regional composition",
        "",
        "Primary unit: paired donor. Downstream subset: 699 nuclei from BA17, BA9, or BA10; 13 donors. The locked annotation sample remains 1,000 nuclei from 27 donors.",
        "",
        dataframe_to_markdown(pair_table, float_digits=4),
        "",
        "The Pearson interval is a donor bootstrap. The permutation null shuffles SPORE compartment labels across the two regions within each paired donor while preserving donor label totals and region sizes.",
    ]
    (TABLE_ROOT / "e3_neuro_paired_region_case_20260921.md").write_text(
        "\n".join(neuro_markdown) + "\n", encoding="utf-8"
    )

    lbcl_table = transitions[
        (transitions["kind"].isin(["descendant", "ancestor"]))
        & (transitions["n"] >= 2)
    ].copy()
    lbcl_table.to_csv(
        TABLE_ROOT / "e3_lbcl_metric_boundary_20260921.csv", index=False
    )
    conflict_table = pd.DataFrame(lbcl_summary["conflicting_descendants"])
    lbcl_markdown = [
        "# E3 LBCL companion — ontology-metric boundary audit",
        "",
        f"The locked 1,000-cell case has hAcc {lbcl_summary['hacc']:.3f}. Of {lbcl_summary['descendant_count']} descendant-compatible predictions, {lbcl_summary['explicit_tissue_context_conflict_count']} ({100 * lbcl_summary['explicit_tissue_context_conflict_fraction_of_descendants']:.1f}%) carry an explicit organ-restricted label modifier inconsistent with lymph-node tissue. This is a conservative lower bound, not a full biological adjudication.",
        "",
        dataframe_to_markdown(conflict_table),
        "",
        "The previous marker dot plot is excluded: its color scale used a seven-gene subtotal rather than whole-library normalization, and two displayed groups had n=1.",
    ]
    (TABLE_ROOT / "e3_lbcl_metric_boundary_20260921.md").write_text(
        "\n".join(lbcl_markdown) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="recompute locked-study statistics instead of using the cached summary",
    )
    parser.add_argument(
        "--neuro-only",
        action="store_true",
        help="render only the neuro audit and final paper figures",
    )
    arguments = parser.parse_args()
    configure_plotting()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    FIG_ROOT.mkdir(parents=True, exist_ok=True)
    TABLE_ROOT.mkdir(parents=True, exist_ok=True)

    cached_summary = OUT_ROOT / "summary.json"
    cached_delta_table = OUT_ROOT / "neuro_donor_compartment_deltas.csv"
    use_cache = not arguments.recompute and cached_summary.exists() and cached_delta_table.exists()
    if use_cache:
        combined_summary = json.loads(cached_summary.read_text(encoding="utf-8"))
        neuro_summary = combined_summary["neuro"]
        lbcl_summary = combined_summary["lbcl"]
        delta_table = pd.read_csv(cached_delta_table)
    else:
        neuro_summary, delta_table, compartment_table = neuro_analysis()
        lbcl_summary, transitions = lbcl_analysis()
        combined_summary = {
            "created_at": "2026-09-21",
            "seed": SEED,
            "neuro": neuro_summary,
            "lbcl": lbcl_summary,
        }
        cached_summary.write_text(
            json.dumps(combined_summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        write_tables(
            neuro_summary,
            delta_table,
            compartment_table,
            lbcl_summary,
            transitions,
        )
    print("Using cached statistics" if use_cache else "Recomputed statistics")
    render_neuro_audit_figure(neuro_summary, delta_table)
    render_neuro_final_figure(neuro_summary, delta_table)
    if not arguments.neuro_only:
        if lbcl_summary is None:
            lbcl_summary = combined_summary["lbcl"]
        render_lbcl_figure(lbcl_summary)
    print(json.dumps(combined_summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
