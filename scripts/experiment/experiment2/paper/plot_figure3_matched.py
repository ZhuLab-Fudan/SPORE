#!/usr/bin/env python3
"""Render the matched Experiment 2 main figure (Figure 3).

Panel A: cross-study semantic geometry under the strict 2x2 interface audit
(checkpoint x pooling). Distance-binned cross-dataset cosine similarity for
the first-token (deployment-facing) readout is shown with solid lines; the
mean-pool readout is shown dashed for reference. The inset reports the macro
ontology Spearman rho for all four cells.

Panel B: label-efficient frozen transfer under a matched linear readout
(frozen Geneformer-6L vs SPORE PT, both native 256-d, identical extraction
interface). Error bars are the standard deviation across the four held-out
domains.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


CKPT_COLORS = {"frozen": "#4C78A8", "spore": "#E45756"}
CKPT_LABELS = {"frozen": "Frozen", "spore": "SPORE"}
INTERFACE_STYLES = {"first_token": "-", "mean_pool": "--"}
INTERFACE_LABELS = {"first_token": "first-token readout", "mean_pool": "mean-pool readout"}
FRACTIONS = [0.01, 0.05, 0.1, 0.25, 1.0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry-dir", type=Path, required=True)
    parser.add_argument("--fewshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    summary = pd.read_csv(args.geometry_dir / "geometry_interface_2x2_summary.csv")
    cells = summary[summary["row_type"].eq("cell")]
    curves = {
        (row.checkpoint, row.interface): pd.read_csv(
            args.geometry_dir
            / f"geometry_distance_curve_macro__{row.checkpoint}_{row.interface}.csv"
        )
        for row in cells.itertuples()
    }
    fewshot = pd.read_csv(args.fewshot)

    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.3), constrained_layout=True)

    # Panel A: geometry by ontology distance under both readout interfaces.
    ax = axes[0]
    for (checkpoint, interface), frame in curves.items():
        frame = frame.reset_index(drop=True)
        ax.plot(
            range(len(frame)),
            frame["macro_mean_cosine_similarity"],
            marker="o",
            markersize=3,
            linewidth=2.0 if (checkpoint, interface) == ("spore", "first_token") else 1.1,
            linestyle=INTERFACE_STYLES[interface],
            color=CKPT_COLORS[checkpoint],
            alpha=1.0 if interface == "first_token" else 0.55,
            label=f"{CKPT_LABELS[checkpoint]}, {INTERFACE_LABELS[interface]}",
        )
    ref = curves[("spore", "first_token")]
    ax.set_xticks(range(len(ref)), [str(b) for b in ref["distance_bin"]], fontsize=6.5)
    ax.set_xlabel("Cell Ontology distance (bin)")
    ax.set_ylabel("Cross-dataset cosine similarity")
    ax.set_title("A  Semantic geometry by readout interface")
    ax.legend(frameon=False, fontsize=6.5, loc="lower left")

    inset = ax.inset_axes([0.50, 0.36, 0.47, 0.42])
    order = [("frozen", "mean_pool"), ("spore", "mean_pool"), ("frozen", "first_token"), ("spore", "first_token")]
    rho = cells.set_index(["checkpoint", "interface"])["macro_rho"]
    for i, key in enumerate(order):
        inset.bar(
            i,
            rho[key],
            color=CKPT_COLORS[key[0]],
            alpha=0.55 if key[1] == "mean_pool" else 1.0,
            width=0.7,
        )
    inset.set_xticks(range(4), ["F mp", "S mp", "F ft", "S ft"], fontsize=6)
    inset.set_ylabel("Macro ρ", fontsize=7)
    inset.tick_params(axis="y", labelsize=6)
    inset.set_title("Ontology Spearman", fontsize=7)
    for spine in ("top", "right"):
        inset.spines[spine].set_visible(False)

    # Panel B: matched linear-probe label efficiency.
    ax = axes[1]
    for variant, checkpoint in (("frozen_6l", "frozen"), ("spore_pt", "spore")):
        frame = fewshot[fewshot["variant"].eq(variant)].set_index("label_fraction").reindex(FRACTIONS)
        ax.errorbar(
            [f * 100 for f in FRACTIONS],
            frame["auroc_mean"],
            yerr=frame["auroc_std"],
            marker="o",
            markersize=3.5,
            linewidth=2.0 if checkpoint == "spore" else 1.1,
            elinewidth=0.7,
            alpha=0.85,
            color=CKPT_COLORS[checkpoint],
            label=CKPT_LABELS[checkpoint],
            capsize=1.2,
        )
    ax.set_xscale("log")
    ax.set_xticks([1, 5, 10, 25, 100], ["1", "5", "10", "25", "100"])
    ax.set_xlabel("Labeled training cells (%)")
    ax.set_ylabel("Held-out Cancer AUROC")
    ax.set_title("B  Label-efficient frozen transfer (linear readout)")
    ax.legend(frameon=False, fontsize=7, loc="lower right")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300)
    fig.savefig(args.output.with_suffix(".pdf"))
    print(f"wrote {args.output} and {args.output.with_suffix('.pdf')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
