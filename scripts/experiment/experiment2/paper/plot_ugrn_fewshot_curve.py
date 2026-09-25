#!/usr/bin/env python3
"""Render the appendix standalone copy of the Experiment 2 panel-B UGRN curve.

This is a proportional enlargement of panel B of
``plot_experiment2_summary.py`` (the bound main figure): same matched-curve
input, same colors, labels, markers, line widths, log-x axis, and font scale.
Only Macro AUPRC is shown, without error bars, exactly as in panel B.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


COLORS = {"base": "#4C78A8", "spore": "#E45756"}
LABELS = {"base": "Base", "spore": "Spore"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curve", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    ugrn = pd.read_csv(args.curve)

    plt.rcParams.update(
        {
            "font.size": 15,
            "axes.titlesize": 16,
            "axes.labelsize": 15,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    figure, axis = plt.subplots(1, 1, figsize=(7.5, 4.0))
    figure.subplots_adjust(left=0.11, right=0.985, bottom=0.14, top=0.90)

    for variant, frame in ugrn.groupby("variant", sort=False):
        frame = frame.sort_values("label_fraction")
        axis.plot(
            frame["label_fraction"] * 100,
            frame["mean_test_aupr"],
            marker="o",
            linewidth=2 if variant == "spore" else 1.4,
            color=COLORS.get(variant, "#777777"),
            label=LABELS.get(variant, variant.replace("_", " ")),
        )
    axis.set_xscale("log")
    axis.set_ylabel("AUPRC")
    axis.set_xlabel("Edges used (%)")
    axis.set_title("B. UGRN few-shot")
    axis.legend(frameon=False, fontsize=13, loc="lower right")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=220)
    figure.savefig(args.output.with_suffix(".pdf"))
    print(f"wrote {args.output} and {args.output.with_suffix('.pdf')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
