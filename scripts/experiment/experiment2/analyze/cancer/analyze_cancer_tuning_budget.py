#!/usr/bin/env python3
"""Experiment 2 accessibility: matched tuning-budget curves from shared-H ledgers.

Both representations of a pair must have been evaluated over the *same*
deterministic ordered configuration list (``shared_vrex_config_list_v1.json``)
with the same selection rule.  For a prefix ``k`` the matched-budget estimate is

    h*_k = argmax_{j <= k} ValidationScore(h_j)
    TestScore(k) = TestScore(h*_k)

i.e. "how good is the decoder I would have shipped after evaluating k
configurations, if I had picked on held-in validation only".  Because the list
and its order are shared, this is a paired comparison at every budget.

Nothing here touches GPU, re-trains, or re-selects: it reads the per-trial
ledgers that the shared-list runs already wrote and verifies their provenance
against the frozen config list before computing anything.

Example::

    python scripts/experiment/experiment2/analyze/cancer/analyze_cancer_tuning_budget.py \
      --ledger frozen_tf=inputs/cancer_finder/frozen_tf \
      --config-list results/tables/experiment2/shared_vrex_config_list_v1.json \
      --output-dir outputs/e2/cancer_shared
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "src"))

DEFAULT_PREFIXES = (1, 2, 5, 10, 20)
CONFIG_KEYS = ("lr", "dropout", "weight_decay", "batch_size")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
            )
            .strip()
        )
    except Exception:  # pragma: no cover - provenance only
        return "unknown"


def parse_ledger_arg(item: str) -> tuple[str, Path]:
    if "=" not in item:
        raise argparse.ArgumentTypeError(f"expected name=path, got {item!r}")
    name, raw = item.split("=", 1)
    return name.strip(), Path(raw).expanduser()


def load_config_list(path: Path) -> list[dict]:
    configs = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(configs, list) or not configs:
        raise ValueError(f"{path}: expected a non-empty JSON list")
    return configs


def _close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(float(a) - float(b)) <= tol


def load_trials(ledger_dir: Path) -> pd.DataFrame:
    """Load the per-trial ledger, preferring per-trial JSON over trials.csv."""
    records: dict[int, dict] = {}
    for path in sorted(ledger_dir.glob("trial_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload.get("trial"), int):
            records[payload["trial"]] = payload
    if records:
        rows = []
        for number, record in sorted(records.items()):
            row = {
                key: record.get(key)
                for key in (
                    "trial",
                    "shared_order",
                    *CONFIG_KEYS,
                    "max_epoch",
                    "patience",
                    "seed",
                    "inner_val_frac",
                    "selection",
                    "early_stop",
                    "mean_val_auroc",
                    "mean_test_auroc",
                )
            }
            for domain, block in record.get("domains", {}).items():
                row[f"{domain}_val_auroc"] = block["val"]["auroc"]
                row[f"{domain}_test_auroc"] = block["test"]["auroc"]
                row[f"{domain}_best_epoch"] = block.get("best_epoch")
            rows.append(row)
        return pd.DataFrame(rows).sort_values("trial").reset_index(drop=True)

    csv_path = ledger_dir / "trials.csv"
    if csv_path.is_file():
        frame = pd.read_csv(csv_path).sort_values("trial").reset_index(drop=True)
        # The canonical writer always emits shared_order; a hand-made trials.csv
        # without it would silently mis-order the budget curve, so refuse it.
        if "shared_order" not in frame.columns:
            raise ValueError(
                f"{csv_path}: missing 'shared_order'; cannot prove config order"
            )
        return frame
    raise FileNotFoundError(f"no trial_*.json or trials.csv under {ledger_dir}")


def verify_against_config_list(
    frame: pd.DataFrame, configs: list[dict], label: str
) -> list[str]:
    """Prove the ledger is exactly the canonical list, in order. Returns notes."""
    notes: list[str] = []
    if len(frame) != len(configs):
        raise ValueError(
            f"{label}: ledger has {len(frame)} trials but the config list has "
            f"{len(configs)}; a matched prefix comparison requires the same H"
        )
    if sorted(frame["shared_order"].tolist()) != list(range(len(configs))):
        raise ValueError(f"{label}: shared_order is not a permutation of 0..n-1")
    ordered = frame.sort_values("shared_order")
    for position, (_, row) in enumerate(ordered.iterrows()):
        expected = configs[position]
        for key in CONFIG_KEYS:
            got = float(row[key])
            want = float(expected[key])
            if not _close(got, want, tol=1e-9):
                raise ValueError(
                    f"{label}: trial at shared_order={position} has {key}={got} "
                    f"but the frozen config list has {want}"
                )
    notes.append(f"{label}: {len(frame)} trials match the frozen config list exactly")
    return notes


def verify_shared_protocol(frames: dict[str, pd.DataFrame]) -> None:
    """The paired comparison needs one protocol, not one protocol per method."""
    fields = ("selection", "early_stop", "max_epoch", "patience", "seed")
    reference_name = next(iter(frames))
    reference = frames[reference_name]
    for name, frame in frames.items():
        for field in fields:
            if field not in frame.columns:
                continue
            ref_value = reference[field].dropna().unique()
            value = frame[field].dropna().unique()
            if len(ref_value) != 1 or len(value) != 1:
                raise ValueError(
                    f"{name}: {field} is not constant across trials "
                    f"({sorted(set(value.tolist()))})"
                )
            if ref_value[0] != value[0]:
                raise ValueError(
                    f"shared-protocol violation on {field}: {reference_name}="
                    f"{ref_value[0]!r} vs {name}={value[0]!r}"
                )


def budget_curve(frame: pd.DataFrame, prefixes) -> pd.DataFrame:
    """Matched-budget curve: pick on validation within the prefix, report test."""
    ordered = frame.sort_values("shared_order").reset_index(drop=True)
    val = ordered["mean_val_auroc"].to_numpy(dtype=float)
    rows = []
    seen: set[int] = set()
    for k in prefixes:
        if k > len(ordered):
            continue
        window = val[:k]
        # First argmax on ties keeps the earliest configuration, mirroring the
        # canonical select_best_shared() and making the curve deterministic.
        best_position = int(np.argmax(window))
        chosen = ordered.iloc[best_position]
        rows.append(
            {
                "budget_k": int(k),
                "selected_order": int(chosen["shared_order"]),
                "selected_lr": float(chosen["lr"]),
                "selected_dropout": float(chosen["dropout"]),
                "selected_weight_decay": float(chosen["weight_decay"]),
                "selected_batch_size": int(chosen["batch_size"]),
                "selected_val_auroc": float(chosen["mean_val_auroc"]),
                "test_mean_auroc": float(chosen["mean_test_auroc"]),
                "new_config_at_k": int(best_position) not in seen,
            }
        )
        seen.add(best_position)
    return pd.DataFrame(rows)


def per_domain_table(frame: pd.DataFrame, name: str, prefixes) -> pd.DataFrame:
    ordered = frame.sort_values("shared_order").reset_index(drop=True)
    val = ordered["mean_val_auroc"].to_numpy(dtype=float)
    domains = sorted(
        {c[: -len("_test_auroc")] for c in ordered.columns if c.endswith("_test_auroc")}
    )
    rows = []
    for k in prefixes:
        if k > len(ordered):
            continue
        chosen = ordered.iloc[int(np.argmax(val[:k]))]
        row = {"representation": name, "budget_k": int(k)}
        for domain in domains:
            row[f"{domain}_test_auroc"] = float(chosen[f"{domain}_test_auroc"])
        row["mean_test_auroc"] = float(chosen["mean_test_auroc"])
        rows.append(row)
    return pd.DataFrame(rows)


def render_figure(
    curves: dict[str, pd.DataFrame], output_stem: Path, title: str
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6.2, 4.2), dpi=200)
    # Eight distinct (colour, marker) pairs: the first five are the original
    # palette, extended because the E2 figure now carries up to six series and
    # a wrap-around would draw two different representations identically.
    colours = [
        "#4C566A", "#BF616A", "#5E81AC", "#A3BE8C", "#B48EAD",
        "#D08770", "#8FBCBB", "#EBCB8B",
    ]
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
    for index, (name, curve) in enumerate(curves.items()):
        if index >= len(colours) or index >= len(markers):
            raise ValueError(
                f"{len(curves)} series were requested but only "
                f"{min(len(colours), len(markers))} distinct styles exist; two curves "
                "would render identically"
            )
        axis.plot(
            curve["budget_k"],
            curve["test_mean_auroc"],
            marker=markers[index],
            color=colours[index],
            linewidth=1.8,
            markersize=6,
            label=name,
        )
    axis.set_xscale("log")
    axis.set_xticks(sorted({int(k) for c in curves.values() for k in c["budget_k"]}))
    axis.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axis.set_xlabel("Decoder configurations evaluated (matched H prefix)")
    axis.set_ylabel("Held-out domain mean AUROC")
    axis.set_title(title, fontsize=10)
    axis.grid(alpha=0.25, linewidth=0.6)
    axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    for suffix in (".pdf", ".png"):
        figure.savefig(output_stem.with_suffix(suffix), bbox_inches="tight")
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", action="append", type=parse_ledger_arg, required=True)
    parser.add_argument("--config-list", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prefixes", nargs="+", type=int, default=list(DEFAULT_PREFIXES))
    parser.add_argument("--title", default="Cancer-Finder tuning-budget efficiency")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    configs = load_config_list(args.config_list)

    frames: dict[str, pd.DataFrame] = {}
    provenance: dict[str, dict] = {}
    notes: list[str] = []
    for name, ledger_dir in args.ledger:
        frame = load_trials(ledger_dir)
        notes.extend(verify_against_config_list(frame, configs, name))
        frames[name] = frame
        provenance[name] = {
            "ledger_dir": str(ledger_dir),
            "n_trials": int(len(frame)),
            "selection": str(frame["selection"].iloc[0]),
            "early_stop": str(frame["early_stop"].iloc[0]),
            "max_epoch": int(frame["max_epoch"].iloc[0]),
            "patience": int(frame["patience"].iloc[0]),
            "seed": int(frame["seed"].iloc[0]),
            "inner_val_frac": float(frame["inner_val_frac"].iloc[0]),
            "trials_csv_sha256": (
                sha256_file(ledger_dir / "trials.csv")
                if (ledger_dir / "trials.csv").is_file()
                else None
            ),
        }
    verify_shared_protocol(frames)
    notes.append(
        "shared protocol confirmed: "
        + ", ".join(f"{k}={v}" for k, v in provenance[next(iter(frames))].items() if k in ("selection", "early_stop", "max_epoch", "patience", "seed", "inner_val_frac"))
    )

    # Long-form trial ledger, tagged by representation.
    ledger_rows = []
    for name, frame in frames.items():
        tagged = frame.copy()
        tagged.insert(0, "representation", name)
        ledger_rows.append(tagged)
    pd.concat(ledger_rows, ignore_index=True).to_csv(
        args.output_dir / "trial_ledger.csv", index=False
    )

    curves = {name: budget_curve(frame, args.prefixes) for name, frame in frames.items()}
    curve_rows = []
    for name, curve in curves.items():
        tagged = curve.copy()
        tagged.insert(0, "representation", name)
        curve_rows.append(tagged)
    curve_frame = pd.concat(curve_rows, ignore_index=True)
    curve_frame.to_csv(args.output_dir / "tuning_budget_curve.csv", index=False)

    domains = pd.concat(
        [
            per_domain_table(frame, name, args.prefixes)
            for name, frame in frames.items()
        ],
        ignore_index=True,
    )
    domains.to_csv(args.output_dir / "tuning_budget_by_domain.csv", index=False)

    render_figure(
        curves, args.output_dir / "e2_cancer_tuning_budget", args.title
    )

    # Paired deltas at each budget, for a PT relative to the frozen reference.
    paired = None
    if len(frames) == 2:
        names = list(frames)
        left, right = curves[names[0]], curves[names[1]]
        merged = left.merge(right, on="budget_k", suffixes=("_a", "_b"))
        paired = pd.DataFrame(
            {
                "budget_k": merged["budget_k"],
                "a_representation": names[0],
                "b_representation": names[1],
                "a_test_mean_auroc": merged["test_mean_auroc_a"],
                "b_test_mean_auroc": merged["test_mean_auroc_b"],
                "delta_b_minus_a": merged["test_mean_auroc_b"]
                - merged["test_mean_auroc_a"],
            }
        )
        paired.to_csv(args.output_dir / "tuning_budget_paired_delta.csv", index=False)

    manifest = {
        "analysis": "e2_cancer_tuning_budget",
        "status": "DEVELOPMENT/ANALYSIS",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "git_commit": git_commit(),
        "python": sys.version.split()[0],
        "config_list": str(args.config_list),
        "config_list_sha256": sha256_file(args.config_list),
        "n_configs": len(configs),
        "prefixes": list(args.prefixes),
        "selection_rule": "argmax mean_val_auroc within prefix; test never used",
        "representations": provenance,
        "verification_notes": notes,
        "outputs": sorted(p.name for p in args.output_dir.iterdir()),
    }
    (args.output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    print(json.dumps({"verification": notes, "curve_rows": len(curve_frame)}, indent=2))
    print(curve_frame.to_string(index=False))
    if paired is not None:
        print()
        print(paired.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
