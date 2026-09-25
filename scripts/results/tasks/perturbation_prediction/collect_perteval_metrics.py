#!/usr/bin/env python3
"""Collect compact PertEval Norman MLP metrics from Lightning CSV logs."""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import yaml


OVERRIDE_RE = re.compile(r"^-\s*(?P<key>[^=]+)=(?P<value>.*)$")
TIME_RE = {
    "elapsed": re.compile(r"Elapsed \(wall clock\) time .*: (?P<value>.+)$"),
    "max_rss_kb": re.compile(r"Maximum resident set size \(kbytes\): (?P<value>\d+)"),
    "exit_status": re.compile(r"Exit status: (?P<value>\d+)"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--logs-root",
        type=Path,
        action="append",
        required=True,
        help=(
            "PertEval log root containing train/runs and resources. "
            "May be repeated for local and remote-synced logs."
        ),
    )
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument(
        "--method-registry",
        type=Path,
        default=Path("src/config/experiment/perteval/method_registry.yaml"),
        help="Paper-facing method registry used to annotate collected rows",
    )
    return parser.parse_args()


def load_method_registry(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return payload.get("methods", {})


def parse_overrides(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        match = OVERRIDE_RE.match(line.strip())
        if match:
            values[match.group("key")] = match.group("value")
    return values


def parse_metric(path: Path, column: str) -> float | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    values = [row.get(column, "") for row in rows]
    numeric = [float(value) for value in values if value not in ("", None)]
    return numeric[-1] if numeric else None


def parse_time(path: Path) -> dict[str, str]:
    values = {"elapsed": "", "max_rss_kb": "", "exit_status": ""}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        for key, regex in TIME_RE.items():
            match = regex.search(line)
            if match:
                values[key] = match.group("value")
    return values


def resource_log_name(logs_root: Path, data_type: str, data_name: str, split: str, replicate: str) -> Path:
    data_stem = data_name.replace("_", "")
    resources = logs_root / "resources"
    # New grid runs encode the literal split value (e.g. split0.3) in the
    # resource log name, so multi-split grids stay distinguishable.
    literal_pattern = f"perteval_{data_type}_{data_stem}_split{split}_rep{replicate}_*.time.txt"
    candidates = sorted(resources.glob(literal_pattern), key=lambda path: path.stat().st_mtime)
    if candidates:
        # Multiple machines may have produced the same protocol row. Prefer a
        # successful resource record; otherwise use the newest record.
        successful = [path for path in candidates if parse_time(path)["exit_status"] == "0"]
        return (successful or candidates)[-1]
    # Legacy pilot runs only ever used split 0.0 and encoded it as split0.
    split_stem = str(int(float(split))) if split else split
    preferred = resources / f"perteval_{data_type}_{data_stem}_split{split_stem}_rep{replicate}_4090d.time.txt"
    if preferred.exists():
        return preferred
    pattern = f"perteval_{data_type}_{data_stem}_split{split_stem}_rep{replicate}*.time.txt"
    candidates = sorted(resources.glob(pattern), key=lambda path: path.stat().st_mtime)
    if candidates:
        successful = [path for path in candidates if parse_time(path)["exit_status"] == "0"]
        return (successful or candidates)[-1]
    return preferred


def collect(logs_root: Path, registry: dict[str, dict[str, str]]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    # Training runs land in train/runs; the parameter-free mean baseline is
    # evaluated through src/eval.py and lands in test/runs.
    run_dirs: list[Path] = []
    for task_name in ("train", "test"):
        task_runs = logs_root / task_name / "runs"
        if task_runs.is_dir():
            run_dirs.extend(sorted(task_runs.glob("*")))
    for run_dir in run_dirs:
        if not run_dir.is_dir():
            continue
        metrics_path = run_dir / "csv" / "version_0" / "metrics.csv"
        overrides = parse_overrides(run_dir / ".hydra" / "overrides.yaml")
        if not overrides:
            continue
        test_mse = parse_metric(metrics_path, "test/mse")
        data_type = overrides.get("data.data_type", "")
        data_name = overrides.get("data.data_name", "")
        split = overrides.get("data.split", "")
        replicate = overrides.get("data.replicate", "")
        try:
            split_value = float(split)
            replicate_value = int(replicate)
        except ValueError:
            split_value = -1.0
            replicate_value = -1
        if not (0.0 <= split_value <= 1.0) or not (0 <= replicate_value < 100):
            # Historical malformed runs recorded fm names or shifted argument
            # values in data.split/data.replicate due to a fixed wrapper
            # argument-order bug; they carry no usable protocol identity, so
            # skip them.
            print(f"skipping run with out-of-range split/replicate "
                  f"({split!r}/{replicate!r}): {run_dir}", file=sys.stderr)
            continue
        time_values = parse_time(resource_log_name(logs_root, data_type, data_name, split, replicate))
        method_info = registry.get(data_type, {})
        status = "complete" if test_mse is not None and time_values["exit_status"] == "0" else "running"
        if time_values["exit_status"] not in ("", "0"):
            status = "failed"
        if status == "failed" and test_mse is None:
            continue
        rows.append(
            {
                "status": status,
                "method": data_type,
                "paper_method": str(method_info.get("paper_method") or data_type),
                "setting": str(method_info.get("setting") or "unregistered"),
                "checkpoint": str(method_info.get("checkpoint") or ""),
                "dataset": data_name,
                "split": split,
                "replicate": replicate,
                "max_epochs": overrides.get("trainer.max_epochs", ""),
                "batch_size": overrides.get("data.batch_size", ""),
                "emb_dim": overrides.get("emb_dim", ""),
                "hidden_dim": overrides.get("hidden_dim", ""),
                "test_mse": f"{test_mse:.9f}" if test_mse is not None else "",
                "elapsed": time_values["elapsed"],
                "max_rss_kb": time_values["max_rss_kb"],
                "exit_status": time_values["exit_status"],
                "metrics_csv": str(metrics_path),
            }
        )
    return sorted(rows, key=lambda row: (row["dataset"], row["method"]))


def deduplicate(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Keep one row per method/dataset/split/replicate, preferring completed runs."""
    best: dict[tuple[str, str, str, str], dict[str, str]] = {}

    def rank(row: dict[str, str]) -> tuple[int, int, str]:
        status_rank = {"failed": 0, "running": 1, "complete": 2}.get(row["status"], 0)
        has_metric = 1 if row["test_mse"] else 0
        return (status_rank, has_metric, row["metrics_csv"])

    for row in rows:
        key = (row["method"], row["dataset"], row["split"], row["replicate"])
        if key not in best or rank(row) > rank(best[key]):
            best[key] = row
    return sorted(best.values(), key=lambda row: (row["dataset"], row["method"]))


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "method",
        "paper_method",
        "setting",
        "checkpoint",
        "status",
        "dataset",
        "split",
        "replicate",
        "max_epochs",
        "batch_size",
        "emb_dim",
        "hidden_dim",
        "test_mse",
        "elapsed",
        "max_rss_kb",
        "exit_status",
        "metrics_csv",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = ["Method", "Paper method", "Setting", "Checkpoint", "Status", "Dataset", "Split", "Rep", "Epochs", "Test MSE", "Elapsed", "Max RSS KB"]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["method"],
                    row["paper_method"],
                    row["setting"],
                    row["checkpoint"],
                    row["status"],
                    row["dataset"],
                    row["split"],
                    row["replicate"],
                    row["max_epochs"],
                    row["test_mse"],
                    row["elapsed"],
                    row["max_rss_kb"],
                ]
            )
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    registry = load_method_registry(args.method_registry)
    rows: list[dict[str, str]] = []
    for logs_root in args.logs_root:
        rows.extend(collect(logs_root, registry))
    rows = deduplicate(rows)
    write_csv(args.output_csv, rows)
    write_md(args.output_md, rows)
    print(f"Wrote {len(rows)} PertEval rows to {args.output_csv} and {args.output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
