#!/usr/bin/env python3
"""Run upstream-style SCAD hyperparameter selection for one drug/software pair.

This is a fixed, traceable wrapper around
DrugSensitivity/utils/SCAD_train_binarized_5folds-pub.py. It preserves the
original Optuna search space from hyperparameter_selection.py, but fixes the
missing software argument and records every trial.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

import optuna
import pandas as pd


DRUGS = ("Sorafenib", "NVP-TAE684", "PLX4720_451Lu", "Etoposide")
METRIC_RE = re.compile(
    r"Average Test AUC = (?P<auc>\d+(?:\.\d+)?); "
    r"Average Test Precision Recall = (?P<auprc>\d+(?:\.\d+)?);"
)
VAL_METRIC_RE = re.compile(r"BULK AUC:(?P<val_auc>\d+(?:\.\d+)?)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drug", required=True, choices=DRUGS)
    parser.add_argument("--software", required=True)
    parser.add_argument(
        "--upstream-software",
        default=None,
        help="Enum passed to the upstream trainer; defaults to --software.",
    )
    parser.add_argument(
        "--scad-root",
        type=Path,
        default=Path("Packages/scFM-Bench/DrugSensitivity"),
        help="DrugSensitivity package root.",
    )
    parser.add_argument(
        "--python-bin",
        type=Path,
        default=Path("Packages/scFM-Bench/.venv/bin/python"),
        help="Python interpreter for the scFM-Bench package environment.",
    )
    parser.add_argument("--n-trials", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--study-seed", type=int, default=42)
    parser.add_argument("--timeout", type=int, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/raw/scfm_bench/scad_strict_hparam_selection"),
    )
    parser.add_argument("--storage", default=None, help="Optional Optuna storage URL.")
    parser.add_argument("--study-name", default=None)
    parser.add_argument(
        "--checkpoint-policy",
        choices=("all_epochs", "final_only", "none"),
        default="all_epochs",
        help="Checkpoint writes for this search; all_epochs preserves legacy behavior.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Persist/load the Optuna study and continue until --n-trials total trials exist.",
    )
    parser.add_argument(
        "--replay-trial-number",
        type=int,
        default=None,
        help="Replay one existing study trial to repair a missing JSON/CSV ledger record.",
    )
    parser.add_argument(
        "--selection-metric",
        choices=("test_auc", "val_auc"),
        default="test_auc",
        help="Metric used for trial selection; test_auc preserves legacy behavior.",
    )
    return parser.parse_args()


def run_scad(args: argparse.Namespace, params: dict) -> dict:
    upstream_software = args.upstream_software or args.software
    summary_path = (
        args.scad_root
        / "emb_results_norm"
        / args.drug
        / f"{upstream_software}_train_test_summary_5folds_5seeds.txt"
    )
    # The upstream package appends to a fixed sidecar named by its software
    # enum. Remove only that sidecar before each isolated trial so parsing
    # cannot consume a previous run's final record.
    summary_path.unlink(missing_ok=True)
    trainer_args = [
        "-e",
        "FX",
        "-d",
        args.drug,
        "-g",
        "_norm",
        "-s",
        str(args.seed),
        "-h_dim",
        str(params["h_dim"]),
        "-z_dim",
        str(params["z_dim"]),
        "-ep",
        str(params["ep"]),
        "-la1",
        str(params["la1"]),
        "-mbS",
        str(params["mb"]),
        "-mbT",
        str(params["mb"]),
        "-emb",
        "1",
        "--software",
        upstream_software,
    ]
    if args.checkpoint_policy == "all_epochs":
        command = [str(args.python_bin), "utils/SCAD_train_binarized_5folds-pub.py", *trainer_args]
    else:
        runner = Path(__file__).with_name("run_scad_trainer.py")
        command = [
            str(args.python_bin),
            str(runner),
            "--trainer",
            "utils/SCAD_train_binarized_5folds-pub.py",
            "--checkpoint-policy",
            args.checkpoint_policy,
            "--",
            *trainer_args,
        ]
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", "/tmp/spore-mpl")
    proc = subprocess.run(
        command,
        cwd=args.scad_root,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    match = None
    for match in METRIC_RE.finditer(proc.stdout):
        pass
    if match is None:
        return {
            "auc": 0.0,
            "val_auc": None,
            "auprc": 0.0,
            "returncode": proc.returncode,
            "command": command,
            "stdout_tail": proc.stdout[-4000:],
            "failed_parse": True,
        }
    # The upstream SCAD program writes the source/bulk validation aggregate to
    # its per-software summary sidecar, not stdout.  Read the final appended
    # record after this serial trial finishes; stdout alone contains only
    # per-fold lines and cannot support validation-only selection.
    # The upstream trainer writes this sidecar under the exact value passed
    # through ``--software``.  That may differ from our checkpoint identifier
    # for legacy lanes, so continue using ``upstream_software`` here as well.
    summary_path = (
        args.scad_root
        / "emb_results_norm"
        / args.drug
        / f"{upstream_software}_train_test_summary_5folds_5seeds.txt"
    )
    summary_text = (
        summary_path.read_text(encoding="utf-8", errors="replace")
        if summary_path.is_file()
        else ""
    )
    val_match = None
    for val_match in VAL_METRIC_RE.finditer(summary_text):
        pass
    val_auc = float(val_match.group("val_auc")) if val_match else None
    prune_trial_artifacts(args, upstream_software)
    return {
        "auc": float(match.group("auc")),
        "val_auc": val_auc,
        "auprc": float(match.group("auprc")),
        "val_auc_source": str(summary_path) if val_match else None,
        "returncode": proc.returncode,
        "command": command,
        "stdout_tail": proc.stdout[-4000:],
        "failed_parse": proc.returncode != 0,
    }


def prune_trial_artifacts(args: argparse.Namespace, upstream_software: str) -> None:
    """Delete one trial's fold-embedding intermediates from emb_results_norm.

    The upstream trainer writes per-fold float32 embedding blobs under
    emb_results_norm/{drug} on every trial and never removes them; N_TRIALS
    fold/seed combinations re-embed the same dataset repeatedly, which is what
    accumulated hundreds of GB per drug directory (disk-filling across reruns).
    Only the per-software summary sidecar is needed after a trial (it is read
    above and overwritten by the next trial anyway).  Delete files owned by
    THIS software only: concurrent runs of other checkpoints share the drug
    directory and must not lose their in-flight artifacts.
    """
    import shutil

    drug_dir = args.scad_root / "emb_results_norm" / args.drug
    if not drug_dir.is_dir():
        return
    keep = f"{upstream_software}_train_test_summary_5folds_5seeds.txt"
    for path in drug_dir.iterdir():
        if path.name == keep or not path.name.startswith(upstream_software):
            continue
        try:
            shutil.rmtree(path) if path.is_dir() else path.unlink()
        except OSError:
            pass


def suggest_params(trial: optuna.Trial) -> dict:
    return {
        "h_dim": trial.suggest_int("h_dim", 512, 2049),
        "z_dim": trial.suggest_int("z_dim", 128, 513),
        "ep": trial.suggest_int("ep", 20, 101),
        "la1": trial.suggest_float("la1", 0.0, 5.0),
        "mb": trial.suggest_categorical("mb", [8, 16, 32]),
    }


def search_distributions() -> dict[str, optuna.distributions.BaseDistribution]:
    """The fixed Optuna domain, also used to restore a pre-SQLite ledger."""
    # Server worker environments still use Optuna 2.x, while the development
    # environment may expose the renamed 3.x/4.x distribution classes.  Keep
    # the scientific search space identical across both APIs so ledger
    # recovery is an infrastructure concern rather than a protocol change.
    int_distribution = getattr(
        optuna.distributions, "IntDistribution", optuna.distributions.IntUniformDistribution
    )
    float_distribution = getattr(
        optuna.distributions, "FloatDistribution", optuna.distributions.UniformDistribution
    )
    return {
        "h_dim": int_distribution(512, 2049),
        "z_dim": int_distribution(128, 513),
        "ep": int_distribution(20, 101),
        "la1": float_distribution(0.0, 5.0),
        "mb": optuna.distributions.CategoricalDistribution([8, 16, 32]),
    }


def load_records(out_dir: Path) -> dict[int, dict]:
    records: dict[int, dict] = {}
    for path in sorted(out_dir.glob("trial_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload.get("trial"), int):
            records[payload["trial"]] = payload
    return records


def write_trials_csv(out_dir: Path, records: dict[int, dict]) -> None:
    rows = [
        {key: value for key, value in record.items() if key not in {"command", "stdout_tail"}}
        for _, record in sorted(records.items())
    ]
    pd.DataFrame(rows).to_csv(out_dir / "trials.csv", index=False)


def record_trial(
    out_dir: Path,
    records: dict[int, dict],
    trial_number: int,
    args: argparse.Namespace,
    params: dict,
    result: dict,
) -> None:
    selection_auc = result["auc"] if args.selection_metric == "test_auc" else result["val_auc"]
    record = {
        "trial": trial_number,
        "drug": args.drug,
        "software": args.software,
        "selection_metric": args.selection_metric,
        **params,
        **{k: v for k, v in result.items() if k not in {"command", "stdout_tail"}},
    }
    records[trial_number] = record
    (out_dir / f"trial_{trial_number:04d}.json").write_text(
        json.dumps({**record, "command": result["command"], "stdout_tail": result["stdout_tail"]}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    write_trials_csv(out_dir, records)
    if result["failed_parse"] or selection_auc is None:
        raise RuntimeError(f"SCAD trial replay failed: {result['stdout_tail']}")


def restore_legacy_records(
    study: optuna.Study, records: dict[int, dict], args: argparse.Namespace
) -> None:
    """Seed a new persistent study from the append-only JSON ledger.

    Earlier strict runs wrote trial JSON but no Optuna storage.  Importing
    those completed records means a disk-recovery restart continues from the
    existing trial count instead of overwriting/repeating it.
    """
    if study.trials or not records:
        return
    distributions = search_distributions()
    required = set(distributions)
    for number, record in sorted(records.items()):
        if number != len(study.trials):
            raise ValueError(f"non-contiguous legacy SCAD trial ledger at trial {number}")
        params = {key: record[key] for key in distributions}
        if set(params) != required:
            raise ValueError(f"legacy trial {number} is missing search parameters")
        value = record["auc"] if args.selection_metric == "test_auc" else record.get("val_auc")
        failed = bool(record.get("failed_parse", False)) or value is None
        trial = optuna.trial.create_trial(
            params=params,
            distributions=distributions,
            value=None if failed else float(value),
            state=optuna.trial.TrialState.FAIL if failed else optuna.trial.TrialState.COMPLETE,
        )
        study.add_trial(trial)


def main() -> int:
    args = parse_args()
    launch_cwd = Path.cwd()
    if not args.python_bin.is_absolute():
        args.python_bin = launch_cwd / args.python_bin
    if not args.scad_root.is_absolute():
        args.scad_root = launch_cwd / args.scad_root
    if not args.python_bin.exists():
        raise FileNotFoundError(args.python_bin)
    out_dir = args.output_dir / args.software / args.drug
    out_dir.mkdir(parents=True, exist_ok=True)
    records = load_records(out_dir)
    storage_mode = os.environ.get("SPORE_OPTUNA_STORAGE_MODE", "sqlite").lower()
    if args.resume and args.storage is None and storage_mode in {"memory", "none"}:
        # Trial JSON/CSV files are the durable ledger for this runner.  An
        # in-memory Optuna study rebuilt from that ledger avoids worker-local
        # SQLite schema/version mismatches while preserving --resume semantics.
        args.storage = None
    elif args.resume and args.storage is None:
        # NAS-backed SQLite files can suffer transient locking or incomplete
        # schema initialization over sshfs. An explicit local ledger root
        # keeps Optuna state durable on the worker while trial JSON/CSV
        # artifacts remain in the shared result directory. This is opt-in so
        # historical callers retain their original storage path.
        local_storage_root = os.environ.get("SPORE_OPTUNA_STORAGE_ROOT")
        if local_storage_root:
            ledger = Path(local_storage_root).expanduser().resolve()
            ledger.mkdir(parents=True, exist_ok=True)
            args.storage = f"sqlite:///{(ledger / f'{args.software}_{args.drug}.sqlite3').resolve()}"
        else:
            args.storage = f"sqlite:///{(out_dir / 'optuna_study.sqlite3').resolve()}"
    if args.resume and args.study_name is None:
        args.study_name = f"{args.software}_{args.drug}"

    sampler = optuna.samplers.TPESampler(seed=args.study_seed)
    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        storage=args.storage,
        study_name=args.study_name,
        load_if_exists=bool(args.resume and args.storage and args.study_name),
    )
    if args.resume:
        restore_legacy_records(study, records, args)

    if args.replay_trial_number is not None:
        existing = next((t for t in study.trials if t.number == args.replay_trial_number), None)
        if existing is None:
            raise ValueError(f"trial {args.replay_trial_number} not found in persistent study")
        result = run_scad(args, dict(existing.params))
        record_trial(out_dir, records, existing.number, args, dict(existing.params), result)
        print(json.dumps({"replayed_trial": existing.number, "output_dir": str(out_dir)}, indent=2))
        return 0

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial)
        result = run_scad(args, params)
        selection_auc = result["auc"] if args.selection_metric == "test_auc" else result["val_auc"]
        if selection_auc is None:
            result["failed_parse"] = True
            selection_auc = 0.0
        record = {
            "trial": trial.number,
            "drug": args.drug,
            "software": args.software,
            "selection_metric": args.selection_metric,
            **params,
            **{k: v for k, v in result.items() if k not in {"command", "stdout_tail"}},
        }
        records[trial.number] = record
        (out_dir / f"trial_{trial.number:04d}.json").write_text(
            json.dumps({**record, "command": result["command"], "stdout_tail": result["stdout_tail"]}, indent=2)
            + "\n",
            encoding="utf-8",
        )
        write_trials_csv(out_dir, records)
        if result["failed_parse"]:
            raise RuntimeError(
                "SCAD trial failed or metric parse failed. "
                f"returncode={result['returncode']} stdout_tail={result['stdout_tail']}"
            )
        return float(selection_auc)

    remaining_trials = max(0, args.n_trials - len(study.trials)) if args.resume else args.n_trials
    study.optimize(objective, n_trials=remaining_trials, timeout=args.timeout)
    summary = {
        "drug": args.drug,
        "software": args.software,
        "n_trials": len(study.trials),
        "best_auc": float(study.best_value),
        "best_params": study.best_params,
        "output_dir": str(out_dir),
    }
    (out_dir / "best.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
