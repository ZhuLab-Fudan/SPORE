#!/usr/bin/env python3
"""Run the in-process VREx Cancer-Finder readout (fixed or Optuna search).

Thin CLI around ``spore.tasks.cancer_finder.vrex``. Run with the
an environment with torch, optuna, anndata, and scikit-learn, e.g.:

    python scripts/benchmark/tasks/cancer_finder/run_vrex_hparam.py \
      --mode search --n-trials 20 --input-dir INPUT_DIR --output-dir OUTPUT_DIR

Fixed mode defaults to the upstream ``train.sh`` configuration; pass
``--preset historical`` for the historical Spore wrapper configuration.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "src"))

from spore.tasks.cancer_finder.vrex import (
    HISTORICAL_FIXED,
    LABEL_FRACTIONS,
    UPSTREAM_FIXED,
    VRExConfig,
    build_label_fraction_manifest,
    load_domain_data,
    load_domain_labels,
    run_fixed,
    run_label_efficiency,
    run_search,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=False, default=None)
    parser.add_argument("--output-dir", type=Path, required=False, default=None)
    parser.add_argument("--embedding-key", default=None)
    parser.add_argument(
        "--domains", nargs="+", default=["Blood", "Bone", "Brain", "Eye"]
    )
    parser.add_argument(
        "--mode",
        choices=(
            "fixed",
            "search",
            "shared-list",
            "label-efficiency",
            "build-label-fraction-manifest",
        ),
        required=False,
        default=None,
    )
    parser.add_argument(
        "--preset",
        choices=("upstream", "historical", "custom"),
        default="upstream",
        help="Fixed-mode hyperparameter preset; search mode only takes "
        "max_epoch/patience/seed from it.",
    )
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-epoch", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--early-stop",
        choices=("test", "inner_val"),
        default=None,
        help="Early-stopping signal for fixed mode (default: test, the "
        "upstream protocol). Search mode uses --selection.",
    )
    parser.add_argument("--inner-val-frac", type=float, default=0.15)
    parser.add_argument(
        "--selection",
        choices=("inner_val", "test"),
        default="inner_val",
        help="Search objective/early-stopping signal. 'test' reproduces the "
        "upstream train_opt.py protocol (test-selected; diagnostic only).",
    )
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument("--study-seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--storage",
        default=None,
        help="Optuna storage URL (e.g. sqlite:///...) for parallel workers. "
        "Keep the sqlite file on local disk, not NFS.",
    )
    parser.add_argument("--study-name", default=None)
    parser.add_argument(
        "--worker",
        action="store_true",
        help="Worker mode: run trials only; skip best.json/trials.csv "
        "(produced later by --finalize).",
    )
    parser.add_argument(
        "--config-list",
        type=Path,
        default=None,
        help="Shared-H JSON list of VREx config dicts for --mode shared-list.",
    )
    parser.add_argument(
        "--gen-config-list",
        type=Path,
        default=None,
        help="Write a deterministic fixed config list here and exit "
        "(for --mode shared-list).",
    )
    parser.add_argument(
        "--label-fractions",
        nargs="+",
        type=float,
        default=list(LABEL_FRACTIONS),
        help="Downstream training-label budgets for --mode label-efficiency.",
    )
    parser.add_argument(
        "--contract-order",
        type=int,
        default=1,
        help="Index into --config-list giving the single frozen decoder "
        "contract used for every label fraction (no per-budget re-tuning).",
    )
    parser.add_argument(
        "--label-fraction-manifest",
        type=Path,
        default=None,
        help="Frozen nested label-fraction manifest JSON. Required input for "
        "--mode label-efficiency; output path for "
        "--mode build-label-fraction-manifest (refuses to overwrite).",
    )
    parser.add_argument(
        "--finalize",
        action="store_true",
        help="Do not run trials; build best.json/trials.csv/best_predictions "
        "from the ledger and storage of a completed worker search.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    preset = UPSTREAM_FIXED if args.preset == "upstream" else dict(HISTORICAL_FIXED)
    if args.preset == "custom":
        preset = dict(UPSTREAM_FIXED)
    overrides = {
        key: value
        for key, value in {
            "lr": args.lr,
            "dropout": args.dropout,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "max_epoch": args.max_epoch,
            "patience": args.patience,
        }.items()
        if value is not None
    }
    config = VRExConfig(**{**preset, **overrides, "seed": args.seed})

    if args.gen_config_list is not None:
        from spore.tasks.cancer_finder.vrex import generate_shared_config_list

        configs = generate_shared_config_list(output=args.gen_config_list)
        print(json.dumps({"n_configs": len(configs), "output": str(args.gen_config_list)}))
        return 0

    if args.mode is None:
        raise ValueError("--mode is required outside --gen-config-list")
    if args.input_dir is None:
        raise ValueError("--input-dir is required outside --gen-config-list")
    if args.output_dir is None and args.mode != "build-label-fraction-manifest":
        raise ValueError("--output-dir is required outside --gen-config-list")

    if args.mode == "build-label-fraction-manifest":
        if args.label_fraction_manifest is None:
            raise ValueError(
                "--mode build-label-fraction-manifest requires "
                "--label-fraction-manifest"
            )
        if args.label_fraction_manifest.exists():
            raise FileExistsError(
                f"{args.label_fraction_manifest} already exists; the frozen "
                "manifest is immutable - choose a new path"
            )
        labels = load_domain_labels(args.input_dir, args.domains)
        manifest = build_label_fraction_manifest(
            labels_by_domain=labels,
            domains=args.domains,
            fractions=tuple(args.label_fractions),
            inner_val_frac=args.inner_val_frac,
            seed=args.study_seed,
        )
        manifest["reference_input_dir"] = str(args.input_dir)
        args.label_fraction_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.label_fraction_manifest.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        stub = {
            "mode": "build-label-fraction-manifest",
            "manifest": str(args.label_fraction_manifest),
            "folds": {k: sorted(v["fractions"]) for k, v in manifest["folds"].items()},
        }
        print(json.dumps(stub, indent=2))
        return 0

    if args.mode == "search" and args.finalize:
        from spore.tasks.cancer_finder.vrex import finalize_search

        summary = finalize_search(
            output_dir=args.output_dir,
            base_config=config,
            storage=args.storage,
            study_name=args.study_name,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    data = load_domain_data(args.input_dir, args.embedding_key, args.domains)
    dims = {name: d.x.shape[1] for name, d in data.items()}
    if len(set(dims.values())) != 1:
        raise ValueError(f"inconsistent embedding dims across domains: {dims}")

    if args.mode == "shared-list":
        if args.config_list is None:
            raise ValueError("--mode shared-list requires --config-list")
        from spore.tasks.cancer_finder.vrex import run_shared_list

        configs = json.loads(args.config_list.read_text(encoding="utf-8"))
        summary = run_shared_list(
            data=data,
            domains=args.domains,
            base_config=config,
            device=args.device,
            output_dir=args.output_dir,
            configs=configs,
            inner_val_frac=args.inner_val_frac,
            selection=args.selection,
        )
    elif args.mode == "label-efficiency":
        if args.label_fraction_manifest is None:
            raise ValueError(
                "--mode label-efficiency requires --label-fraction-manifest"
            )
        if args.config_list is None:
            raise ValueError(
                "--mode label-efficiency requires --config-list so the single "
                "frozen decoder contract is explicit"
            )
        from spore.tasks.cancer_finder.vrex import run_label_efficiency

        shared = json.loads(args.config_list.read_text(encoding="utf-8"))
        contract = VRExConfig(
            **{
                **asdict(config),
                **shared[args.contract_order],
            }
        )
        summary = run_label_efficiency(
            data=data,
            domains=args.domains,
            contract=contract,
            device=args.device,
            output_dir=args.output_dir,
            fractions=tuple(args.label_fractions),
            inner_val_frac=args.inner_val_frac,
            seed=args.seed,
            manifest_path=args.label_fraction_manifest,
        )
    elif args.mode == "fixed":
        summary = run_fixed(
            data=data,
            domains=args.domains,
            config=config,
            device=args.device,
            output_dir=args.output_dir,
            early_stop=args.early_stop or "test",
            inner_val_frac=args.inner_val_frac,
        )
    elif args.finalize:
        raise ValueError("--finalize requires --mode search")
    else:
        summary = run_search(
            data=data,
            domains=args.domains,
            base_config=config,
            device=args.device,
            output_dir=args.output_dir,
            n_trials=args.n_trials,
            study_seed=args.study_seed,
            inner_val_frac=args.inner_val_frac,
            resume=args.resume,
            storage=args.storage,
            study_name=args.study_name,
            worker=args.worker,
            selection=args.selection,
        )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
