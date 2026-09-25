from __future__ import annotations

import argparse
import json
from pathlib import Path

from spore.artifacts.contracts import (
    load_contract,
    template_contract,
    validate_contract,
    write_contract,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create or validate a Spore benchmark contract.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_parser = subparsers.add_parser("init", help="Write a benchmark-contract template.")
    init_parser.add_argument("--output", type=Path, required=True)
    init_parser.add_argument("--name", default="sporebench_v0")
    init_parser.add_argument("--benchmark-version", default="0.1")
    init_parser.add_argument("--manifest", required=True)
    init_parser.add_argument("--output-dir", required=True)
    init_parser.add_argument("--method-name", required=True)
    init_parser.add_argument(
        "--protocol",
        default="frozen_embedding_source_probe",
        choices=[
            "frozen_embedding_source_probe",
            "strict_global_head_zero_shot",
            "target_label_probe",
            "perturbation_retention",
            "debug",
        ],
    )

    validate_parser = subparsers.add_parser("validate", help="Validate required keys and referenced files.")
    validate_parser.add_argument("contract", type=Path)
    validate_parser.add_argument("--base-dir", type=Path, default=Path.cwd())
    validate_parser.add_argument("--hash-files", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.command == "init":
        contract = template_contract(
            name=args.name,
            benchmark_version=args.benchmark_version,
            manifest=args.manifest,
            output_dir=args.output_dir,
            method_name=args.method_name,
            protocol=args.protocol,
        )
        write_contract(args.output, contract)
        print(args.output)
        return 0

    contract = load_contract(args.contract)
    report = validate_contract(contract, base_dir=args.base_dir, hash_files=args.hash_files)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
