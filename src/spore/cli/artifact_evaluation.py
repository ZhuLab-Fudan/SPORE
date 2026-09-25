from __future__ import annotations

import argparse
from pathlib import Path

from spore.artifacts.contracts import load_contract
from spore.tasks.representation import evaluate_contract_outputs, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate predictions/embeddings referenced by a Spore benchmark contract."
    )
    parser.add_argument("contract", type=Path)
    parser.add_argument("--output", type=Path, help="Where to write metrics JSON.")
    parser.add_argument("--label-column", help="Override contract data.label_column.")
    parser.add_argument("--prediction-column", default="prediction")
    parser.add_argument("--split-column", default="split")
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--test-split", default="test")
    parser.add_argument(
        "--group-columns",
        default="dataset_id,tissue,tissue_general,donor_id",
        help="Comma-separated columns for grouped classification metrics.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    group_columns = [item.strip() for item in args.group_columns.split(",") if item.strip()]
    metrics = evaluate_contract_outputs(
        args.contract,
        label_column=args.label_column,
        prediction_column=args.prediction_column,
        split_column=args.split_column,
        train_split=args.train_split,
        test_split=args.test_split,
        group_columns=group_columns,
    )
    output = args.output
    if output is None:
        contract = load_contract(args.contract)
        metrics_json = contract.get("artifacts", {}).get("metrics_json")
        if metrics_json:
            output = Path(metrics_json)
            if not output.is_absolute():
                output = args.contract.parent / output
        else:
            output = args.contract.with_suffix(".metrics.json")
    write_json(output, metrics)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
