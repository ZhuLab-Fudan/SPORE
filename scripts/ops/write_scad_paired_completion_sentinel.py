#!/usr/bin/env python3
"""Summarize four paired frozen-decoder SCAD readouts after they all finish."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


DRUGS = ("Sorafenib", "NVP-TAE684", "PLX4720_451Lu", "Etoposide")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    records: list[dict[str, object]] = []
    for drug in DRUGS:
        path = args.input_root / drug / "result.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing paired SCAD result: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        result = payload.get("result")
        if not isinstance(result, dict) or result.get("failed_parse") or result.get("returncode") != 0:
            raise ValueError(f"paired SCAD result is not successful: {path}")
        records.append(
            {
                "drug": drug,
                "test_auc": float(result["auc"]),
                "result_json": str(path),
                "decoder_source": payload.get("decoder_source"),
                "decoder_source_status": payload.get("decoder_source_status"),
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "schema": "spore.scad-paired-frozen-decoder-completion.v1",
        "drugs": records,
        "macro_test_auc": sum(float(record["test_auc"]) for record in records) / len(records),
    }
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
