#!/usr/bin/env python3
"""Evaluate one PT SCAD embedding with a frozen method's saved decoder params.

This is a paired fixed-decoder diagnostic, not a replacement for the formal
validation-selected PT hyperparameter search.  The source JSON is preserved in
the output provenance because older frozen search records may be test-selected.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from run_strict_hparam_selection import DRUGS, run_scad


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drug", required=True, choices=DRUGS)
    parser.add_argument("--params-json", type=Path, required=True)
    parser.add_argument("--software", required=True)
    parser.add_argument("--upstream-software", required=True)
    parser.add_argument("--scad-root", type=Path, required=True)
    parser.add_argument("--python-bin", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source = json.loads(args.params_json.read_text(encoding="utf-8"))
    params = source.get("best_params")
    if not isinstance(params, dict):
        raise ValueError(f"Missing best_params in {args.params_json}")

    run_args = SimpleNamespace(
        drug=args.drug,
        software=args.software,
        upstream_software=args.upstream_software,
        scad_root=args.scad_root,
        python_bin=args.python_bin,
        seed=42,
        # Fixed-parameter readout: keep only the final fold checkpoint.
        checkpoint_policy="final_only",
    )
    result = run_scad(run_args, params)
    payload = {
        "schema": "spore.scad-frozen-decoder-transfer.v1",
        "drug": args.drug,
        "software": args.software,
        "upstream_software": args.upstream_software,
        "decoder_params": params,
        "decoder_source": str(args.params_json),
        "decoder_source_status": source.get("status", "unknown"),
        "protocol": "paired fixed-decoder transfer; source decoder may be test-selected",
        "result": result,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, sort_keys=True))
    return 0 if result.get("returncode") == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
