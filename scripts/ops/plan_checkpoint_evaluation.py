#!/usr/bin/env python3
"""Validate a checkpoint evaluation manifest and write its auditable plan."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from spore.runtime.config import load_mapping
from spore.runtime.evaluation_plan import (
    build_evaluation_plan,
    render_plan_markdown,
    validate_evaluation_manifest,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    manifest = load_mapping(args.manifest)
    errors = validate_evaluation_manifest(manifest, root)
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 2
    output = args.output_dir or root / "results" / "queues" / str(manifest["checkpoint_id"])
    output.mkdir(parents=True, exist_ok=True)
    plan = build_evaluation_plan(manifest, args.manifest, root)
    (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    (output / "plan.md").write_text(render_plan_markdown(plan), encoding="utf-8")
    print(f"Wrote {output / 'plan.json'}")
    print(f"Wrote {output / 'plan.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
