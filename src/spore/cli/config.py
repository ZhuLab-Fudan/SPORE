"""Configuration inspection through the public Spore command tree."""

import argparse
import json
from pathlib import Path

from spore.runtime.config_audit import build_config_audit
from spore.runtime.scientific import load_recipe


def validate_command(args: argparse.Namespace) -> int:
    load_recipe(args.config)
    print(f"valid v2 scientific recipe: {args.config}")
    return 0


def audit_command(args: argparse.Namespace) -> int:
    report = build_config_audit(args.root)
    rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        print(json.dumps(report["summary"], indent=2))
        print(f"audit: {args.output}")
    else:
        print(rendered, end="")
    return int(any(row["kind"] == "invalid" for row in report["entries"]))


def configure_parser(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="config_command", required=True)
    validate = commands.add_parser("validate", help="validate a v2 scientific recipe without materializing a run")
    validate.add_argument("config", type=Path)
    validate.set_defaults(handler=validate_command)
    audit = commands.add_parser("audit", help="inventory config boundaries and literal callers without changing configs")
    audit.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    audit.add_argument("--output", type=Path, help="write the audit JSON; default: stdout")
    audit.set_defaults(handler=audit_command)
