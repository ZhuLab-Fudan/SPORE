"""Argument handling for the public post-training command."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from spore.runtime.posttrain import materialize_posttrain_run, repo_root

def run_command(args: argparse.Namespace) -> int:
    materialized = materialize_posttrain_run(
        args.config,
        resume=args.resume,
        run_id_override=args.run_id,
        machine_profile_override=args.machine_profile,
        machine_override=args.machine,
        gpu_override=args.gpu,
        output_root=args.output_dir,
        run_output_dir=args.run_output_dir,
    )
    launch_path = Path(materialized["launch_path"])
    print(f"resolved launch: {launch_path}")
    launcher = [sys.executable, str(repo_root() / "scripts/ops/launch_from_yaml.py"), str(launch_path)]
    if args.dry_run:
        launcher.append("--dry-run")
        return subprocess.run(launcher, check=False).returncode
    if args.execute:
        return subprocess.run(launcher, check=False).returncode
    print("plan-only: add --dry-run to inspect the shell or --execute to launch in tmux")
    return 0


def configure_parser(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="posttrain_command", required=True)
    run = commands.add_parser("run", help="resolve a scientific config and optionally launch it")
    run.add_argument("config", type=Path)
    run.add_argument("--resume", help="override the configured Stage-1/resume checkpoint")
    run.add_argument("--run-id", help="override run_id for a new tuning run")
    run.add_argument("--machine-profile", type=Path, help="override the machine-specific path profile")
    run.add_argument("--machine", help="override the placement label/SSH host")
    run.add_argument("--gpu", type=int, help="override the GPU index")
    run.add_argument("--output-dir", type=Path, help="local run-artifact directory")
    run.add_argument("--run-output-dir", help="worker output directory (separate from local --output-dir)")
    mode = run.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="materialize and print the resolved launch shell")
    mode.add_argument("--execute", action="store_true", help="launch the reviewed run in tmux")
    run.set_defaults(handler=run_command)
