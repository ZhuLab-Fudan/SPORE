#!/usr/bin/env python3
"""Launch a run from a YAML execution config.

The YAML format is intentionally small:

    run_id: geneformer_celltype_head_only_100k_seed37
    machine: local            # ssh alias or host
    gpu: 0
    tmux_session: spore_geneformer_head_only_100k
    workdir: .
    python: Packages/Geneformer/.venv/bin/python
    # The selected external-model venv has ``spore`` installed editable.
    command:
      - -m
      - spore.posttraining.runners.geneformer
      - src/config/backbone/geneformer_celltype_head_only_100k.yaml
      - --seed
      - "37"
    log: ./external/sporebench_v0_1/logs/spore_geneformer_head_only_100k.log
    time_log: ./external/sporebench_v0_1/logs/resources/spore_geneformer_head_only_100k.time.txt
    resource_log: ./external/sporebench_v0_1/logs/resources/spore_geneformer_head_only_100k.gpu.csv
    resource_interval_seconds: 30

The launcher builds the command, exports the environment, masks to the requested
GPU via CUDA_VISIBLE_DEVICES, starts a tmux session on the remote machine, and
teess output to the configured log path. If the YAML uses a relative workdir,
it is resolved relative to the user's home on the remote machine (the ssh
session lands in ~).
"""
import argparse
import os
import shlex
import shutil
import socket
import string
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml

from spore.runtime.config import resolve_config_path


def load_launch_yaml(path: str) -> Dict[str, Any]:
    requested = Path(path)
    resolved_path = resolve_config_path(requested, Path.cwd())
    with resolved_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Launch YAML {path} must contain a mapping")
    profile_path = data.get("machine_profile")
    if profile_path:
        launch_file = resolved_path.resolve()
        repo_root = next(
            (parent for parent in (launch_file.parent, *launch_file.parents)
             if (parent / ".git").exists()),
            launch_file.parent,
        )
        profile_file = Path(str(profile_path))
        if not profile_file.is_absolute():
            profile_file = repo_root / profile_file
        # Generated evaluation bundles may live under ``results/queues`` or a
        # reviewed temporary directory outside the checkout. In that case the
        # launch file has no ``.git`` ancestor, but the invocation still runs
        # from the canonical Spore root. Preserve the existing relative-path
        # behavior first, then use the working checkout as a compatibility
        # fallback.
        if not profile_file.is_file():
            cwd_profile = Path.cwd() / str(profile_path)
            if cwd_profile.is_file():
                profile_file = cwd_profile
        # Resolved launch artifacts can retain an absolute path from the
        # worker that created them. For local validation, reuse the canonical
        # repo profile with the same ``src/config/machines/...`` suffix.
        if not profile_file.is_file():
            parts = Path(str(profile_path)).parts
            marker = ("src", "config", "machines")
            for index in range(len(parts) - len(marker) + 1):
                if tuple(parts[index : index + len(marker)]) == marker:
                    local_profile = Path.cwd().joinpath(*parts[index:])
                    if local_profile.is_file():
                        profile_file = local_profile
                    break
        if not profile_file.is_file():
            raise ValueError(f"Machine profile not found: {profile_file}")
        with profile_file.open("r", encoding="utf-8") as f:
            profile = yaml.safe_load(f) or {}
        if not isinstance(profile, dict):
            raise ValueError(f"Machine profile {profile_file} must contain a mapping")
        profile_env = dict(profile.get("env", {}) or {})
        launch_env = dict(data.get("env", {}) or {})
        profile.pop("machine_profile", None)
        profile.update(data)
        profile["env"] = {**profile_env, **launch_env}
        data = profile
    required = {"run_id", "machine", "gpu", "tmux_session", "command"}
    missing = required - set(data.keys())
    if missing:
        raise ValueError(f"Launch YAML {path} missing required keys: {sorted(missing)}")
    env = {str(k): str(v) for k, v in (data.get("env", {}) or {}).items()}
    template = string.Template

    # A machine profile may define a stable root, while a launch YAML derives
    # several paths from it (for example ``${SPORE_NAS}/...``). Resolve that
    # small environment vocabulary to a fixed point before expanding command
    # arguments. A one-pass expansion can leave a literal ``${SPORE_NAS}`` in
    # an argv element, and shlex then correctly protects that literal instead
    # of letting the shell expand it. This is path composition only: no shell
    # evaluation or environment lookup is introduced here.
    for _ in range(len(env) + 1):
        resolved_env = {
            key: template(value).safe_substitute(env)
            for key, value in env.items()
        }
        if resolved_env == env:
            break
        env = resolved_env
    else:
        raise ValueError("could not resolve launch environment templates")
    data["env"] = env

    def expand(value: Any) -> Any:
        if isinstance(value, str):
            return template(value).safe_substitute(env)
        if isinstance(value, list):
            return [expand(item) for item in value]
        if isinstance(value, dict):
            return {key: expand(item) for key, item in value.items()}
        return value

    return expand(data)


def build_remote_script(cfg: Dict[str, Any]) -> str:
    workdir = cfg.get("workdir", ".")
    python = cfg.get("python", "python")
    gpu = cfg.get("gpu", 0)
    log = cfg.get("log")
    resource_log = cfg.get("resource_log")
    time_log = cfg.get("time_log")
    resource_interval = int(cfg.get("resource_interval_seconds", 30))
    wait_for = cfg.get("wait_for", []) or []
    if isinstance(wait_for, (str, Path)):
        wait_for = [wait_for]
    env = cfg.get("env", {}) or {}
    args = cfg.get("command", [])

    if not isinstance(args, list):
        raise ValueError("'command' must be a list of arguments")
    if resource_interval <= 0:
        raise ValueError("'resource_interval_seconds' must be positive")

    # Build the execution line as ${python} ${command args}. This keeps the
    # interpreter explicit and avoids guessing whether the first arg is a script
    # or a full executable path.
    exec_parts = [shlex.quote(str(python))] + [shlex.quote(str(a)) for a in args]
    if time_log:
        exec_parts = [
            "/usr/bin/time",
            "-v",
            "-o",
            shlex.quote(str(time_log)),
        ] + exec_parts
    exec_line = " ".join(exec_parts)
    if log:
        exec_line += f" 2>&1 | tee -a {shlex.quote(str(log))}"

    lines = [
        "#!/bin/bash",
        "set -eo pipefail",
        f"export CUDA_VISIBLE_DEVICES={_shquote(gpu)}",
    ]
    for key, value in env.items():
        lines.append(f"export {key}={shlex.quote(str(value))}")
    lines.append(f"cd {shlex.quote(str(workdir))}")
    for dependency in wait_for:
        dep = shlex.quote(str(dependency))
        lines.extend([
            f"while ! test -f {dep}; do sleep 60; done",
        ])
    # Create all parent directories before starting the tee/time wrapper.  In
    # particular, generated evaluation bundles often use a fresh log root;
    # without this, the pipeline exits before the actual worker starts.
    tracking_paths = [path for path in (log, resource_log, time_log) if path]
    for path in tracking_paths:
        lines.append(f"mkdir -p $(dirname {shlex.quote(str(path))})")
    if resource_log and gpu is not None:
        quoted_resource_log = shlex.quote(str(resource_log))
        lines.extend(
            [
                f"echo 'timestamp,gpu_index,memory_used_mib,utilization_percent' > {quoted_resource_log}",
                "monitor_resources() {",
                "  while true; do",
                "    nvidia-smi "
                "--query-gpu=timestamp,index,memory.used,utilization.gpu "
                "--format=csv,noheader,nounits "
                f"-i {_shquote(gpu)} >> {quoted_resource_log} 2>/dev/null || true",
                f"    sleep {resource_interval}",
                "  done",
                "}",
                "monitor_resources &",
                "resource_monitor_pid=$!",
                "cleanup_resource_monitor() { kill \"$resource_monitor_pid\" 2>/dev/null || true; }",
                "trap cleanup_resource_monitor EXIT",
            ]
        )
    lines.append(exec_line)
    return "\n".join(lines) + "\n"


def _shquote(s: Any) -> str:
    """Backwards-compatible alias for shlex.quote."""
    return shlex.quote(str(s))


def _local_addresses() -> set[str]:
    """Return a best-effort set of local IPv4/IPv6 addresses."""
    addrs: set[str] = {"127.0.0.1", "::1"}
    try:
        addrs.add(socket.gethostbyname(socket.gethostname()))
    except socket.gaierror:
        pass
    return addrs


def is_local_machine(machine: str) -> bool:
    """Return True if ``machine`` resolves to the local host."""
    machine_lower = machine.lower()
    if machine_lower in {"localhost", "127.0.0.1", "::1"}:
        return True
    try:
        resolved = socket.gethostbyname(machine)
    except socket.gaierror:
        return False
    return resolved in _local_addresses()


def main(argv: List[str] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("yaml", help="Path to launch YAML")
    parser.add_argument("--dry-run", action="store_true", help="Print the remote script and exit")
    parser.add_argument(
        "--local",
        action="store_true",
        help="Run the YAML on the current worker without SSH/SCP alias resolution.",
    )
    args = parser.parse_args(argv)

    cfg = load_launch_yaml(args.yaml)
    remote_script = build_remote_script(cfg)

    if args.dry_run:
        print(remote_script)
        return 0

    machine = cfg["machine"]
    # ``machine`` is the human-readable placement label. A profile may supply
    # a distinct SSH alias/host without forcing every experiment YAML to use
    # a host-specific name. Existing YAMLs without ``ssh_host`` are unchanged.
    ssh_host = cfg.get("ssh_host", machine)
    session = cfg["tmux_session"]
    local_path = f"/tmp/launch_{cfg['run_id']}.sh"
    with open(local_path, "w", encoding="utf-8") as f:
        f.write(remote_script)
    os.chmod(local_path, 0o755)

    local_machine = args.local or is_local_machine(ssh_host)

    try:
        if local_machine:
            for item in cfg.get("stage_files", []) or []:
                if not isinstance(item, dict) or not item.get("local") or not item.get("remote"):
                    raise ValueError("stage_files entries require local and remote paths")
                remote_file = Path(str(item["remote"]))
                remote_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(item["local"]), remote_file)
            subprocess.run(["tmux", "kill-session", "-t", session], check=False)
            subprocess.run(["tmux", "new-session", "-d", "-s", session, local_path], check=True)
            print(f"Launched {cfg['run_id']} locally on GPU {cfg['gpu']} as tmux session {session}")
        else:
            remote_path = f"/tmp/launch_{cfg['run_id']}.sh"
            for item in cfg.get("stage_files", []) or []:
                if not isinstance(item, dict) or not item.get("local") or not item.get("remote"):
                    raise ValueError("stage_files entries require local and remote paths")
                subprocess.run(
                    ["scp", "-o", "ConnectTimeout=10", str(item["local"]), f"{ssh_host}:{item['remote']}"],
                    check=True,
                )
            subprocess.run(["scp", "-o", "ConnectTimeout=10", local_path, f"{ssh_host}:{remote_path}"], check=True)
            subprocess.run(
                [
                    "ssh", "-o", "ConnectTimeout=10", ssh_host,
                    f"chmod +x {remote_path}; "
                    f"tmux kill-session -t {session} 2>/dev/null || true; "
                    f"tmux new-session -d -s {session} {remote_path}",
                ],
                check=True,
            )
            print(f"Launched {cfg['run_id']} on {machine} ({ssh_host}) GPU {cfg['gpu']} as tmux session {session}")
    finally:
        # A tmux server may not have opened its launch script before this
        # process returns. Keep the tiny /tmp script for both local and remote
        # modes: deleting it creates a launch race, and retaining it makes a
        # failed run inspectable.
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
