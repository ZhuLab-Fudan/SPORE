"""Read-only configuration census; findings never authorize deletion."""

from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path
import re
import subprocess
from typing import Any

import yaml


PLACEMENT_FIELDS = frozenset({
    "machine", "machine_profile", "gpu", "tmux_session", "python", "workdir",
    "run_id", "log", "time_log", "resource_log", "resource_interval_seconds",
    "ssh_host", "output_dir", "output_root", "command", "stage_files",
})
PATH_REFERENCE = re.compile(r"src/config/[A-Za-z0-9_./${}-]+\.ya?ml")


def leaf_fields(value: Any, prefix: str = ""):
    """Yield dotted mapping/list paths, including nested override fields."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield from leaf_fields(item, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from leaf_fields(item, f"{prefix}[{index}]")
    else:
        yield prefix, value


def build_config_audit(root: Path) -> dict[str, Any]:
    """Inspect tracked and nonignored files, without reading external assets.

    Literal references are evidence of callers, not proof that a config is
    active. Dynamic paths and remote execution require a separate audit.
    """
    root = root.resolve()
    listing = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=root, capture_output=True, check=True,
    )
    names = sorted(set(listing.stdout.decode().strip("\0").split("\0")))
    references: dict[str, set[str]] = {}
    configs: list[str] = []
    for name in names:
        path = root / name
        if path.is_symlink() or not path.is_file():
            continue
        if name.startswith("src/config/") and path.suffix in {".yaml", ".yml"}:
            configs.append(name)
        if path.suffix not in {".py", ".sh", ".md", ".yaml", ".yml", ".toml", ".tex", ".json"}:
            continue
        # Generated audits must not become evidence for their own retention.
        if name.startswith("results/manifests/code_config_audit"):
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeError:
            continue
        for target in set(PATH_REFERENCE.findall(content)):
            if target != name:
                references.setdefault(target, set()).add(name)

    records = []
    digests: dict[str, list[str]] = {}
    for name in configs:
        raw = (root / name).read_bytes()
        record: dict[str, Any] = {"path": name, "sha256": hashlib.sha256(raw).hexdigest()}
        try:
            config = yaml.safe_load(raw)
            if not isinstance(config, dict):
                raise ValueError("YAML root must be a mapping")
        except (yaml.YAMLError, ValueError) as error:
            record.update(kind="invalid", error=str(error), use_status="unknown")
            records.append(record)
            continue
        relative = name.removeprefix("src/config/")
        namespace = relative.split("/", 1)[0] if "/" in relative else "root"
        launch = "command" in config and "machine" in config
        kind = "execution" if launch else "recipe_or_contract"
        if namespace == "machines":
            kind = "machine_profile"
        if namespace == "archive":
            kind = "archived_" + kind
        fields = list(leaf_fields(config))
        placement = sorted(key for key, _ in fields if key.split(".")[-1] in PLACEMENT_FIELDS)
        absolute = sorted(key for key, value in fields if isinstance(value, str) and value.startswith("/"))
        refs = sorted(references.get(name, set()))
        signature = hashlib.sha256(yaml.safe_dump(config, sort_keys=True).encode()).hexdigest()
        digests.setdefault(signature, []).append(name)
        record.update(
            namespace=namespace, kind=kind, schema=config.get("schema"),
            placement_fields=placement, absolute_path_fields=absolute,
            literal_references=refs,
            owner="perteval" if "perteval" in name.lower() else "requires_review",
            use_status="provenance-only" if namespace == "archive" else "unknown",
            decision="retain_pending_review",
        )
        records.append(record)
    return {
        "schema": "spore.config-audit.v1",
        "scope": "tracked and nonignored local repository files; no remote liveness verification",
        "limitations": ["literal references miss dynamic callers", "paper use is not inferred from filenames", "identical YAML does not imply safe deletion"],
        "summary": {
            "total": len(records),
            "by_namespace": dict(sorted(Counter(row.get("namespace", "invalid") for row in records).items())),
            "mixed_experiment_configs": sum(row.get("namespace") == "experiment" and bool(row.get("placement_fields")) for row in records),
            "absolute_path_configs": sum(bool(row.get("absolute_path_fields")) for row in records),
        },
        "identical_content_groups": sorted((paths for paths in digests.values() if len(paths) > 1), key=lambda paths: paths[0]),
        "entries": records,
    }
