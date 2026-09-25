"""Export UCE post-trained embeddings for one prepared input artifact."""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--input-h5ad", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--posttrain-checkpoint", type=Path, required=True)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    config.update(
        mode="export_embeddings",
        metadata_h5ad=str(args.input_h5ad),
        work_dir=str(args.work_dir),
        output_dir=str(args.output_dir),
        posttrain_checkpoint=str(args.posttrain_checkpoint),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
        config_path = Path(handle.name)
    try:
        return subprocess.run(
            [sys.executable, "-m", "spore.posttraining.runners.uce", str(config_path)],
            check=False,
        ).returncode
    finally:
        config_path.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
