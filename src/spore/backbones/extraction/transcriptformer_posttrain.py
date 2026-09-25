"""Export TF-Sapiens post-trained embeddings for one input H5AD."""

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
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--posttrain-checkpoint", type=Path, required=True)
    parser.add_argument("--gene-col-name", default="ensembl_id")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override evaluation batch size for export-only inference.",
    )
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    config.update(
        stage="export_embeddings",
        input_h5ad=str(args.input_h5ad),
        output_dir=str(args.output_dir),
        init_checkpoint=str(args.posttrain_checkpoint),
    )
    # TISCH mapping artifacts store the intended matrix in X and do not carry
    # AnnData.raw; feature IDs must therefore follow the export input contract.
    config["use_raw"] = False
    config["gene_col_name"] = args.gene_col_name
    if args.batch_size is not None:
        if args.batch_size < 1:
            raise ValueError("--batch-size must be positive")
        config["batch_size"] = int(args.batch_size)
        config["eval_batch_size"] = int(args.batch_size)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
        config_path = Path(handle.name)
    try:
        return subprocess.run(
            [sys.executable, "-m", "spore.posttraining.runners.transcriptformer", str(config_path)],
            check=False,
        ).returncode
    finally:
        config_path.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
