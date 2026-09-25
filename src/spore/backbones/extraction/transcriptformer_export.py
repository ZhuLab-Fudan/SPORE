"""Export official TranscriptFormer H5AD embeddings under the Spore contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from spore.backbones.extraction.transcriptformer import export_embeddings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--embedding-key", default="embeddings")
    args = parser.parse_args()
    print(json.dumps(export_embeddings(args.input, args.output_dir, args.embedding_key), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
