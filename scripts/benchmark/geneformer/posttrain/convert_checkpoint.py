#!/usr/bin/env python3
"""Convert a Geneformer post-training checkpoint to a HuggingFace-compatible directory.

The training script saves ``best_model.pt`` as a ``GeneformerCellClassifier``
state dict.  This script loads it, copies the ``bert`` backbone weights into a
fresh ``BertForMaskedLM`` (so that ``extract_geneformer_embeddings.py`` can
load it with ``from_pretrained``), and writes the result to ``--output-dir``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml
from transformers import BertForMaskedLM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True, help="Directory containing best_model.pt + experiment_config.yaml")
    parser.add_argument("--output-dir", type=Path, required=True, help="Where to write the HF-compatible model directory")
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ckpt_dir = args.checkpoint_dir
    cfg_path = ckpt_dir / "experiment_config.yaml"
    ckpt_path = ckpt_dir / "best_model.pt"

    if not cfg_path.exists():
        raise SystemExit(f"Config not found: {cfg_path}")
    if not ckpt_path.exists():
        raise SystemExit(f"Checkpoint not found: {ckpt_path}")

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    pretrained_path = cfg["pretrained_path"]

    print(f"Loading original Geneformer from {pretrained_path}")
    base = BertForMaskedLM.from_pretrained(pretrained_path)

    print(f"Loading post-training state dict from {ckpt_path}")
    state = torch.load(ckpt_path, map_location=args.device, weights_only=True)

    # The training script saves model.state_dict() where model.bert is a BertModel.
    # Filter to bert.* keys and strip the "bert." prefix so they match base.bert.
    bert_state = {}
    for k, v in state.items():
        if k.startswith("bert."):
            bert_state[k[5:]] = v  # strip "bert."

    print(f"Found {len(bert_state)} bert parameters")
    missing, unexpected = base.bert.load_state_dict(bert_state, strict=False)
    if missing:
        print(f"Warning: missing keys in bert load: {missing}", file=sys.stderr)
    if unexpected:
        print(f"Warning: unexpected keys in bert load: {unexpected}", file=sys.stderr)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    base.save_pretrained(args.output_dir)
    print(f"Saved converted model to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
