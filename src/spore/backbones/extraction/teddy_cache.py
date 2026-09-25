"""Extract frozen TEDDY-G cell embeddings directly from a Spore cache.

This deliberately remains separate from :mod:`teddy`: the two runners share
the TEDDY model API, but accept different scientific inputs and publish
different historical artifact contracts.  This cache runner consumes selected
gene IDs and cache shard row indices rather than an h5ad/loom file.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from spore.artifacts.cache import resolve_shard_metadata


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract TEDDY-G cell embeddings from Spore cache shards.")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Optional Spore TEDDY backbone checkpoint.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-cells", type=int, default=0, help="0 means all cells.")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def cache_shards(cache_config: dict, splits: list[str]) -> list[dict]:
    split_set = set(splits)
    return [shard for shard in cache_config["shards"] if shard["split"] in split_set]


def row_to_tokens(
    row: np.ndarray,
    gene_token_ids: np.ndarray,
    cls_id: int,
    pad_id: int,
    max_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    valid = (gene_token_ids >= 0) & (row > 0)
    valid_idx = np.flatnonzero(valid)
    keep = max_length - 1
    tokens = np.full(max_length, pad_id, dtype=np.int64)
    attention = np.zeros(max_length, dtype=np.int64)
    tokens[0] = cls_id
    attention[0] = 1
    if len(valid_idx) == 0:
        return tokens, attention
    if len(valid_idx) > keep:
        local = np.argpartition(row[valid_idx], -keep)[-keep:]
        valid_idx = valid_idx[local]
    valid_idx = valid_idx[np.argsort(-row[valid_idx])]
    selected_tokens = gene_token_ids[valid_idx].astype(np.int64, copy=False)
    tokens[1 : 1 + len(selected_tokens)] = selected_tokens
    attention[1 : 1 + len(selected_tokens)] = 1
    return tokens, attention


def build_batch(
    x: np.ndarray,
    gene_token_ids: np.ndarray,
    cls_id: int,
    pad_id: int,
    max_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    token_rows = []
    mask_rows = []
    for row in x:
        tokens, attention = row_to_tokens(row, gene_token_ids, cls_id, pad_id, max_length)
        token_rows.append(tokens)
        mask_rows.append(attention)
    return np.stack(token_rows), np.stack(mask_rows)


def main() -> int:
    from teddy.models.teddy_g.model import TeddyGConfig, TeddyGModel
    from teddy.tokenizer.gene_tokenizer import GeneTokenizer

    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_config = read_json(args.cache_dir / "cache_config.json")
    manifest = pd.read_csv(args.cache_dir / "manifest.csv")
    gene_ids = read_lines(args.cache_dir / "selected_gene_ids.txt")
    selected_shards = cache_shards(cache_config, args.splits)

    tokenizer = GeneTokenizer.from_pretrained(args.model_dir)
    gene_token_ids = np.asarray([tokenizer.vocab.get(gene_id, -1) for gene_id in gene_ids], dtype=np.int64)
    matched_genes = int((gene_token_ids >= 0).sum())

    device = torch.device(args.device)
    config = TeddyGConfig.from_pretrained(args.model_dir)
    if not hasattr(TeddyGModel, "all_tied_weights_keys"):
        TeddyGModel.all_tied_weights_keys = {}
    model = TeddyGModel(config)
    weights_path = args.model_dir / "model.safetensors"
    if weights_path.exists():
        from safetensors.torch import load_file

        state_dict = load_file(str(weights_path))
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            print(json.dumps({"event": "teddy_weight_load_non_strict", "missing_keys": len(missing), "unexpected_keys": len(unexpected)}, sort_keys=True), flush=True)
    else:
        model = TeddyGModel.from_pretrained(args.model_dir, config=config)
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        state_dict = checkpoint.get("model", checkpoint)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        print(json.dumps({"event": "teddy_checkpoint_loaded", "checkpoint": str(args.checkpoint), "missing_keys": len(missing), "unexpected_keys": len(unexpected)}, sort_keys=True), flush=True)
    model = model.to(device)
    model.eval()
    emb_dim = int(model.config.d_model)
    max_length = min(int(args.max_length), int(model.config.max_position_embeddings))

    total_cells = sum(int(shard["n_cells"]) for shard in selected_shards)
    if args.max_cells > 0:
        total_cells = min(total_cells, int(args.max_cells))
    embeddings_path = args.output_dir / "embeddings.npy"
    embeddings = np.lib.format.open_memmap(embeddings_path, mode="w+", dtype=np.float32, shape=(total_cells, emb_dim))

    metadata_parts = []
    write_offset = 0
    with torch.no_grad():
        for shard in selected_shards:
            if write_offset >= total_cells:
                break
            x = np.load(args.cache_dir / shard["x"], mmap_mode="r")
            rows = np.load(args.cache_dir / shard["manifest_rows"], mmap_mode="r")
            n_take = min(int(shard["n_cells"]), total_cells - write_offset)
            x = x[:n_take]
            rows = rows[:n_take]
            metadata_parts.append(resolve_shard_metadata(manifest, str(shard["split"]), shard, rows, n_take))
            for start in range(0, n_take, args.batch_size):
                batch = np.asarray(x[start : start + args.batch_size], dtype=np.float32)
                token_batch, mask_batch = build_batch(batch, gene_token_ids, tokenizer.cls_token_id, tokenizer.pad_token_id, max_length)
                output = model(gene_ids=torch.from_numpy(token_batch).to(device), attention_mask=torch.from_numpy(mask_batch).to(device))
                cell_emb = output["cell_emb"].detach().cpu().numpy().astype(np.float32, copy=False)
                batch_offset = write_offset + start
                embeddings[batch_offset : batch_offset + len(cell_emb)] = cell_emb
            write_offset += n_take
            print(json.dumps({"event": "teddy_shard_complete", "rows_done": int(write_offset), "rows_total": int(total_cells)}, sort_keys=True), flush=True)

    metadata = pd.concat(metadata_parts, ignore_index=True)
    metadata.to_csv(args.output_dir / "metadata.csv", index=False)
    metrics = {
        "model": "teddy_g",
        "n_cells": int(total_cells),
        "embedding_dim": emb_dim,
        "embedding_file": "embeddings.npy",
        "metadata_file": "metadata.csv",
        "matched_genes": matched_genes,
        "n_genes": len(gene_ids),
        "max_length": max_length,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    provenance = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": "teddy_g_full_after_mlp_head" if args.checkpoint else "teddy_g_frozen",
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "cache_dir": str(args.cache_dir),
        "model_dir": str(args.model_dir),
        "splits": args.splits,
        "max_cells": None if args.max_cells <= 0 else args.max_cells,
        "batch_size": args.batch_size,
        "max_length": max_length,
        "device": args.device,
        "input_transform": cache_config.get("transform"),
        "input_x_layer": cache_config.get("x_layer"),
    }
    (args.output_dir / "provenance.yaml").write_text(yaml.safe_dump(provenance, sort_keys=False), encoding="utf-8")
    print(json.dumps({"event": "teddy_embeddings_complete", **metrics}, sort_keys=True), flush=True)
    return 0
