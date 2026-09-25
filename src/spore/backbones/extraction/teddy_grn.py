"""TEDDY-G attention extraction for perturbation/GRN evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adata", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--dict-dir", type=Path, required=True)
    parser.add_argument("--target-tsv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tf-name", default="BHLHE40")
    parser.add_argument("--condition-col", default="condition")
    parser.add_argument("--gene-col", default="gene_name")
    parser.add_argument("--control-condition", default="ctrl")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def _last_layer_with_attention(layer, hidden, padding_mask):
    """Run a TransformerEncoderLayer and retain per-head self-attention."""
    if layer.norm_first:
        query = layer.norm1(hidden)
        attended, weights = layer.self_attn(
            query,
            query,
            query,
            key_padding_mask=padding_mask,
            need_weights=True,
            average_attn_weights=False,
        )
        hidden = hidden + layer.dropout1(attended)
        hidden = hidden + layer._ff_block(layer.norm2(hidden))
    else:
        attended, weights = layer.self_attn(
            hidden,
            hidden,
            hidden,
            key_padding_mask=padding_mask,
            need_weights=True,
            average_attn_weights=False,
        )
        hidden = layer.norm1(hidden + layer.dropout1(attended))
        hidden = layer.norm2(hidden + layer._ff_block(hidden))
    return hidden, weights


def run(args: argparse.Namespace) -> dict[str, object]:
    import scanpy as sc
    import torch
    from safetensors.torch import load_file
    from teddy.models.teddy_g.model import TeddyGConfig, TeddyGModel
    from teddy.tokenizer.gene_tokenizer import GeneTokenizer

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.dict_dir / "gene_name_id_dict.pkl").open("rb") as handle:
        symbol_to_ensembl = pickle.load(handle)

    adata = sc.read_h5ad(args.adata)
    perturbed_condition = f"{args.tf_name}+ctrl"
    keep_cells = adata.obs[args.condition_col].isin(
        [args.control_condition, perturbed_condition]
    ).to_numpy()
    adata = adata[keep_cells].copy()
    symbols = adata.var[args.gene_col].astype(str).to_numpy()
    ensembl = np.asarray([symbol_to_ensembl.get(symbol, "") for symbol in symbols])

    tokenizer = GeneTokenizer.from_pretrained(str(args.model_dir))
    vocab_ids = np.asarray([tokenizer.vocab.get(gene, -1) for gene in ensembl])
    valid = vocab_ids >= 0
    adata = adata[:, valid].copy()
    symbols, ensembl, vocab_ids = symbols[valid], ensembl[valid], vocab_ids[valid]

    config = TeddyGConfig.from_pretrained(str(args.model_dir))
    if not hasattr(TeddyGModel, "all_tied_weights_keys"):
        TeddyGModel.all_tied_weights_keys = {}
    model = TeddyGModel(config)
    model.load_state_dict(load_file(str(args.model_dir / "model.safetensors")), strict=False)
    device = torch.device(args.device)
    model = model.to(device).eval()

    max_length = min(args.max_length, config.max_position_embeddings)
    keep_genes = max_length - 1
    score_sums: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    score_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    expression = adata.X
    conditions = adata.obs[args.condition_col].astype(str).to_numpy()

    with torch.no_grad():
        for start in range(0, adata.n_obs, args.batch_size):
            end = min(start + args.batch_size, adata.n_obs)
            rows = expression[start:end]
            if hasattr(rows, "toarray"):
                rows = rows.toarray()
            rows = np.asarray(rows)
            token_ids = np.full((end - start, max_length), tokenizer.pad_token_id, dtype=np.int64)
            token_genes: list[list[str]] = []
            token_ids[:, 0] = tokenizer.cls_token_id
            for row_index, row in enumerate(rows):
                expressed = np.flatnonzero(row > 0)
                ranked = expressed[np.argsort(-row[expressed])[:keep_genes]]
                selected_ids = vocab_ids[ranked]
                token_ids[row_index, 1 : len(selected_ids) + 1] = selected_ids
                token_genes.append(ensembl[ranked].tolist())

            ids = torch.from_numpy(token_ids).to(device)
            padding_mask = ids.eq(tokenizer.pad_token_id)
            positions = torch.arange(max_length, device=device)
            hidden = model.embeddings(ids) + model.position_embeddings(positions)
            for layer in model.encoder.layers[:-1]:
                hidden = layer(hidden, src_key_padding_mask=padding_mask)
            _, attention = _last_layer_with_attention(
                model.encoder.layers[-1], hidden, padding_mask
            )
            cls_attention = attention.mean(dim=1)[:, 0, :].cpu().numpy()
            for local_index, genes in enumerate(token_genes):
                condition = conditions[start + local_index]
                for position, gene in enumerate(genes, start=1):
                    score_sums[condition][gene] += float(cls_attention[local_index, position])
                    score_counts[condition][gene] += 1
            print(f"[TEDDY GRN] {end}/{adata.n_obs}", flush=True)

    target_symbols = set()
    with args.target_tsv.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            target_symbols.add(row["Target_genes"])
    ensembl_to_symbol = {value: key for key, value in symbol_to_ensembl.items()}
    genes = set(score_sums[args.control_condition]) | set(score_sums[perturbed_condition])
    ranked_rows = []
    for gene in genes:
        control = score_sums[args.control_condition].get(gene, 0.0) / max(
            score_counts[args.control_condition].get(gene, 0), 1
        )
        perturbed = score_sums[perturbed_condition].get(gene, 0.0) / max(
            score_counts[perturbed_condition].get(gene, 0), 1
        )
        symbol = ensembl_to_symbol.get(gene, "")
        ranked_rows.append((gene, symbol, perturbed - control, symbol in target_symbols))
    ranked_rows.sort(key=lambda row: row[2], reverse=True)

    output_csv = args.output_dir / "attention_diff.csv"
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ensembl_id", "gene_symbol", "attention_diff", "chip_atlas_target"])
        writer.writerows(ranked_rows)
    overlaps = {
        f"top{topk}": sum(bool(row[3]) for row in ranked_rows[:topk])
        for topk in (20, 50, 100)
    }
    metrics = {
        "model": "TEDDY-G-70M",
        "dataset": "Adamson",
        "tf": args.tf_name,
        "n_cells": int(adata.n_obs),
        "n_genes_ranked": len(ranked_rows),
        "conditions": [args.control_condition, perturbed_condition],
        **overlaps,
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    return metrics


def main() -> int:
    print(json.dumps(run(parse_args()), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
