#!/usr/bin/env python3
"""Extract Geneformer cell embeddings from one h5ad benchmark file.

This intentionally avoids importing scFM-Bench's top-level extraction module:
that path currently pulls in unrelated scGPT/scIB/tensorboard dependencies at
import time. The implementation follows the same Geneformer preprocessing
contract: map gene symbols to Ensembl IDs, write a temporary loom, tokenize with
Geneformer's tokenizer, and average non-padding hidden states.
"""

from __future__ import annotations

import argparse
import inspect
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scanpy as sc
import torch
import torch.nn.functional as F
from datasets import load_from_disk
from geneformer.tokenizer import TranscriptomeTokenizer
from scipy import sparse
from tqdm.auto import trange
from transformers import BertForMaskedLM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adata", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--dict-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-name", default="pancreas_scib")
    parser.add_argument("--layer-key", default="counts")
    parser.add_argument("--gene-col", default="")
    parser.add_argument("--label-col", default="celltype")
    parser.add_argument("--batch-col", default="batch")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--layer", type=int, default=-2)
    parser.add_argument("--nproc", type=int, default=4)
    parser.add_argument("--min-genes", type=int, default=10)
    parser.add_argument("--min-cells", type=int, default=10)
    parser.add_argument("--min-match-frac", type=float, default=0.5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-cells", type=int, default=0)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--model-version", default="V2", choices=["V1", "V2"], help="Geneformer model version (V1 for 10M/30M models, V2 for 104M)")
    parser.add_argument("--model-name", default="Geneformer-12L")
    parser.add_argument("--special-token", type=lambda x: x.lower() == "true", default=False, help="Tokenizer special_token flag")
    parser.add_argument("--model-input-size", type=int, default=2048, help="Max input size for tokenization")
    parser.add_argument("--gene-mapping-file", type=str, default="", help="Path to gene mapping pkl (default: None to use identity mapping)")
    return parser.parse_args()


def load_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle)


def first_existing(directory: Path, names: list[str]) -> Path:
    for name in names:
        candidate = directory / name
        if candidate.exists():
            return candidate
    expected = ", ".join(names)
    raise FileNotFoundError(f"None of the expected files exist in {directory}: {expected}")


def prepare_loom(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    preprocessed_dir = args.output_dir / "preprocessed"
    preprocessed_dir.mkdir(parents=True, exist_ok=True)
    loom_path = preprocessed_dir / f"{args.dataset_name}.loom"
    var_csv = preprocessed_dir / f"{args.dataset_name}_var.csv"
    config_path = preprocessed_dir / f"{args.dataset_name}_preprocess_config.json"
    if loom_path.exists() and config_path.exists():
        return loom_path, json.loads(config_path.read_text(encoding="utf-8"))

    gene_name_id = load_pickle(
        first_existing(
            args.dict_dir,
            ["gene_name_id_dict.pkl", "gene_name_id_dict_gc104M.pkl", "gene_name_id_dict_gc30M.pkl"],
        )
    )
    adata = sc.read_h5ad(args.adata)
    if args.max_cells and args.max_cells < adata.n_obs:
        rng = np.random.default_rng(args.seed)
        take = np.sort(rng.choice(adata.n_obs, size=args.max_cells, replace=False))
        adata = adata[take, :].copy()
    if args.layer_key == "X":
        pass
    elif args.layer_key in adata.layers:
        adata.X = adata.layers[args.layer_key].copy()
    else:
        raise KeyError(f"Layer {args.layer_key!r} not found; available: {list(adata.layers.keys())}")

    sc.pp.calculate_qc_metrics(adata, percent_top=None, log1p=False, inplace=True)
    adata.obs["n_counts"] = adata.obs["total_counts"].astype(np.float32)
    sc.pp.filter_cells(adata, min_genes=args.min_genes)
    sc.pp.filter_genes(adata, min_cells=args.min_cells)

    if args.gene_col:
        gene_symbols = adata.var[args.gene_col].astype(str)
    else:
        gene_symbols = pd.Series(adata.var_names.astype(str), index=adata.var_names)
    adata.var["gene_symbol"] = gene_symbols.to_numpy()
    adata.var["ensembl_id"] = gene_symbols.map(gene_name_id).to_numpy()
    adata.var["has_ensembl_match"] = adata.var["ensembl_id"].notna()
    n_all_genes = int(adata.n_vars)
    n_matched = int(adata.var["has_ensembl_match"].sum())
    match_frac = n_matched / n_all_genes if n_all_genes else 0.0
    if match_frac < args.min_match_frac:
        raise ValueError(
            f"Only {match_frac:.3f} of genes matched Geneformer dictionary "
            f"({n_matched}/{n_all_genes}); threshold is {args.min_match_frac}."
        )

    adata.var.to_csv(var_csv)
    adata = adata[:, adata.var["has_ensembl_match"].to_numpy()].copy()
    adata.obs["adata_order"] = adata.obs_names.astype(str)
    if args.label_col in adata.obs:
        adata.obs["cell_type"] = adata.obs[args.label_col].astype(str)
    else:
        adata.obs["cell_type"] = "unknown"
    if args.batch_col in adata.obs:
        adata.obs["batch"] = adata.obs[args.batch_col].astype(str)
    else:
        adata.obs["batch"] = "batch0"

    if sparse.issparse(adata.X):
        adata.X = adata.X.astype(np.float32)
    else:
        adata.X = np.asarray(adata.X, dtype=np.float32)
    adata.write_loom(loom_path, write_obsm_varm=False)

    config = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_adata": str(args.adata),
        "loom_path": str(loom_path),
        "n_cells": int(adata.n_obs),
        "n_genes_before_filter": n_all_genes,
        "n_genes_matched": n_matched,
        "n_genes_after_filter": int(adata.n_vars),
        "gene_match_frac": match_frac,
        "layer_key": args.layer_key,
        "label_col": args.label_col,
        "batch_col": args.batch_col,
    }
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
    return loom_path, config


def tokenize(args: argparse.Namespace, loom_path: Path) -> Path:
    tokenized_dir = args.output_dir / "tokenized"
    tokenized_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = tokenized_dir / f"{args.dataset_name}.dataset"
    if dataset_path.exists():
        return dataset_path

    # The installed Geneformer package's V1 branch overwrites explicit
    # dictionary paths with Git-LFS files bundled in the package.  Those files
    # may be pointer stubs, so keep the V1 tokenization settings while using
    # the reviewed complete dictionaries supplied by the run configuration.
    tokenizer_model_version = "V2" if args.model_version == "V1" else args.model_version
    tokenizer_kwargs = dict(
        nproc=args.nproc,
        gene_median_file=first_existing(
            args.dict_dir,
            ["gene_median_dictionary.pkl", "gene_median_dictionary_gc104M.pkl", "gene_median_dictionary_gc30M.pkl"],
        ),
        token_dictionary_file=first_existing(
            args.dict_dir,
            ["token_dictionary.pkl", "token_dictionary_gc104M.pkl", "token_dictionary_gc30M.pkl"],
        ),
        model_version=tokenizer_model_version,
        special_token=args.special_token,
        model_input_size=args.model_input_size,
    )
    if args.gene_mapping_file:
        tokenizer_kwargs["gene_mapping_file"] = args.gene_mapping_file
    else:
        tokenizer_kwargs["gene_mapping_file"] = None
    # Geneformer releases expose different tokenizer constructor signatures.
    # Keep reviewed dictionary paths, while passing optional controls only when
    # the installed implementation supports them.
    supported_kwargs = set(inspect.signature(TranscriptomeTokenizer).parameters)
    tokenizer = TranscriptomeTokenizer(
        {"cell_type": "cell_type", "adata_order": "adata_order", "batch": "batch"},
        **{key: value for key, value in tokenizer_kwargs.items() if key in supported_kwargs},
    )
    tokenizer.tokenize_data(loom_path.parent, tokenized_dir, args.dataset_name)
    return dataset_path


def pad_batch(input_ids: list[Any], pad_token_id: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    tensors = [torch.as_tensor(ids, dtype=torch.long) for ids in input_ids]
    max_len = max(int(t.numel()) for t in tensors)
    batch = torch.full((len(tensors), max_len), pad_token_id, dtype=torch.long)
    lengths = torch.empty(len(tensors), dtype=torch.long)
    for idx, tensor in enumerate(tensors):
        length = int(tensor.numel())
        batch[idx, :length] = tensor
        lengths[idx] = length
    batch = batch.to(device)
    lengths = lengths.to(device)
    mask = torch.arange(max_len, device=device).unsqueeze(0) < lengths.unsqueeze(1)
    return batch, mask


def extract(args: argparse.Namespace, dataset_path: Path) -> dict[str, Any]:
    output_model_dir = args.output_dir / "model_outputs"
    output_model_dir.mkdir(parents=True, exist_ok=True)
    embeddings_path = output_model_dir / "cell_emb.npy"
    obs_path = output_model_dir / "adata_obs.csv"
    if embeddings_path.exists() and obs_path.exists():
        embeddings = np.load(embeddings_path, mmap_mode="r")
        return {"embedding_path": str(embeddings_path), "n_cells": int(embeddings.shape[0]), "embedding_dim": int(embeddings.shape[1])}

    token_dict = load_pickle(
        first_existing(args.dict_dir, ["token_dictionary.pkl", "token_dictionary_gc104M.pkl", "token_dictionary_gc30M.pkl"])
    )
    pad_token_id = int(token_dict["<pad>"])
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    model = BertForMaskedLM.from_pretrained(args.model_dir, output_hidden_states=True)
    model.to(device)
    model.eval()

    dataset = load_from_disk(str(dataset_path))
    rows = []
    chunks = []
    with torch.no_grad():
        for start in trange(0, len(dataset), args.batch_size, desc="Geneformer extraction"):
            stop = min(start + args.batch_size, len(dataset))
            batch_dataset = dataset.select(range(start, stop))
            input_ids, attention_mask = pad_batch(batch_dataset["input_ids"], pad_token_id, device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            hidden = outputs.hidden_states[args.layer]
            lengths = attention_mask.sum(dim=1).clamp_min(1)
            pooled = (hidden * attention_mask.unsqueeze(-1)).sum(dim=1) / lengths.unsqueeze(-1)
            chunks.append(pooled.detach().cpu().numpy().astype(np.float32))
            for i in range(stop - start):
                rows.append(
                    {
                        "adata_order": str(batch_dataset["adata_order"][i]),
                        "cell_type": str(batch_dataset["cell_type"][i]),
                        "batch": str(batch_dataset["batch"][i]),
                    }
                )
            del outputs, hidden, input_ids, attention_mask, pooled
            if device.type == "cuda":
                torch.cuda.empty_cache()

    embeddings = np.concatenate(chunks, axis=0)
    np.save(embeddings_path, embeddings)
    pd.DataFrame(rows).to_csv(obs_path, index=False)
    return {"embedding_path": str(embeddings_path), "n_cells": int(embeddings.shape[0]), "embedding_dim": int(embeddings.shape[1])}


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    loom_path, preprocess_config = prepare_loom(args)
    dataset_path = tokenize(args, loom_path)
    extract_config = extract(args, dataset_path)
    serializable_args = {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
    }
    run_config = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_name": args.dataset_name,
        "model_name": args.model_name,
        "source_adata": str(args.adata),
        "model_dir": str(args.model_dir),
        "dict_dir": str(args.dict_dir),
        "output_dir": str(args.output_dir),
        "tokenized_dataset": str(dataset_path),
        "preprocess": preprocess_config,
        "extraction": extract_config,
        "args": serializable_args,
    }
    (args.output_dir / "embedding_config.json").write_text(
        json.dumps(run_config, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (args.output_dir / "run.yaml").write_text(
        "\n".join(
            [
                "run:",
                f'  id: "{args.model_name.lower().replace("-", "_")}_{args.dataset_name}_embedding"',
                '  result_type: "scfm_bench_embedding_extraction"',
                f'  dataset: "{args.dataset_name}"',
                f'  model: "{args.model_name}"',
                f'  source_adata: "{args.adata}"',
                f'  embedding_file: "{extract_config["embedding_path"]}"',
                f'  metadata_csv: "{args.output_dir / "model_outputs" / "adata_obs.csv"}"',
                '  tracked_table: "pending"',
                '  notes: "Spore-owned narrow Geneformer runner using scFM-Bench weights/dicts."',
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(json.dumps(run_config, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
