"""Deterministic scGPT token-cache construction and frozen extraction.

This module owns the model-native cache contract used to pair a frozen scGPT
artifact with a post-training run.  It deliberately does *not* implement the
scFM-Bench HVG protocol in :mod:`spore.backbones.extraction.scgpt`: a fixed
raw-count token cache has different sampling, preprocessing, and output
semantics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


class CachedDataset(Dataset):
    """Fixed token/value rows written by :func:`build_token_cache`.

    ``int16`` cached values are widened only at the model boundary, matching
    the original extraction adapter.
    """

    def __init__(self, genes: np.ndarray, values: np.ndarray) -> None:
        self.genes = genes
        self.values = values

    def __len__(self) -> int:
        return len(self.genes)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self.genes[index].astype(np.int64, copy=False)),
            torch.from_numpy(self.values[index].astype(np.float32, copy=False)),
        )


def load_config(path: Path) -> dict[str, Any]:
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping")
    return data


def _cache_paths(output_dir: Path) -> dict[str, Path]:
    return {
        "genes": output_dir / "genes.npy",
        "values": output_dir / "values.npy",
        "lengths": output_dir / "lengths.npy",
        "metadata": output_dir / "metadata.csv",
        "manifest": output_dir / "provenance.json",
    }


def build_token_cache(
    cfg: dict[str, Any],
    *,
    load_vocab_fn: Callable[[Path], Any] | None = None,
    read_h5ad_fn: Callable[[str], Any] | None = None,
    binning_fn: Callable[[np.ndarray, int], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Build the existing fixed-length, raw-count-derived token cache.

    Optional callables make the native-package boundary contract-testable;
    normal callers use the original scGPT/Scanpy functions unchanged.
    """

    if load_vocab_fn is None:
        from spore.backbones.extraction.scgpt import load_vocab

        load_vocab_fn = load_vocab
    if read_h5ad_fn is None:
        import scanpy as sc

        read_h5ad_fn = sc.read_h5ad
    if binning_fn is None:
        from scgpt.preprocess import binning

        binning_fn = binning

    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = _cache_paths(output_dir)
    if any(path.exists() for path in paths.values()):
        raise FileExistsError(f"Refusing to overwrite existing cache: {output_dir}")

    vocab = load_vocab_fn(Path(cfg["model_dir"]))
    adata = read_h5ad_fn(str(cfg["input_h5ad"]))
    gene_col = cfg.get("gene_col", "feature_name")
    gene_names = adata.var[gene_col].astype(str).to_numpy()
    in_vocab = np.asarray([gene in vocab for gene in gene_names], dtype=bool)
    if float(in_vocab.mean()) < float(cfg.get("min_match_frac", 0.5)):
        raise ValueError(f"Only {in_vocab.mean():.3f} of genes match scGPT vocabulary")
    adata = adata[:, in_vocab].copy()
    gene_ids = np.asarray(vocab(adata.var[gene_col].astype(str).tolist()), dtype=np.int32)

    max_length = int(cfg.get("max_length", 1200))
    n_bins = int(cfg.get("n_bins", 51))
    seed = int(cfg.get("seed", 37))
    cls_id = int(vocab["<cls>"])
    pad_id = int(vocab["<pad>"])
    pad_value = int(cfg.get("pad_value", -2))
    n_cells = adata.n_obs
    genes = np.full((n_cells, max_length), pad_id, dtype=np.int32)
    values = np.full((n_cells, max_length), pad_value, dtype=np.int16)
    lengths = np.zeros(n_cells, dtype=np.int32)

    for cell_index in range(n_cells):
        row = adata.X[cell_index]
        if hasattr(row, "toarray"):
            row = row.toarray().ravel()
        else:
            row = np.asarray(row).ravel()
        nonzero = np.flatnonzero(row)
        if len(nonzero) > max_length - 1:
            rng = np.random.default_rng(seed + cell_index)
            selected = rng.choice(len(nonzero), size=max_length - 1, replace=False)
            nonzero = nonzero[selected]
        token_genes = np.concatenate(([cls_id], gene_ids[nonzero]))
        token_values = np.concatenate(
            ([pad_value], binning_fn(row[nonzero].astype(np.float32, copy=False), n_bins))
        )
        length = len(token_genes)
        genes[cell_index, :length] = token_genes
        values[cell_index, :length] = token_values.astype(np.int16, copy=False)
        lengths[cell_index] = length
        if cell_index and cell_index % int(cfg.get("progress_interval", 10000)) == 0:
            print(f"cached {cell_index}/{n_cells} cells", flush=True)

    np.save(paths["genes"], genes)
    np.save(paths["values"], values)
    np.save(paths["lengths"], lengths)
    metadata = adata.obs.copy()
    if "soma_joinid" not in metadata:
        metadata.insert(0, "soma_joinid", metadata.index.astype(str))
    metadata.to_csv(paths["metadata"], index=False)
    manifest = {
        "input_h5ad": str(cfg["input_h5ad"]),
        "model_dir": str(cfg["model_dir"]),
        "gene_col": gene_col,
        "n_cells": n_cells,
        "n_genes_after_vocab_filter": int(adata.n_vars),
        "gene_match_fraction": float(in_vocab.mean()),
        "max_length": max_length,
        "n_bins": n_bins,
        "seed_rule": "numpy.default_rng(seed + cell_row_index)",
        "sampling": "one deterministic without-replacement sample per cell",
        "genes": str(paths["genes"]),
        "values": str(paths["values"]),
        "lengths": str(paths["lengths"]),
        "metadata": str(paths["metadata"]),
    }
    paths["manifest"].write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def extract_cached_embeddings(
    cfg: dict[str, Any],
    *,
    load_vocab_fn: Callable[[Path], Any] | None = None,
    load_model_fn: Callable[[SimpleNamespace, Any, torch.device], Any] | None = None,
) -> dict[str, Any]:
    """Emit the unchanged paired-frozen artifact from a fixed token cache."""

    if load_vocab_fn is None or load_model_fn is None:
        from spore.backbones.extraction.scgpt import load_model, load_vocab

        load_vocab_fn = load_vocab if load_vocab_fn is None else load_vocab_fn
        load_model_fn = load_model if load_model_fn is None else load_model_fn

    cache_dir = Path(cfg["cache_dir"])
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    embedding_path = output_dir / "embeddings.npy"
    metadata_path = output_dir / "metadata.csv"
    provenance_path = output_dir / "provenance.yaml"
    if any(path.exists() for path in (embedding_path, metadata_path, provenance_path)):
        raise FileExistsError(f"Refusing to overwrite existing output: {output_dir}")

    vocab = load_vocab_fn(Path(cfg["model_dir"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model_fn(
        SimpleNamespace(
            model_dir=Path(cfg["model_dir"]),
            n_bins=int(cfg.get("n_bins", 51)),
            use_fast_transformer=bool(cfg.get("use_fast_transformer", False)),
        ),
        vocab,
        device,
    )
    genes = np.load(cache_dir / "genes.npy", mmap_mode="r")
    values = np.load(cache_dir / "values.npy", mmap_mode="r")
    metadata = pd.read_csv(cache_dir / "metadata.csv")
    if len(metadata) != len(genes) or len(values) != len(genes):
        raise ValueError("Token cache arrays and metadata have inconsistent row counts")

    loader = DataLoader(
        CachedDataset(genes, values),
        batch_size=int(cfg.get("batch_size", 64)),
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    embeddings = np.empty((len(genes), int(cfg.get("embedding_dim", 512))), dtype=np.float32)
    cursor = 0
    pad_id = int(vocab["<pad>"])
    with torch.no_grad():
        for input_genes, input_values in loader:
            input_genes = input_genes.to(device, non_blocking=True)
            input_values = input_values.to(device, non_blocking=True)
            encoded = model._encode(
                input_genes,
                input_values,
                src_key_padding_mask=input_genes.eq(pad_id),
                batch_labels=None,
            )[:, 0, :]
            encoded = torch.nn.functional.normalize(encoded, p=2, dim=1)
            end = cursor + len(encoded)
            embeddings[cursor:end] = encoded.cpu().numpy().astype(np.float32, copy=False)
            cursor = end
    np.save(embedding_path, embeddings)
    metadata.to_csv(metadata_path, index=False)
    provenance_path.write_text(
        "\n".join(
            [
                "method: scgpt_frozen_deterministic_cache",
                f"cache_dir: {cache_dir}",
                f"model_dir: {cfg['model_dir']}",
                f"n_cells: {len(genes)}",
                f"embedding_dim: {embeddings.shape[1]}",
                "input_contract: fixed raw-count-derived token cache with official binning",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return {"event": "scgpt_cached_embedding_complete", "output_dir": str(output_dir), "shape": list(embeddings.shape)}


def _config_arg(description: str) -> Path:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("config", type=Path)
    return parser.parse_args().config


def build_token_cache_main() -> int:
    cfg = load_config(_config_arg("Build a deterministic, reusable native-input cache for scGPT cell tasks."))
    manifest = build_token_cache(cfg)
    print(json.dumps({"event": "scgpt_token_cache_complete", "output_dir": cfg["output_dir"], "n_cells": manifest["n_cells"], "max_length": manifest["max_length"]}), flush=True)
    return 0


def extract_cached_embeddings_main() -> int:
    cfg = load_config(_config_arg("Extract scGPT frozen embeddings from a deterministic token cache."))
    print(json.dumps(extract_cached_embeddings(cfg)), flush=True)
    return 0
