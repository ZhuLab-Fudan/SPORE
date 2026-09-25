"""Extract scGPT cell embeddings from one h5ad benchmark file.

The upstream scFM-Bench entrypoint imports several model families at startup,
which makes a single-model extraction fragile. This runner keeps the same
scGPT preprocessing shape used there: raw counts -> normalize/log1p/HVG/binning
-> tokenization -> pretrained scGPT cell embeddings.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scanpy as sc
import torch
from scipy import sparse
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from scgpt.model import TransformerModel
from scgpt.preprocess import Preprocessor
from scgpt.tokenizer import tokenize_and_pad_batch
from scgpt.tokenizer.gene_tokenizer import GeneVocab

try:
    torch.multiprocessing.set_sharing_strategy("file_system")
except RuntimeError:
    pass


class SeqDataset(Dataset):
    def __init__(self, data: dict[str, torch.Tensor]) -> None:
        self.data = data

    def __len__(self) -> int:
        return int(self.data["genes"].shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "gene_ids": self.data["genes"][idx],
            "values": self.data["values"][idx],
            "idx": torch.tensor(idx, dtype=torch.long),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adata", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-name", default="pancreas_scib")
    parser.add_argument("--layer-key", default="counts")
    parser.add_argument("--gene-col", default="")
    parser.add_argument("--label-col", default="celltype")
    parser.add_argument("--batch-col", default="batch")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-hvg", type=int, default=1200)
    parser.add_argument("--hvg-flavor", default="seurat_v3")
    parser.add_argument("--n-bins", type=int, default=51)
    parser.add_argument("--max-seq-len", type=int, default=1200)
    parser.add_argument("--normalize-total", type=float, default=10000.0)
    parser.add_argument("--filter-gene-by-counts", type=int, default=3)
    parser.add_argument("--filter-cell-by-counts", type=int, default=0)
    parser.add_argument("--min-match-frac", type=float, default=0.5)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-cells", type=int, default=0)
    parser.add_argument("--seed", type=int, default=13)
    return parser.parse_args()


def as_jsonable(args: argparse.Namespace) -> dict[str, Any]:
    return {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}


def make_anndata_h5ad_string_safe(adata: sc.AnnData) -> None:
    """Avoid Arrow-backed pandas strings that current AnnData cannot serialize."""
    adata.obs_names = pd.Index(adata.obs_names.astype(str), dtype=object)
    adata.var_names = pd.Index(adata.var_names.astype(str), dtype=object)
    for frame in (adata.obs, adata.var):
        for column in frame.columns:
            if pd.api.types.is_string_dtype(frame[column].dtype):
                frame[column] = frame[column].astype(str).astype(object)


def load_vocab(model_dir: Path) -> GeneVocab:
    with (model_dir / "vocab.json").open("r", encoding="utf-8") as handle:
        token_to_idx = json.load(handle)
    tokens = [token for token, _ in sorted(token_to_idx.items(), key=lambda item: item[1])]
    vocab = GeneVocab(tokens, default_token=None)
    for token in ["<pad>", "<cls>", "<eoc>"]:
        if token not in vocab:
            vocab.append_token(token)
    vocab.set_default_index(vocab["<pad>"])
    return vocab


def load_model(args: argparse.Namespace, vocab: GeneVocab, device: torch.device) -> TransformerModel:
    with (args.model_dir / "args.json").open("r", encoding="utf-8") as handle:
        pretrained_args = json.load(handle)

    use_fast_transformer = bool(
        getattr(args, "use_fast_transformer", pretrained_args.get("fast_transformer", pretrained_args.get("use_fast_transformer", True)))
    )
    model = TransformerModel(
        ntoken=len(vocab),
        d_model=int(pretrained_args.get("embsize", 512)),
        nhead=int(pretrained_args.get("nheads", 8)),
        d_hid=int(pretrained_args.get("d_hid", 512)),
        nlayers=int(pretrained_args.get("nlayers", 12)),
        nlayers_cls=int(pretrained_args.get("n_layers_cls", pretrained_args.get("nlayers_cls", 3))),
        n_cls=1,
        vocab=vocab,
        dropout=float(pretrained_args.get("dropout", 0.2)),
        pad_token="<pad>",
        pad_value=-2,
        do_mvc=bool(pretrained_args.get("MVC", pretrained_args.get("do_mvc", True))),
        do_dab=False,
        use_batch_labels=False,
        num_batch_labels=None,
        domain_spec_batchnorm=False,
        input_emb_style=str(pretrained_args.get("input_emb_style", "continuous")),
        n_input_bins=args.n_bins,
        cell_emb_style="cls",
        mvc_decoder_style="inner product",
        ecs_threshold=0.3,
        explicit_zero_prob=False,
        use_fast_transformer=use_fast_transformer,
        fast_transformer_backend=str(pretrained_args.get("fast_transformer_backend", "flash")),
        pre_norm=bool(pretrained_args.get("pre_norm", False)),
    )
    state = torch.load(args.model_dir / "best_model.pt", map_location="cpu")
    model_state = model.state_dict()
    compatible = {k: v for k, v in state.items() if k in model_state and tuple(v.shape) == tuple(model_state[k].shape)}
    missing = sorted(set(model_state) - set(compatible))
    model_state.update(compatible)
    model.load_state_dict(model_state)
    model.to(device)
    model.eval()
    return model


def preprocess(args: argparse.Namespace, vocab: GeneVocab) -> tuple[sc.AnnData, dict[str, Any]]:
    preprocessed_dir = args.output_dir / "preprocessed"
    preprocessed_dir.mkdir(parents=True, exist_ok=True)
    preprocessed_path = preprocessed_dir / f"{args.dataset_name}.h5ad"
    config_path = preprocessed_dir / f"{args.dataset_name}_preprocess_config.json"
    if preprocessed_path.exists() and config_path.exists():
        return sc.read_h5ad(preprocessed_path), json.loads(config_path.read_text(encoding="utf-8"))

    print(f"[scGPT] reading {args.adata}", flush=True)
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

    gene_names = adata.var[args.gene_col].astype(str) if args.gene_col else pd.Series(adata.var_names.astype(str), index=adata.var_names)
    adata.var["gene_name"] = gene_names.to_numpy()
    in_vocab = np.array([gene in vocab for gene in adata.var["gene_name"]], dtype=bool)
    match_frac = float(in_vocab.mean()) if len(in_vocab) else 0.0
    if match_frac < args.min_match_frac:
        raise ValueError(f"Only {match_frac:.3f} of genes matched scGPT vocab; threshold is {args.min_match_frac}.")
    adata = adata[:, in_vocab].copy()
    adata.obs["adata_order"] = adata.obs_names.astype(str)
    print(
        f"[scGPT] matched {int(in_vocab.sum())}/{len(in_vocab)} genes; "
        f"cells={adata.n_obs}; hvg={args.n_hvg}",
        flush=True,
    )

    if sparse.issparse(adata.X):
        adata.X = adata.X.astype(np.float32)
    else:
        adata.X = np.asarray(adata.X, dtype=np.float32)

    preprocessor = Preprocessor(
        use_key="X",
        filter_gene_by_counts=args.filter_gene_by_counts,
        filter_cell_by_counts=args.filter_cell_by_counts if args.filter_cell_by_counts > 0 else False,
        normalize_total=args.normalize_total,
        result_normed_key="X_normed",
        log1p=True,
        result_log1p_key="X_log1p",
        subset_hvg=args.n_hvg if args.n_hvg > 0 else False,
        hvg_flavor=args.hvg_flavor,
        binning=args.n_bins,
        result_binned_key="X_binned",
    )
    print("[scGPT] preprocessing counts", flush=True)
    preprocessor(adata, batch_key=args.batch_col if args.batch_col in adata.obs else None)
    print(f"[scGPT] preprocessed shape={adata.shape}", flush=True)
    make_anndata_h5ad_string_safe(adata)
    adata.write_h5ad(preprocessed_path)

    config = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_adata": str(args.adata),
        "preprocessed_h5ad": str(preprocessed_path),
        "n_cells": int(adata.n_obs),
        "n_genes_after_vocab_filter_and_hvg": int(adata.n_vars),
        "gene_match_frac_before_hvg": match_frac,
        "layer_key": args.layer_key,
        "n_hvg": args.n_hvg,
        "n_bins": args.n_bins,
        "label_col": args.label_col,
        "batch_col": args.batch_col,
    }
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
    return adata, config


def tokenize(adata: sc.AnnData, args: argparse.Namespace, vocab: GeneVocab) -> dict[str, torch.Tensor]:
    print("[scGPT] tokenizing", flush=True)
    input_data = adata.layers["X_binned"]
    if sparse.issparse(input_data):
        input_data = input_data.toarray()
    genes = adata.var["gene_name"].astype(str).to_numpy()
    gene_ids = np.array(vocab(list(genes)), dtype=int)
    tokenized = tokenize_and_pad_batch(
        input_data,
        gene_ids,
        max_len=args.max_seq_len,
        vocab=vocab,
        pad_token="<pad>",
        pad_value=-2,
        append_cls=True,
        include_zero_gene=False,
    )
    tokenized["values"] = tokenized["values"].float()
    return tokenized


def extract_embeddings(
    args: argparse.Namespace,
    adata: sc.AnnData,
    model: TransformerModel,
    vocab: GeneVocab,
    tokenized: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, Any]:
    output_model_dir = args.output_dir / "model_outputs"
    output_model_dir.mkdir(parents=True, exist_ok=True)
    embeddings_path = output_model_dir / "cell_emb.npy"
    obs_path = output_model_dir / "adata_obs.csv"
    if embeddings_path.exists() and obs_path.exists():
        embeddings = np.load(embeddings_path, mmap_mode="r")
        return {"embedding_path": str(embeddings_path), "n_cells": int(embeddings.shape[0]), "embedding_dim": int(embeddings.shape[1])}

    print("[scGPT] extracting embeddings", flush=True)
    dataset = SeqDataset(tokenized)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=args.num_workers)
    pad_token_id = vocab["<pad>"]
    chunks: list[np.ndarray] = []
    batch_indices: list[np.ndarray] = []
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=device.type == "cuda"):
        for batch in tqdm(loader, desc="scGPT extraction"):
            input_gene_ids = batch["gene_ids"].to(device)
            input_values = batch["values"].to(device)
            src_key_padding_mask = input_gene_ids.eq(pad_token_id)
            output = model(
                input_gene_ids,
                input_values,
                src_key_padding_mask=src_key_padding_mask,
                batch_labels=None,
                MVC=True,
                ECS=False,
                CLS=False,
                CCE=False,
            )
            chunks.append(output["cell_emb"].detach().cpu().numpy().astype(np.float32))
            batch_indices.append(batch["idx"].detach().cpu().numpy())

    embeddings = np.concatenate(chunks, axis=0)
    indices = np.concatenate(batch_indices, axis=0)
    if not np.all(indices[:-1] <= indices[1:]):
        embeddings = embeddings[np.argsort(indices)]
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.clip(norms, a_min=1e-12, a_max=None)
    np.save(embeddings_path, embeddings.astype(np.float32))
    adata.obs.to_csv(obs_path)
    return {"embedding_path": str(embeddings_path), "n_cells": int(embeddings.shape[0]), "embedding_dim": int(embeddings.shape[1])}


def main() -> int:
    args = parse_args()
    print("[scGPT] runner entered", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    print(f"[scGPT] using device={device}", flush=True)
    vocab = load_vocab(args.model_dir)
    print(f"[scGPT] vocab size={len(vocab)}", flush=True)
    adata, preprocess_config = preprocess(args, vocab)
    print("[scGPT] loading model", flush=True)
    model = load_model(args, vocab, device)
    tokenized = tokenize(adata, args, vocab)
    extraction_config = extract_embeddings(args, adata, model, vocab, tokenized, device)

    run_config = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_name": args.dataset_name,
        "model_name": "scGPT-human",
        "source_adata": str(args.adata),
        "model_dir": str(args.model_dir),
        "output_dir": str(args.output_dir),
        "preprocess": preprocess_config,
        "extraction": extraction_config,
        "args": as_jsonable(args),
    }
    (args.output_dir / "embedding_config.json").write_text(json.dumps(run_config, indent=2, sort_keys=True), encoding="utf-8")
    (args.output_dir / "run.yaml").write_text(
        "\n".join(
            [
                "run:",
                '  id: "scgpt_human_pancreas_scib_embedding"',
                '  result_type: "scfm_bench_embedding_extraction"',
                '  dataset: "pancreas_scib"',
                '  model: "scGPT-human"',
                f'  source_adata: "{args.adata}"',
                f'  embedding_file: "{extraction_config["embedding_path"]}"',
                f'  metadata_csv: "{args.output_dir / "model_outputs" / "adata_obs.csv"}"',
                '  tracked_table: "pending"',
                '  notes: "Spore-owned narrow scGPT runner using scFM-Bench weights."',
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(json.dumps(run_config, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
