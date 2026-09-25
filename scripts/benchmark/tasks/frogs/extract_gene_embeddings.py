#!/usr/bin/env python3
"""Extract scFM gene-token embeddings into FRoGS CSV format.

This is a Spore-owned replacement for the scFM-Bench helper script with
configurable paths. It writes CSV files consumed by
`Packages/scFM-Bench/FRoGS/demo/classifier_GO.py` and
`Packages/scFM-Bench/FRoGS/demo/classifier_tissue.py`.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights-root",
        type=Path,
        required=True,
        help="scFM-Bench data/weights root.",
    )
    parser.add_argument(
        "--gene-map",
        type=Path,
        default=Path("Packages/scFM-Bench/FRoGS/data/gene_id2symbol.csv"),
        help="CSV with GeneID and Symbol columns.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("Packages/scFM-Bench/FRoGS/gene_embs"),
    )
    parser.add_argument(
        "--models",
        default="scgpt,geneformer",
        help=(
            "Comma-separated models to extract. Supported: "
            "scgpt,geneformer,transcriptformer,transcriptformer_pt,uce_esm2,scfoundation,teddy_pt."
        ),
    )
    parser.add_argument(
        "--hgnc-tsv",
        type=Path,
        default=Path("./external/assets/hgnc/hgnc_complete_set.txt"),
        help="HGNC complete set TSV used to map symbols to Ensembl IDs.",
    )
    parser.add_argument(
        "--transcriptformer-gene-h5",
        type=Path,
        default=Path(
            "./external/baseline_weights/transcriptformer/"
            "tf_sapiens/vocabs/homo_sapiens_gene.h5"
        ),
        help="TranscriptFormer H5 containing arrays/<EnsemblID> gene embeddings.",
    )
    parser.add_argument(
        "--transcriptformer-posttrain-checkpoint",
        type=Path,
        default=None,
        help=(
            "Completed TF-Sapiens post-training checkpoint. Required for "
            "the transcriptformer_pt extractor."
        ),
    )
    parser.add_argument(
        "--transcriptformer-genept-targets",
        type=Path,
        default=None,
        help=(
            "GenePT token_ids.npy/token_symbols.json directory used by the "
            "TF-Sapiens PT run. It provides the audited token-to-symbol map "
            "for an updated vocabulary."
        ),
    )
    parser.add_argument(
        "--transcriptformer-output-name",
        default="transcriptformer_posttrain",
        help="Stem used for the TF-Sapiens PT gene-vector CSV.",
    )
    parser.add_argument(
        "--uce-human-esm2-pt",
        type=Path,
        default=Path(
            "./external/baseline_weights/uce/full_model/"
            "protein_embeddings/Homo_sapiens.GRCh38.gene_symbol_to_embedding_ESM2.pt"
        ),
        help="UCE human ESM2 gene-symbol-to-embedding torch file.",
    )
    parser.add_argument(
        "--scfoundation-checkpoint",
        type=Path,
        default=Path("./external/baseline_weights/scFoundation/models.ckpt"),
        help="scFoundation checkpoint used to load the input gene-position embedding layer.",
    )
    parser.add_argument(
        "--scfoundation-gene-index",
        type=Path,
        default=Path("Packages/scFoundation/OS_scRNA_gene_index.19264.tsv"),
        help="scFoundation 19,264-gene vocabulary order TSV.",
    )
    parser.add_argument(
        "--teddy-model-dir",
        type=Path,
        default=Path(
            "./external/baseline_weights/teddy/"
            "Merck_TEDDY_70M/teddy/models/teddy_g/70M"
        ),
    )
    parser.add_argument("--teddy-checkpoint", type=Path, default=None)
    parser.add_argument("--geneformer-model-dir", type=Path, default=None)
    parser.add_argument("--geneformer-dict-dir", type=Path, default=None)
    parser.add_argument("--geneformer-model-name", default="Geneformer-12L")
    parser.add_argument("--geneformer-output-name", default="geneformer_pt")
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("docs/benchmark/scfm_bench/reports/frogs_gene_embedding_extraction_report.json"),
    )
    return parser.parse_args()


def load_gene_map(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"GeneID": str, "Symbol": str})
    required = {"GeneID", "Symbol"}
    if not required <= set(df.columns):
        raise SystemExit(f"{path} must contain columns: {sorted(required)}")
    df = df.dropna(subset=["GeneID", "Symbol"]).copy()
    df["GeneID"] = df["GeneID"].astype(str)
    df["Symbol"] = df["Symbol"].astype(str)
    df = df[df["Symbol"].str.len() > 0]
    return df.drop_duplicates("Symbol")


def write_frogs_csv(df: pd.DataFrame, output: Path) -> dict[str, Any]:
    output.parent.mkdir(parents=True, exist_ok=True)
    dim_cols = [col for col in df.columns if col not in {"GeneID", "Symbol"}]
    out = df[["GeneID", *dim_cols]].copy()
    out.to_csv(output, header=False, index=False)
    return {"output": str(output), "n_genes": len(out), "embedding_dim": len(dim_cols)}


def load_symbol_to_ensembl(path: Path) -> dict[str, str]:
    hgnc = pd.read_csv(path, sep="\t", dtype=str, low_memory=False)
    required = {"symbol", "ensembl_gene_id"}
    if not required <= set(hgnc.columns):
        raise SystemExit(f"{path} must contain columns: {sorted(required)}")
    valid = hgnc["symbol"].notna() & hgnc["ensembl_gene_id"].notna()
    return dict(zip(hgnc.loc[valid, "symbol"], hgnc.loc[valid, "ensembl_gene_id"]))


def extract_scgpt(weights_root: Path, gene_map: pd.DataFrame, output_dir: Path) -> dict[str, Any]:
    model_dir = weights_root / "scgpt" / "scGPT_human"
    vocab_path = model_dir / "vocab.json"
    ckpt_path = model_dir / "best_model.pt"
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    state = torch.load(ckpt_path, map_location="cpu")
    token_emb = state["encoder.embedding.weight"].float().cpu().numpy()
    rows = []
    for row in gene_map.itertuples(index=False):
        idx = vocab.get(row.Symbol)
        if idx is None or int(idx) >= token_emb.shape[0]:
            continue
        rows.append((row.GeneID, row.Symbol, *token_emb[int(idx)].tolist()))
    columns = ["GeneID", "Symbol", *[str(i) for i in range(token_emb.shape[1])]]
    merged = pd.DataFrame(rows, columns=columns)
    info = write_frogs_csv(merged, output_dir / f"gene_vec_scgpt_{token_emb.shape[1]}.csv")
    info.update({"model": "scgpt", "vocab_size": len(vocab), "checkpoint": str(ckpt_path)})
    return info


def extract_geneformer(
    weights_root: Path,
    gene_map: pd.DataFrame,
    output_dir: Path,
    *,
    model_dir: Path | None = None,
    dict_dir: Path | None = None,
    output_name: str = "geneformer",
) -> dict[str, Any]:
    model_dir = model_dir or (weights_root / "Geneformer" / "default" / "12L")
    dict_dir = dict_dir or (weights_root / "Geneformer" / "dicts")
    state = torch.load(model_dir / "pytorch_model.bin", map_location="cpu")
    token_emb = state["bert.embeddings.word_embeddings.weight"].float().cpu().numpy()
    with (dict_dir / "token_dictionary.pkl").open("rb") as handle:
        token_dict = pickle.load(handle)
    with (dict_dir / "gene_name_id_dict.pkl").open("rb") as handle:
        gene_name_to_ensembl = pickle.load(handle)
    ensembl_to_gene_name = {ensembl: name for name, ensembl in gene_name_to_ensembl.items()}
    symbol_to_idx: dict[str, int] = {}
    for ensembl, idx in token_dict.items():
        symbol = ensembl_to_gene_name.get(ensembl)
        if symbol is not None:
            symbol_to_idx.setdefault(symbol, int(idx))
    rows = []
    for row in gene_map.itertuples(index=False):
        idx = symbol_to_idx.get(row.Symbol)
        if idx is None or idx >= token_emb.shape[0]:
            continue
        rows.append((row.GeneID, row.Symbol, *token_emb[idx].tolist()))
    columns = ["GeneID", "Symbol", *[str(i) for i in range(token_emb.shape[1])]]
    merged = pd.DataFrame(rows, columns=columns)
    info = write_frogs_csv(merged, output_dir / f"gene_vec_{output_name}_{token_emb.shape[1]}.csv")
    info.update(
        {
            "model": output_name,
            "vocab_size": len(token_dict),
            "checkpoint": str(model_dir / "pytorch_model.bin"),
        }
    )
    return info


def extract_geneformer_pt(
    gene_map: pd.DataFrame,
    output_dir: Path,
    *,
    model_dir: Path,
    dict_dir: Path,
    output_name: str,
) -> dict[str, Any]:
    """Export input-token embeddings from a converted Geneformer PT checkpoint."""
    from safetensors.torch import load_file

    weights_path = model_dir / "model.safetensors"
    if not weights_path.exists():
        raise FileNotFoundError(f"Missing converted Geneformer weights: {weights_path}")
    state = load_file(str(weights_path), device="cpu")
    token_emb = state["bert.embeddings.word_embeddings.weight"].float().numpy()
    token_dict_path = next(
        (
            dict_dir / name
            for name in ("token_dictionary.pkl", "token_dictionary_gc30M.pkl", "token_dictionary_gc104M.pkl")
            if (dict_dir / name).is_file()
        ),
        None,
    )
    gene_name_path = next(
        (
            dict_dir / name
            for name in ("gene_name_id_dict.pkl", "gene_name_id_dict_gc30M.pkl", "gene_name_id_dict_gc104M.pkl")
            if (dict_dir / name).is_file()
        ),
        None,
    )
    if token_dict_path is None or gene_name_path is None:
        raise FileNotFoundError(
            f"Missing Geneformer token/gene-name dictionary in {dict_dir}; "
            "expected standard, gc30M, or gc104M filenames."
        )
    with token_dict_path.open("rb") as handle:
        token_dict = pickle.load(handle)
    with gene_name_path.open("rb") as handle:
        gene_name_to_ensembl = pickle.load(handle)
    ensembl_to_gene_name = {ensembl: name for name, ensembl in gene_name_to_ensembl.items()}
    symbol_to_idx: dict[str, int] = {}
    for ensembl, idx in token_dict.items():
        symbol = ensembl_to_gene_name.get(ensembl)
        if symbol is not None:
            symbol_to_idx.setdefault(symbol, int(idx))
    rows = []
    for row in gene_map.itertuples(index=False):
        idx = symbol_to_idx.get(row.Symbol)
        if idx is None or idx >= token_emb.shape[0]:
            continue
        rows.append((row.GeneID, row.Symbol, *token_emb[idx].tolist()))
    columns = ["GeneID", "Symbol", *[str(i) for i in range(token_emb.shape[1])]]
    merged = pd.DataFrame(rows, columns=columns)
    info = write_frogs_csv(
        merged,
        output_dir / f"gene_vec_{output_name}_{token_emb.shape[1]}.csv",
    )
    info.update({"model": output_name, "checkpoint": str(weights_path), "vocab_size": len(token_dict)})
    return info


def extract_transcriptformer(
    weights_root: Path,
    gene_map: pd.DataFrame,
    output_dir: Path,
    *,
    hgnc_tsv: Path,
    gene_h5: Path,
) -> dict[str, Any]:
    del weights_root
    symbol_to_ensembl = load_symbol_to_ensembl(hgnc_tsv)
    rows = []
    with h5py.File(gene_h5, "r") as handle:
        arrays = handle["arrays"]
        first_key = next(iter(arrays.keys()))
        embedding_dim = int(arrays[first_key].shape[0])
        for row in gene_map.itertuples(index=False):
            ensembl_id = symbol_to_ensembl.get(row.Symbol)
            if ensembl_id is None or ensembl_id not in arrays:
                continue
            rows.append((row.GeneID, row.Symbol, *arrays[ensembl_id][:].astype("float32").tolist()))
    columns = ["GeneID", "Symbol", *[str(i) for i in range(embedding_dim)]]
    merged = pd.DataFrame(rows, columns=columns)
    info = write_frogs_csv(
        merged,
        output_dir / f"gene_vec_transcriptformer_tf_sapiens_{embedding_dim}.csv",
    )
    info.update(
        {
            "model": "transcriptformer_tf_sapiens",
            "hgnc_tsv": str(hgnc_tsv),
            "gene_h5": str(gene_h5),
        }
    )
    return info


def extract_transcriptformer_pt(
    gene_map: pd.DataFrame,
    output_dir: Path,
    *,
    checkpoint: Path,
    genept_targets_dir: Path,
    output_name: str,
) -> dict[str, Any]:
    """Export the updated TF-Sapiens vocabulary from a PT checkpoint.

    The training wrapper stores the full ``CellTypeModel`` state under
    ``model_state_dict``.  Its ``backbone.gene_embeddings.embedding.weight``
    tensor is the only valid source for a run where the gene vocabulary was
    trainable.  ``token_ids.npy`` and ``token_symbols.json`` are written by
    the GenePT target-preparation step from the exact native TF vocabulary;
    using them avoids reconstructing token order from an incidental CSV order.
    """
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing TF-Sapiens PT checkpoint: {checkpoint}")
    token_ids_path = genept_targets_dir / "token_ids.npy"
    token_symbols_path = genept_targets_dir / "token_symbols.json"
    if not token_ids_path.is_file() or not token_symbols_path.is_file():
        raise FileNotFoundError(
            "TF-Sapiens PT extraction requires token_ids.npy and "
            f"token_symbols.json in {genept_targets_dir}"
        )

    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = payload.get("model_state_dict", payload)
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported TF-Sapiens PT checkpoint payload: {type(state).__name__}")
    weight_key = next(
        (
            key
            for key in (
                "backbone.gene_embeddings.embedding.weight",
                "gene_embeddings.embedding.weight",
            )
            if key in state
        ),
        None,
    )
    if weight_key is None:
        raise KeyError(
            "TF-Sapiens PT checkpoint has no gene embedding tensor; expected "
            "backbone.gene_embeddings.embedding.weight"
        )
    token_embeddings = state[weight_key].detach().float().cpu().numpy()
    token_ids = np.load(token_ids_path, allow_pickle=False)
    token_symbols = json.loads(token_symbols_path.read_text(encoding="utf-8"))
    if len(token_ids) != len(token_symbols):
        raise ValueError(
            "GenePT token map length mismatch: "
            f"{len(token_ids)} ids vs {len(token_symbols)} symbols"
        )
    if len(token_ids) == 0 or int(np.max(token_ids)) >= token_embeddings.shape[0]:
        raise ValueError(
            "GenePT token IDs are incompatible with the checkpoint vocabulary: "
            f"max_id={int(np.max(token_ids)) if len(token_ids) else 'none'}, "
            f"vocab_size={token_embeddings.shape[0]}"
        )

    symbol_to_token: dict[str, int] = {}
    for token_id, symbol in zip(token_ids.tolist(), token_symbols, strict=True):
        key = str(symbol).strip().upper()
        if key:
            symbol_to_token.setdefault(key, int(token_id))
    rows = []
    for row in gene_map.itertuples(index=False):
        token_id = symbol_to_token.get(str(row.Symbol).strip().upper())
        if token_id is None:
            continue
        rows.append((row.GeneID, row.Symbol, *token_embeddings[token_id].tolist()))
    if not rows:
        raise ValueError("No FRoGS genes matched the TF-Sapiens PT token map")
    columns = ["GeneID", "Symbol", *[str(i) for i in range(token_embeddings.shape[1])]]
    merged = pd.DataFrame(rows, columns=columns)
    info = write_frogs_csv(merged, output_dir / f"gene_vec_{output_name}.csv")
    info.update(
        {
            "model": output_name,
            "checkpoint": str(checkpoint),
            "genept_targets_dir": str(genept_targets_dir),
            "weight_key": weight_key,
            "vocab_size": int(token_embeddings.shape[0]),
            "mapped_gene_tokens": len(symbol_to_token),
            "updated_gene_vocabulary": True,
        }
    )
    return info


def extract_uce_esm2(
    weights_root: Path,
    gene_map: pd.DataFrame,
    output_dir: Path,
    *,
    uce_human_esm2_pt: Path,
) -> dict[str, Any]:
    del weights_root
    symbol_to_embedding = torch.load(uce_human_esm2_pt, map_location="cpu")
    rows = []
    embedding_dim: int | None = None
    for row in gene_map.itertuples(index=False):
        emb = symbol_to_embedding.get(str(row.Symbol).upper())
        if emb is None:
            continue
        emb = emb.float().cpu()
        embedding_dim = int(emb.numel())
        rows.append((row.GeneID, row.Symbol, *emb.tolist()))
    if embedding_dim is None:
        raise SystemExit(f"No FRoGS genes matched UCE ESM2 embeddings in {uce_human_esm2_pt}")
    columns = ["GeneID", "Symbol", *[str(i) for i in range(embedding_dim)]]
    merged = pd.DataFrame(rows, columns=columns)
    info = write_frogs_csv(merged, output_dir / f"gene_vec_uce_esm2_{embedding_dim}.csv")
    info.update(
        {
            "model": "uce_esm2",
            "uce_human_esm2_pt": str(uce_human_esm2_pt),
            "note": "Static UCE input protein embeddings, not contextualized UCE transformer outputs.",
        }
    )
    return info


def extract_scfoundation(
    weights_root: Path,
    gene_map: pd.DataFrame,
    output_dir: Path,
    *,
    checkpoint: Path,
    gene_index: Path,
) -> dict[str, Any]:
    del weights_root
    import sys

    model_dir = Path("Packages/scFoundation/model").resolve()
    sys.path.insert(0, str(model_dir))
    from load import load_model_frommmf  # type: ignore

    model, _config = load_model_frommmf(str(checkpoint), "cell")
    gene_vocab = pd.read_csv(gene_index, sep="\t", dtype=str)
    if "gene_name" not in gene_vocab.columns:
        raise SystemExit(f"{gene_index} must contain a gene_name column")
    symbol_to_index = {
        symbol: idx
        for idx, symbol in enumerate(gene_vocab["gene_name"].astype(str).tolist())
    }
    pos_emb = model.pos_emb.weight.detach().float().cpu()
    embedding_dim = int(pos_emb.shape[1])
    rows = []
    for row in gene_map.itertuples(index=False):
        idx = symbol_to_index.get(str(row.Symbol))
        if idx is None or idx >= pos_emb.shape[0]:
            continue
        rows.append((row.GeneID, row.Symbol, *pos_emb[idx].tolist()))
    columns = ["GeneID", "Symbol", *[str(i) for i in range(embedding_dim)]]
    merged = pd.DataFrame(rows, columns=columns)
    info = write_frogs_csv(merged, output_dir / f"gene_vec_scfoundation_pos_emb_{embedding_dim}.csv")
    info.update(
        {
            "model": "scfoundation_pos_emb",
            "checkpoint": str(checkpoint),
            "gene_index": str(gene_index),
            "note": "scFoundation input gene-position embedding layer, not cell-conditioned gene outputs.",
        }
    )
    return info


def extract_teddy_pt(
    gene_map: pd.DataFrame,
    output_dir: Path,
    *,
    model_dir: Path,
    checkpoint: Path,
    hgnc_tsv: Path,
) -> dict[str, Any]:
    """Export the trained TEDDY token embedding using the FRoGS CSV contract."""
    from teddy.models.teddy_g.model import TeddyGConfig, TeddyGModel
    from teddy.tokenizer.gene_tokenizer import GeneTokenizer

    tokenizer = GeneTokenizer.from_pretrained(str(model_dir))
    config = TeddyGConfig.from_pretrained(str(model_dir))
    if not hasattr(TeddyGModel, "all_tied_weights_keys"):
        TeddyGModel.all_tied_weights_keys = {}
    model = TeddyGModel(config)
    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state_dict = checkpoint_data.get("model", checkpoint_data)
    incompatible = model.load_state_dict(state_dict, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "TEDDY PT gene embedding checkpoint mismatch: "
            f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
        )
    token_emb = model.embeddings.weight.detach().float().cpu().numpy()
    symbol_to_ensembl = load_symbol_to_ensembl(hgnc_tsv)
    rows = []
    for row in gene_map.itertuples(index=False):
        # Geneformer's HGNC map is loaded by the caller and attached below.
        ensembl_id = symbol_to_ensembl.get(row.Symbol)
        token_id = tokenizer.vocab.get(ensembl_id, -1) if ensembl_id else -1
        if token_id < 0 or token_id >= token_emb.shape[0]:
            continue
        rows.append((row.GeneID, row.Symbol, *token_emb[int(token_id)].tolist()))
    columns = ["GeneID", "Symbol", *[str(i) for i in range(token_emb.shape[1])]]
    merged = pd.DataFrame(rows, columns=columns)
    info = write_frogs_csv(
        merged,
        output_dir / f"gene_vec_teddy_g_70m_full_after_mlp_head_{token_emb.shape[1]}.csv",
    )
    info.update(
        {
            "model": "teddy_g_70m_full_after_mlp_head",
            "checkpoint": str(checkpoint),
            "missing_keys": len(incompatible.missing_keys),
            "unexpected_keys": len(incompatible.unexpected_keys),
        }
    )
    return info


def main() -> int:
    args = parse_args()
    gene_map = load_gene_map(args.gene_map)
    requested = [item.strip().lower() for item in args.models.split(",") if item.strip()]
    extractors = {
        "scgpt": extract_scgpt,
        "geneformer": extract_geneformer,
    }
    report: dict[str, Any] = {
        "weights_root": str(args.weights_root),
        "gene_map": str(args.gene_map),
        "n_gene_map_rows": len(gene_map),
        "outputs": [],
    }
    for model in requested:
        if model == "transcriptformer":
            report["outputs"].append(
                extract_transcriptformer(
                    args.weights_root,
                    gene_map,
                    args.output_dir,
                    hgnc_tsv=args.hgnc_tsv,
                    gene_h5=args.transcriptformer_gene_h5,
                )
            )
            continue
        if model == "transcriptformer_pt":
            if args.transcriptformer_posttrain_checkpoint is None or args.transcriptformer_genept_targets is None:
                raise SystemExit(
                    "--transcriptformer-posttrain-checkpoint and "
                    "--transcriptformer-genept-targets are required for transcriptformer_pt"
                )
            report["outputs"].append(
                extract_transcriptformer_pt(
                    gene_map,
                    args.output_dir,
                    checkpoint=args.transcriptformer_posttrain_checkpoint,
                    genept_targets_dir=args.transcriptformer_genept_targets,
                    output_name=args.transcriptformer_output_name,
                )
            )
            continue
        if model == "geneformer":
            report["outputs"].append(
                extract_geneformer(
                    args.weights_root,
                    gene_map,
                    args.output_dir,
                    model_dir=args.geneformer_model_dir,
                    dict_dir=args.geneformer_dict_dir,
                    output_name=args.geneformer_model_name,
                )
            )
            continue
        if model == "uce_esm2":
            report["outputs"].append(
                extract_uce_esm2(
                    args.weights_root,
                    gene_map,
                    args.output_dir,
                    uce_human_esm2_pt=args.uce_human_esm2_pt,
                )
            )
            continue
        if model == "scfoundation":
            report["outputs"].append(
                extract_scfoundation(
                    args.weights_root,
                    gene_map,
                    args.output_dir,
                    checkpoint=args.scfoundation_checkpoint,
                    gene_index=args.scfoundation_gene_index,
                )
            )
            continue
        if model == "teddy_pt":
            if args.teddy_checkpoint is None:
                raise SystemExit("--teddy-checkpoint is required for teddy_pt")
            report["outputs"].append(
                extract_teddy_pt(
                    gene_map,
                    args.output_dir,
                    model_dir=args.teddy_model_dir,
                    checkpoint=args.teddy_checkpoint,
                    hgnc_tsv=args.hgnc_tsv,
                )
            )
            continue
        if model == "geneformer_pt":
            if args.geneformer_model_dir is None or args.geneformer_dict_dir is None:
                raise SystemExit(
                    "--geneformer-model-dir and --geneformer-dict-dir are required for geneformer_pt"
                )
            report["outputs"].append(
                extract_geneformer_pt(
                    gene_map,
                    args.output_dir,
                    model_dir=args.geneformer_model_dir,
                    dict_dir=args.geneformer_dict_dir,
                    output_name=args.geneformer_output_name,
                )
            )
            continue
        if model not in extractors:
            raise SystemExit(f"unsupported model: {model}")
        report["outputs"].append(extractors[model](args.weights_root, gene_map, args.output_dir))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
