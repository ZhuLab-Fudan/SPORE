#!/usr/bin/env python3
"""Extract scGPT cell embeddings with an auditable 1200-HVG protocol.

Protocol ``scfmbench_c`` follows scFM-Bench: normalize/log1p, Seurat-v3 HVG
selection, then binning.  Protocol ``hvg_only_b`` selects Seurat-v3 HVGs from
raw counts and applies only the existing scGPT binning/tokenization steps.
Neither protocol modifies the input AnnData file.

This is the canonical model-native implementation.  Its benchmark path is an
external scGPT/scFM-Bench runtime bridge retained for named protocol receipts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-h5ad", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scfm-bench-root", type=Path, required=True)
    parser.add_argument("--gene-col", default="feature_name")
    parser.add_argument("--counts-layer", default="X")
    parser.add_argument("--n-hvg", type=int, default=1200)
    parser.add_argument("--n-bins", type=int, default=51)
    parser.add_argument("--normalize-total", type=float, default=1e4)
    parser.add_argument(
        "--protocol",
        choices=("scfmbench_c", "hvg_only_b"),
        default="scfmbench_c",
        help="C: normalize/log1p/HVG; B: raw-count HVG only plus scGPT binning.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    bench_root = args.scfm_bench_root.resolve()
    sys.path.insert(0, str(bench_root))

    import scanpy as sc
    import torch
    from sc_foundation_evals import data, scgpt_forward, utils

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    model = scgpt_forward.scGPT_instance(
        saved_model_path=str(args.model_dir),
        model_run="pretrained",
        batch_size=args.batch_size,
        save_dir=str(output / "upstream"),
        explicit_save_dir=True,
        num_workers=0,
        log_wandb=False,
    )
    model.device = torch.device(args.device)
    model.create_configs(
        seed=args.seed,
        max_seq_len=args.n_hvg + 1,
        n_bins=args.n_bins,
    )
    # The released checkpoint stores attention as fast-transformer ``Wqkv``.
    # This environment does not provide flash-attn, so scGPT would otherwise
    # silently fall back to PyTorch attention and drop every QKV projection.
    # Convert the equivalent concatenated projection to PyTorch's in_proj
    # names and require all encoder weights to load.
    model.update_config()
    model.load_vocab()
    model.initialize_model()
    checkpoint = torch.load(
        args.model_dir / "best_model.pt", map_location="cpu", weights_only=True
    )
    converted = dict(checkpoint)
    for layer in range(int(model.model_config["nlayers"])):
        prefix = f"transformer_encoder.layers.{layer}.self_attn"
        weight_key = f"{prefix}.Wqkv.weight"
        bias_key = f"{prefix}.Wqkv.bias"
        if weight_key in converted:
            converted[f"{prefix}.in_proj_weight"] = converted.pop(weight_key)
        if bias_key in converted:
            converted[f"{prefix}.in_proj_bias"] = converted.pop(bias_key)
    model_keys = model.model.state_dict()
    compatible = {
        key: value
        for key, value in converted.items()
        if key in model_keys and tuple(value.shape) == tuple(model_keys[key].shape)
    }
    missing, unexpected = model.model.load_state_dict(compatible, strict=False)
    missing_encoder = [
        key for key in missing
        if key.startswith(("encoder.", "value_encoder.", "transformer_encoder."))
    ]
    if missing_encoder:
        raise RuntimeError(f"scGPT encoder weights were not fully loaded: {missing_encoder[:8]}")
    model.model.to(model.device).eval()

    input_data = data.InputData(str(args.input_h5ad))
    if args.counts_layer == "X":
        counts_layer = "X"
    else:
        counts_layer = args.counts_layer
    if args.protocol == "scfmbench_c":
        input_data.preprocess_data(
            gene_col=args.gene_col,
            gene_vocab=list(model.vocab.get_stoi().keys()),
            model_type="scGPT",
            data_is_raw=True,
            counts_layer=counts_layer,
            n_hvg=args.n_hvg,
            normalize_total=args.normalize_total,
            n_bins=args.n_bins,
            filter_gene_by_counts=3,
            filter_cell_by_counts=False,
        )
    else:
        # B changes only the feature set relative to the historical A path:
        # HVGs are selected from raw counts, while normalization/log1p remain
        # disabled before the usual scGPT per-cell value binning.
        import scanpy as sc
        from scgpt.preprocess import Preprocessor

        adata = input_data.adata
        if counts_layer == "X" and adata.raw is not None:
            adata.X = adata.raw.X.copy()
            adata.raw = None
        elif counts_layer != "X":
            adata.X = adata.layers[counts_layer].copy()
        gene_vocab = set(model.vocab.get_stoi().keys())
        keep = adata.var[args.gene_col].astype(str).isin(gene_vocab).to_numpy()
        adata = adata[:, keep].copy()
        sc.pp.highly_variable_genes(
            adata, n_top_genes=args.n_hvg, flavor="seurat_v3", subset=True
        )
        Preprocessor(
            use_key="X",
            filter_gene_by_counts=False,
            filter_cell_by_counts=False,
            normalize_total=False,
            log1p=False,
            subset_hvg=False,
            binning=args.n_bins,
            result_binned_key="X_binned",
        )(adata)
        input_data.adata = adata
        input_data.gene_col = args.gene_col
        input_data.data_config["gene_col"] = args.gene_col
    model.tokenize_data(input_data, input_layer_key="X_binned", include_zero_genes=False)
    model.get_dataloader(input_data, input_layer_key="X_binned", include_zero_gene=False)
    model.model.eval()
    batches: list[np.ndarray] = []
    batch_indices: list[np.ndarray] = []
    for batch_number, batch_data in enumerate(model.data_loader, start=1):
        input_gene_ids = batch_data["gene_ids"].to(model.device)
        input_values = batch_data["values"].to(model.device)
        # Permutation is part of the scFM-Bench C diagnostic only. The
        # historical main-table path and the B post-training path preserve
        # the native token order so the frozen artifact and Stage 2 see the
        # same representation contract.
        if args.protocol == "scfmbench_c" and model.run_config["permute_gene_order"]:
            input_values, permutation = utils.permute_values(input_values)
            input_gene_ids = utils.rearrange(input_gene_ids, permutation)
        padding = input_gene_ids.eq(model.vocab[model.model_config["pad_token"]])
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=model.model_config["amp"]):
            outputs = model.model(
                input_gene_ids,
                input_values,
                src_key_padding_mask=padding,
                batch_labels=None,
                MVC=model.model_config["do_mvc"],
                ECS=model.model_config["do_ecs"],
                CLS=model.model_config["do_cls"],
                CCE=model.model_config["do_cce"],
            )
        batches.append(outputs["cell_emb"].detach().float().cpu().numpy())
        batch_indices.append(batch_data["idx"].cpu().numpy())
        if batch_number == 1 or batch_number % 100 == 0:
            print(f"Extracting embeddings for batch {batch_number}/{len(model.data_loader)}", flush=True)
    order = np.argsort(np.concatenate(batch_indices))
    embeddings = np.concatenate(batches, axis=0)[order]
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    metadata = input_data.adata.obs.copy()
    metadata.insert(0, "row_index", np.arange(len(metadata), dtype=np.int64))
    metadata.to_csv(output / "metadata.csv", index=False)
    np.save(output / "embeddings.npy", embeddings)

    provenance = {
        "method": "scgpt_frozen_hvg1200",
        "input_h5ad": str(args.input_h5ad),
        "model_dir": str(args.model_dir),
        "protocol": {
            "raw_counts": True,
            "counts_layer": counts_layer,
            "normalize_total": args.normalize_total if args.protocol == "scfmbench_c" else False,
            "log1p": args.protocol == "scfmbench_c",
            "hvg_flavor": "seurat_v3",
            "n_hvg": args.n_hvg,
            "n_bins": args.n_bins,
            "include_zero_genes": False,
            "max_seq_len": args.n_hvg + 1,
            "permute_gene_order": bool(
                args.protocol == "scfmbench_c" and model.run_config["permute_gene_order"]
            ),
            "protocol": args.protocol,
        },
        "seed": args.seed,
        "batch_size": args.batch_size,
        "embedding_shape": list(embeddings.shape),
        "metadata_rows": len(metadata),
        "checkpoint_load": {
            "attention_conversion": "Wqkv_to_in_proj",
            "n_compatible_parameters": len(compatible),
            "n_missing_parameters": len(missing),
            "n_unexpected_parameters": len(unexpected),
            "missing_parameters": list(missing),
            "unexpected_parameters": list(unexpected),
        },
        "gene_columns_after_preprocessing": list(input_data.adata.var[args.gene_col].astype(str)),
    }
    (output / "provenance.yaml").write_text(
        yaml.safe_dump(provenance, sort_keys=False), encoding="utf-8"
    )
    (output / "provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )
    print(json.dumps({"artifact_dir": str(output), "shape": list(embeddings.shape)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
