#!/usr/bin/env python3
"""Extract UGRN-compatible VVP/GDT features from frozen scGPT.

This script implements the UGRN ``transfer_ours.py`` feature definitions for a
scGPT checkpoint. It does not call scGPT's native GRN or attention interface.
The output parquet cache is consumed by
``scripts/benchmark/tasks/grn/run_ugrn_cached_vvp_gdt_ensemble.py``.

The benchmark script is only the external scGPT/UGRN runtime bridge.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch


def load_external_runtime(repo_root: Path) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Import isolated scGPT/UGRN dependencies at the runtime boundary."""

    ugrn_root = repo_root / "Packages/UGRN"
    if str(ugrn_root) not in sys.path:
        sys.path.insert(0, str(ugrn_root))
    from spore.backbones.extraction.scgpt import load_model, load_vocab
    from ugrn.config import get_genelink_label_dir, select_experiments
    from ugrn.dataset import load_expression_matrix, load_genelink_splits

    return load_model, load_vocab, get_genelink_label_dir, select_experiments, load_expression_matrix, load_genelink_splits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--genelink-root", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--manifest-json", type=Path, required=True)
    parser.add_argument("--benchmark", default="STRING")
    parser.add_argument("--dataset", default="all")
    parser.add_argument("--mode", nargs="+", default=["perturbation", "grad"], choices=["perturbation", "grad"])
    parser.add_argument("--feature-type", default="combined", choices=["embedding", "perturbation", "combined"])
    parser.add_argument("--num-tfs", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--pos-neg-ratio", type=float, default=1.0)
    parser.add_argument("--n-bins", type=int, default=51)
    parser.add_argument("--input-factors", nargs="+", type=float, default=[0.0, 3.3, 6.7, 10.0, 13.3, 16.7, 20.0, 23.3, 26.7, 30.0])
    parser.add_argument("--pert-bases", nargs="+", type=float, default=[2.0] * 10)
    parser.add_argument("--grad-bases", nargs="+", type=float, default=[round(0.1 * i, 1) for i in range(41)])
    parser.add_argument("--integ-batch-size", type=int, default=4)
    parser.add_argument("--perturb-batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force-extract", action="store_true")
    return parser.parse_args()


def load_id_name_map(path: Path) -> dict[int, str]:
    frame = pd.read_csv(path)
    id_col = "index" if "index" in frame.columns else next(
        (c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])),
        None,
    )
    if id_col is None:
        raise ValueError(f"No numeric id column in {path}")
    name_col = next(
        (c for c in ["Gene", "TF", "Target", "gene", "tf", "target"] if c in frame.columns),
        None,
    )
    if name_col is None:
        name_col = next((c for c in frame.columns if c != id_col and not c.startswith("Unnamed")), None)
    if name_col is None:
        raise ValueError(f"No gene-name column in {path}")
    return dict(zip(frame[id_col].astype(int), frame[name_col].astype(str).str.upper()))


def gene_to_vocab_id(gene: str, vocab: Any) -> int | None:
    for candidate in (gene, gene.upper(), gene.capitalize()):
        if candidate in vocab:
            return int(vocab[candidate])
    return None


def build_valid_gene_context(
    label_dir: Path,
    vocab: Any,
    args: argparse.Namespace,
    *,
    load_expression_matrix_fn: Any,
    load_genelink_splits_fn: Any,
) -> dict[str, Any] | None:
    splits = load_genelink_splits_fn(
        str(label_dir),
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        pos_neg_ratio=args.pos_neg_ratio,
    )
    try:
        all_pairs = np.concatenate([s[0] for s in splits[:3] if s[0] is not None], axis=0)
        all_labels = np.concatenate([s[1] for s in splits[:3] if s[1] is not None], axis=0)
    except Exception:
        return None

    id_to_gene = {
        **load_id_name_map(label_dir / "TF.csv"),
        **load_id_name_map(label_dir / "Target.csv"),
    }
    expr_gene_names, expr = load_expression_matrix_fn(str(label_dir))
    if expr.shape[0] != len(expr_gene_names):
        expr = expr.T
    expr_name_to_index = {str(g).upper(): i for i, g in enumerate(expr_gene_names)}

    valid_real_ids: list[int] = []
    vocab_ids: list[int] = []
    expr_indices: list[int] = []
    pos_by_real_id: dict[int, int] = {}
    for real_id in sorted(set(all_pairs.flatten())):
        symbol = id_to_gene.get(int(real_id), "").upper()
        vocab_id = gene_to_vocab_id(symbol, vocab)
        if vocab_id is None or symbol not in expr_name_to_index:
            continue
        pos_by_real_id[int(real_id)] = len(valid_real_ids)
        valid_real_ids.append(int(real_id))
        vocab_ids.append(vocab_id)
        expr_indices.append(expr_name_to_index[symbol])

    if not valid_real_ids:
        return None
    valid_set = set(valid_real_ids)
    mask = np.isin(all_pairs[:, 0], list(valid_set)) & np.isin(all_pairs[:, 1], list(valid_set))
    valid_pairs = all_pairs[mask].astype(np.int64)
    valid_labels = all_labels[mask].astype(int)
    if len(valid_pairs) == 0:
        return None

    return {
        "pairs": valid_pairs,
        "labels": valid_labels,
        "id_to_gene": id_to_gene,
        "pos_by_real_id": pos_by_real_id,
        "vocab_ids": np.asarray(vocab_ids, dtype=np.int64),
        "valid_real_ids": valid_real_ids,
        "expr": expr,
        "expr_indices": expr_indices,
    }


def scgpt_response(
    model: Any,
    vocab: Any,
    gene_ids: np.ndarray | torch.Tensor,
    values: np.ndarray | torch.Tensor,
    device: torch.device,
    require_grad: bool = False,
) -> torch.Tensor:
    if isinstance(gene_ids, np.ndarray):
        gene_ids_t = torch.tensor(gene_ids, device=device, dtype=torch.long)
    else:
        gene_ids_t = gene_ids.to(device=device, dtype=torch.long)
    if isinstance(values, np.ndarray):
        values_t = torch.tensor(values, device=device, dtype=torch.float32)
    else:
        values_t = values.to(device=device, dtype=torch.float32)
    if gene_ids_t.ndim == 1:
        gene_ids_t = gene_ids_t.unsqueeze(0).expand(values_t.shape[0], -1)
    batch = int(values_t.shape[0])
    cls_id = int(vocab["<cls>"])
    pad_id = int(vocab["<pad>"])
    src = torch.cat(
        [torch.full((batch, 1), cls_id, device=device, dtype=torch.long), gene_ids_t],
        dim=1,
    )
    vals = torch.cat(
        [torch.zeros((batch, 1), device=device, dtype=torch.float32), values_t],
        dim=1,
    )
    mask = src.eq(pad_id)
    context = torch.enable_grad() if require_grad else torch.no_grad()
    with context:
        output = model(
            src,
            vals,
            src_key_padding_mask=mask,
            batch_labels=None,
            MVC=True,
            ECS=False,
            CLS=False,
            CCE=False,
        )
        response = output.get("mvc_output", output["mlm_output"])[:, 1:]
    return response


def extract_one_mode(
    model: Any,
    vocab: Any,
    context: dict[str, Any],
    mode: str,
    args: argparse.Namespace,
    device: torch.device,
) -> pd.DataFrame:
    pairs = context["pairs"]
    labels = context["labels"]
    pos = context["pos_by_real_id"]
    vocab_ids = context["vocab_ids"]
    feat_parts: list[np.ndarray] = []

    if args.feature_type in ["embedding", "combined"]:
        emb = model.encoder.embedding.weight.detach().cpu().numpy()
        pair_emb = np.asarray(
            [
                np.concatenate(
                    [
                        emb[gene_to_vocab_id(context["id_to_gene"][int(s)], vocab)],
                        emb[gene_to_vocab_id(context["id_to_gene"][int(t)], vocab)],
                    ]
                )
                for s, t in pairs
            ],
            dtype=np.float32,
        )
        feat_parts.append(pair_emb)

    if args.feature_type in ["perturbation", "combined"]:
        if mode == "perturbation":
            feat_parts.append(extract_perturbation(model, vocab, context, args, device))
        elif mode == "grad":
            feat_parts.append(extract_grad(model, vocab, context, args, device))
        else:
            raise ValueError(f"Unknown mode: {mode}")

    if not feat_parts:
        raise ValueError("No feature parts requested")
    features = np.concatenate(feat_parts, axis=1)
    return (
        pd.DataFrame(features)
        .add_prefix("feat_")
        .assign(TF=pairs[:, 0], Target=pairs[:, 1], Label=labels)
    )


def extract_perturbation(
    model: Any,
    vocab: Any,
    context: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
) -> np.ndarray:
    pairs = context["pairs"]
    pos = context["pos_by_real_id"]
    vocab_ids = context["vocab_ids"]
    unique_genes = list(set(pairs.flatten()))
    all_blocks: list[np.ndarray] = []

    if len(args.pert_bases) != len(args.input_factors):
        raise ValueError("--pert-bases and --input-factors must have the same length")
    for base_value, factor_value in zip(args.pert_bases, args.input_factors):
        current_base = np.full(len(vocab_ids), base_value, dtype=np.float32)
        base_response = scgpt_response(
            model, vocab, vocab_ids, current_base[None, :], device
        )[0].detach().cpu().numpy()
        response_delta: dict[int, np.ndarray] = {}
        for start in range(0, len(unique_genes), args.perturb_batch_size):
            batch_genes = unique_genes[start : start + args.perturb_batch_size]
            batch_values = np.tile(current_base, (len(batch_genes), 1))
            for row, real_id in enumerate(batch_genes):
                batch_values[row, pos[int(real_id)]] = factor_value
            delta = scgpt_response(model, vocab, vocab_ids, batch_values, device)
            delta_np = delta.detach().cpu().numpy() - base_response
            for row, real_id in enumerate(batch_genes):
                response_delta[int(real_id)] = delta_np[row]

        block = np.asarray(
            [
                [
                    response_delta[int(s)][pos[int(t)]],
                    response_delta[int(t)][pos[int(s)]],
                    current_base[pos[int(s)]],
                    current_base[pos[int(t)]],
                ]
                for s, t in pairs
            ],
            dtype=np.float32,
        )
        all_blocks.append(block)
    return np.concatenate(all_blocks, axis=1)


def extract_grad(
    model: Any,
    vocab: Any,
    context: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
) -> np.ndarray:
    pairs = context["pairs"]
    pos = context["pos_by_real_id"]
    vocab_ids = context["vocab_ids"]
    unique_targets = list(set(pairs[:, 1]))
    bases = args.grad_bases if args.grad_bases else [0.0]
    grad_accumulator: dict[tuple[int, int], float] = {}
    gene_ids_t = torch.tensor(vocab_ids, device=device, dtype=torch.long).unsqueeze(0)

    for start in range(0, len(bases), args.integ_batch_size):
        current_bases = bases[start : start + args.integ_batch_size]
        values = torch.cat(
            [
                torch.full((1, len(vocab_ids)), float(base), device=device, dtype=torch.float32)
                for base in current_bases
            ],
            dim=0,
        ).requires_grad_(True)
        src_ids = gene_ids_t.repeat(len(current_bases), 1)
        response = scgpt_response(
            model, vocab, src_ids, values, device, require_grad=True
        )
        grads_tuple = None
        for target_real_id in unique_targets:
            target_index = pos[int(target_real_id)]
            target_output = response[:, target_index]
            grads_tuple = torch.autograd.grad(
                outputs=target_output,
                inputs=values,
                grad_outputs=torch.ones_like(target_output),
                retain_graph=True,
                create_graph=False,
            )
            summed = grads_tuple[0].sum(dim=0).detach().cpu().numpy()
            subset_indices = np.where(pairs[:, 1] == int(target_real_id))[0]
            for pair_index in subset_indices:
                source_real_id = int(pairs[pair_index, 0])
                key = (source_real_id, int(target_real_id))
                grad_accumulator[key] = grad_accumulator.get(key, 0.0) + float(summed[pos[source_real_id]])
        del response, values, src_ids, grads_tuple
        if device.type == "cuda":
            torch.cuda.empty_cache()

    base_ref = float(bases[0])
    return np.asarray(
        [
            [
                grad_accumulator.get((int(s), int(t)), 0.0),
                grad_accumulator.get((int(t), int(s)), 0.0),
                base_ref,
                base_ref,
            ]
            for s, t in pairs
        ],
        dtype=np.float32,
    )


def mode_tag(mode: str, args: argparse.Namespace) -> str:
    if mode == "grad":
        return f"GradAccum{len(args.grad_bases)}"
    return f"Enumerate{len(args.pert_bases)}"


def main() -> int:
    args = parse_args()
    args.feature_dir.mkdir(parents=True, exist_ok=True)
    args.manifest_json.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    repo_root = Path(__file__).resolve().parents[4]
    (
        load_model,
        load_vocab,
        get_genelink_label_dir,
        select_experiments,
        load_expression_matrix,
        load_genelink_splits,
    ) = load_external_runtime(repo_root)
    vocab = load_vocab(args.model_dir)
    model_args = argparse.Namespace(model_dir=args.model_dir, n_bins=args.n_bins)
    model = load_model(model_args, vocab, device).eval()
    experiments = select_experiments(args.benchmark, args.dataset)
    records: list[dict[str, Any]] = []
    for network, dataset in experiments:
        label_dir = Path(get_genelink_label_dir(str(args.genelink_root), network, dataset, args.num_tfs))
        context = build_valid_gene_context(
            label_dir,
            vocab,
            args,
            load_expression_matrix_fn=load_expression_matrix,
            load_genelink_splits_fn=load_genelink_splits,
        )
        if context is None:
            records.append({"network": network, "dataset": dataset, "status": "skipped_no_valid_pairs"})
            continue
        for mode in args.mode:
            tag = mode_tag(mode, args)
            output_path = args.feature_dir / f"{network}_{dataset}_{args.feature_type}_{tag}_features.parquet"
            if output_path.exists() and not args.force_extract:
                records.append({"network": network, "dataset": dataset, "mode": mode, "status": "cached", "path": str(output_path)})
                continue
            frame = extract_one_mode(model, vocab, context, mode, args, device)
            frame.to_parquet(output_path, index=False)
            records.append(
                {
                    "network": network,
                    "dataset": dataset,
                    "mode": mode,
                    "status": "extracted",
                    "path": str(output_path),
                    "rows": int(len(frame)),
                    "features": int(len([c for c in frame.columns if c.startswith("feat_")])),
                    "valid_genes": int(len(context["vocab_ids"])),
                }
            )
            print(json.dumps(records[-1], sort_keys=True), flush=True)
    manifest = {
        "model": "scGPT",
        "model_dir": str(args.model_dir),
        "feature_dir": str(args.feature_dir),
        "benchmark": args.benchmark,
        "dataset": args.dataset,
        "feature_type": args.feature_type,
        "modes": args.mode,
        "embedding_dim": int(model.encoder.embedding.weight.shape[1] * 2),
        "records": records,
    }
    args.manifest_json.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"event": "scgpt_ugrn_vvp_gdt_features_complete", **manifest}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
