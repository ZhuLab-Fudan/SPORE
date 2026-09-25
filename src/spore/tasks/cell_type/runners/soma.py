from __future__ import annotations

import argparse
import json
from pathlib import Path
from collections.abc import Sequence
import warnings

import numpy as np
import torch

from spore.tasks.cell_type.runners.h5ad import (
    DEFAULT_WANDB_BASE_URL,
    DEFAULT_WANDB_PROJECT,
    build_model,
    balanced_class_weights,
    encode_labels,
    grouped_metrics,
    init_wandb,
    per_label_metrics,
    weighted_f1,
)
from spore.artifacts.gene_embeddings import load_aligned_gene_embeddings
from spore.runtime.run_metadata import experiment_config, write_experiment_config
from spore.tasks.cell_type.expression_training import macro_f1


OBS_COLUMNS = [
    "soma_joinid",
    "dataset_id",
    "assay",
    "cell_type",
    "cell_type_ontology_term_id",
    "tissue",
    "tissue_general",
    "disease",
    "donor_id",
    "suspension_type",
    "is_primary_data",
]


def read_gene_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def organism_key(organism: str) -> str:
    return organism.strip().lower().replace(" ", "_")


def normalize_total_log1p_matrix(x, target_sum: float = 10_000.0) -> np.ndarray:
    row_sums = np.asarray(x.sum(axis=1)).reshape(-1)
    row_sums[row_sums == 0] = 1.0
    scale = target_sum / row_sums
    if hasattr(x, "multiply"):
        x = x.multiply(scale[:, None]).tocsr()
        x.data = np.log1p(x.data)
        return x.toarray().astype(np.float32, copy=False)
    return np.log1p(np.asarray(x, dtype=np.float32) * scale[:, None])


def selected_var_from_gene_ids(census, organism: str, gene_ids: list[str], missing_mode: str):
    var = (
        census["census_data"][organism_key(organism)]
        .ms["RNA"]
        .var.read(column_names=["soma_joinid", "feature_id", "feature_name"])
        .concat()
        .to_pandas()
    )
    var["feature_id"] = var["feature_id"].astype(str)
    lookup = var.set_index("feature_id", drop=False)
    missing_gene_ids = [gene_id for gene_id in gene_ids if gene_id not in lookup.index]
    if missing_gene_ids and missing_mode == "error":
        raise SystemExit(
            f"{len(missing_gene_ids)} requested genes are absent from Census var; "
            f"first missing: {missing_gene_ids[:5]}"
        )
    present_gene_ids = [gene_id for gene_id in gene_ids if gene_id in lookup.index]
    if not present_gene_ids:
        raise SystemExit("none of the requested genes are present in Census var")
    selected = lookup.loc[present_gene_ids].reset_index(drop=True)
    return selected, present_gene_ids, missing_gene_ids


def soma_batches(
    census,
    organism: str,
    frame,
    var_coords: list[int],
    label_lookup: dict[str, int],
    batch_size: int,
    sort_soma_coords: bool = True,
):
    import cellxgene_census

    for start in range(0, len(frame), batch_size):
        batch = frame.iloc[start : start + batch_size].copy()
        coords = batch["soma_joinid"].astype("int64").tolist()
        read_coords = sorted(coords) if sort_soma_coords else coords
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Transforming to str index.")
            adata = cellxgene_census.get_anndata(
                census=census,
                organism=organism,
                X_name="raw",
                obs_coords=read_coords,
                var_coords=var_coords,
                obs_column_names=OBS_COLUMNS,
                var_column_names=["soma_joinid", "feature_id", "feature_name"],
            )
        order = {int(value): index for index, value in enumerate(adata.obs["soma_joinid"].tolist())}
        row_order = [order[int(value)] for value in coords]
        x = adata.X[row_order, :]
        x = normalize_total_log1p_matrix(x)
        y = np.asarray([label_lookup[str(value)] for value in batch["label"].tolist()], dtype=np.int64)
        yield torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long), batch


def train_epoch_soma(model, census, args, train_frame, var_coords, label_lookup, optimizer, loss_fn, device, epoch):
    model.train()
    losses = []
    shuffled = train_frame.sample(frac=1.0, random_state=args.seed + epoch).reset_index(drop=True)
    total_batches = int(np.ceil(len(shuffled) / args.batch_size))
    for batch_idx, (x, y, _) in enumerate(
        soma_batches(
            census,
            args.organism,
            shuffled,
            var_coords,
            label_lookup,
            args.batch_size,
            sort_soma_coords=args.sort_soma_coords,
        ),
        start=1,
    ):
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
        if args.log_every_batches and (batch_idx == 1 or batch_idx % args.log_every_batches == 0):
            print(
                json.dumps(
                    {
                        "event": "train_batch",
                        "epoch": epoch,
                        "batch": batch_idx,
                        "total_batches": total_batches,
                        "loss": float(loss.item()),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    return float(np.mean(losses)) if losses else 0.0


def predict_soma(model, census, args, frame, var_coords, label_lookup, device, split_name: str = "predict"):
    y_true = []
    y_pred = []
    obs_parts = []
    model.eval()
    total_batches = int(np.ceil(len(frame) / args.batch_size))
    with torch.no_grad():
        for batch_idx, (x, y, obs) in enumerate(
            soma_batches(
                census,
                args.organism,
                frame,
                var_coords,
                label_lookup,
                args.batch_size,
                sort_soma_coords=args.sort_soma_coords,
            ),
            start=1,
        ):
            pred = model(x.to(device)).argmax(dim=1).cpu().numpy()
            y_pred.append(pred)
            y_true.append(y.numpy())
            obs_parts.append(obs)
            if args.log_every_batches and (batch_idx == 1 or batch_idx % args.log_every_batches == 0):
                print(
                    json.dumps(
                        {
                            "event": f"{split_name}_batch",
                            "batch": batch_idx,
                            "total_batches": total_batches,
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
    import pandas as pd

    return np.concatenate(y_true), np.concatenate(y_pred), pd.concat(obs_parts, axis=0).reset_index(drop=True)


def evaluate_soma(model, census, args, frame, var_coords, label_lookup, device) -> dict:
    truth, pred, _ = predict_soma(model, census, args, frame, var_coords, label_lookup, device, split_name="val")
    return {
        "accuracy": float((truth == pred).mean()),
        "f1_micro": float((truth == pred).mean()),
        "f1_macro": macro_f1(truth, pred),
        "f1_weighted": weighted_f1(truth, pred),
    }


def add_wandb_args(parser: argparse.ArgumentParser) -> None:
    wandb_group = parser.add_mutually_exclusive_group()
    wandb_group.add_argument("--wandb", action="store_true", dest="wandb", default=True)
    wandb_group.add_argument("--no-wandb", action="store_false", dest="wandb")
    parser.add_argument("--wandb-base-url", default=DEFAULT_WANDB_BASE_URL)
    parser.add_argument("--wandb-project", default=DEFAULT_WANDB_PROJECT)
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-run-name")
    parser.add_argument("--wandb-group")
    parser.add_argument("--wandb-tags")
    parser.add_argument("--wandb-dir", type=Path)
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="online")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Spore classifier directly from CELLxGENE SOMA.")
    parser.add_argument("--census-uri", required=True)
    parser.add_argument("--organism", default="Homo sapiens")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--gene-ids", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--model",
        choices=["expression_mlp", "weighted_sum_esm", "esm2_expression_mlp"],
        default="esm2_expression_mlp",
    )
    parser.add_argument("--embedding-file", type=Path)
    parser.add_argument("--missing-embeddings", choices=["error", "zero"], default="error")
    parser.add_argument(
        "--missing-census-genes",
        choices=["skip", "error"],
        default="skip",
        help=(
            "How to handle requested gene IDs absent from Census var. Default `skip` "
            "uses the ordered intersection and records skipped genes."
        ),
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--log-every-batches", type=int, default=10)
    parser.add_argument(
        "--sort-soma-coords",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Sort obs soma_joinid coordinates inside each batch for more local SOMA reads, then restore batch order.",
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--n-hidden", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--esm-input-mode", choices=["semantic", "concat"], default="semantic")
    parser.add_argument(
        "--class-weights",
        choices=["balanced", "none"],
        default="balanced",
        help="Training loss class weighting. `balanced` follows the scTab/HCE baseline convention.",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=13)
    add_wandb_args(parser)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    import pandas as pd

    args = parse_args(argv)
    import cellxgene_census

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(args.manifest)
    if "label" not in manifest.columns:
        raise SystemExit("manifest must contain a `label` column")
    if "split" not in manifest.columns:
        raise SystemExit("manifest must contain a `split` column")

    labels, label_names = encode_labels(manifest["label"].astype(str).tolist())
    label_lookup = {label: index for index, label in enumerate(label_names)}
    split_counts = manifest["split"].value_counts().to_dict()
    train_frame = manifest[manifest["split"] == "train"].reset_index(drop=True)
    val_frame = manifest[manifest["split"] == "val"].reset_index(drop=True)
    test_frame = manifest[manifest["split"] == "test"].reset_index(drop=True)
    if train_frame.empty or val_frame.empty or test_frame.empty:
        raise SystemExit(f"manifest has empty split: {split_counts}")

    requested_gene_ids = read_gene_ids(args.gene_ids)
    device = torch.device(args.device)
    with cellxgene_census.open_soma(uri=args.census_uri) as census:
        selected_var, gene_ids, missing_census_genes = selected_var_from_gene_ids(
            census,
            args.organism,
            requested_gene_ids,
            missing_mode=args.missing_census_genes,
        )
        if missing_census_genes:
            print(
                json.dumps(
                    {
                        "event": "missing_census_genes_skipped",
                        "n_requested_genes": len(requested_gene_ids),
                        "n_selected_genes": len(gene_ids),
                        "n_missing_census_genes": len(missing_census_genes),
                        "first_missing": missing_census_genes[:10],
                    },
                    sort_keys=True,
                )
            )
        selected_gene_ids_path = args.output_dir / "selected_gene_ids.txt"
        missing_census_genes_path = args.output_dir / "missing_census_gene_ids.txt"
        selected_gene_ids_path.write_text("\n".join(gene_ids) + "\n", encoding="utf-8")
        missing_census_genes_path.write_text("\n".join(missing_census_genes) + "\n", encoding="utf-8")
        var_coords = selected_var["soma_joinid"].astype("int64").tolist()
        esm = None
        embedding_summary = None
        if args.embedding_file is not None:
            aligned = load_aligned_gene_embeddings(args.embedding_file, gene_ids, missing=args.missing_embeddings)
            esm = torch.tensor(aligned.matrix, dtype=torch.float32)
            embedding_summary = {
                "embedding_file": str(args.embedding_file),
                "shape": list(aligned.matrix.shape),
                "matched_genes": len(aligned.matched_gene_ids),
                "missing_genes": len(aligned.missing_gene_ids),
                "coverage": aligned.coverage,
            }
        model = build_model(args, len(gene_ids), len(label_names), esm).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        train_label_ids = np.asarray([label_lookup[str(value)] for value in train_frame["label"].tolist()])
        loss_weight = None
        if args.class_weights == "balanced":
            loss_weight = balanced_class_weights(train_label_ids, len(label_names), device)
        loss_fn = torch.nn.CrossEntropyLoss(weight=loss_weight)
        run_config = {
            **vars(args),
            "input_mode": "soma_manifest",
            "n_cells": int(len(manifest)),
            "n_genes": int(len(gene_ids)),
            "n_requested_genes": int(len(requested_gene_ids)),
            "n_missing_census_genes": int(len(missing_census_genes)),
            "selected_gene_ids": str(selected_gene_ids_path),
            "missing_census_gene_ids": str(missing_census_genes_path),
            "n_classes": int(len(label_names)),
            "split_counts": split_counts,
            "label_column": "label",
            "embedding": embedding_summary,
            "class_weights": args.class_weights,
        }
        wandb_run = init_wandb(args, run_config)
        run_config["wandb_run_name"] = args.wandb_run_name
        config_path = args.output_dir / "experiment_config.yaml"
        write_experiment_config(config_path, experiment_config(vars(args), run_config))

        history = []
        best_val = -1.0
        best_path = args.output_dir / f"{args.model}.pt"
        for epoch in range(1, args.epochs + 1):
            train_loss = train_epoch_soma(
                model, census, args, train_frame, var_coords, label_lookup, optimizer, loss_fn, device, epoch
            )
            val_metrics = evaluate_soma(model, census, args, val_frame, var_coords, label_lookup, device)
            history.append({"epoch": epoch, "train_loss": train_loss, "val": val_metrics})
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "epoch": epoch,
                        "train/loss": train_loss,
                        "val/accuracy": val_metrics["accuracy"],
                        "val/f1_micro": val_metrics["f1_micro"],
                        "val/f1_macro": val_metrics["f1_macro"],
                        "val/f1_weighted": val_metrics["f1_weighted"],
                    },
                    step=epoch,
                )
            if val_metrics["f1_macro"] > best_val:
                best_val = val_metrics["f1_macro"]
                torch.save(model.state_dict(), best_path)
            print(json.dumps(history[-1], sort_keys=True))

        try:
            state_dict = torch.load(best_path, map_location=device, weights_only=True)
        except TypeError:
            state_dict = torch.load(best_path, map_location=device)
        model.load_state_dict(state_dict)
        y_true, y_pred, test_obs = predict_soma(
            model,
            census,
            args,
            test_frame,
            var_coords,
            label_lookup,
            device,
            split_name="test",
        )

    test_obs["y_true_id"] = y_true
    test_obs["y_pred_id"] = y_pred
    test_obs["y_true"] = [label_names[int(value)] for value in y_true]
    test_obs["y_pred"] = [label_names[int(value)] for value in y_pred]

    detailed_path = args.output_dir / f"{args.model}_detailed_results.csv"
    per_class_path = args.output_dir / f"{args.model}_per_class_metrics.csv"
    overall_path = args.output_dir / f"{args.model}_overall_metrics.csv"
    test_obs.to_csv(detailed_path, index=False)
    pd.DataFrame(per_label_metrics(y_true, y_pred, label_names)).to_csv(per_class_path, index=False)
    test_metrics = {
        "accuracy": float((y_true == y_pred).mean()),
        "f1_micro": float((y_true == y_pred).mean()),
        "f1_macro": macro_f1(y_true, y_pred),
        "f1_weighted": weighted_f1(y_true, y_pred),
    }
    pd.DataFrame([test_metrics]).to_csv(overall_path, index=False)
    grouped_paths = {}
    for column, output_name in {
        "dataset_id": "dataset",
        "assay": "assay",
        "disease": "disease",
        "tissue": "tissue",
        "tissue_general": "tissue_general",
        "donor_id": "donor",
    }.items():
        rows = grouped_metrics(test_obs, column, label_names)
        if rows:
            path = args.output_dir / f"{args.model}_per_{output_name}_metrics.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            grouped_paths[output_name] = str(path)

    metrics = {
        "model": args.model,
        "input_mode": "soma_manifest",
        "census_uri": args.census_uri,
        "manifest": str(args.manifest),
        "gene_ids": str(args.gene_ids),
        "n_cells": int(len(manifest)),
        "n_genes": int(len(gene_ids)),
        "n_requested_genes": int(len(requested_gene_ids)),
        "n_missing_census_genes": int(len(missing_census_genes)),
        "selected_gene_ids": str(selected_gene_ids_path),
        "missing_census_gene_ids": str(missing_census_genes_path),
        "n_classes": len(label_names),
        "split_counts": {key: int(value) for key, value in split_counts.items()},
        "embedding": embedding_summary,
        "history": history,
        "test": test_metrics,
        "checkpoint": str(best_path),
        "experiment_config": str(config_path),
        "overall_metrics": str(overall_path),
        "per_class_metrics": str(per_class_path),
        "detailed_results": str(detailed_path),
        "grouped_metrics": grouped_paths,
        "label_names": label_names,
        "wandb": {
            "enabled": bool(args.wandb and args.wandb_mode != "disabled"),
            "base_url": args.wandb_base_url if args.wandb else None,
            "project": args.wandb_project if args.wandb else None,
            "mode": args.wandb_mode if args.wandb else "disabled",
            "run_id": getattr(wandb_run, "id", None) if wandb_run is not None else None,
            "run_url": getattr(wandb_run, "url", None) if wandb_run is not None else None,
        },
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    if wandb_run is not None:
        wandb_run.log(
            {
                "test/accuracy": test_metrics["accuracy"],
                "test/f1_micro": test_metrics["f1_micro"],
                "test/f1_macro": test_metrics["f1_macro"],
                "test/f1_weighted": test_metrics["f1_weighted"],
                "best_val/f1_macro": best_val,
            },
            step=args.epochs,
        )
        wandb_run.summary.update(
            {
                "test_accuracy": test_metrics["accuracy"],
                "test_f1_macro": test_metrics["f1_macro"],
                "test_f1_weighted": test_metrics["f1_weighted"],
                "best_val_f1_macro": best_val,
                "metrics_json": str(args.output_dir / "metrics.json"),
            }
        )
        wandb_run.finish()
    print(json.dumps(test_metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
