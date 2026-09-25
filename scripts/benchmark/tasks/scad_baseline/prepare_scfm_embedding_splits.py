#!/usr/bin/env python3
"""Prepare SCAD embedding splits from existing scFM cell embeddings.

This mirrors the upstream scFM-Bench embedding split semantics but makes the
fold indices explicit and reusable. Feature matrices are method-specific, so
only the fold-index manifest is shared across methods and machines.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


DRUGS = ("Sorafenib", "NVP-TAE684", "PLX4720_451Lu", "Etoposide")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drug", required=True, choices=DRUGS)
    parser.add_argument("--software", required=True)
    parser.add_argument("--ckpt-name", required=True)
    parser.add_argument(
        "--emb-dir",
        type=Path,
        required=True,
        help=(
            "Embedding root. Supports either Source_<drug>/cell_emb.npy and "
            "Target_<drug>/cell_emb.npy, their historical model_outputs/ layout, "
            "or <drug>/Source/model_outputs/cell_emb.npy and "
            "<drug>/Target/model_outputs/cell_emb.npy."
        ),
    )
    parser.add_argument(
        "--native-root",
        type=Path,
        default=Path("Packages/scFM-Bench/DrugSensitivity/data/native_inputs"),
        help="Native SCAD TSV root.",
    )
    parser.add_argument(
        "--split-root",
        type=Path,
        default=Path("Packages/scFM-Bench/data/Drug_Sensitivity/data/split_norm"),
        help="scFM-Bench split_norm root.",
    )
    parser.add_argument(
        "--canonical-root",
        type=Path,
        default=Path("./external/scfm_bench/scad_canonical_splits"),
        help="Shared fold-index manifest root.",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing method split archive.")
    return parser.parse_args()


def make_folds(raw: pd.DataFrame, domain: str) -> dict[str, dict[str, list[str]]]:
    y = raw.iloc[:, 0]
    x = raw.iloc[:, 1:] if domain == "target" else raw.iloc[:, 2:]
    skf = StratifiedKFold(n_splits=5, random_state=42, shuffle=True)
    out: dict[str, dict[str, list[str]]] = {}
    for fold_id, (train_idx, holdout_idx) in enumerate(skf.split(x, y), start=1):
        if domain == "source":
            out[f"split{fold_id}"] = {
                "train": raw.index[train_idx].astype(str).tolist(),
                "val": raw.index[holdout_idx].astype(str).tolist(),
            }
        else:
            out[f"split{fold_id}"] = {
                "train": raw.index[train_idx].astype(str).tolist(),
                "test": raw.index[holdout_idx].astype(str).tolist(),
            }
    return out


def load_or_create_manifest(path: Path, source_raw: pd.DataFrame, target_raw: pd.DataFrame) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    manifest = {
        "splitter": "StratifiedKFold(n_splits=5, random_state=42, shuffle=True)",
        "source": make_folds(source_raw, "source"),
        "target": make_folds(target_raw, "target"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def embedding_frame(raw: pd.DataFrame, embedding: np.ndarray, domain: str) -> pd.DataFrame:
    if embedding.shape[0] != raw.shape[0]:
        raise ValueError(
            f"{domain} embedding rows {embedding.shape[0]} do not match raw rows {raw.shape[0]}"
        )
    emb = pd.DataFrame(embedding, index=raw.index.astype(str))
    if domain == "source":
        return pd.concat([raw.iloc[:, :2].set_index(raw.index.astype(str)), emb], axis=1)
    return pd.concat([raw.iloc[:, :1].set_index(raw.index.astype(str)), emb], axis=1)


def write_source_splits(frame: pd.DataFrame, manifest: dict, out_root: Path) -> None:
    for split, parts in manifest["source"].items():
        split_dir = out_root / "source_5_folds" / split
        split_dir.mkdir(parents=True, exist_ok=True)
        for part in ("train", "val"):
            rows = parts[part]
            sub = frame.loc[rows]
            sub.iloc[:, 2:].to_csv(split_dir / f"X_{part}_source.tsv", sep="\t", index=True)
            sub.iloc[:, 0].to_csv(
                split_dir / f"Y_{part}_source.tsv", sep="\t", index=True, header=True
            )
            sub.iloc[:, 1].to_csv(
                split_dir / f"Y_logIC50{part}_source.tsv", sep="\t", index=True, header=True
            )


def write_target_splits(frame: pd.DataFrame, manifest: dict, out_root: Path) -> None:
    for split, parts in manifest["target"].items():
        split_dir = out_root / "target_5_folds" / split
        split_dir.mkdir(parents=True, exist_ok=True)
        for part in ("train", "test"):
            rows = parts[part]
            sub = frame.loc[rows]
            sub.iloc[:, 1:].to_csv(split_dir / f"X_{part}_target.tsv", sep="\t", index=True)
            sub.iloc[:, 0].to_csv(
                split_dir / f"Y_{part}_target.tsv", sep="\t", index=True, header=True
            )


def replace_symlink(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.exists() or link.is_symlink():
        if not link.is_symlink():
            raise FileExistsError(f"Refusing to replace non-symlink split path: {link}")
        link.unlink()
    link.symlink_to(target.name)


def find_embedding(emb_dir: Path, drug: str, domain: str) -> Path:
    """Resolve legacy flat and native per-drug embedding layouts."""
    candidates = (
        emb_dir / f"{domain}_{drug}" / "cell_emb.npy",
        emb_dir / f"{domain}_{drug}" / "model_outputs" / "cell_emb.npy",
        emb_dir / drug / domain.title() / "model_outputs" / "cell_emb.npy",
    )
    for path in candidates:
        if path.exists():
            return path
    formatted = "\n  ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        f"No {domain} embedding found for {drug}; checked:\n  {formatted}"
    )


def main() -> int:
    args = parse_args()
    source_raw = pd.read_csv(
        args.native_root / args.drug / f"Source_{args.drug}.tsv", sep="\t", index_col=0
    )
    target_raw = pd.read_csv(
        args.native_root / args.drug / f"Target_{args.drug}.tsv", sep="\t", index_col=0
    )
    # Some generated native Source TSVs contain an exact duplicate block of
    # cell IDs, while the corresponding model input and canonical split use
    # one row per cell. Keep the first occurrence so labels and embeddings
    # retain the shared unique-cell contract.
    source_duplicates = int(source_raw.index.duplicated(keep=False).sum())
    target_duplicates = int(target_raw.index.duplicated(keep=False).sum())
    if source_duplicates:
        source_raw = source_raw.loc[~source_raw.index.duplicated(keep="first")].copy()
    if target_duplicates:
        target_raw = target_raw.loc[~target_raw.index.duplicated(keep="first")].copy()
    if source_duplicates or target_duplicates:
        print(
            "deduplicated native cell IDs: "
            f"source={source_duplicates}, target={target_duplicates}"
        )
    source_raw.index = source_raw.index.astype(str)
    target_raw.index = target_raw.index.astype(str)

    manifest_path = args.canonical_root / args.drug / "fold_indices.json"
    manifest = load_or_create_manifest(manifest_path, source_raw, target_raw)

    source_path = find_embedding(args.emb_dir, args.drug, "Source")
    target_path = find_embedding(args.emb_dir, args.drug, "Target")
    source_emb = np.load(source_path)
    target_emb = np.load(target_path)
    print(f"source embedding: {source_path}")
    print(f"target embedding: {target_path}")
    source_frame = embedding_frame(source_raw, source_emb, "source")
    target_frame = embedding_frame(target_raw, target_emb, "target")

    software_root = args.split_root / args.drug / args.software
    archive = software_root / f"paper_embedding_stratified_emb_{args.ckpt_name}"
    if archive.exists():
        if not args.force:
            raise FileExistsError(f"Split archive exists; pass --force to overwrite: {archive}")
        if archive.is_symlink():
            archive.unlink()
        else:
            import shutil

            shutil.rmtree(archive)
    write_source_splits(source_frame, manifest, archive)
    write_target_splits(target_frame, manifest, archive)
    replace_symlink(software_root / "stratified_emb", archive)

    print(f"wrote {archive}")
    print(f"linked {software_root / 'stratified_emb'} -> {archive.resolve()}")
    print(f"canonical {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
