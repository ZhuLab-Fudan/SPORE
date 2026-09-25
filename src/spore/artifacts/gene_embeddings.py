from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class AlignedEmbeddings:
    matrix: np.ndarray
    matched_gene_ids: list[str]
    missing_gene_ids: list[str]

    @property
    def coverage(self) -> float:
        total = len(self.matched_gene_ids) + len(self.missing_gene_ids)
        return len(self.matched_gene_ids) / total if total else 0.0


def align_embedding_mapping(
    embeddings: Mapping[str, np.ndarray],
    gene_ids: Sequence[str],
    *,
    missing: str = "error",
) -> AlignedEmbeddings:
    if missing not in {"error", "zero"}:
        raise ValueError("missing must be 'error' or 'zero'")

    vectors: list[np.ndarray] = []
    matched: list[str] = []
    missing_ids: list[str] = []
    embedding_dim: int | None = None

    for gene_id in gene_ids:
        vector = embeddings.get(str(gene_id))
        if vector is None:
            missing_ids.append(str(gene_id))
            continue
        vector = np.asarray(vector, dtype=np.float32)
        if vector.ndim != 1:
            raise ValueError(f"embedding for {gene_id!r} must be 1D, got shape {vector.shape}")
        if embedding_dim is None:
            embedding_dim = int(vector.shape[0])
        elif int(vector.shape[0]) != embedding_dim:
            raise ValueError(
                f"inconsistent embedding dimension for {gene_id!r}: "
                f"{vector.shape[0]} != {embedding_dim}"
            )
        vectors.append(vector)
        matched.append(str(gene_id))

    if missing_ids and missing == "error":
        preview = ", ".join(missing_ids[:5])
        raise ValueError(f"{len(missing_ids)} genes are missing embeddings, e.g. {preview}")
    if missing_ids and embedding_dim is None:
        raise ValueError("all requested genes are missing embeddings")

    ordered: list[np.ndarray] = []
    by_gene = {gene_id: vector for gene_id, vector in zip(matched, vectors)}
    for gene_id in gene_ids:
        vector = by_gene.get(str(gene_id))
        if vector is None:
            vector = np.zeros(int(embedding_dim), dtype=np.float32)
        ordered.append(vector)

    return AlignedEmbeddings(
        matrix=np.stack(ordered, axis=0).astype(np.float32, copy=False),
        matched_gene_ids=matched,
        missing_gene_ids=missing_ids,
    )


def load_npz_embedding_mapping(path: Path) -> dict[str, np.ndarray]:
    archive = np.load(path, allow_pickle=False)
    try:
        return {str(key): archive[key].astype(np.float32) for key in archive.files}
    finally:
        archive.close()


def _decode_h5_strings(values: np.ndarray) -> list[str]:
    decoded = []
    for value in values.tolist():
        if isinstance(value, bytes):
            decoded.append(value.decode("utf-8"))
        else:
            decoded.append(str(value))
    return decoded


def _collect_h5_datasets(handle) -> dict[str, object]:
    import h5py

    datasets: dict[str, object] = {}

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset):
            datasets[name] = obj

    handle.visititems(visit)
    return datasets


def _load_h5_arrays_group_mapping(datasets: Mapping[str, object]) -> dict[str, np.ndarray] | None:
    keys_dataset = datasets.get("keys")
    if keys_dataset is None or not _looks_like_string_dataset(keys_dataset):
        return None

    gene_ids = _decode_h5_strings(keys_dataset[:])
    arrays_prefix = "arrays/"
    if not all(f"{arrays_prefix}{gene_id}" in datasets for gene_id in gene_ids):
        return None

    mapping = {}
    for gene_id in gene_ids:
        vector = np.asarray(datasets[f"{arrays_prefix}{gene_id}"][:], dtype=np.float32)
        if vector.ndim != 1:
            raise ValueError(f"HDF5 dataset arrays/{gene_id} must be 1D, got shape {vector.shape}")
        mapping[gene_id] = vector
    return mapping


def _looks_like_string_dataset(dataset) -> bool:
    return dataset.ndim == 1 and (
        dataset.dtype.kind in {"S", "U", "O"} or "str" in str(dataset.dtype).lower()
    )


def _looks_like_embedding_dataset(dataset) -> bool:
    return dataset.ndim == 2 and dataset.dtype.kind in {"f", "i", "u"}


def load_h5_embedding_mapping(
    path: Path,
    *,
    embedding_key: str | None = None,
    gene_id_key: str | None = None,
) -> dict[str, np.ndarray]:
    import h5py

    with h5py.File(path, "r") as handle:
        datasets = _collect_h5_datasets(handle)

        if embedding_key is None and gene_id_key is None:
            arrays_group_mapping = _load_h5_arrays_group_mapping(datasets)
            if arrays_group_mapping is not None:
                return arrays_group_mapping

        if embedding_key is not None:
            if embedding_key not in datasets:
                raise KeyError(f"embedding dataset {embedding_key!r} not found in {path}")
            embedding_dataset = datasets[embedding_key]
        else:
            candidates = [dataset for dataset in datasets.values() if _looks_like_embedding_dataset(dataset)]
            if len(candidates) != 1:
                names = [name for name, dataset in datasets.items() if _looks_like_embedding_dataset(dataset)]
                raise ValueError(
                    "could not infer unique 2D embedding dataset; pass embedding_key. "
                    f"Candidates: {names}"
                )
            embedding_dataset = candidates[0]

        embeddings = np.asarray(embedding_dataset[:], dtype=np.float32)

        if gene_id_key is not None:
            if gene_id_key not in datasets:
                raise KeyError(f"gene ID dataset {gene_id_key!r} not found in {path}")
            gene_dataset = datasets[gene_id_key]
        else:
            candidates = [
                dataset
                for dataset in datasets.values()
                if _looks_like_string_dataset(dataset) and int(dataset.shape[0]) == int(embeddings.shape[0])
            ]
            if len(candidates) != 1:
                names = [
                    name
                    for name, dataset in datasets.items()
                    if _looks_like_string_dataset(dataset) and int(dataset.shape[0]) == int(embeddings.shape[0])
                ]
                raise ValueError(
                    "could not infer unique gene ID dataset; pass gene_id_key. "
                    f"Candidates: {names}"
                )
            gene_dataset = candidates[0]

        gene_ids = _decode_h5_strings(gene_dataset[:])
        if len(gene_ids) != embeddings.shape[0]:
            raise ValueError(
                f"gene ID count {len(gene_ids)} does not match embedding rows {embeddings.shape[0]}"
            )
        return {gene_id: embeddings[index] for index, gene_id in enumerate(gene_ids)}


def load_aligned_gene_embeddings(
    path: Path,
    gene_ids: Sequence[str],
    *,
    missing: str = "error",
    embedding_key: str | None = None,
    gene_id_key: str | None = None,
) -> AlignedEmbeddings:
    path = path.expanduser().resolve()
    suffix = path.suffix.lower()
    if suffix == ".npz":
        mapping = load_npz_embedding_mapping(path)
    elif suffix in {".h5", ".hdf5"}:
        mapping = load_h5_embedding_mapping(
            path,
            embedding_key=embedding_key,
            gene_id_key=gene_id_key,
        )
    else:
        raise ValueError(f"unsupported embedding file format: {suffix}")
    return align_embedding_mapping(mapping, gene_ids, missing=missing)
