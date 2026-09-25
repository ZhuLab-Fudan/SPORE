"""Shared Cell Ontology preservation evaluation utilities.

Extracted from ``scripts/benchmark/run_scgraph_ontology_preservation.py``.
Compares classwise embedding distances with Cell Ontology graph distances
and reference count/PCA distances.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
# Heavy deps (scanpy, scipy) imported lazily inside functions.

RDF_ABOUT = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}about"
RDF_RESOURCE = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}resource"
RDFS_SUBCLASS = "{http://www.w3.org/2000/01/rdf-schema#}subClassOf"
OWL_CLASS = "{http://www.w3.org/2002/07/owl#}Class"


# ── CL ID handling ────────────────────────────────────────────────────────────

def normalize_cl_id(value: Any) -> str:
    """Normalize a Cell Ontology ID to ``CL:NNNNNNN`` form."""
    text = str(value).strip()
    if text.startswith("http://purl.obolibrary.org/obo/CL_"):
        return text.rsplit("/", 1)[-1].replace("_", ":")
    if text.startswith("CL_"):
        return text.replace("_", ":")
    return text


# ── CL graph parsing ──────────────────────────────────────────────────────────

def parse_cl_edges(owl_path: Path) -> dict[str, set[str]]:
    """Parse subclass edges from a Cell Ontology OWL file."""
    graph: dict[str, set[str]] = {}
    for _, elem in ET.iterparse(owl_path, events=("end",)):
        if elem.tag != OWL_CLASS:
            elem.clear()
            continue
        child_uri = elem.attrib.get(RDF_ABOUT)
        if not child_uri or "/CL_" not in child_uri:
            elem.clear()
            continue
        child = normalize_cl_id(child_uri)
        graph.setdefault(child, set())
        for sub in elem:
            if (
                sub.tag == RDFS_SUBCLASS
                and RDF_RESOURCE in sub.attrib
                and "/CL_" in sub.attrib[RDF_RESOURCE]
            ):
                parent = normalize_cl_id(sub.attrib[RDF_RESOURCE])
                graph.setdefault(parent, set())
                graph[child].add(parent)
                graph[parent].add(child)
        elem.clear()
    return graph


def add_relationship_json_edges(
    graph: dict[str, set[str]], path: Path
) -> None:
    """Merge scCello-style celltype_relationship.json edges into a CL graph."""
    relationships = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(relationships, list):
        raise ValueError(f"{path} must contain a list of relationship records")
    for record in relationships:
        if (
            not isinstance(record, dict)
            or "id" not in record
            or "pId" not in record
        ):
            continue
        child = normalize_cl_id(record["id"])
        parent = normalize_cl_id(record["pId"])
        if not child.startswith("CL:") or not parent.startswith("CL:"):
            continue
        graph.setdefault(child, set()).add(parent)
        graph.setdefault(parent, set()).add(child)


def shortest_path_distance_frame(
    graph: dict[str, set[str]], labels: list[str]
) -> pd.DataFrame:
    """Compute all-pairs shortest-path distances over a CL graph."""
    rows: dict[str, dict[str, float]] = {}
    label_set = set(labels)
    for source in labels:
        distances = {source: 0}
        queue: deque[str] = deque([source])
        while queue:
            node = queue.popleft()
            for nxt in graph.get(node, set()):
                if nxt not in distances:
                    distances[nxt] = distances[node] + 1
                    queue.append(nxt)
        rows[source] = {
            target: (
                float(distances[target])
                if target in distances
                else math.nan
            )
            for target in label_set
        }
    return pd.DataFrame(rows).T.loc[labels, labels]


# ── Embedding distance ────────────────────────────────────────────────────────

def trimmed_centroids(
    embedding: np.ndarray,
    labels: pd.Series,
    min_cells: int,
    trim_proportion: float,
) -> dict[str, np.ndarray]:
    """Compute trimmed-mean centroids per label."""
    from scipy.stats import trim_mean

    centroids: dict[str, np.ndarray] = {}
    counts = labels.value_counts()
    for label in sorted(counts.index.astype(str)):
        if int(counts[label]) < min_cells:
            continue
        mask = labels.astype(str).to_numpy() == label
        centroids[label] = trim_mean(
            embedding[mask], proportiontocut=trim_proportion, axis=0
        )
    return centroids


def distance_frame(centroids: dict[str, np.ndarray]) -> pd.DataFrame:
    """Normalised Euclidean distance matrix between class centroids."""
    from scipy.spatial.distance import cdist

    labels = sorted(centroids)
    matrix = np.stack([centroids[label] for label in labels], axis=0)
    distances = cdist(matrix, matrix, metric="euclidean")
    frame = pd.DataFrame(distances, index=labels, columns=labels)
    maxima = frame.max(axis=0).replace(0, np.nan)
    return frame.div(maxima, axis=1)


def load_reference(path: Path | None, labels: list[str]) -> pd.DataFrame | None:
    """Load a reference distance CSV, normalising CL IDs and subsetting."""
    if path is None:
        return None
    frame = pd.read_csv(path, index_col=0)
    frame.index = [normalize_cl_id(x) for x in frame.index]
    frame.columns = [normalize_cl_id(x) for x in frame.columns]
    common = [
        label
        for label in labels
        if label in frame.index and label in frame.columns
    ]
    return frame.loc[common, common]


def compare_distance_frames(
    pred: pd.DataFrame, ref: pd.DataFrame
) -> dict[str, Any]:
    """Upper-triangle Pearson/Spearman/rank-diff between two distance matrices."""
    common = [
        label
        for label in pred.index
        if label in ref.index and label in ref.columns
    ]
    if len(common) < 3:
        return {
            "n_labels": len(common),
            "pearson": None,
            "spearman": None,
            "rank_mean_abs_diff": None,
        }
    a = pred.loc[common, common].to_numpy(dtype=float)
    b = ref.loc[common, common].to_numpy(dtype=float)
    mask = (
        np.triu(np.ones(a.shape, dtype=bool), k=1)
        & np.isfinite(a)
        & np.isfinite(b)
    )
    x = a[mask]
    y = b[mask]
    if x.size < 3:
        return {
            "n_labels": len(common),
            "n_pairs": int(x.size),
            "pearson": None,
            "spearman": None,
            "rank_mean_abs_diff": None,
        }
    from scipy.stats import pearsonr, spearmanr

    x_rank = pd.Series(x).rank().to_numpy()
    y_rank = pd.Series(y).rank().to_numpy()
    return {
        "n_labels": len(common),
        "n_pairs": int(x.size),
        "pearson": float(pearsonr(x, y).statistic),
        "spearman": float(spearmanr(x, y).statistic),
        "rank_mean_abs_diff": float(np.mean(np.abs(x_rank - y_rank))),
    }


# ── Canonical entry point ─────────────────────────────────────────────────────

def run_ontology_preservation(
    *,
    adata_path: Path,
    embedding_file: Path,
    metadata_csv: Path | None,
    output_dir: Path,
    dataset_name: str,
    model_name: str,
    cl_owl: Path,
    label_col: str = "cell_type_ontology_term_id",
    min_cells_per_label: int = 10,
    trim_proportion: float = 0.2,
    count_reference_csv: Path | None = None,
    pca_reference_csv: Path | None = None,
    celltype_relationship_json: Path | None = None,
    method_variant: str = "spore_cl_dag_shortest_path",
) -> dict[str, Any]:
    """Run ontology-preservation evaluation and write outputs.

    Returns the full metrics dict.
    """
    import scanpy as sc

    output_dir.mkdir(parents=True, exist_ok=True)

    embedding = np.load(embedding_file)
    source = sc.read_h5ad(adata_path, backed="r")
    if metadata_csv is not None:
        metadata = pd.read_csv(metadata_csv)
        if "adata_order" in metadata.columns:
            obs = source.obs.loc[metadata["adata_order"].astype(str)].copy()
        else:
            obs = metadata.copy()
    else:
        obs = source.obs.iloc[: embedding.shape[0]].copy()

    if obs.shape[0] != embedding.shape[0]:
        raise ValueError(
            f"metadata rows ({obs.shape[0]}) != embedding rows ({embedding.shape[0]})"
        )
    if label_col not in obs.columns:
        raise KeyError(
            f"Missing label column {label_col!r}; "
            f"available: {list(obs.columns[:20])}"
        )
    obs[label_col] = obs[label_col].map(normalize_cl_id)

    centroids = trimmed_centroids(
        embedding.astype(np.float32, copy=False),
        obs[label_col].astype(str),
        min_cells_per_label,
        trim_proportion,
    )
    if len(centroids) < 3:
        raise ValueError(
            f"Only {len(centroids)} labels remain after min-cells filtering"
        )

    embedding_dist = distance_frame(centroids)
    labels = list(embedding_dist.index)

    graph = parse_cl_edges(cl_owl)
    if celltype_relationship_json is None:
        candidate = cl_owl.with_name("celltype_relationship.json")
        if candidate.exists():
            celltype_relationship_json = candidate
    if celltype_relationship_json is not None:
        add_relationship_json_edges(graph, celltype_relationship_json)

    cl_labels = [label for label in labels if label in graph]
    ontology_dist = shortest_path_distance_frame(graph, cl_labels)
    ontology_norm = ontology_dist.div(
        ontology_dist.max(axis=0).replace(0, np.nan), axis=1
    )

    count_ref = load_reference(count_reference_csv, labels)
    pca_ref = load_reference(pca_reference_csv, labels)

    metrics: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_name": dataset_name,
        "model_name": model_name,
        "method_variant": method_variant,
        "source_adata": str(adata_path),
        "embedding_file": str(embedding_file),
        "metadata_csv": str(metadata_csv) if metadata_csv else None,
        "label_col": label_col,
        "n_cells": int(embedding.shape[0]),
        "embedding_dim": int(embedding.shape[1]),
        "n_labels_total": int(obs[label_col].nunique()),
        "n_labels_used": int(len(labels)),
        "n_labels_in_cl_graph": int(len(cl_labels)),
        "min_cells_per_label": min_cells_per_label,
        "trim_proportion": trim_proportion,
        "cl_owl": str(cl_owl),
        "celltype_relationship_json": (
            str(celltype_relationship_json)
            if celltype_relationship_json is not None
            else None
        ),
        "count_reference_csv": (
            str(count_reference_csv) if count_reference_csv else None
        ),
        "pca_reference_csv": str(pca_reference_csv) if pca_reference_csv else None,
        "comparisons": {
            "count_reference": (
                compare_distance_frames(embedding_dist, count_ref)
                if count_ref is not None
                else None
            ),
            "pca_reference": (
                compare_distance_frames(embedding_dist, pca_ref)
                if pca_ref is not None
                else None
            ),
            "cell_ontology_shortest_path": compare_distance_frames(
                embedding_dist, ontology_norm
            ),
        },
        "notes": (
            "Spore CL-DAG shortest-path ontology metric inspired by "
            "scFM-Bench/scGraph. Not identical to upstream OntoRWR unless "
            "method_variant/source assets say otherwise."
        ),
    }

    # Write outputs
    embedding_dist.to_csv(output_dir / "embedding_class_distance.csv")
    ontology_norm.to_csv(output_dir / "cl_shortest_path_distance.csv")
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as h:
        json.dump(metrics, h, indent=2, sort_keys=True)
    pd.DataFrame(
        [
            {"comparison": key, **value}
            for key, value in metrics["comparisons"].items()
            if value is not None
        ]
    ).to_csv(output_dir / "metrics.csv", index=False)
    (output_dir / "run.yaml").write_text(
        "\n".join(
            [
                "run:",
                f'  id: "{dataset_name}_{model_name.lower().replace(" ", "_")}_scgraph_ontology"',
                '  result_type: "scgraph_ontology_preservation"',
                f'  dataset: "{dataset_name}"',
                f'  model: "{model_name}"',
                f'  source_adata: "{adata_path}"',
                f'  embedding_file: "{embedding_file}"',
                f'  metrics_json: "{output_dir / "metrics.json"}"',
                f'  method_variant: "{method_variant}"',
                '  tracked_table: "pending"',
                "",
            ]
        ),
        encoding="utf-8",
    )
    return metrics
