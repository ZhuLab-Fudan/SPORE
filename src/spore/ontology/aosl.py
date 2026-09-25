"""Asymmetric Ontology Soft Labels (AOSL) for Cell Ontology classes.

The ontology graph is directed from child to parent. Cost rows are indexed by
the true class and columns by the candidate prediction class.
"""

from __future__ import annotations

import hashlib
import json
import math
import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from spore.ontology.metrics import build_child_matrix

RDF_ABOUT = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}about"
RDF_RESOURCE = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}resource"
RDFS_SUBCLASS = "{http://www.w3.org/2000/01/rdf-schema#}subClassOf"
OWL_CLASS = "{http://www.w3.org/2002/07/owl#}Class"
ALT_ID_TAGS = {
    "{http://www.geneontology.org/formats/oboInOwl#}hasAlternativeId",
    "{http://www.geneontology.org/formats/oboInOwl#}hasDbXref",
}


def normalize_cl_id(value: Any) -> str:
    """Normalize common Cell Ontology URI and CURIE forms."""
    text = str(value).strip()
    if text.startswith("http://purl.obolibrary.org/obo/"):
        text = text.rsplit("/", 1)[-1]
    if text.startswith("CL_"):
        return text.replace("_", ":", 1)
    return text


def _is_cl(value: str) -> bool:
    return "/CL_" in value or value.startswith("CL:") or value.startswith("CL_")


def parse_is_a_owl(path: Path) -> tuple[dict[str, set[str]], dict[str, str]]:
    """Parse canonical child->parent edges and alternative-ID mappings."""
    graph: dict[str, set[str]] = {}
    alt_to_canonical: dict[str, str] = {}
    for _, elem in ET.iterparse(path, events=("end",)):
        if elem.tag != OWL_CLASS:
            continue
        about = elem.attrib.get(RDF_ABOUT)
        if not about or not _is_cl(about):
            elem.clear()
            continue
        child = normalize_cl_id(about)
        graph.setdefault(child, set())
        for sub in elem:
            if sub.tag == RDFS_SUBCLASS:
                resource = sub.attrib.get(RDF_RESOURCE)
                if resource and _is_cl(resource):
                    parent = normalize_cl_id(resource)
                    graph.setdefault(parent, set())
                    graph[child].add(parent)
            elif sub.tag in ALT_ID_TAGS and sub.text and _is_cl(sub.text):
                alt_to_canonical[normalize_cl_id(sub.text)] = child
        elem.clear()
    return transitive_reduction(graph), alt_to_canonical


def transitive_reduction(graph: dict[str, set[str]]) -> dict[str, set[str]]:
    """Remove direct edges implied by another path, preserving reachability."""
    indegree = {node: 0 for node in graph}
    for parents in graph.values():
        for parent in parents:
            indegree[parent] = indegree.get(parent, 0) + 1
    queue = deque(node for node, degree in indegree.items() if degree == 0)
    topo: list[str] = []
    while queue:
        node = queue.popleft()
        topo.append(node)
        for parent in graph.get(node, set()):
            indegree[parent] -= 1
            if indegree[parent] == 0:
                queue.append(parent)
    if len(topo) != len(indegree):
        raise ValueError("Cell Ontology is_a graph contains a cycle")

    reachable: dict[str, set[str]] = {node: set() for node in graph}
    for node in reversed(topo):
        for parent in graph.get(node, set()):
            reachable[node].add(parent)
            reachable[node].update(reachable[parent])

    reduced: dict[str, set[str]] = {}
    for node, parents in graph.items():
        keep: set[str] = set()
        for parent in parents:
            if not any(parent in reachable[other] for other in parents if other != parent):
                keep.add(parent)
        reduced[node] = keep
    return reduced


def upward_distances(graph: dict[str, set[str]], node: str) -> dict[str, int]:
    """Return shortest child-to-parent distances, including the node itself."""
    distances = {node: 0}
    queue: deque[str] = deque([node])
    while queue:
        current = queue.popleft()
        for parent in graph.get(current, set()):
            if parent not in distances:
                distances[parent] = distances[current] + 1
                queue.append(parent)
    return distances


def build_asymmetric_cost_matrix(
    graph: dict[str, set[str]], class_ids: list[str], beta: float
) -> np.ndarray:
    """Build ``cost[true_class, candidate_class]`` from the AOSL formula."""
    if not 0.0 <= beta <= 1.0:
        raise ValueError("beta must be in [0, 1]")
    distances = {node: upward_distances(graph, node) for node in class_ids}
    cost = np.zeros((len(class_ids), len(class_ids)), dtype=np.float32)
    for y_idx, true_id in enumerate(class_ids):
        true_dist = distances[true_id]
        for v_idx, candidate_id in enumerate(class_ids):
            candidate_dist = distances[candidate_id]
            common = set(true_dist).intersection(candidate_dist)
            if not common:
                raise ValueError(f"No common ancestor for true={true_id}, candidate={candidate_id}")
            cost[y_idx, v_idx] = min(
                beta * candidate_dist[ancestor] + true_dist[ancestor]
                for ancestor in common
            )
    return cost


def cost_to_soft_targets(cost: np.ndarray, tau: float) -> np.ndarray:
    """Convert each true-class cost row to a numerically stable distribution."""
    if tau <= 0:
        raise ValueError("tau must be positive")
    logits = -np.asarray(cost, dtype=np.float64) / tau
    logits -= logits.max(axis=1, keepdims=True)
    values = np.exp(logits)
    return (values / values.sum(axis=1, keepdims=True)).astype(np.float32)


def asymmetric_ontology_soft_label_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    soft_target_matrix: torch.Tensor,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute weighted or unweighted AOSL cross-entropy."""
    if logits.ndim != 2 or targets.ndim != 1:
        raise ValueError("logits must be [B, K] and targets must be [B]")
    if soft_target_matrix.shape != (logits.shape[1], logits.shape[1]):
        raise ValueError("soft_target_matrix must have shape [K, K]")
    log_probs = F.log_softmax(logits, dim=-1)
    per_sample = -(soft_target_matrix[targets] * log_probs).sum(dim=-1)
    if class_weights is None:
        return per_sample.mean()
    weights = class_weights[targets]
    return (per_sample * weights).sum() / weights.sum().clamp_min(1e-12)


def build_aosl_artifacts(
    ontology_path: Path,
    class_ids: list[str],
    beta: float,
    tau: float,
    output_dir: Path,
    relationship_path: Path | None = None,
) -> dict[str, Any]:
    """Build and persist the cost/soft-target matrices for one run."""
    graph, alt_ids = parse_is_a_owl(ontology_path)
    if relationship_path is not None:
        relationships = json.loads(relationship_path.read_text(encoding="utf-8"))
        if not isinstance(relationships, list):
            raise ValueError(f"{relationship_path} must contain a list of relationship records")
        for record in relationships:
            if not isinstance(record, dict) or "id" not in record or "pId" not in record:
                continue
            child = normalize_cl_id(record["id"])
            parent = normalize_cl_id(record["pId"])
            if child.startswith("CL:") and parent.startswith("CL:"):
                graph.setdefault(child, set()).add(parent)
                graph.setdefault(parent, set())
        graph = transitive_reduction(graph)
    canonical = [alt_ids.get(normalize_cl_id(label), normalize_cl_id(label)) for label in class_ids]
    missing = [label for label in canonical if label not in graph]
    if missing:
        raise ValueError(f"Labels missing from Cell Ontology: {missing[:20]}")
    cost = build_asymmetric_cost_matrix(graph, canonical, beta)
    soft_targets = cost_to_soft_targets(cost, tau)
    child_matrix = build_child_matrix(graph, class_ids, alt_ids)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "ontology_cost.npy", cost)
    np.save(output_dir / "ontology_soft_targets.npy", soft_targets)
    np.save(output_dir / "ontology_child_matrix.npy", child_matrix)
    (output_dir / "ontology_class_ids.json").write_text(json.dumps(class_ids, indent=2), encoding="utf-8")
    digest = hashlib.sha256(ontology_path.read_bytes()).hexdigest()
    metadata = {
        "ontology_file": str(ontology_path),
        "ontology_sha256": digest,
        "relationship_file": str(relationship_path) if relationship_path else None,
        "relations_used": ["is_a"],
        "edge_direction": "child_to_parent",
        "transitive_reduction": True,
        "n_graph_nodes": len(graph),
        "n_graph_edges": sum(len(parents) for parents in graph.values()),
        "class_ids": class_ids,
        "canonical_class_ids": canonical,
        "beta": beta,
        "tau": tau,
    }
    (output_dir / "ontology_build_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {"cost": cost, "soft_targets": soft_targets, "metadata": metadata}
