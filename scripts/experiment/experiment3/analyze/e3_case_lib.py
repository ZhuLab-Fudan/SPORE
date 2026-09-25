"""Shared library for the E3 case-study (direct cell annotation zoom-in).

Implements the 5-way ontology error taxonomy and the performance-blind
candidate gate from docs/goals/2026-09-18_e3_case_study.md.  Every ontology
relationship below is derived from the same frozen CL contract artifact
(/tmp/cl-latest.owl, sha 1fa30560…) used by the E3.1 collector, via the same
primitives (parse_is_a_owl / canonicalize_ontology_id / ancestor_closure).
"""

from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from collections import Counter, deque, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(".")
RUN_ROOT = REPO / "results/runs/experiment3/cell_case_study_20260918"
STAGING = RUN_ROOT / "staging"
OWL_PATH = Path("/tmp/cl-latest.owl")
PACKAGE_PRED = (
    REPO
    / "results/runs/experiment3/bounded_ood_metrics_20260903/post2023_tf_sapiens_ontology_pt/predictions.csv"
)
MANIFEST_DIR = REPO / "results/runs/experiment3/lts_ood_balanced_post2023_manifest_20260902"

# Trial order per the goal doc §5 (performance-blind structural ordering).
STUDY_REGISTRY = {
    "lbcl": {
        "study_key": "doi:10.1016/j.ccell.2025.06.002",
        "name": "Single cell atlas of large B-cell lymphoma",
        "slug": None,  # filled by slug() below
        "expected_n": 1000,
        "order": 1,
    },
    "crc_liver_mets": {
        "study_key": "doi:10.1186/s12943-025-02430-7",
        "name": "CRC liver metastasis atlas (natural multiomic profiling)",
        "slug": None,
        "expected_n": 1000,
        "order": 2,
    },
    "kidney_obstruction": {
        "study_key": "doi:10.1038/s41467-025-59997-4",
        "name": "Ureteral obstruction kidney atlas",
        "slug": None,
        "expected_n": 1000,
        "order": 3,
    },
    "intestine_chip": {
        "study_key": "doi:10.1016/j.celrep.2024.114247",
        "name": "iPSC-derived small intestine-on-chip",
        "slug": None,
        "expected_n": 750,
        "order": 4,
    },
    "fetal_retina": {
        "study_key": "doi:10.1038/s41467-024-50853-5",
        "name": "Fetal retina multiome atlas",
        "slug": None,
        "expected_n": 750,
        "order": 5,
    },
}
EXCLUDED = [
    {
        "study_key": "doi:10.1016/j.isci.2024.111337",
        "name": "Focal cortical dysplasia",
        "reason": "brain: excluded by PI decision (annotation vocabulary chaos)",
    },
    {
        "study_key": "doi:10.1016/j.neuron.2024.05.013",
        "name": "Aging/sex neurons (BA46)",
        "reason": "brain",
    },
    {
        "study_key": "doi:10.1038/s41586-024-07234-1",
        "name": "First-trimester neurodevelopment",
        "reason": "brain",
    },
    {
        "study_key": "doi:10.1038/s41586-024-08351-7",
        "name": "Neocortex atlas",
        "reason": "brain",
    },
    {
        "study_key": "doi:10.1038/s41588-025-02083-8",
        "name": "Postnatal brain development",
        "reason": "brain",
    },
    {
        "study_key": "doi:10.1101/2024.11.01.621259",
        "name": "Archived tumor Visium/GeoMx",
        "reason": "spatial technologies (Visium/GeoMx): mismatched with the 'new scRNA-seq study' deployment framing",
    },
]


def slug(study_key: str) -> str:
    """Shard-directory slug = sha256(study_key)[:12] (sporebench convention)."""
    return hashlib.sha256(study_key.encode()).hexdigest()[:12]


for _sid, _meta in STUDY_REGISTRY.items():
    _meta["slug"] = slug(_meta["study_key"])


def load_ontology() -> tuple[dict[str, set[str]], dict[str, str], dict[str, str]]:
    """Return (child->parent reduced graph, alt_id->canonical, replacements).

    Mirrors the collector: parse_is_a_owl for the graph, parse_ontology_contract
    for obsolete replacements.  Raises if the local OWL sha ever drifts from the
    frozen E3.1 contract (1fa30560…).
    """
    import sys

    sys.path.insert(0, str(REPO / "src"))
    from spore.ontology.aosl import parse_is_a_owl
    from spore.tasks.cell_type.annotation import parse_ontology_contract

    digest = hashlib.sha256(OWL_PATH.read_bytes()).hexdigest()
    expected = "1fa30560eee5e1e9e6143d91aef55c0406ba586206d35567a2d844b4b6a6d399"
    if digest != expected:
        raise RuntimeError(
            f"ontology drift: {OWL_PATH} sha {digest} != frozen contract {expected}"
        )
    graph, aliases = parse_is_a_owl(OWL_PATH)
    contract = parse_ontology_contract(OWL_PATH)
    return graph, aliases, contract.replacements


def id2name() -> dict[str, str]:
    """rdfs:label only (no synonyms) for CL ids in the contract OWL."""
    RDF_ABOUT = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}about"
    RDFS_LABEL = "{http://www.w3.org/2000/01/rdf-schema#}label"
    OWL_CLASS = "{http://www.w3.org/2002/07/owl#}Class"
    from spore.ontology.aosl import normalize_cl_id

    names: dict[str, str] = {}
    for _, elem in ET.iterparse(OWL_PATH, events=("end",)):
        if elem.tag != OWL_CLASS:
            continue
        about = elem.attrib.get(RDF_ABOUT, "")
        if "/CL_" not in about and not about.startswith(("CL:", "CL_")):
            elem.clear()
            continue
        cl_id = normalize_cl_id(about)
        for child in elem:
            if child.tag == RDFS_LABEL and child.text:
                names[cl_id] = child.text.strip()
        elem.clear()
    return names


def canonicalize(cl_id: str, ctx: dict, role: str) -> str:
    import sys

    sys.path.insert(0, str(REPO / "src"))
    from spore.tasks.cell_type.annotation import canonicalize_ontology_id

    return canonicalize_ontology_id(
        cl_id,
        ctx["graph"],
        ctx["aliases"],
        ctx["replacements"],
        ctx["obsolete_ids"],
        role=role,
    )[0]


def ontology_context() -> dict:
    import sys

    sys.path.insert(0, str(REPO / "src"))
    from spore.tasks.cell_type.annotation import parse_ontology_contract

    graph, aliases, _ = load_ontology()
    contract = parse_ontology_contract(OWL_PATH)
    return {
        "graph": graph,
        "aliases": aliases,
        "replacements": contract.replacements,
        "obsolete_ids": contract.obsolete_ids,
    }


CLASSIFY = ["exact", "descendant", "ancestor", "sibling", "unrelated"]


def classify_pair(true_id: str, pred_id: str, ctx: dict) -> tuple[str, dict]:
    """5-way ontology error taxonomy (goal doc §7).

    exact: t == p; descendant: pred is a descendant of true (compatible,
    more specific); ancestor: pred is an ancestor of true (less specific);
    sibling: share >=1 direct is_a parent in the transitive-reduced graph;
    unrelated: everything else.  Extra lateral info returned for CSV detail.
    """
    import sys

    sys.path.insert(0, str(REPO / "src"))
    from spore.ontology.aosl import upward_distances
    from spore.ontology.metrics import ancestor_closure

    graph = ctx["graph"]
    t = canonicalize(true_id, ctx, "true")
    p = canonicalize(pred_id, ctx, "prediction")
    if t == p:
        kind = "exact"
    elif t in ancestor_closure(graph, p):
        kind = "descendant"
    elif p in ancestor_closure(graph, t):
        kind = "ancestor"
    elif graph.get(t, set()) & graph.get(p, set()):
        kind = "sibling"
    else:
        kind = "unrelated"
    t_dist, p_dist = upward_distances(graph, t), upward_distances(graph, p)
    shared = set(t_dist) & set(p_dist)
    lca = min(shared, key=lambda a: t_dist[a] + p_dist[a])
    info = {"canonical_true": t, "canonical_pred": p, "lca": lca,
            "lca_true_hops": t_dist[lca], "lca_pred_hops": p_dist[lca]}
    return kind, info


def branch_grouping(true_ids: list[str], ctx: dict) -> dict[str, str]:
    """Most-specific informative branch for each observed label.

    branch(label) = the closest ancestor (including the label itself) that is
    an ancestor of >=2 *observed* labels; isolated labels form their own
    singleton branch.  Deterministic: min hop distance, then max coverage.
    """
    import sys

    sys.path.insert(0, str(REPO / "src"))
    from spore.ontology.metrics import ancestor_closure

    observed = [canonicalize(i, ctx, "branch label") for i in set(true_ids)]
    closure = {lab: ancestor_closure(ctx["graph"], lab) for lab in observed}
    coverage: dict[str, int] = defaultdict(int)
    for lab in observed:
        for anc in closure[lab]:
            coverage[anc] += 1
    from spore.ontology.aosl import upward_distances

    branch: dict[str, str] = {}
    for lab in observed:
        dist = upward_distances(ctx["graph"], lab)  # includes self (0) + ancestors
        candidates = [a for a in dist if coverage.get(a, 0) >= 2]
        if not candidates:
            branch[lab] = lab
            continue
        best = min(candidates, key=lambda a: (dist[a], -coverage[a], a))
        branch[lab] = best
    return branch


def zoom_candidates(
    true_ids: list[str], ctx: dict, counts: dict[str, int],
    min_labels: int = 3, min_cells_per_label: int = 10, top_k: int = 3,
    max_hop: int = 4,
) -> list[dict]:
    """Candidate zoom lineages for the case-study panel C (metadata only).

    For every CL class that is an ancestor of any observed label (including the
    labels themselves), the candidate covers the observed labels in its
    descendant/equal set.  Eligibility: >=min_labels labels, each with
    >=min_cells_per_label reference cells; vertical span <= max_hop; and the
    candidate sits >=2 hops below the cell root (no root-level blanket
    classes).  Ranking is pre-registered as (max_hop asc [adjacent
    fine-grained subclasses first], n_labels desc, n_cells desc); ties broken
    by the ancestor id.  No prediction content is used anywhere.
    """
    from spore.ontology.metrics import ancestor_closure
    from spore.ontology.aosl import upward_distances

    observed_set = set(canonicalize(i, ctx, "zoom label") for i in set(true_ids))
    closure = {lab: ancestor_closure(ctx["graph"], lab) for lab in observed_set}
    covered_by: dict[str, list[str]] = defaultdict(list)
    for lab in observed_set:
        for anc in closure[lab]:
            covered_by[anc].append(lab)
    dist_cache: dict[str, dict[str, int]] = {}
    root_depth = {lab: (upward_distances(ctx["graph"], lab).get("CL:0000000"))
                  for lab in observed_set}
    candidates: list[dict] = []
    for anc, labels in covered_by.items():
        if len(labels) < min_labels:
            continue
        if any(counts.get(lab, 0) < min_cells_per_label for lab in labels):
            continue
        anc_depth = upward_distances(ctx["graph"], anc).get("CL:0000000")
        if anc_depth is None or anc_depth < 2:
            continue  # cell root or its immediate children: not a zoom lineage
        dists = []
        for lab in labels:
            if lab not in dist_cache:
                dist_cache[lab] = upward_distances(ctx["graph"], lab)
            dists.append(dist_cache[lab][anc])
        if max(dists) > max_hop:
            continue
        candidates.append({
            "ancestor": anc,
            "labels": sorted(labels),
            "n_labels": len(labels),
            "n_cells": int(sum(counts[lab] for lab in labels)),
            "sum_hop_distance": int(sum(dists)),
            "max_hop_distance": int(max(dists)),
        })
    candidates.sort(
        key=lambda c: (c["max_hop_distance"], -c["n_labels"],
                       -c["n_cells"], c["ancestor"])
    )
    return candidates[:top_k]


TOP_LEVEL_BRANCHES = [
    "CL:0000738",  # immune cell
    "CL:0000115",  # endothelial cell
    "CL:0000066",  # epithelial cell
    "CL:0000057",  # fibroblast
    "CL:0000187",  # muscle cell
    "CL:0002320",  # connective tissue cell
    "CL:0000540",  # neuron
    "CL:0000125",  # glial cell
]


def branch_panel_B(true_ids: list[str], ctx: dict) -> dict[str, str]:
    """Coarse top-level lineage grouping for the Panel B stacked bars.

    Each label maps to its shallowest (min-hop) ancestor among the canonical
    top-level branches; labels outside all branches map to themselves.
    """
    from spore.ontology.aosl import upward_distances

    observed = set(canonicalize(i, ctx, "panel B label") for i in set(true_ids))
    branch: dict[str, str] = {}
    for lab in observed:
        dist = upward_distances(ctx["graph"], lab)
        hits = [(d, b) for b in TOP_LEVEL_BRANCHES if (d := dist.get(b)) is not None]
        branch[lab] = min(hits, key=lambda hb: hb[0])[1] if hits else lab
    return branch


def study_query_package(study_key: str, expected_n: int) -> pd.DataFrame:
    df = pd.read_csv(PACKAGE_PRED)
    sub = df[df["study_key_manifest"] == study_key].copy()
    assert len(sub) == expected_n, f"package rows {len(sub)} != expected {expected_n}"
    assert sub["soma_joinid"].is_unique
    return sub


def staged_shards(study_id: str) -> list[Path]:
    base = STAGING / study_id / "inference_tf_sapiens"
    return sorted(base.glob("shard_*"))


def load_expression(study_id: str, genes: list[str]) -> pd.DataFrame:
    """Marker-matrix: index = cell (string soma_joinid), columns = gene symbols,
    values = log10(1 + CPM).  Only the requested genes are materialized."""
    import anndata as ad

    parts = []
    for shard in sorted((STAGING / study_id / "materialized").glob("shard_*_full")):
        a = ad.read_h5ad(shard / "raw_counts.h5ad")
        names = a.var["feature_name"].astype(str).reset_index(drop=True)
        keep_col = names.index[names.isin(genes)]
        sym_sub = names.iloc[keep_col]
        X = a.X[:, keep_col.to_numpy()]
        X = np.asarray(X.toarray()) if hasattr(X, "toarray") else np.asarray(X)
        totals = X.sum(axis=1, keepdims=True)
        cpm = X / np.maximum(totals, 1.0) * 1e4
        parts.append(pd.DataFrame(np.log10(1.0 + cpm),
                                  index=a.obs["soma_joinid"].astype(str),
                                  columns=list(sym_sub)))
    out = pd.concat(parts)
    return out.loc[:, ~out.columns.duplicated()]