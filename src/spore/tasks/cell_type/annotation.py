"""Frozen-prediction cell annotation and ontology scoring contracts."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from spore.ontology.aosl import normalize_cl_id
from spore.ontology.metrics import ancestor_closure, hierarchical_f1

RDF_ABOUT = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}about"
RDF_RESOURCE = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}resource"
RDFS_LABEL = "{http://www.w3.org/2000/01/rdf-schema#}label"
OWL_CLASS = "{http://www.w3.org/2002/07/owl#}Class"
OWL_ONTOLOGY = "{http://www.w3.org/2002/07/owl#}Ontology"
OWL_VERSION_IRI = "{http://www.w3.org/2002/07/owl#}versionIRI"
OWL_VERSION_INFO = "{http://www.w3.org/2002/07/owl#}versionInfo"
OWL_DEPRECATED = "{http://www.w3.org/2002/07/owl#}deprecated"
EXACT_SYNONYM = "{http://www.geneontology.org/formats/oboInOwl#}hasExactSynonym"
ALTERNATIVE_ID = "{http://www.geneontology.org/formats/oboInOwl#}hasAlternativeId"
REPLACED_BY = "{http://purl.obolibrary.org/obo/}IAO_0100001"


@dataclass(frozen=True)
class OntologyContract:
    """Frozen release and identifier-resolution contract for one CL artifact."""

    version_iri: str
    version_info: str
    alternative_ids: dict[str, str]
    obsolete_ids: frozenset[str]
    replacements: dict[str, str]


def parse_ontology_contract(path: Path) -> OntologyContract:
    """Read release metadata, alt IDs, and unambiguous obsolete replacements."""
    version_iri = ""
    version_info = ""
    alternative_ids: dict[str, str] = {}
    obsolete_ids: set[str] = set()
    replacement_sets: dict[str, set[str]] = defaultdict(set)
    for _, element in ET.iterparse(path, events=("end",)):
        if element.tag == OWL_ONTOLOGY:
            for child in element:
                if child.tag == OWL_VERSION_IRI:
                    version_iri = child.attrib.get(RDF_RESOURCE, "")
                elif child.tag == OWL_VERSION_INFO and child.text:
                    version_info = child.text.strip()
            element.clear()
            continue
        if element.tag != OWL_CLASS:
            continue
        about = element.attrib.get(RDF_ABOUT, "")
        if "/CL_" not in about and not about.startswith(("CL:", "CL_")):
            element.clear()
            continue
        canonical = normalize_cl_id(about)
        for child in element:
            if child.tag == ALTERNATIVE_ID and child.text:
                alternative_ids[normalize_cl_id(child.text)] = canonical
            elif child.tag == OWL_DEPRECATED and (child.text or "").strip().casefold() == "true":
                obsolete_ids.add(canonical)
            elif child.tag == REPLACED_BY:
                resource = child.attrib.get(RDF_RESOURCE, "")
                if "/CL_" in resource or resource.startswith(("CL:", "CL_")):
                    replacement_sets[canonical].add(normalize_cl_id(resource))
        element.clear()
    ambiguous = {key: values for key, values in replacement_sets.items() if len(values) > 1}
    if ambiguous:
        raise ValueError(f"ambiguous obsolete CL replacements: {ambiguous}")
    return OntologyContract(
        version_iri=version_iri,
        version_info=version_info,
        alternative_ids=alternative_ids,
        obsolete_ids=frozenset(obsolete_ids),
        replacements={key: next(iter(values)) for key, values in replacement_sets.items()},
    )


def canonicalize_ontology_id(
    value: str,
    graph: dict[str, set[str]],
    aliases: dict[str, str],
    replacements: dict[str, str] | None = None,
    obsolete_ids: frozenset[str] | set[str] = frozenset(),
    role: str = "label",
) -> tuple[str, str]:
    """Resolve one CL ID and fail explicitly when its ontology status is unusable."""
    original = normalize_cl_id(value)
    canonical = aliases.get(original, original)
    status = "alt_id" if canonical != original else "canonical"
    replacements = replacements or {}
    visited: set[str] = set()
    while canonical in obsolete_ids:
        if canonical in visited:
            raise ValueError(f"{role} {original}: cyclic obsolete replacement at {canonical}")
        visited.add(canonical)
        replacement = replacements.get(canonical)
        if replacement is None:
            raise ValueError(f"{role} {original}: obsolete CL ID {canonical} has no CL replacement")
        canonical = aliases.get(replacement, replacement)
        status = "obsolete_replaced"
    if canonical not in graph:
        raise ValueError(f"{role} {original}: unmapped CL ID after canonicalization ({canonical})")
    return canonical, status


def upward_distances(graph: dict[str, set[str]], node: str) -> dict[str, int]:
    """Return minimum unweighted child-to-ancestor hops, including self."""
    distances = {node: 0}
    queue: deque[str] = deque([node])
    while queue:
        current = queue.popleft()
        for parent in graph.get(current, set()):
            if parent not in distances:
                distances[parent] = distances[current] + 1
                queue.append(parent)
    return distances


def lcad_error_distances(
    y_true: list[str],
    y_pred: list[str],
    graph: dict[str, set[str]],
    aliases: dict[str, str],
    replacements: dict[str, str] | None = None,
    obsolete_ids: frozenset[str] | set[str] = frozenset(),
) -> tuple[list[int | None], dict[str, Any]]:
    """Compute ground-truth specificity loss for every strict-label error.

    Exact matches receive ``None`` and are excluded from the conditional mean.
    A strict error whose prediction is a descendant of the truth receives zero
    and remains in the denominator.
    """
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("predictions must be non-empty and aligned")
    true: list[str] = []
    pred: list[str] = []
    resolution_counts: dict[str, int] = defaultdict(int)
    for role, values, target in (("true", y_true, true), ("prediction", y_pred, pred)):
        for value in values:
            canonical, status = canonicalize_ontology_id(
                value, graph, aliases, replacements, obsolete_ids, role=role
            )
            target.append(canonical)
            resolution_counts[f"{role}_{status}"] += 1

    distance_cache: dict[str, dict[str, int]] = {}

    def distances(node: str) -> dict[str, int]:
        if node not in distance_cache:
            distance_cache[node] = upward_distances(graph, node)
        return distance_cache[node]

    per_cell: list[int | None] = []
    errors: list[int] = []
    for truth, guess in zip(true, pred):
        if truth == guess:
            per_cell.append(None)
            continue
        truth_distances = distances(truth)
        shared = set(truth_distances).intersection(distances(guess))
        if not shared:
            raise ValueError(f"no shared CL ancestor for true={truth}, prediction={guess}")
        # Deterministic over every shared ancestor; no arbitrary DAG LCA choice.
        loss = min(truth_distances[ancestor] for ancestor in shared)
        per_cell.append(loss)
        errors.append(loss)
    report: dict[str, Any] = {
        "lcad_error": float(np.mean(errors)) if errors else None,
        "lcad_error_count": len(errors),
        "lcad_zero_loss_error_count": sum(distance == 0 for distance in errors),
        "lcad_status": "computed" if errors else "undefined_no_strict_errors",
        "ontology_id_resolution_counts": dict(sorted(resolution_counts.items())),
    }
    return per_cell, report


def ontology_names(path: Path) -> dict[str, set[str]]:
    """Return case-insensitive Cell Ontology labels/synonyms to CL IDs."""
    names: dict[str, set[str]] = defaultdict(set)
    for _, element in ET.iterparse(path, events=("end",)):
        if element.tag != OWL_CLASS:
            continue
        about = element.attrib.get(RDF_ABOUT, "")
        if "/CL_" not in about and not about.startswith(("CL:", "CL_")):
            element.clear()
            continue
        cl_id = normalize_cl_id(about)
        for child in element:
            if child.tag in {RDFS_LABEL, EXACT_SYNONYM} and child.text:
                names[child.text.strip().casefold()].add(cl_id)
        element.clear()
    return dict(names)


def resolve_label_names(
    labels: list[str],
    names: dict[str, set[str]],
    overrides: dict[str, str] | None = None,
) -> dict[str, str]:
    """Resolve every classifier label, failing on missing or ambiguous names."""
    overrides = overrides or {}
    resolved: dict[str, str] = {}
    errors: list[str] = []
    for label in labels:
        if label in overrides:
            resolved[label] = normalize_cl_id(overrides[label])
            continue
        candidates = names.get(label.casefold(), set())
        if len(candidates) != 1:
            errors.append(f"{label!r}: {sorted(candidates)}")
        else:
            resolved[label] = next(iter(candidates))
    if errors:
        raise ValueError("unresolved/ambiguous ontology labels: " + "; ".join(errors))
    return resolved


def descendant_compatible(
    true_id: str,
    pred_id: str,
    graph: dict[str, set[str]],
    aliases: dict[str, str],
) -> bool:
    """Accept an exact or descendant prediction for the stated true label."""
    true_id = aliases.get(normalize_cl_id(true_id), normalize_cl_id(true_id))
    pred_id = aliases.get(normalize_cl_id(pred_id), normalize_cl_id(pred_id))
    return true_id in ancestor_closure(graph, pred_id)


def score_predictions(
    y_true: list[str],
    y_pred: list[str],
    target_labels: list[str],
    graph: dict[str, set[str]],
    aliases: dict[str, str],
    replacements: dict[str, str] | None = None,
    obsolete_ids: frozenset[str] | set[str] = frozenset(),
) -> dict[str, Any]:
    """Score one saved prediction set under the Experiment 3 metric contract."""
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("predictions must be non-empty and aligned")
    canonical = lambda value, role: canonicalize_ontology_id(
        value, graph, aliases, replacements, obsolete_ids, role=role
    )[0]
    true = [canonical(value, "true") for value in y_true]
    pred = [canonical(value, "prediction") for value in y_pred]
    labels = [canonical(value, "target label") for value in target_labels]
    corrected = [
        truth if descendant_compatible(truth, guess, graph, aliases) else guess
        for truth, guess in zip(true, pred)
    ]
    hierarchy = hierarchical_f1(true, pred, graph, aliases)
    _, lcad = lcad_error_distances(
        y_true, y_pred, graph, aliases, replacements=replacements, obsolete_ids=obsolete_ids
    )
    return {
        "ontology_corrected_accuracy": float(accuracy_score(true, corrected)),
        "ontology_corrected_macro_f1": float(
            f1_score(true, corrected, labels=labels, average="macro", zero_division=0)
        ),
        "hierarchical_precision": hierarchy["hierarchical_precision"],
        "hierarchical_recall": hierarchy["hierarchical_recall"],
        "hierarchical_f1": hierarchy["hierarchical_f1"],
        "strict_accuracy": float(accuracy_score(true, pred)),
        "strict_macro_f1": float(
            f1_score(true, pred, labels=labels, average="macro", zero_division=0)
        ),
        "strict_weighted_f1": float(
            f1_score(true, pred, labels=labels, average="weighted", zero_division=0)
        ),
        "strict_balanced_accuracy": float(balanced_accuracy_score(true, pred)),
        "accepted_count": int(np.sum(np.asarray(true) == np.asarray(corrected))),
        **lcad,
    }
