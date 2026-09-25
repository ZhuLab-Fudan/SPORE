"""Shared library for the E3.2 neuro case study (unseen multi-region brain atlas).

A NEW case line, pre-registered in docs/goals/2026-09-18_e3_neuro_case_study.md;
the LBCL case (e3_case_lib.py) stays untouched.  Same frozen CL contract, same
5-way taxonomy, same lock-before-read discipline; what differs is the
downstream question: does target-free direct annotation support
region-resolved composition analysis on an unseen brain atlas?

The region column and donor column are external biological metadata (Census
manifest), never used to select the candidate by performance.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from e3_case_lib import (  # reused frozen-contract primitives, read-only
    MANIFEST_DIR,
    PACKAGE_PRED,
    REPO,
    canonicalize,
    classify_pair,
    id2name,
    ontology_context,
)
from spore.ontology.metrics import ancestor_closure

RUN_ROOT = REPO / "results/runs/experiment3/neuro_case_study_20260918"
STAGING = RUN_ROOT / "staging"
RECEIPT = RUN_ROOT / "neuro_case_selection_receipt.json"

# Priority ordering per the goal doc §2 (metadata only; tier 1 first).
NEURO_STUDY_REGISTRY = {
    "devneocortex": {
        "study_key": "doi:10.1038/s41586-024-08351-7",
        "name": "Developing human neocortex (Nature 2024)",
        "tier": 1,
        "tier_note": "multi-region cortex: BA17(V1)/BA9/BA10, 27 donors, single assay, rich EN/IN subclasses",
        "order": 1,
        "expected_n": 1000,
    },
    "fcd": {
        "study_key": "doi:10.1016/j.isci.2024.111337",
        "name": "Focal cortical dysplasia (iScience 2024)",
        "tier": 2,
        "tier_note": "disease axis FCD-vs-normal; no excitatory subclasses",
        "order": 2,
        "expected_n": 1000,
    },
    "aging_sex_ba46": {
        "study_key": "doi:10.1016/j.neuron.2024.05.013",
        "name": "Aging/sex single-region BA46 (Neuron 2024)",
        "tier": 4,
        "tier_note": "single region; mixed assay (10x multiome + mCT-seq); state axis age/sex",
        "order": 3,
        "expected_n": 1000,
    },
    "postnatal_dev": {
        "study_key": "doi:10.1038/s41588-025-02083-8",
        "name": "Postnatal brain development (Nat Genet 2025)",
        "tier": 3,
        "tier_note": "developmental; 4 regions but no neuronal subclasses",
        "order": 4,
        "expected_n": 1000,
    },
    "first_trim_neuro": {
        "study_key": "doi:10.1038/s41586-024-07234-1",
        "name": "First-trimester neurodevelopment (Nature 2024)",
        "tier": 3,
        "tier_note": "developmental; coarse region labels only, no neuronal subclasses",
        "order": 5,
        "expected_n": 1000,
    },
}

# Fine Brodmann regions (exact manifest `tissue` strings; the study's own
# anatomical labels).  Coarse-region cells are recorded but excluded from the
# region-resolved panel (mixed granularity would dilute the contrast).
FINE_REGIONS = {
    "BA17 (V1)": "Brodmann (1909) area 17",
    "BA9": "Brodmann (1909) area 9",
    "BA10": "Brodmann (1909) area 10",
}
COARSE_REGIONS = {  # for audit-reporting only; not part of the composition panel
    "prefrontal cortex (coarse)": "prefrontal cortex",
    "visual cortex (coarse)": "visual cortex",
    "neocortex (coarse)": "neocortex",
    "telencephalon": "telencephalon",
    "forebrain": "forebrain",
}

# Family anchors for panel 2 (excitatory / inhibitory / glia).  Order matters:
# check neuronal families before the glial one (glial is disjoint anyway).
FAMILY_ANCHORS = {
    "excitatory": "CL:0000679",  # glutamatergic neuron
    "inhibitory": "CL:0000099",  # GABAergic neuron
    "glia": "CL:0000125",        # glial cell
}


def slug(study_key: str) -> str:
    return hashlib.sha256(study_key.encode()).hexdigest()[:12]


for _sid, _meta in NEURO_STUDY_REGISTRY.items():
    _meta["slug"] = slug(_meta["study_key"])


def manifest_rows(study_id: str) -> pd.DataFrame:
    meta = NEURO_STUDY_REGISTRY[study_id]
    cells = pd.read_parquet(MANIFEST_DIR / "ood_cells.parquet")
    sub = cells[cells["study_key"] == meta["study_key"]].copy()
    assert len(sub) == meta["expected_n"], (len(sub), meta["expected_n"])
    return sub


def package_ids_true(study_id: str) -> pd.DataFrame:
    """Package rows with ids + study reference labels ONLY.

    `pred_cl` is deliberately not loaded: the gate must never see a
    prediction value (lock-before-read).
    """
    meta = NEURO_STUDY_REGISTRY[study_id]
    df = pd.read_csv(
        PACKAGE_PRED,
        usecols=["soma_joinid", "study_key_manifest", "true_cl"],
    )
    sub = df[df["study_key_manifest"] == meta["study_key"]].copy()
    return sub


def family_of(canonical_cl_id: str, ctx: dict) -> str | None:
    closure = ancestor_closure(ctx["graph"], canonical_cl_id)
    for family, anc in FAMILY_ANCHORS.items():
        if anc in closure:
            return family
    return None


def fine_region_of(tissue: str) -> str | None:
    for region, raw in FINE_REGIONS.items():
        if tissue == raw:
            return region
    return None


def js_distance(u: np.ndarray, v: np.ndarray) -> float:
    """Jensen-Shannon distance (0..1) between two normalized distributions."""
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    su, sv = u / max(u.sum(), 1e-12), v / max(v.sum(), 1e-12)
    m = 0.5 * (su + sv)
    klu = np.sum(np.where(su > 0, su * np.log(np.maximum(su, 1e-12) / m), 0.0))
    klv = np.sum(np.where(sv > 0, sv * np.log(np.maximum(sv, 1e-12) / m), 0.0))
    return float(np.sqrt(max(0.5 * (klu + klv), 0.0)))


def gate_checks(study_id: str, ctx: dict):
    meta = NEURO_STUDY_REGISTRY[study_id]
    checks: list[dict] = []
    artifacts: dict = {}

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    # ---- G1: package rows for this study (ids + reference labels only) ----
    try:
        package = package_ids_true(study_id)
        ok = (len(package) == meta["expected_n"]
              and package["soma_joinid"].is_unique)
        add("G1_package_rows", ok,
            f"{len(package)} rows, unique ids={'yes' if ok else 'no'}")
    except Exception as exc:  # noqa: BLE001
        add("G1_package_rows", False, str(exc))
        return checks, artifacts

    # ---- manifest metadata ----
    try:
        cells = manifest_rows(study_id)
    except Exception as exc:  # noqa: BLE001
        add("G1b_manifest_rows", False, str(exc))
        return checks, artifacts
    add("G1b_manifest_rows", True, f"{len(cells)} manifest rows")
    tissues = cells["tissue"].astype(str)
    donors = cells["donor_id"].astype(str)

    # ---- G2: >=2 fine anatomical regions, each >=100 cells ----
    fine_counts = {r: int((tissues == raw).sum()) for r, raw in FINE_REGIONS.items()}
    fine_regions_ok = sorted(r for r, n in fine_counts.items() if n >= 100)
    coarse_counts = Counter(
        t for t in tissues.unique() if t in COARSE_REGIONS.values())
    add("G2_fine_regions", len(fine_regions_ok) >= 2,
        f"fine regions >=100 cells: {fine_regions_ok} ({fine_counts}); "
        f"coarse-region cells: {dict(coarse_counts)}")

    # ---- G3: donor coverage: >=2 fine regions with >=5 donors each, and
    #      >=2 donors paired across two fine regions ----
    region_masks = {r: (tissues == raw).to_numpy() for r, raw in FINE_REGIONS.items()}
    n_donors_per_region = {r: int(donors[m].nunique()) for r, m in region_masks.items()}
    well_covered = sorted(r for r, n in n_donors_per_region.items() if n >= 5)
    pairings: dict[str, int] = {}
    for r1, m1 in region_masks.items():
        for r2, m2 in region_masks.items():
            if r1 >= r2:
                continue
            pairings[f"{r2}-{r1}"] = int(len(set(donors[m1]) & set(donors[m2])))
    paired_multi = {k: v for k, v in pairings.items() if v >= 2}
    add("G3_donor_coverage", len(well_covered) >= 2 and bool(paired_multi),
        f"donors per region {n_donors_per_region}; regions >=5 donors: {well_covered}; "
        f"paired-donor region pairs (>=2 shared donors): {paired_multi}")

    # ---- G4: single assay / single suspension / primary data ----
    assays = cells["assay"].astype(str).unique().tolist()
    susp = cells["suspension_type"].astype(str).unique().tolist()
    primary = bool(cells["is_primary_data"].astype(str).eq("True").all())
    add("G4_assay_uniform",
        len(assays) == 1 and len(susp) == 1 and primary,
        f"assay={assays}, suspension={susp}, primary={primary}")

    # ---- G5: label richness: >=2 excitatory + >=2 inhibitory subclasses ----
    fam_counter: Counter[str] = Counter()
    canonical_true: list[str] = []
    try:
        for v in package["true_cl"]:
            canonical_true.append(canonicalize(v, ctx, "true"))
    except Exception as exc:  # noqa: BLE001
        add("G5_label_richness", False, f"canonicalization failed before richness: {exc}")
        return checks, artifacts
    for cl_id in set(canonical_true):
        fam = family_of(cl_id, ctx)
        if fam:
            fam_counter[fam] += 1
    # generic neuron-level classes still count as their family, but the gate
    # demands *subclass* granularity, so require >=2 per neuronal family with
    # >=3 observed labels: L6b/NP/CT (+generic) for EN; 6 IN subclasses for IN.
    en_labs = [v for v in set(canonical_true)
               if family_of(v, ctx) == "excitatory"]
    in_labs = [v for v in set(canonical_true)
               if family_of(v, ctx) == "inhibitory"]
    ok5 = len(en_labs) >= 2 and len(in_labs) >= 2
    add("G5_label_richness", ok5,
        f"families {dict(fam_counter)}; excitatory labels {len(en_labs)} "
        f"({sorted(id2name().get(v, v) for v in en_labs)}); inhibitory labels "
        f"{len(in_labs)} ({sorted(id2name().get(v, v) for v in in_labs)})")

    # ---- G6: icon diseases -- none (region contrast must not be
    #      confounded by a disease axis) ----
    diseases = {k: int(v) for k, v in
            cells["disease"].astype(str).value_counts().items()}
    add("G6_no_disease_axis", len(diseases) == 1 and "normal" in diseases,
        f"disease={diseases}")

    # ---- G7: reference CL ids all canonicalize under the frozen contract
    #      (fail-closed; exceptions above would already have bounced) ----
    observed = sorted(set(canonical_true))
    add("G7_label_canonicalization", len(observed) >= 5,
        f"{len(observed)} unique canonical reference labels")

    artifacts.update({
        "fine_region_counts": fine_counts,
        "coarse_region_counts": {k: int(v) for k, v in coarse_counts.items()},
        "n_donors_per_region": n_donors_per_region,
        "paired_donor_counts": pairings,
        "assays": assays,
        "suspension": susp,
        "diseases": diseases,
        "n_donors_total": int(donors.nunique()),
        "observed_labels": observed,
        "label_counts": {
            id2name().get(v, v): int(Counter(canonical_true)[v]) for v in observed},
        "family_counts": dict(fam_counter),
    })
    return checks, artifacts


def load_receipt() -> dict:
    if RECEIPT.exists():
        import json

        return json.loads(RECEIPT.read_text(encoding="utf-8"))
    import json as _json
    return {
        "protocol": "docs/goals/2026-09-18_e3_neuro_case_study.md",
        "trial_rule": ("performance-blind structural gate, first-pass locks; "
                       "performance never participates in selection; predictions "
                       "may only be read after selection_locked_at"),
        "candidate_order": [
            NEURO_STUDY_REGISTRY[s]["name"]
            for s in sorted(NEURO_STUDY_REGISTRY, key=lambda s: NEURO_STUDY_REGISTRY[s]["order"])],
        "ordering_fields": ["multi-region cortex first", "disease/state axis second",
                            "developmental third", "single-region last",
                            "assay uniformity", "label richness", "paired donors"],
        "trials": [],
        "selection_locked_at": None,
        "selected_study": None,
    }