#!/usr/bin/env python3
"""Build the method/backbone by downstream-task evidence matrix.

The matrix is paper-facing but deliberately conservative: cells are populated
only from existing compact result tables. Missing entries remain explicit so
the table doubles as a coverage tracker.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from typing import Iterable


TASK_COLUMNS = [
    "cell_type",
    "scib_lite",
    "ontology",
    "cancer_finder",
    "drug_sensitivity",
    "gene_go",
    "gene_tissue",
    "ugrn",
    "perturbation_prediction",
]

MATRIX_TASK_COLUMNS = [
    "cell_type",
    "cancer_finder",
    "drug_sensitivity",
    "gene_go",
    "gene_tissue",
    "ugrn",
    "perturbation_prediction",
]
EXPERIMENT2_COLUMNS = ["method", "setting", "scib_lite", "ontology"]
EXPERIMENT3_COLUMNS = ["method", "setting", "cell_type"]
CSV_COLUMNS = ["method", "setting", *MATRIX_TASK_COLUMNS]

# The comprehensive row set is retained for method-specific tuning tables.
# The paper-facing matrix uses one explicitly selected PT representative per
# method, so no task column can silently select a different checkpoint.
MAIN_SELECTED_PT = {
    "Geneformer": "Geneformer ontology+context PT",
    "UCE": "UCE ontology+context PT",
    "TF-Sapiens": "TF-Sapiens full-FT post-train (flat CE)",
    "scCello": "scCello full-FT post-train",
    "TEDDY-G 70M": "TEDDY-G 70M full-FT post-train",
}

METHOD_TABLES = {
    "Geneformer": Path("results/tables/methods/geneformer/downstream_task_matrix"),
    "TF-Sapiens": Path("results/tables/methods/tf_sapiens/downstream_task_matrix"),
    "UCE": Path("results/tables/methods/uce/downstream_task_matrix"),
}

MARKDOWN_HEADERS = {
    "method": "Method",
    "setting": "Setting",
    "cell_type": "Cell type",
    "scib_lite": "scIB-lite",
    "ontology": "Ontology",
    "cancer_finder": "Cancer-Finder",
    "drug_sensitivity": "Drug sensitivity",
    "gene_go": "Gene-GO",
    "gene_tissue": "Gene-Tissue",
    "ugrn": "UGRN",
    "perturbation_prediction": "Perturbation prediction",
}

ROW_DISPLAY = {
    "scGPT frozen": ("scGPT", "frozen"),
    "Geneformer frozen": ("Geneformer", "frozen"),
    "Geneformer full-FT post-train": ("Geneformer", "flat CellPT"),
    "scFoundation frozen": ("scFoundation", "frozen"),
    "UCE frozen": ("UCE", "frozen"),
    "TF-Sapiens frozen": ("TF-Sapiens", "frozen"),
    "scTab supervised frozen (exploratory)": (
        "scTab supervised",
        "native cell-type head",
    ),
    "scCello frozen": ("scCello", "frozen"),
    "scCello full-FT post-train": ("scCello", "flat CellPT"),
    "TEDDY-G 70M frozen": ("TEDDY-G 70M", "frozen"),
    "TEDDY-G 70M full-FT post-train": (
        "TEDDY-G 70M",
        "flat CellPT",
    ),
    "UCE full-FT post-train (flat CE)": ("UCE", "full-FT flat CE"),
    "UCE context PT retry4": ("UCE", "context PT retry4"),
    "UCE ontology PT retry4": ("UCE", "ontology PT retry4"),
    "UCE ontology+context PT": ("UCE", "ontology classification + context PT"),
    "TF-Sapiens full-FT post-train (flat CE)": (
        "TF-Sapiens",
        "full-FT flat CE",
    ),
    "TF-Sapiens context PT retry4": ("TF-Sapiens", "context PT retry4"),
    "TF-Sapiens ontology PT retry4": ("TF-Sapiens", "ontology PT retry4"),
    "TF-Sapiens ontology+context PT retry5": (
        "TF-Sapiens",
        "ontology+context PT retry5",
    ),
    "Geneformer ontology PT (AOSL)": ("Geneformer", "ontology classification PT"),
    "Geneformer ontology+context PT": (
        "Geneformer",
        "ontology classification + context PT",
    ),
    "Geneformer Gene Semantic projector-only": (
        "Geneformer",
        "Gene Semantic projector-only",
    ),
    "Geneformer Spore (Cell+Context+Gene) PT": (
        "Geneformer",
        "Spore (Cell+Context+Gene) PT",
    ),
    "Expression baseline": ("Expression", "baseline"),
    "One-hot": ("One-hot", "non-scFM gene baseline"),
    "FRoGS-ArchS4": ("FRoGS-ArchS4", "non-scFM gene baseline"),
    "FRoGS-GO": ("FRoGS-GO", "non-scFM gene baseline"),
    "Raw/X expression": ("Raw/X expression", "non-scFM Cancer-Finder baseline"),
    "scVI normalized": ("scVI normalized", "non-scFM Cancer-Finder baseline"),
}

# Keep the main matrix readable: group each backbone and order its training
# settings from frozen transfer through increasingly structured post-training.
MAIN_ROW_ORDER = (
    "scGPT frozen",
    "Geneformer frozen",
    "Geneformer full-FT post-train",
    "Geneformer ontology PT (AOSL)",
    "Geneformer ontology+context PT",
    "Geneformer Gene Semantic projector-only",
    "Geneformer Spore (Cell+Context+Gene) PT",
    "scFoundation frozen",
    "UCE frozen",
    "UCE full-FT post-train (flat CE)",
    "UCE context PT retry4",
    "UCE ontology PT retry4",
    "UCE ontology+context PT",
    "TF-Sapiens frozen",
    "TF-Sapiens full-FT post-train (flat CE)",
    "TF-Sapiens context PT retry4",
    "TF-Sapiens ontology PT retry4",
    "TF-Sapiens ontology+context PT retry5",
    "scCello frozen",
    "scCello full-FT post-train",
    "TEDDY-G 70M frozen",
    "TEDDY-G 70M full-FT post-train",
    "Expression baseline",
    "One-hot",
    "FRoGS-ArchS4",
    "FRoGS-GO",
    "Raw/X expression",
    "scVI normalized",
)


def resolve_compact_path(path: Path) -> Path:
    """Resolve compact result files after the table hierarchy migration.

    Older code paths often refer to ``results/tables/<name>``.  The active
    layout keeps only the paper-facing baseline matrix at that root and stores
    supporting tables under task subdirectories.  Resolve by basename while
    deliberately ignoring archived files.
    """
    if path.exists():
        return path
    table_root = Path("results/tables")
    try:
        path.relative_to(table_root)
    except ValueError:
        return path
    candidates = [
        candidate
        for candidate in table_root.rglob(path.name)
        if "archive" not in candidate.relative_to(table_root).parts
    ]
    if not candidates:
        return path
    return sorted(candidates, key=lambda candidate: (len(candidate.parts), str(candidate)))[0]


def read_csv(path: Path) -> list[dict[str, str]]:
    path = resolve_compact_path(path)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_first_csv(*paths: Path) -> list[dict[str, str]]:
    for path in paths:
        rows = read_csv(path)
        if rows:
            return rows
    return []


def first_existing_path(*paths: Path) -> Path | None:
    for path in paths:
        resolved = resolve_compact_path(path)
        if resolved.exists():
            return resolved
    return None


def fmt(value: float | str | None, digits: int = 3) -> str:
    if value is None or value == "":
        return "—"
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            return value
    return f"{value:.{digits}f}"


def mean_column(rows: Iterable[dict[str, str]], column: str) -> float | None:
    values: list[float] = []
    for row in rows:
        raw = row.get(column, "")
        if raw == "":
            continue
        values.append(float(raw))
    return mean(values) if values else None


def blank_row(label: str) -> dict[str, str]:
    row = {"method_baseline": label}
    for task in TASK_COLUMNS:
        row[task] = "not run"
    return row


def add_scib(rows: list[dict[str, str]], table_rows: list[dict[str, str]]) -> None:
    label_map = {
        "Geneformer-12L": "Geneformer frozen",
        "scGPT-human": "scGPT frozen",
        "scCello": "scCello frozen",
        "TEDDY-G-70M": "TEDDY-G 70M frozen",
        "TF-Sapiens-frozen": "TF-Sapiens frozen",
        "scTab-supervised-exploratory": "scTab supervised frozen (exploratory)",
        "Geneformer-posttrain-full-seed37": "Geneformer full-FT post-train",
    }
    for src in table_rows:
        label = label_map.get(src.get("model_name", ""))
        if label:
            get_row(rows, label)["scib_lite"] = f"overall={fmt(src.get('overall'))}"


def add_frozen_celltype_probes(rows: list[dict[str, str]], table_rows: list[dict[str, str]]) -> None:
    artifact_map = {
        "scgpt_frozen_100k": "scGPT frozen",
        "teddy_g_70m_frozen_100k": "TEDDY-G 70M frozen",
        "transcriptformer_tf_sapiens_frozen_100k": "TF-Sapiens frozen",
        "scfoundation_frozen_100k_top5k": "scFoundation frozen",
        "uce_frozen_100k": "UCE frozen",
    }
    by_artifact: dict[str, list[dict[str, str]]] = {}
    for src in table_rows:
        if src.get("probe") == "mlp":
            by_artifact.setdefault(src.get("artifact", ""), []).append(src)
    for artifact, label in artifact_map.items():
        candidates = by_artifact.get(artifact, [])
        if not candidates:
            continue
        src = sorted(
            candidates,
            key=lambda row: (
                not row.get("run", "").endswith("seed37"),
                "local" in row.get("run", ""),
                row.get("run", ""),
            ),
        )[0]
        suffix = " (exploratory)" if label.startswith("scTab") else ""
        get_row(rows, label)["cell_type"] = (
            f"acc={fmt(src.get('accuracy'))}, macro_F1={fmt(src.get('macro_f1'))}"
            f"{suffix}"
        )
    sccello = [
        src for src in table_rows
        if src.get("probe") == "mlp" and src.get("artifact", "").startswith("sccello_frozen_100k")
    ]
    if sccello:
        import statistics

        acc = [float(src["accuracy"]) for src in sccello]
        f1 = [float(src["macro_f1"]) for src in sccello]
        get_row(rows, "scCello frozen")["cell_type"] = (
            f"acc={statistics.mean(acc):.3f}+/-{statistics.stdev(acc):.3f}, "
            f"macro_F1={statistics.mean(f1):.3f}+/-{statistics.stdev(f1):.3f} "
            f"({len(sccello)} seeds)"
        )


def _probe_cell_type_cell(metrics_path: Path, suffix: str) -> str | None:
    metrics_path = resolve_compact_path(metrics_path)
    if not metrics_path.exists():
        return None
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    mlp = metrics.get("mlp_probe") or {}
    test = mlp.get("test") or {}
    if test.get("accuracy") is None:
        return None
    return (
        f"acc={fmt(test.get('accuracy'))}, "
        f"macro_F1={fmt(test.get('macro_f1'))}{suffix}"
    )


def add_corrected_raw_celltype_status(rows: list[dict[str, str]]) -> None:
    """Prefer corrected raw-count cell-type reruns over old processed-cache probes."""
    specs = [
        (
            "scGPT frozen",
            Path(
                "./external/sporebench_v0_1/artifacts/"
                "scgpt_frozen_100k_raw_counts"
            ),
            Path(
                "./external/sporebench_v0_1/results/"
                "scgpt_frozen_100k_raw_counts_mlp_probe/probe_metrics.json"
            ),
            [
                Path(
                    "./external/sporebench_v0_1/logs/"
                    "scgpt_frozen_100k_raw_counts.log"
                ),
                Path(
                    "./external/sporebench_v0_1/logs/"
                    "scgpt_frozen_100k_raw_counts_4090d.log"
                ),
            ],
        ),
        (
            "TF-Sapiens frozen",
            Path(
                "./external/sporebench_v0_1/artifacts/"
                "transcriptformer_tf_sapiens_frozen_100k_raw_counts"
            ),
            Path(
                "./external/sporebench_v0_1/results/"
                "transcriptformer_tf_sapiens_frozen_100k_raw_counts_mlp_probe_seed37/"
                "probe_metrics.json"
            ),
            [
                Path(
                    "./external/sporebench_v0_1/logs/"
                    "transcriptformer_tf_sapiens_frozen_100k_raw_counts.log"
                ),
            ],
        ),
    ]
    for label, artifact, metrics_path, log_paths in specs:
        row = get_row(rows, label)
        value = _probe_cell_type_cell(metrics_path, " (raw-count)")
        if value is None and label == "scGPT frozen":
            value = _probe_cell_type_cell(
                Path("results/tables/scgpt_frozen_100k_raw_counts_mlp_probe_metrics.json"),
                " (raw-count)",
            )
        if value is None and label == "TF-Sapiens frozen":
            value = _probe_cell_type_cell(
                Path(
                    "results/tables/"
                    "transcriptformer_tf_sapiens_frozen_100k_raw_counts_mlp_probe_seed37_metrics.json"
                ),
                " (raw-count)",
            )
        if value is not None:
            row["cell_type"] = value
        elif (artifact / "embeddings.npy").exists() or (
            artifact / "model_outputs" / "cell_emb.npy"
        ).exists():
            row["cell_type"] = "raw-count embedding complete; probe pending"
        elif any(log_path.exists() for log_path in log_paths):
            row["cell_type"] = "raw-count rerun running"
        else:
            row["cell_type"] = "invalid (processed-cache result; raw-count rerun pending)"


def add_sctab_native_celltype_status(rows: list[dict[str, str]]) -> None:
    row = get_row(rows, "scTab supervised frozen (exploratory)")
    result_root = Path("./external/sporebench_v0_1/results")
    metrics_path = first_existing_path(
        result_root / "sctab_native_celltype_raw_test_100k/metrics.json",
        Path("results/tables/sctab_native_celltype_raw_test_100k_metrics.json"),
    )
    legacy_metrics_path = result_root / "sctab_native_celltype_100k/metrics.json"
    if metrics_path is None:
        if legacy_metrics_path.exists():
            row["cell_type"] = "invalid (full-100k/processed-cache diagnostic)"
        else:
            row["cell_type"] = "raw-count test-only rerun pending"
        return
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if (
        metrics.get("expression_source") != "raw.X"
        or metrics.get("input_transform") != "sf-log1p"
        or metrics.get("split_value") != "test"
    ):
        row["cell_type"] = "invalid (requires raw.X, sf-log1p, split=test)"
        return
    row["cell_type"] = (
        f"acc={fmt(metrics.get('accuracy'))}, "
        f"macro_F1={fmt(metrics.get('macro_f1'))} (native head)"
    )


def _celltype_metrics_cell(metrics_path: Path, suffix: str = "") -> str | None:
    metrics_path = resolve_compact_path(metrics_path)
    if not metrics_path.exists():
        return None
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    test = metrics.get("test") or {}
    if test.get("hAcc") is not None and test.get("hMacroF1") is not None:
        return f"hAcc={fmt(test['hAcc'])}, hMacro_F1={fmt(test['hMacroF1'])}{suffix}"
    if test.get("accuracy") is None:
        return None
    return f"acc={fmt(test.get('accuracy'))}, macro_F1={fmt(test.get('macro_f1'))}{suffix}"


def add_ontology_corrected_celltype_metrics(rows: list[dict[str, str]]) -> None:
    """Promote paired ontology metrics to the primary E1 cell-type field.

    The detailed collector is intentionally the source of truth.  Rows without
    saved per-cell predictions are left unchanged here so the matrix continues
    to expose their legacy strict audit value while the detailed table marks
    the missing ontology result explicitly.
    """
    audit_path = Path("results/tables/cell_type/hierarchy_compatible_metrics.csv")
    if not audit_path.exists():
        return
    audit = {row.get("run", ""): row for row in read_csv(audit_path)}
    row_to_run = {
        "scGPT frozen": "scgpt",
        "Geneformer frozen": "geneformer",
        "scFoundation frozen": "scfoundation",
        "UCE frozen": "uce",
        "TF-Sapiens frozen": "tf_sapiens",
        "scCello frozen": "sccello",
        "TEDDY-G 70M frozen": "teddy_seed37",
        "Geneformer full-FT post-train": "geneformer_celltype_full_100k_seed37",
        "Geneformer ontology PT (AOSL)": "geneformer_celltype_aosl_full_100k_seed37",
        "Geneformer ontology+context PT": "geneformer_celltype_context_joint_100k_seed37",
        "Geneformer Gene Semantic projector-only": "geneformer_celltype_genept_projector_only_retry_100k_seed37_nas_restart_20260806_seed37",
        "Geneformer Spore (Cell+Context+Gene) PT": "geneformer_celltype_aosl_context_genept_joint_100k_seed37_nas_restart_20260806_seed37",
        "scCello full-FT post-train": "sccello_celltype_full_after_mlp_head_100k_seed37",
        "TEDDY-G 70M full-FT post-train": "teddy_celltype_full_after_mlp_head_splitfix_100k_seed37",
    }
    for label, run in row_to_run.items():
        source = audit.get(run)
        if not source:
            continue
        row = get_row(rows, label)
        row["cell_type"] = (
            f"hAcc={source['hierarchy_corrected_accuracy']}, "
            f"hMacro_F1={source['hierarchy_corrected_macro_f1']}"
        )

    # Do not silently present an old strict-only number as the primary metric.
    # Keep it as an audit value until the matching per-cell predictions arrive.
def add_sccello_posttrain_status(rows: list[dict[str, str]]) -> None:
    """Add completed scCello full-FT post-training transfer status."""
    result_root = Path("./external/sporebench_v0_1/results")
    bench_root = Path("./external/results/scfm_bench")
    full_row = get_row(rows, "scCello full-FT post-train")

    full_metrics = (
        result_root
        / "sccello_celltype_full_after_mlp_head_100k_seed37"
        / "metrics.json"
    )
    full_cell = _celltype_metrics_cell(full_metrics, " (full-after-MLP)")
    if full_cell is None:
        full_cell = _celltype_metrics_cell(
            Path("results/tables/sccello_celltype_full_after_mlp_head_100k_seed37_metrics.json"),
            " (full-after-MLP)",
        )
    full_log = (
        Path("./external/sporebench_v0_1/logs")
        / "sccello_celltype_full_after_mlp_head_100k_seed37.log"
    )

    if full_cell is not None:
        full_row["cell_type"] = full_cell
    elif full_log.exists():
        full_row["cell_type"] = "running (full-after-MLP-head)"
    for task in TASK_COLUMNS:
        if task != "cell_type":
            full_row[task] = "not evaluated (post-trained embeddings not extracted)"

    scib_metrics = first_existing_path(
        bench_root
        / "spore_scib_lite"
        / "pancreas_scib_sccello_full_after_mlp_head"
        / "metrics.json",
        Path("results/tables/scib_lite_sccello_full_after_mlp_head_metrics.json"),
    )
    scib_embedding = (
        bench_root
        / "sccello_full_after_mlp_head"
        / "pancreas_scib"
        / "model_outputs"
        / "cell_emb.npy"
    )
    scib_log = bench_root / "logs" / "sccello_full_after_mlp_head_pancreas_scib.log"
    scib_eval_log = bench_root / "logs" / "eval_sccello_full_after_mlp_head_pancreas_scib.log"
    if scib_metrics is not None:
        metrics = json.loads(scib_metrics.read_text(encoding="utf-8"))
        full_row["scib_lite"] = f"overall={fmt(metrics.get('overall'))}"
    elif scib_eval_log.exists():
        full_row["scib_lite"] = "evaluation running"
    elif scib_embedding.exists():
        full_row["scib_lite"] = "embeddings complete; eval pending"
    elif scib_log.exists():
        full_row["scib_lite"] = "embedding extraction running"

    ontology_metrics = first_existing_path(
        bench_root
        / "scgraph_ontology"
        / "AIDA_v2_new_sccello_full_after_mlp_head"
        / "metrics.json",
        Path("results/tables/scgraph_ontology_sccello_full_after_mlp_head_metrics.json"),
    )
    ontology_embedding = (
        bench_root
        / "sccello_full_after_mlp_head"
        / "AIDA_v2_new"
        / "model_outputs"
        / "cell_emb.npy"
    )
    ontology_log = bench_root / "logs" / "sccello_full_after_mlp_head_AIDA_v2_new.log"
    if ontology_metrics is not None:
        metrics = json.loads(ontology_metrics.read_text(encoding="utf-8"))
        comparison = (metrics.get("comparisons") or {}).get("cell_ontology_shortest_path") or {}
        value = metrics.get("cl_spearman") or metrics.get("spearman") or comparison.get("spearman")
        full_row["ontology"] = f"CL Spearman={fmt(value)}"
    elif ontology_embedding.exists():
        full_row["ontology"] = "embeddings complete; eval pending"
    elif ontology_log.exists():
        full_row["ontology"] = "embedding extraction running"

    cancer_summary = Path(
        "results/tables/scfm_bench_cancerfinder_sccello_full_after_mlp_head_summary.csv"
    )
    cancer_inputs = bench_root / "cancerfinder_inputs" / "TISCH_sccello_full_after_mlp_head"
    tisch_root = bench_root / "sccello_full_after_mlp_head" / "tisch"
    tisch_logs = list(
        (bench_root / "logs").glob("sccello_full_after_mlp_head_tisch_shard*.log")
    )
    cancer_logs = list(
        (bench_root / "logs").glob("cancerfinder_sccello_full_after_mlp_head_*.log")
    )
    cancer_value = mean_column(read_csv(cancer_summary), "AUROC")
    if cancer_value is None:
        cancer_value = mean_column(read_csv(cancer_summary), "auroc")
    if cancer_value is not None:
        full_row["cancer_finder"] = f"AUROC={fmt(cancer_value)}"
    elif cancer_logs:
        full_row["cancer_finder"] = "evaluation running"
    elif all((cancer_inputs / f"{domain}.h5ad").exists() for domain in ("Blood", "Bone", "Brain", "Eye")):
        full_row["cancer_finder"] = "inputs complete; eval pending"
    elif tisch_root.exists():
        n_embeddings = len(list(tisch_root.glob("*/*/model_outputs/cell_emb.npy")))
        if n_embeddings:
            full_row["cancer_finder"] = f"embeddings {n_embeddings}/10; extraction running"
        elif tisch_logs:
            full_row["cancer_finder"] = "embedding extraction running"
    elif tisch_logs:
        full_row["cancer_finder"] = "embedding extraction running"

    frogs_rows = read_first_csv(
        bench_root
        / "frogs"
        / "sccello_full_after_mlp_head"
        / "scfm_bench_frogs_gene_tasks_summary.csv",
        Path("results/tables/scfm_bench_frogs_sccello_full_after_mlp_head_summary.csv"),
    )
    for src in frogs_rows:
        if src.get("model") != "sccello_full_after_mlp_head":
            continue
        target = "gene_go" if src.get("task") == "go" else "gene_tissue"
        full_row[target] = f"acc={fmt(src.get('accuracy_mean'))}"

    native_scad_summary = Path(
        "results/tables/scfm_bench_scad_sccello_full_after_mlp_head_native_summary.csv"
    )
    native_scad_value = mean_column(read_csv(native_scad_summary), "test_auc")
    if native_scad_value is not None:
        full_row["drug_sensitivity"] = f"test AUC={fmt(native_scad_value)}"


def add_teddy_scib_from_metric(rows: list[dict[str, str]]) -> None:
    specs = (
        (
            "TEDDY-G 70M frozen",
            Path(
                "./external/results/scfm_bench/spore_scib_lite/"
                "pancreas_scib_teddy_g_70M/metrics.json"
            ),
            Path("results/tables/scib_lite_teddy_g_70M_metrics.json"),
        ),
        (
            "TEDDY-G 70M full-FT post-train",
            Path(
                "./external/results/scfm_bench/spore_scib_lite/"
                "pancreas_scib_teddy_full_after_mlp_head/metrics.json"
            ),
            Path("results/tables/scib_lite_teddy_full_after_mlp_head_metrics.json"),
        ),
    )
    for label, *paths in specs:
        path = first_existing_path(*paths)
        if path is None:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        overall = data.get("overall")
        if overall is not None:
            get_row(rows, label)["scib_lite"] = f"overall={fmt(overall)}"


def add_perturbation_prediction(rows: list[dict[str, str]], table_rows: list[dict[str, str]]) -> None:
    label_map = {
        "scgpt": "scGPT frozen",
        "geneformer": "Geneformer frozen",
        "geneformer_posttrain": "Geneformer full-FT post-train",
        "scfoundation": "scFoundation frozen",
        "uce": "UCE frozen",
        "transcriptformer_tf_sapiens": "TF-Sapiens frozen",
        "sccello": "scCello frozen",
        "sccello_full_after_mlp_head": "scCello full-FT post-train",
        "sctab_supervised": "scTab supervised frozen (exploratory)",
        "teddy": "TEDDY-G 70M frozen",
        "teddy_full_after_mlp_head": "TEDDY-G 70M full-FT post-train",
        "raw_expression": "Expression baseline",
    }
    for src in table_rows:
        label = label_map.get(src.get("method", ""))
        if not label:
            continue
        dataset = src.get("dataset", "Norman_1")
        dataset_display = "Norman_1" if dataset == "norman_1" else dataset
        test_mse = src.get("test_mse", "")
        status = src.get("status", "")
        if test_mse:
            get_row(rows, label)["perturbation_prediction"] = (
                f"{dataset_display} MSE={fmt(test_mse)}"
            )
        elif status:
            get_row(rows, label)["perturbation_prediction"] = f"{dataset_display} {status}"


def add_ugrn(rows: list[dict[str, str]], table_rows: list[dict[str, str]]) -> None:
    label_map = {
        "scgpt_frozen": "scGPT frozen",
        "geneformer_frozen": "Geneformer frozen",
        "geneformer_full_ft_posttrain": "Geneformer full-FT post-train",
        "scfoundation_frozen": "scFoundation frozen",
        "uce_frozen": "UCE frozen",
        "transcriptformer_tf_sapiens_frozen": "TF-Sapiens frozen",
        "sccello_frozen": "scCello frozen",
        "sccello_full_after_mlp_head": "scCello full-FT post-train",
        "teddy_g_70m_frozen": "TEDDY-G 70M frozen",
        "teddy_g_70m_full_after_mlp_head": "TEDDY-G 70M full-FT post-train",
    }
    for src in table_rows:
        label = label_map.get(src.get("method", ""))
        aupr = src.get("mean_test_aupr", "")
        if label and aupr:
            get_row(rows, label)["ugrn"] = f"AUPRC={fmt(aupr)}"


def add_geneformer_pt_ugrn_status(rows: list[dict[str, str]]) -> None:
    """Collect or expose progress for the two structured Geneformer UGRN runs."""
    specs = (
        (
            "Geneformer ontology PT (AOSL)",
            Path("./external/ugrn/results/ugrn_baseline_emb_geneformer_aosl_pt"),
        ),
        (
            "Geneformer ontology+context PT",
            Path("./external/ugrn/results/ugrn_baseline_emb_geneformer_context_pt"),
        ),
        (
            "Geneformer Gene Semantic projector-only",
            Path(
                "./external/ugrn/results/"
                "ugrn_baseline_emb_geneformer_gene_semantic_projector_only"
            ),
        ),
        (
            "Geneformer Spore (Cell+Context+Gene) PT",
            Path(
                "./external/ugrn/results/"
                "ugrn_baseline_emb_geneformer_spore_cell_context_gene"
            ),
        ),
    )
    for label, output_root in specs:
        summaries = sorted(output_root.glob("*_summary.csv"))
        if summaries:
            rows_for_model = read_csv(summaries[0])
            test_avg = [item for item in rows_for_model if item.get("dataset") == "Test Avg"]
            value = mean_column(test_avg, "mean_test_aupr")
            if value is not None:
                get_row(rows, label)["ugrn"] = f"AUPRC={fmt(value)}"
                continue
        if output_root.exists():
            get_row(rows, label)["ugrn"] = "running (UGRN Baseline-Emb)"


def add_teddy_posttrain_status(rows: list[dict[str, str]]) -> None:
    """Add corrected TEDDY two-stage full-FT post-training status."""
    row = get_row(rows, "TEDDY-G 70M full-FT post-train")
    metrics_path = Path(
        "./external/sporebench_v0_1/results/"
        "teddy_celltype_full_after_mlp_head_splitfix_100k_seed37/metrics.json"
    )
    log_path = Path(
        "./external/sporebench_v0_1/logs/"
        "teddy_celltype_full_after_mlp_head_splitfix_100k_seed37.log"
    )
    probe_path = Path(
        "./external/sporebench_v0_1/results/"
        "teddy_celltype_full_after_mlp_head_splitfix_100k_seed37/probe_metrics.json"
    )
    cell = _celltype_metrics_cell(metrics_path, " (full-after-MLP)")
    if cell is None and probe_path.exists():
        data = json.loads(probe_path.read_text(encoding="utf-8"))
        test = (data.get("mlp_probe") or {}).get("test") or {}
        if test.get("accuracy") is not None and test.get("macro_f1") is not None:
            cell = (
                f"acc={fmt(test['accuracy'])}, "
                f"macro_F1={fmt(test['macro_f1'])} (full-after-MLP)"
            )
    if cell is not None:
        row["cell_type"] = cell
    elif log_path.exists():
        row["cell_type"] = "running (full-after-MLP-head)"

    for task in TASK_COLUMNS:
        if task != "cell_type":
            row[task] = "not evaluated (post-trained embeddings not extracted)"


def _posttrain_celltype_value(path: Path | None, suffix: str) -> str | None:
    """Read either the standard nested metrics schema or legacy flat schema."""
    if path is None or not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    test = data.get("test") or {}
    h_acc = test.get("hAcc", test.get("hierarchy_corrected_accuracy"))
    h_macro = test.get("hMacroF1", test.get("hierarchy_corrected_macro_f1"))
    if h_acc is not None and h_macro is not None:
        return f"hAcc={fmt(h_acc)}, hMacro_F1={fmt(h_macro)}{suffix}"
    accuracy = test.get("accuracy", data.get("test_accuracy"))
    macro_f1 = test.get("macro_f1", data.get("test_macro_f1"))
    if accuracy is None or macro_f1 is None:
        return None
    return f"acc={fmt(accuracy)}, macro_F1={fmt(macro_f1)}{suffix}"


def add_additional_posttrain_celltype(rows: list[dict[str, str]]) -> None:
    """Add only completed, traceable post-training cell-type artifacts."""
    specs = (
        (
            "UCE full-FT post-train (flat CE)",
            Path(
                "./external/sporebench_v0_1/results/"
                "uce_celltype_full_after_head_100k_seed37/metrics.json"
            ),
            Path(
                "./external/sporebench_v0_1/results/"
                "uce_celltype_full_after_head_100k_seed37/best_model.pt"
            ),
            Path(
                "./external/sporebench_v0_1/results/"
                "uce_celltype_full_after_head_100k_seed37/probe_metrics.json"
            ),
            Path(
                "./external/sporebench_v0_1/results/"
                "uce_celltype_full_after_head_100k_seed37/probe_hierarchy_metrics.json"
            ),
        ),
        (
            "UCE ontology+context PT",
            Path(
                "results/runs/posttraining/"
                "uce_celltype_ontology_context_pt_retry5_100k_seed37/metrics.json"
            ),
            None,
        ),
        (
            "TF-Sapiens full-FT post-train (flat CE)",
            Path(
                "./external/sporebench_v0_1/results/"
                "transcriptformer_celltype_full_after_head_raw_100k_seed37/metrics.json"
            ),
            Path(
                "./external/sporebench_v0_1/results/"
                "transcriptformer_celltype_full_after_head_raw_100k_seed37/best_model.pt"
            ),
            Path(
                "./external/sporebench_v0_1/results/"
                "transcriptformer_celltype_full_after_head_raw_100k_seed37/probe_metrics.json"
            ),
        ),
        (
            "Geneformer ontology PT (AOSL)",
            Path(
                "./external/sporebench_v0_1/results/"
                "geneformer_celltype_aosl_full_100k_seed37/metrics.json"
            ),
            None,
        ),
        (
            "Geneformer Spore (Cell+Context+Gene) PT",
            first_existing_path(
                Path(
                    "./external/sporebench_v0_1/results/"
                    "geneformer_celltype_aosl_context_genept_joint_100k_seed37_nas_restart_20260806_seed37/metrics.json"
                ),
            ),
            None,
        ),
        (
            "Geneformer Gene Semantic projector-only",
            first_existing_path(
                Path(
                    "./external/sporebench_v0_1/results/"
                    "geneformer_celltype_genept_projector_only_retry_100k_seed37_nas_restart_20260806_seed37/metrics.json"
                ),
                Path(
                    "./external/sporebench_v0_1/results/"
                    "geneformer_celltype_genept_projector_only_retry_100k_seed37/metrics.json"
                ),
            ),
            None,
        ),
        (
            "Geneformer ontology+context PT",
            Path(
                "./external/sporebench_v0_1/results/"
                "geneformer_celltype_context_joint_100k_seed37/metrics.json"
            ),
            None,
        ),
    )
    for label, metrics_path, checkpoint_path, *probe_paths in specs:
        row = get_row(rows, label)
        value = _posttrain_celltype_value(metrics_path, "")
        if value is None:
            for probe_path in probe_paths:
                probe = probe_path if probe_path.exists() else None
                if probe is None:
                    continue
                data = json.loads(probe.read_text(encoding="utf-8"))
                test = (data.get("mlp_probe") or {}).get("test") or {}
                accuracy = test.get("accuracy")
                macro_f1 = test.get("macro_f1")
                if accuracy is not None and macro_f1 is not None:
                    value = f"acc={fmt(accuracy)}, macro_F1={fmt(macro_f1)}"
                    break
        if value is not None:
            row["cell_type"] = value
        elif checkpoint_path is not None and checkpoint_path.exists():
            row["cell_type"] = "checkpoint complete; test metric artifact pending"
        elif label == "Geneformer Gene Semantic projector-only" and Path(
            "./external/sporebench_v0_1/logs/"
            "geneformer_genept_projector_only_retry_100k_seed37.log"
        ).exists():
            row["cell_type"] = "running (Gene Semantic projector-only retry)"
        else:
            row["cell_type"] = "not evaluated"


def add_method_tuning_candidates(rows: list[dict[str, str]]) -> None:
    """Expose validated and started PT candidates in method-specific views."""
    audit = {
        item["run"]: item
        for item in read_csv(Path("results/tables/cell_type/prediction_metrics_20260817.csv"))
    }
    specs = (
        (
            "TF-Sapiens context PT retry4",
            "transcriptformer_celltype_context_pt_labelmap_bf16_retry4_100k_seed37",
        ),
        (
            "TF-Sapiens ontology PT retry4",
            "transcriptformer_celltype_ontology_pt_labelmap_bf16_retry4_100k_seed37",
        ),
        ("TF-Sapiens ontology+context PT retry5", None),
        ("UCE context PT retry4", None),
        ("UCE ontology PT retry4", None),
    )
    for label, run in specs:
        row = get_row(rows, label)
        if run is None:
            row["cell_type"] = "started (no promoted result)"
            continue
        source = audit.get(run)
        if source:
            row["cell_type"] = (
                f"hAcc={fmt(source['hierarchy_corrected_accuracy'])}, "
                f"hMacro_F1={fmt(source['hierarchy_corrected_macro_f1'])}"
            )


def add_frozen_gene_vocabulary_controls(rows: list[dict[str, str]]) -> None:
    """Carry forward gene-task values when PT leaves the gene vocabulary frozen.

    Gene-GO, Gene-Tissue, and UGRN Baseline-Emb consume the model's input-layer
    gene vectors in the current benchmark. UCE and TF-Sapiens PT freeze those
    external ESM vectors, so recomputing these gene-oriented tasks would be
    identical to the frozen rows.
    """
    controls = (
        ("UCE frozen", "UCE full-FT post-train (flat CE)"),
        ("TF-Sapiens frozen", "TF-Sapiens full-FT post-train (flat CE)"),
    )
    for frozen_label, post_label in controls:
        frozen = get_row(rows, frozen_label)
        post = get_row(rows, post_label)
        for task in ("gene_go", "gene_tissue", "ugrn"):
            value = frozen.get(task)
            if value and value not in {"not run", "—"}:
                post[task] = f"{value} (frozen gene vocabulary)"


def _count_embeddings(root: Path) -> int:
    if not root.exists():
        return 0
    return sum(
        1 for path in root.rglob("cell_emb.npy")
        if path.is_file() and path.stat().st_size > 0
    )


def _strict_scad_best_count(method: str) -> int:
    drugs = ("Sorafenib", "NVP-TAE684", "PLX4720_451Lu", "Etoposide")
    root = Path(
        "./external/scfm_bench/"
        "scad_strict_hparam_selection_v2"
    ) / method
    return sum(1 for drug in drugs if (root / drug / "best.json").is_file())


def _strict_scad_has_log(method: str) -> bool:
    root = Path(
        "./external/scfm_bench/logs/"
        "scad_strict_hparam_selection_v2"
    ) / method
    return root.exists() and any(root.glob("*.log"))


def add_posttrain_downstream_status(rows: list[dict[str, str]]) -> None:
    """Expose live PT export progress without promoting incomplete metrics."""
    specs = (
        (
            "UCE full-FT post-train (flat CE)",
            Path("./external/results/scfm_bench/uce/tisch_full_after_head_v2"),
            10,
            Path("./external/results/scfm_bench/uce/scad_full_after_head"),
            8,
            Path("./external/results/scfm_bench/cancerfinder/uce_full_after_head_v2"),
            "cancerfinder_uce_full_after_head_v2",
            "running on local GPU0/GPU3",
        ),
        (
            "TF-Sapiens full-FT post-train (flat CE)",
            Path("./external/results/scfm_bench/transcriptformer/tisch_full_after_head_v2"),
            10,
            Path("./external/results/scfm_bench/transcriptformer/scad_full_after_head"),
            8,
            Path("./external/results/scfm_bench/cancerfinder/transcriptformer_tf_sapiens_full_after_head_v2"),
            "cancerfinder_tf_sapiens_full_after_head_v2",
            "running on local GPU2",
        ),
    )
    for label, cancer_root, cancer_total, scad_root, scad_total, output_root, log_prefix, location in specs:
        row = get_row(rows, label)
        cancer_done = _count_embeddings(cancer_root)
        scad_done = _count_embeddings(scad_root)
        if cancer_done == cancer_total:
            predictions = list(output_root.rglob("predictions.csv")) if output_root.exists() else []
            logs = list(
                Path("./external/results/scfm_bench/logs")
                .glob(f"{log_prefix}_*.log")
            )
            if len(predictions) == 4:
                from sklearn.metrics import roc_auc_score

                aucs = []
                for prediction in predictions:
                    table = read_csv(prediction)
                    if table:
                        y_true = [float(item["y_true"]) for item in table]
                        y_pred = [float(item["y_pred"]) for item in table]
                        if len(set(y_true)) > 1:
                            aucs.append(roc_auc_score(y_true, y_pred))
                row["cancer_finder"] = (
                    f"AUROC={fmt(mean(aucs))}" if len(aucs) == 4
                    else "Cancer-Finder predictions complete 4/4; AUROC pending"
                )
            elif predictions or logs:
                row["cancer_finder"] = (
                    f"Cancer-Finder running; predictions {len(predictions)}/4"
                )
            else:
                row["cancer_finder"] = "embeddings complete; Cancer-Finder pending"
        else:
            row["cancer_finder"] = f"{location}; embedding export {cancer_done}/{cancer_total} datasets"
        if scad_done == scad_total:
            scad_method = (
                "uce_full_after_head"
                if label.startswith("UCE")
                else "transcriptformer_tf_sapiens_full_after_head"
            )
            strict_done = _strict_scad_best_count(scad_method)
            row["drug_sensitivity"] = (
                f"strict SCAD running; best.json {strict_done}/4"
                if strict_done < 4 and _strict_scad_has_log(scad_method)
                else "embeddings complete; strict SCAD pending"
            )
        elif label.startswith("UCE") or scad_done:
            row["drug_sensitivity"] = f"{location}; embedding export {scad_done}/{scad_total} Source/Target files"


def add_geneformer_posttrain_downstream_status(rows: list[dict[str, str]]) -> None:
    """Expose Cancer-Finder/SCAD export progress for the two Geneformer PT runs."""
    specs = (
        (
            "Geneformer ontology PT (AOSL)",
            Path(
                "./external/results/scfm_bench/"
                "tisch_embeddings_geneformer_aosl_pt"
            ),
            Path(
                "./external/results/scfm_bench/"
                "scad_geneformer_aosl_pt"
            ),
            Path(
                "./external/results/scfm_bench/"
                "cancerfinder/geneformer_aosl_pt"
            ),
            "cancerfinder_geneformer_aosl_pt",
            "running on local GPU2",
            "running on local GPU1",
        ),
        (
            "Geneformer ontology+context PT",
            Path(
                "./external/results/scfm_bench/"
                "tisch_embeddings_geneformer_context_pt"
            ),
            Path(
                "./external/results/scfm_bench/"
                "scad_geneformer_context_pt"
            ),
            Path(
                "./external/results/scfm_bench/"
                "cancerfinder/geneformer_context_pt"
            ),
            "cancerfinder_geneformer_context_pt",
            "running on local GPU3",
            "running on local GPU1",
        ),
        (
            "Geneformer Gene Semantic projector-only",
            Path(
                "./external/results/scfm_bench/"
                "tisch_embeddings_geneformer_gene_semantic_projector_only"
            ),
            Path(
                "./external/results/scfm_bench/"
                "scad_geneformer_gene_semantic_projector_only"
            ),
            Path(
                "./external/results/scfm_bench/"
                "cancerfinder/geneformer_gene_semantic_projector_only"
            ),
            "cancerfinder_geneformer_gene_semantic_projector_only",
            "running on local GPU0",
            "running on local GPU3",
        ),
        (
            "Geneformer Spore (Cell+Context+Gene) PT",
            Path(
                "./external/results/scfm_bench/"
                "tisch_embeddings_geneformer_spore_cell_context_gene"
            ),
            Path(
                "./external/results/scfm_bench/"
                "scad_geneformer_spore_cell_context_gene"
            ),
            Path(
                "./external/results/scfm_bench/"
                "cancerfinder/geneformer_spore_cell_context_gene"
            ),
            "cancerfinder_geneformer_spore_cell_context_gene",
            "running on local GPU1",
            "running on local GPU2",
        ),
    )
    for label, cancer_root, scad_root, output_root, log_prefix, cancer_location, scad_location in specs:
        row = get_row(rows, label)
        cancer_done = _count_embeddings(cancer_root)
        scad_done = _count_embeddings(scad_root)
        if cancer_done == 10:
            predictions = list(output_root.rglob("predictions.csv")) if output_root.exists() else []
            logs = list(
                Path("./external/results/scfm_bench/logs")
                .glob(f"{log_prefix}_*.log")
            )
            row["cancer_finder"] = (
                "Cancer-Finder predictions complete 4/4"
                if len(predictions) == 4
                else f"Cancer-Finder running; predictions {len(predictions)}/4"
                if predictions or logs
                else "embeddings complete; Cancer-Finder pending"
            )
            if len(predictions) == 4:
                from sklearn.metrics import roc_auc_score

                aucs = []
                for prediction in predictions:
                    table = read_csv(prediction)
                    if table:
                        y_true = [float(item["y_true"]) for item in table]
                        y_pred = [float(item["y_pred"]) for item in table]
                        if len(set(y_true)) > 1:
                            aucs.append(roc_auc_score(y_true, y_pred))
                if len(aucs) == 4:
                    row["cancer_finder"] = f"AUROC={fmt(mean(aucs))}"
        else:
            row["cancer_finder"] = (
                f"{cancer_location}; embedding export {cancer_done}/10 TISCH datasets"
            )
        if scad_done == 8:
            method = {
                "Geneformer ontology PT (AOSL)": "geneformer_aosl_pt",
                "Geneformer ontology+context PT": "geneformer_context_pt",
                "Geneformer Gene Semantic projector-only": (
                    "geneformer_gene_semantic_projector_only"
                ),
                "Geneformer Spore (Cell+Context+Gene) PT": (
                    "geneformer_spore_cell_context_gene"
                ),
            }.get(label)
            strict_done = _strict_scad_best_count(method)
            row["drug_sensitivity"] = (
                f"strict SCAD running; best.json {strict_done}/4"
                if strict_done < 4 and _strict_scad_has_log(method)
                else "embeddings complete; strict SCAD pending"
            )
        else:
            row["drug_sensitivity"] = (
                f"{scad_location}; embedding export {scad_done}/8 Source/Target files"
            )


def add_scfoundation_status(rows: list[dict[str, str]]) -> None:
    row = get_row(rows, "scFoundation frozen")
    bench_root = Path("./external/results/scfm_bench")
    scib_metrics = first_existing_path(
        Path(
            "./external/results/scfm_bench/spore_scib_lite/"
            "pancreas_scib_scfoundation_top5k/metrics.json"
        ),
        Path("results/tables/scib_lite_scfoundation_top5k_metrics.json"),
    )
    if scib_metrics is not None:
        data = json.loads(scib_metrics.read_text(encoding="utf-8"))
        if data.get("overall") is not None:
            row["scib_lite"] = f"overall={fmt(data['overall'])}"

    artifact = Path(
        "./external/sporebench_v0_1/artifacts/"
        "scfoundation_frozen_100k_top5k"
    )
    shard_root = Path(
        "./external/sporebench_v0_1/artifacts/"
        "scfoundation_frozen_100k_top5k_shards"
    )
    if row["cell_type"] == "not run":
        if (artifact / "embeddings.npy").exists():
            row["cell_type"] = "embedding complete; probe pending"
        elif all((shard_root / f"shard{i}" / "embeddings.npy").exists() for i in range(3)):
            row["cell_type"] = "embedding shards complete; concat/probe pending"

    ontology_metrics = first_existing_path(
        Path(
            "./external/results/scfm_bench/scgraph_ontology/"
            "AIDA_v2_new_scfoundation_top5k/metrics.json"
        ),
        Path("results/tables/scgraph_ontology_scfoundation_top5k_metrics.json"),
    )
    if ontology_metrics is not None:
        data = json.loads(ontology_metrics.read_text(encoding="utf-8"))
        comparison = (data.get("comparisons") or {}).get("cell_ontology_shortest_path") or {}
        if comparison.get("spearman") is not None:
            row["ontology"] = f"CL Spearman={fmt(comparison['spearman'])}"
    else:
        aida_shards = Path(
            "./external/results/scfm_bench/scfoundation/"
            "AIDA_v2_new_top5k_shards"
        )
        if all((aida_shards / f"shard{i}" / "embeddings.npy").exists() for i in range(4)):
            row["ontology"] = "embedding shards complete; eval pending"

    cancer_inputs = bench_root / "cancerfinder_inputs/TISCH_scfoundation"
    tisch_root = bench_root / "scfoundation/tisch"
    tisch_logs = list((bench_root / "logs").glob("scfoundation_tisch_shard*.log"))
    cancer_eval_logs = list((bench_root / "logs").glob("cancerfinder_scfoundation_*.log"))
    if cancer_eval_logs:
        row["cancer_finder"] = "eval running"
    elif (cancer_inputs / "prepare_report.json").exists():
        row["cancer_finder"] = "inputs ready; eval pending"
    elif any(tisch_root.glob("*/*/model_outputs/cell_emb.npy")):
        row["cancer_finder"] = "partial embeddings; extraction running"
    elif tisch_logs:
        row["cancer_finder"] = "extraction running"


def add_uce_status(rows: list[dict[str, str]]) -> None:
    row = get_row(rows, "UCE frozen")
    artifact = Path("./external/sporebench_v0_1/artifacts/uce_frozen_100k")
    raw_counts_artifact = Path(
        "./external/sporebench_v0_1/artifacts/uce_frozen_100k_raw_counts"
    )
    smoke = Path("./external/sporebench_v0_1/artifacts/uce_frozen_smoke_512")
    bench_root = Path("./external/results/scfm_bench")
    asset_dir = Path("./external/baseline_weights/uce/full_model")
    required_assets = [
        "33l_8ep_1024t_1280.torch",
        "all_tokens.torch",
        "species_chrom.csv",
        "species_offsets.pkl",
        "protein_embeddings",
    ]
    raw_counts_log = Path("./external/sporebench_v0_1/logs/uce_frozen_raw100k.log")
    normalized_log = Path("./external/sporebench_v0_1/logs/uce_frozen_100k.log")
    if row["cell_type"] == "not run":
        if (raw_counts_artifact / "embeddings.npy").exists() or (
            raw_counts_artifact / "model_outputs" / "cell_emb.npy"
        ).exists():
            row["cell_type"] = "raw-count embedding complete; probe pending"
        elif raw_counts_log.exists():
            row["cell_type"] = "raw-count extraction running"
        elif (artifact / "embeddings.npy").exists() or (
            artifact / "model_outputs" / "cell_emb.npy"
        ).exists():
            row["cell_type"] = "embedding complete; probe pending"
        elif (smoke / "embeddings.npy").exists() or (
            smoke / "model_outputs" / "cell_emb.npy"
        ).exists():
            row["cell_type"] = "smoke complete; full extraction pending"
        elif normalized_log.exists():
            row["cell_type"] = "invalid (normalized-cache extraction failed)"
        elif all((asset_dir / name).exists() for name in required_assets):
            row["cell_type"] = "assets ready; full extraction pending"
        elif (asset_dir / "protein_embeddings.tar.gz").exists():
            row["cell_type"] = "assets downloaded; protein embeddings extraction pending"

    pancreas_emb = bench_root / "uce/pancreas_scib/model_outputs/cell_emb.npy"
    pancreas_log = bench_root / "logs/uce_pancreas_scib.log"
    pancreas_metrics = first_existing_path(
        bench_root / "spore_scib_lite/pancreas_scib_uce/metrics.json",
        Path("results/tables/scib_lite_uce_metrics.json"),
    )
    if pancreas_metrics is not None:
        data = json.loads(pancreas_metrics.read_text(encoding="utf-8"))
        if data.get("overall") is not None:
            row["scib_lite"] = f"overall={fmt(data['overall'])}"
    elif pancreas_emb.exists():
        row["scib_lite"] = "embedding complete; eval pending"
    elif pancreas_log.exists():
        row["scib_lite"] = "extraction running"

    aida_emb = bench_root / "uce/AIDA_v2_new/model_outputs/cell_emb.npy"
    aida_log = bench_root / "logs/uce_AIDA_v2_new.log"
    ontology_metrics = first_existing_path(
        bench_root / "scgraph_ontology/AIDA_v2_new_uce/metrics.json",
        Path("results/tables/scgraph_ontology_uce_metrics.json"),
    )
    if ontology_metrics is not None:
        data = json.loads(ontology_metrics.read_text(encoding="utf-8"))
        comparison = (data.get("comparisons") or {}).get("cell_ontology_shortest_path") or {}
        if comparison.get("spearman") is not None:
            row["ontology"] = f"CL Spearman={fmt(comparison['spearman'])}"
    elif aida_emb.exists():
        row["ontology"] = "embedding complete; eval pending"
    elif aida_log.exists():
        row["ontology"] = "extraction running"

    uce_tisch_root = bench_root / "uce/tisch"
    uce_tisch_logs = list((bench_root / "logs").glob("uce_tisch_shard*.log"))
    uce_cancer_inputs = bench_root / "cancerfinder_inputs/TISCH_uce"
    if (uce_cancer_inputs / "prepare_report.json").exists():
        row["cancer_finder"] = "inputs ready; eval pending"
    elif any(uce_tisch_root.glob("*/*/model_outputs/cell_emb.npy")):
        row["cancer_finder"] = "partial embeddings; extraction running"
    elif uce_tisch_logs:
        row["cancer_finder"] = "extraction running"


def add_ontology(rows: list[dict[str, str]], table_rows: list[dict[str, str]]) -> None:
    label_map = {
        "Geneformer-12L": "Geneformer frozen",
        "scGPT-human": "scGPT frozen",
        "TEDDY-G-70M": "TEDDY-G 70M frozen",
        "scCello-frozen": "scCello frozen",
        "TF-Sapiens-frozen": "TF-Sapiens frozen",
        "scTab-supervised-exploratory": "scTab supervised frozen (exploratory)",
        "Geneformer-posttrain-full-seed37": "Geneformer full-FT post-train",
    }
    for src in table_rows:
        label = label_map.get(src.get("model", ""))
        if label:
            get_row(rows, label)["ontology"] = f"CL Spearman={fmt(src.get('cl_spearman'))}"


def add_frogs(rows: list[dict[str, str]], table_rows: list[dict[str, str]]) -> None:
    label_map = {
        "geneformer": "Geneformer frozen",
        "scgpt": "scGPT frozen",
        "teddy_g_70M": "TEDDY-G 70M frozen",
        "teddy_g_70m": "TEDDY-G 70M frozen",
        "uce_esm2": "UCE frozen",
        "scfoundation_pos_emb": "scFoundation frozen",
        "transcriptformer": "TF-Sapiens frozen",
        "transcriptformer_tf_sapiens": "TF-Sapiens frozen",
        "geneformer_posttrain_full_seed37": "Geneformer full-FT post-train",
        "geneformer_posttrain_full_seed37_256": "Geneformer full-FT post-train",
        "geneformer_aosl_pt": "Geneformer ontology PT (AOSL)",
        "geneformer_context_pt": "Geneformer ontology+context PT",
        "geneformer_gene_semantic_projector_only": (
            "Geneformer Gene Semantic projector-only"
        ),
        "geneformer_spore_cell_context_gene": (
            "Geneformer Spore (Cell+Context+Gene) PT"
        ),
        "teddy_g_70m_full_after_mlp_head": "TEDDY-G 70M full-FT post-train",
    }
    for src in table_rows:
        label = label_map.get(src.get("model", ""))
        if not label:
            continue
        target = "gene_go" if src.get("task") == "go" else "gene_tissue"
        suffix = ""
        if src.get("model", "") in {"transcriptformer", "transcriptformer_tf_sapiens"}:
            suffix = " (ESM-2-3B)"
        get_row(rows, label)[target] = f"acc={fmt(src.get('accuracy_mean'))}{suffix}"


def add_non_scfm_controls(rows: list[dict[str, str]], root: Path) -> None:
    """Collect compact non-scFM controls from task-owned summary tables."""
    gene_specs = (
        ("One-hot", root / "gene_tasks" / "non_scfm_onehot_gene_tasks.csv"),
        ("FRoGS-ArchS4", root / "gene_tasks" / "non_scfm_archs4_gene_tasks.csv"),
        ("FRoGS-GO", root / "gene_tasks" / "non_scfm_frogs_go_gene_tasks.csv"),
    )
    for label, path in gene_specs:
        for item in read_csv(path):
            task = {"Gene-GO": "gene_go", "Gene-Tissue": "gene_tissue"}.get(
                item.get("task", "")
            )
            if task is None:
                continue
            accuracy = item.get("accuracy_mean", "")
            std = item.get("accuracy_std", "")
            value = f"acc={fmt(accuracy)}"
            if std:
                value += f"+/-{fmt(std)}"
            get_row(rows, label)[task] = value

    cancer_specs = (
        ("Raw/X expression", root / "cancer_finder" / "non_scfm_raw_passthrough_summary.csv"),
        ("scVI normalized", root / "cancer_finder" / "non_scfm_scvi_normalized_summary.csv"),
    )
    for label, path in cancer_specs:
        value = mean_column(read_csv(path), "auroc")
        if value is not None:
            get_row(rows, label)["cancer_finder"] = f"AUROC={fmt(value)}"


def add_cancer(rows: list[dict[str, str]], root: Path) -> None:
    files = [
        ("Geneformer frozen", root / "scfm_bench_cancerfinder_geneformer_summary.csv"),
        ("scGPT frozen", root / "scfm_bench_cancerfinder_scgpt_summary.csv"),
        ("TEDDY-G 70M frozen", root / "scfm_bench_cancerfinder_teddy_g_70m_summary.csv"),
        ("scCello frozen", root / "scfm_bench_cancerfinder_sccello_summary.csv"),
        ("scFoundation frozen", root / "scfm_bench_cancerfinder_scfoundation_summary.csv"),
        ("UCE frozen", root / "scfm_bench_cancerfinder_uce_summary.csv"),
        (
            "TF-Sapiens frozen",
            root / "scfm_bench_cancerfinder_transcriptformer_tf_sapiens_summary.csv",
        ),
    ]
    for label, path in files:
        table_rows = read_csv(path)
        value = mean_column(table_rows, "auroc")
        if value is not None:
            get_row(rows, label)["cancer_finder"] = f"AUROC={fmt(value)}"


def add_external_teddy_frogs(rows: list[dict[str, str]]) -> None:
    table_rows = read_first_csv(
        Path(
            "./external/results/scfm_bench/frogs/"
            "teddy_g_70M/scfm_bench_frogs_gene_tasks_summary.csv"
        ),
        Path("results/tables/scfm_bench_frogs_teddy_g_70M_summary.csv"),
    )
    add_frogs(rows, table_rows)


def add_teddy_posttrain_frogs(rows: list[dict[str, str]]) -> None:
    table_rows = read_first_csv(
        Path(
            "./external/results/scfm_bench/frogs/"
            "teddy_g_70M_full_after_mlp_head/scfm_bench_frogs_gene_tasks_summary.csv"
        ),
        Path("results/tables/scfm_bench_frogs_teddy_g_70M_full_after_mlp_head_summary.csv"),
    )
    add_frogs(rows, table_rows)


def add_geneformer_posttrain_frogs(rows: list[dict[str, str]]) -> None:
    table_rows = read_first_csv(
        Path(
            "./external/results/scfm_bench/frogs/"
            "posttrain_full_seed37/scfm_bench_frogs_gene_tasks_summary.csv"
        ),
        Path("results/tables/scfm_bench_frogs_geneformer_posttrain_full_seed37_summary.csv"),
    )
    add_frogs(rows, table_rows)


def add_geneformer_structured_pt_frogs(rows: list[dict[str, str]]) -> None:
    """Collect FRoGS metrics for the AOSL and ontology+context PT variants."""
    specs = (
        (
            "Geneformer ontology PT (AOSL)",
            Path(
                "./external/results/scfm_bench/frogs/"
                "geneformer_aosl_pt/scfm_bench_frogs_gene_tasks_summary.csv"
            ),
        ),
        (
            "Geneformer ontology+context PT",
            Path(
                "./external/results/scfm_bench/frogs/"
                "geneformer_context_pt/scfm_bench_frogs_gene_tasks_summary.csv"
            ),
        ),
        (
            "Geneformer Gene Semantic projector-only",
            Path(
                "./external/results/scfm_bench/frogs/"
                "geneformer_gene_semantic_projector_only/"
                "scfm_bench_frogs_gene_tasks_summary.csv"
            ),
        ),
        (
            "Geneformer Spore (Cell+Context+Gene) PT",
            Path(
                "./external/results/scfm_bench/frogs/"
                "geneformer_spore_cell_context_gene/"
                "scfm_bench_frogs_gene_tasks_summary.csv"
            ),
        ),
    )
    for label, summary in specs:
        table_rows = read_csv(summary)
        if table_rows:
            add_frogs(rows, table_rows)
            continue
        log_name = {
            "Geneformer ontology PT (AOSL)": "frogs_geneformer_aosl_pt.log",
            "Geneformer ontology+context PT": "frogs_geneformer_context_pt.log",
            "Geneformer Gene Semantic projector-only": (
                "frogs_geneformer_gene_semantic_projector_only.log"
            ),
            "Geneformer Spore (Cell+Context+Gene) PT": (
                "frogs_geneformer_spore_cell_context_gene.log"
            ),
        }[label]
        status = (
            "gene embeddings complete; FRoGS running"
            if Path(
                "./external/results/scfm_bench/logs/"
                + log_name
            ).exists()
            else "gene embeddings complete; FRoGS pending"
        )
        get_row(rows, label)["gene_go"] = status
        get_row(rows, label)["gene_tissue"] = status


def add_uce_frogs(rows: list[dict[str, str]]) -> None:
    table_rows = read_first_csv(
        Path(
            "./external/results/scfm_bench/frogs/"
            "uce_esm2/scfm_bench_frogs_gene_tasks_summary.csv"
        ),
        Path("results/tables/scfm_bench_frogs_uce_esm2_summary.csv"),
    )
    for src in table_rows:
        if src.get("model") != "uce_esm2":
            continue
        target = "gene_go" if src.get("task") == "go" else "gene_tissue"
        get_row(rows, "UCE frozen")[target] = f"acc={fmt(src.get('accuracy_mean'))} (ESM-2-15B)"


def add_scfoundation_frogs(rows: list[dict[str, str]]) -> None:
    table_rows = read_first_csv(
        Path(
            "./external/results/scfm_bench/frogs/"
            "scfoundation_pos_emb/scfm_bench_frogs_gene_tasks_summary.csv"
        ),
        Path("results/tables/scfm_bench_frogs_scfoundation_pos_emb_summary.csv"),
    )
    for src in table_rows:
        if src.get("model") != "scfoundation_pos_emb":
            continue
        target = "gene_go" if src.get("task") == "go" else "gene_tissue"
        get_row(rows, "scFoundation frozen")[target] = f"acc={fmt(src.get('accuracy_mean'))}"


def add_sccello_frogs(rows: list[dict[str, str]]) -> None:
    table_rows = read_first_csv(
        Path(
            "./external/results/scfm_bench/frogs/"
            "sccello/scfm_bench_frogs_gene_tasks_summary.csv"
        ),
        Path("results/tables/scfm_bench_frogs_sccello_summary.csv"),
    )
    for src in table_rows:
        if src.get("model") != "sccello_256":
            continue
        target = "gene_go" if src.get("task") == "go" else "gene_tissue"
        get_row(rows, "scCello frozen")[target] = f"acc={fmt(src.get('accuracy_mean'))}"


def add_sccello_scad_status(rows: list[dict[str, str]]) -> None:
    native_summary = Path("results/tables/scfm_bench_scad_sccello_native_summary.csv")
    native_value = mean_column(read_csv(native_summary), "test_auc")
    if native_value is not None:
        get_row(rows, "scCello frozen")["drug_sensitivity"] = (
            f"test AUC={fmt(native_value)}"
        )


def add_transcriptformer_scad_status(rows: list[dict[str, str]]) -> None:
    native_summary = Path(
        "results/tables/scfm_bench_scad_transcriptformer_tf_sapiens_native_summary.csv"
    )
    native_value = mean_column(read_csv(native_summary), "test_auc")
    if native_value is not None:
        get_row(rows, "TF-Sapiens frozen")["drug_sensitivity"] = (
            f"test AUC={fmt(native_value)}"
        )


def add_scfoundation_scad_status(rows: list[dict[str, str]]) -> None:
    native_summary = Path("results/tables/scfm_bench_scad_scfoundation_native_summary.csv")
    native_value = mean_column(read_csv(native_summary), "test_auc")
    if native_value is not None:
        get_row(rows, "scFoundation frozen")["drug_sensitivity"] = (
            f"test AUC={fmt(native_value)}"
        )


def add_uce_scad_status(rows: list[dict[str, str]]) -> None:
    native_summary = Path("results/tables/scfm_bench_scad_uce_native_summary.csv")
    native_value = mean_column(read_csv(native_summary), "test_auc")
    if native_value is not None:
        get_row(rows, "UCE frozen")["drug_sensitivity"] = (
            f"test AUC={fmt(native_value)}"
        )


def add_scad_controls(rows: list[dict[str, str]], root: Path) -> None:
    controls = [
        ("Expression baseline", root / "scfm_bench_scad_expression_baseline_summary.csv"),
    ]
    for label, path in controls:
        value = mean_column(read_csv(path), "test_auc")
        if value is not None:
            get_row(rows, label)["drug_sensitivity"] = f"test AUC={fmt(value)}"


def add_expression_classifier_metrics(
    rows: list[dict[str, str]], source: Path
) -> None:
    """Collect the Expression MLP cell-type result from raw metrics."""
    if not source.exists():
        return
    metrics = json.loads(source.read_text(encoding="utf-8"))
    test = metrics.get("test", {})
    accuracy = test.get("accuracy")
    macro_f1 = test.get("f1_macro")
    if accuracy is not None and macro_f1 is not None:
        get_row(rows, "Expression baseline")["cell_type"] = (
            f"acc={float(accuracy):.4f}, macro_F1={float(macro_f1):.4f}"
        )


def add_strict_scad_results(rows: list[dict[str, str]], root: Path) -> None:
    """Use strict-search SCAD means only after all four drugs are complete."""
    summary = read_csv(root / "scfm_bench_scad_strict_hparam_selection_summary.csv")
    for item in summary:
        if item.get("n_drugs") != "4":
            continue
        label = item.get("method", "")
        value = item.get("mean_test_auc", "")
        if label in {
            "scGPT frozen",
            "Geneformer frozen",
            "Geneformer full-FT post-train",
            "scCello frozen",
            "scFoundation frozen",
            "UCE frozen",
            "TF-Sapiens frozen",
            "TEDDY-G 70M full-FT post-train",
            "scCello full-FT post-train",
        } and value:
            get_row(rows, label)["drug_sensitivity"] = f"test AUC={fmt(value)}"


def add_strict_scad_nas_results(rows: list[dict[str, str]]) -> None:
    """Collect completed PT four-drug searches directly from the NAS manifest.

    The historical compact CSV predates the newer PT lanes, so those lanes
    must be discovered from their per-drug ``best.json`` artifacts.  A method
    is promoted only when all four required drugs have a 25-trial result.
    Only post-trained lanes may appear in ``method_rows``: bare backbone
    directories such as ``transcriptformer_tf_sapiens`` or ``uce`` hold
    frozen-embedding searches and must never feed a PT row.
    """
    root = Path(
        "./external/scfm_bench/"
        "scad_strict_hparam_selection_v2"
    )
    method_rows = {
        "geneformer_posttrain": "Geneformer full-FT post-train",
        "geneformer_aosl_pt": "Geneformer ontology PT (AOSL)",
        "geneformer_context_pt": "Geneformer ontology+context PT",
        "geneformer_spore_cell_context_gene": "Geneformer Spore (Cell+Context+Gene) PT",
        "teddy_full_after_mlp_head": "TEDDY-G 70M full-FT post-train",
        "uce_full_after_head": "UCE full-FT post-train (flat CE)",
    }
    drugs = ("Etoposide", "NVP-TAE684", "PLX4720_451Lu", "Sorafenib")
    for directory, label in method_rows.items():
        values: list[float] = []
        for drug in drugs:
            candidates = sorted((root / directory / drug).glob("**/best.json"))
            if not candidates:
                values = []
                break
            data = json.loads(candidates[-1].read_text(encoding="utf-8"))
            if data.get("n_trials") != 25 or data.get("best_auc") is None:
                values = []
                break
            values.append(float(data["best_auc"]))
        if len(values) == len(drugs):
            get_row(rows, label)["drug_sensitivity"] = (
                f"test AUC={fmt(mean(values))} (25-trial strict)"
            )


def add_geneformer_scad_status(rows: list[dict[str, str]]) -> None:
    specs = [
        (
            "Geneformer frozen",
            Path("results/tables/scfm_bench_scad_geneformer_native_summary.csv"),
            "scad_geneformer_native_*.log",
        ),
        (
            "Geneformer full-FT post-train",
            Path("results/tables/scfm_bench_scad_geneformer_posttrain_native_summary.csv"),
            "scad_geneformer_posttrain_native_*.log",
        ),
    ]
    log_root = Path("./external/results/scfm_bench/logs")
    local_log_root = Path("./external/scfm_bench/logs")
    for label, summary, pattern in specs:
        value = mean_column(read_csv(summary), "test_auc")
        if value is not None:
            get_row(rows, label)["drug_sensitivity"] = f"test AUC={fmt(value)}"
            continue
        launched = list(log_root.glob(pattern)) + list(local_log_root.glob(pattern))
        if launched:
            get_row(rows, label)["drug_sensitivity"] = (
                f"running native rerun ({len(launched)}/4 drugs launched)"
            )


def add_teddy_scad_status(rows: list[dict[str, str]]) -> None:
    summary = Path("results/tables/scfm_bench_scad_teddy_native_summary.csv")
    value = mean_column(read_csv(summary), "test_auc")
    if value is not None:
        get_row(rows, "TEDDY-G 70M frozen")["drug_sensitivity"] = f"test AUC={fmt(value)}"
    log_root = Path("./external/results/scfm_bench/logs")
    local_log_root = Path("./external/scfm_bench/logs")
    launched = list(log_root.glob("scad_teddy_native_*.log")) + list(
        local_log_root.glob("scad_teddy_native_*.log")
    )
    if launched:
        get_row(rows, "TEDDY-G 70M frozen")["drug_sensitivity"] = (
            f"running native rerun ({len(launched)}/4 drugs launched)"
        )
    strict_log = Path(
        "./external/results/scfm_bench/logs/"
        "scad_strict_hparam_teddy_full_after_mlp_head.log"
    )
    strict_summary = Path(
        "results/tables/scfm_bench_scad_strict_hparam_selection_summary.csv"
    )
    strict_rows = read_csv(strict_summary)
    teddy_complete = any(
        item.get("method") == "TEDDY-G 70M full-FT post-train"
        and item.get("n_drugs") == "4"
        for item in strict_rows
    )
    if not teddy_complete and strict_log.exists():
        get_row(rows, "TEDDY-G 70M full-FT post-train")["drug_sensitivity"] = (
            "running strict 25-trial SCAD search"
        )


def add_teddy_ontology_status(rows: list[dict[str, str]]) -> None:
    root = Path("./external/results/scfm_bench/scgraph_ontology")
    paths = [
        root / "AIDA_v2_new_teddy_g_70M_full/metrics.json",
        Path("results/tables/ontology/scgraph_ontology_teddy_g_70M_full_metrics.json"),
        Path("results/tables/scgraph_ontology_teddy_g_70M_full_metrics.json"),
        root / "AIDA_v2_new_teddy_g_70M/metrics.json",
    ]
    path = next((candidate for candidate in paths if candidate.exists()), None)
    if path is None:
        status_path = first_existing_path(
            Path("results/tables/ontology/scgraph_ontology_teddy_g_70M_full_status.json")
        )
        if status_path is not None:
            status = json.loads(status_path.read_text(encoding="utf-8"))
            get_row(rows, "TEDDY-G 70M frozen")["ontology"] = status.get(
                "matrix_cell",
                "running full rerun",
            )
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    comparison = (data.get("comparisons") or {}).get("cell_ontology_shortest_path") or {}
    n_labels = comparison.get("n_labels")
    if n_labels is not None and n_labels < 10:
        get_row(rows, "TEDDY-G 70M frozen")["ontology"] = (
            f"running full rerun; old invalid ({n_labels} labels)"
        )
    elif comparison.get("spearman") is not None:
        get_row(rows, "TEDDY-G 70M frozen")["ontology"] = (
            f"CL Spearman={fmt(comparison['spearman'])}"
        )


def add_teddy_posttrain_ontology_status(rows: list[dict[str, str]]) -> None:
    path = first_existing_path(
        Path(
            "./external/results/scfm_bench/scgraph_ontology/"
            "AIDA_v2_new_teddy_g_70M_full_after_mlp_head/metrics.json"
        ),
        Path("results/tables/ontology/scgraph_ontology_teddy_g_70M_full_after_mlp_head_metrics.json"),
    )
    row = get_row(rows, "TEDDY-G 70M full-FT post-train")
    if path is None:
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    comparison = (data.get("comparisons") or {}).get("cell_ontology_shortest_path") or {}
    if comparison.get("spearman") is not None:
        row["ontology"] = f"CL Spearman={fmt(comparison['spearman'])}"


def add_teddy_posttrain_cancer(rows: list[dict[str, str]]) -> None:
    """Collect four-domain AUROC directly from completed TEDDY PT predictions."""
    from sklearn.metrics import roc_auc_score

    root = Path(
        "./external/results/scfm_bench/cancerfinder/"
        "teddy_full_after_mlp_head"
    )
    values: list[float] = []
    for domain in ("Blood", "Bone", "Brain", "Eye"):
        prediction = next(root.glob(f"{domain}/TEDDY/*/predictions.csv"), None)
        if prediction is None:
            continue
        table = read_csv(prediction)
        if not table:
            continue
        y_true = [float(item["y_true"]) for item in table]
        y_pred = [float(item["y_pred"]) for item in table]
        if len(set(y_true)) > 1:
            values.append(roc_auc_score(y_true, y_pred))
    row = get_row(rows, "TEDDY-G 70M full-FT post-train")
    if len(values) == 4:
        row["cancer_finder"] = f"AUROC={fmt(mean(values))}"
    elif values:
        row["cancer_finder"] = f"predictions complete {len(values)}/4; AUROC pending"


def add_transcriptformer_status(rows: list[dict[str, str]]) -> None:
    row = get_row(rows, "TF-Sapiens frozen")
    ontology_metrics = Path(
        "./external/results/scfm_bench/scgraph_ontology/"
        "AIDA_v2_new_transcriptformer_tf_sapiens/metrics.json"
    )
    if not ontology_metrics.exists():
        ontology_metrics = resolve_compact_path(
            Path("results/tables/scgraph_ontology_transcriptformer_tf_sapiens_metrics.json")
        )
    if ontology_metrics.exists():
        data = json.loads(ontology_metrics.read_text(encoding="utf-8"))
        comparison = (data.get("comparisons") or {}).get("cell_ontology_shortest_path") or {}
        if comparison.get("spearman") is not None:
            row["ontology"] = f"CL Spearman={fmt(comparison['spearman'])}"
    else:
        aida_embedding = Path(
            "./external/results/scfm_bench/transcriptformer/"
            "AIDA_v2_new/model_outputs/cell_emb.npy"
        )
        row["ontology"] = (
            "embedding complete; eval pending"
            if aida_embedding.exists()
            else "embedding extraction running (4090D GPU1)"
        )

    tisch_root = Path(
        "./external/results/scfm_bench/transcriptformer/tisch"
    )
    n_tisch = len(list(tisch_root.glob("*/*/embeddings.h5ad"))) if tisch_root.exists() else 0
    row["cancer_finder"] = (
        "embeddings complete; eval pending"
        if n_tisch >= 10
        else f"embeddings {n_tisch}/10; shards running"
    )


def add_geneformer_posttrain_comparison(rows: list[dict[str, str]], path: Path) -> None:
    table_rows = read_csv(path)
    frozen = get_row(rows, "Geneformer frozen")
    post = get_row(rows, "Geneformer full-FT post-train")
    for src in table_rows:
        task = src.get("task", "")
        sub_task = src.get("sub_task", "")
        if task.startswith("cell-type") and sub_task == "frozen reference":
            frozen["cell_type"] = src.get("frozen_value", "—")
        elif task.startswith("cell-type") and sub_task == "full-backbone fine-tune":
            post["cell_type"] = src.get("posttrain_value", "—")
        elif task.startswith("scIB-lite") and sub_task.startswith("overall"):
            post["scib_lite"] = f"overall={src.get('posttrain_value', '—')}"
        elif task.startswith("ontology") and sub_task == "CL ontology graph":
            post["ontology"] = src.get("posttrain_value", "—")
        elif task.startswith("FRoGS GO") and sub_task == "accuracy":
            post["gene_go"] = f"acc={src.get('posttrain_value', '—')}"
        elif task.startswith("FRoGS tissue") and sub_task == "accuracy":
            post["gene_tissue"] = f"acc={src.get('posttrain_value', '—')}"
        elif task.startswith("Cancer-Finder") and sub_task == "AUROC mean":
            post["cancer_finder"] = f"AUROC={src.get('posttrain_value', '—')}"


def get_row(rows: list[dict[str, str]], label: str) -> dict[str, str]:
    for row in rows:
        if row["method_baseline"] == label:
            return row
    row = blank_row(label)
    rows.append(row)
    return row


def write_csv(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            display = display_row(row)
            writer.writerow({column: display.get(column, "—") for column in CSV_COLUMNS})


def write_md(
    rows: list[dict[str, str]],
    path: Path,
    title: str = "Baseline × Downstream Task Matrix",
) -> None:
    columns = CSV_COLUMNS
    headers = [MARKDOWN_HEADERS[column] for column in columns]
    lines = [
        f"# {title}",
        "",
        "Rows are grouped by method/backbone and training setting. Columns are "
        "ordered by task family: cell-oriented transfer tasks first (`Cell "
        "type`, `Cancer-Finder`, `Drug sensitivity`), then gene-oriented "
        "tasks (`Gene-GO`, `Gene-Tissue`), followed by "
        "external regulatory and perturbation-transfer tasks (`UGRN`, "
        "`Perturbation prediction`).",
        "",
        "Cells show the newest compact metric or an explicit execution state. "
        "`not run` means no comparable evaluation has completed; `blocked` "
        "names a known prerequisite; `n/a` means the method does not expose the "
        "representation needed for that task.",
        "",
        "Cell-type cells use the ontology-corrected primary pair "
        "`hAcc, hMacro_F1` when paired per-cell predictions are "
        "available. Strict accuracy/micro-F1/macro-F1 remain in the detailed "
        "cell-type audit table; rows without predictions retain their strict "
        "value with an explicit pending audit rather than an invented score.",
        "",
        "For Drug sensitivity, the seven method rows use the newest available "
        "four-drug strict-search record. Completed 25-trial searches are "
        "reported as complete; the five earlier searches use preserved "
        "15--50-trial interim snapshots and remain identified in the detailed "
        "SCAD provenance tables.",
        "",
        "For Gene-GO/Gene-Tissue, TF-Sapiens and UCE ESM annotations are "
        "inferred from the local gene-embedding artifacts: TF-Sapiens uses "
        "2560-dimensional gene vectors consistent with ESM-2-3B, while UCE "
        "uses 5120-dimensional human protein/gene vectors consistent with "
        "ESM-2-15B.",
        "For UCE and TF-Sapiens flat-CE PT, the external ESM gene vectors are "
        "frozen; their Gene-GO/Gene-Tissue/UGRN Baseline-Emb entries therefore carry forward "
        "the corresponding frozen values and are not re-extracted.",
        "PT execution states are live artifact progress rather than metrics: "
        "UCE/TF-Sapiens Cancer-Finder counts TISCH datasets, and UCE/TF-Sapiens "
        "Drug sensitivity counts Source/Target embedding files. Incomplete "
        "exports are never promoted as scores.",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        display = display_row(row)
        lines.append("| " + " | ".join(display.get(col, "—") for col in columns) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def select_main_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Keep frozen baselines and one declared PT representative per method."""
    selected = []
    for row in rows:
        method = ROW_DISPLAY.get(row["method_baseline"], (row["method_baseline"], ""))[0]
        if method not in MAIN_SELECTED_PT:
            selected.append(row)
            continue
        if row["method_baseline"] in {
            f"{method} frozen",
            MAIN_SELECTED_PT[method],
        }:
            selected.append(row)
    return selected


def write_method_tables(rows: list[dict[str, str]]) -> None:
    """Write full frozen/PT candidate tables for the active tuning backbones."""
    for method, stem in METHOD_TABLES.items():
        method_rows = [
            row
            for row in rows
            if ROW_DISPLAY.get(row["method_baseline"], (row["method_baseline"], ""))[0]
            == method
        ]
        write_csv(method_rows, stem.with_suffix(".csv"))
        write_md(
            method_rows,
            stem.with_suffix(".md"),
            title=f"{method}: Frozen and Post-Training Downstream Results",
        )


def write_experiment2_tables(
    rows: list[dict[str, str]], csv_path: Path, md_path: Path
) -> None:
    """Write the separate Experiment 2 integration/ontology table."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=EXPERIMENT2_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            if row["method_baseline"] == "scTab supervised frozen (exploratory)":
                continue
            display = display_row(row)
            writer.writerow({column: display.get(column, "—") for column in EXPERIMENT2_COLUMNS})

    headers = [MARKDOWN_HEADERS[column] for column in EXPERIMENT2_COLUMNS]
    lines = [
        "# Experiment 2: Integration and Ontology Preservation",
        "",
        "This table is separated from the Experiment 1 transfer matrix because "
        "scIB-lite and Cell Ontology scores evaluate representation structure "
        "rather than the main downstream transfer endpoints.",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        if row["method_baseline"] == "scTab supervised frozen (exploratory)":
            continue
        display = display_row(row)
        lines.append("| " + " | ".join(display.get(column, "—") for column in EXPERIMENT2_COLUMNS) + " |")
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_experiment3_table(rows: list[dict[str, str]], csv_path: Path, md_path: Path) -> None:
    """Write the cell-type-only comparison, including scTab's native head."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=EXPERIMENT3_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            display = display_row(row)
            writer.writerow({column: display.get(column, "—") for column in EXPERIMENT3_COLUMNS})
    headers = [
        "Method",
        "Setting",
        "Cell-type classification (hAcc, hMacro-F1; strict audit)",
    ]
    lines = [
        "# Experiment 3: Cell-Type Classification",
        "",
        "This task-specific comparison includes scTab's native supervised head. "
        "It is intentionally separate from the general downstream-transfer matrix.",
        "",
        "| " + " | ".join(headers) + " |",
        "| --- | --- | --- |",
    ]
    for row in rows:
        display = display_row(row)
        lines.append("| " + " | ".join(display.get(column, "—") for column in EXPERIMENT3_COLUMNS) + " |")
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def display_row(row: dict[str, str]) -> dict[str, str]:
    method, setting = ROW_DISPLAY.get(row["method_baseline"], (row["method_baseline"], ""))
    cell_type = row.get("cell_type", "—")
    # hMicro-F1 equals accuracy for this single-label contract and is not part
    # of the compact matrix. Detailed audit tables retain it separately.
    if cell_type not in {"—", "n/a"}:
        cell_type = ", ".join(
            part.strip()
            for part in cell_type.split(",")
            if "hMicro_F1" not in part and "hMicro-F1" not in part
        )
    return {
        "method": method,
        "setting": setting,
        **{
            task: cell_type if task == "cell_type" else row.get(task, "—")
            for task in TASK_COLUMNS
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables-dir", type=Path, default=Path("results/tables"))
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("results/tables/baseline_downstream_task_matrix.csv"),
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=Path("results/tables/baseline_downstream_task_matrix.md"),
    )
    parser.add_argument(
        "--experiment2-csv",
        type=Path,
        default=Path("results/tables/experiment2/scib_ontology_matrix.csv"),
    )
    parser.add_argument(
        "--experiment2-md",
        type=Path,
        default=Path("results/tables/experiment2/scib_ontology_matrix.md"),
    )
    parser.add_argument(
        "--experiment3-csv",
        type=Path,
        default=Path("results/tables/experiment3/cell_type_classification_matrix.csv"),
    )
    parser.add_argument(
        "--experiment3-md",
        type=Path,
        default=Path("results/tables/experiment3/cell_type_classification_matrix.md"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = [blank_row(label) for label in MAIN_ROW_ORDER]
    for label in ("Expression baseline",):
        row = get_row(rows, label)
        for task in TASK_COLUMNS:
            row[task] = "n/a" if task != "drug_sensitivity" else "not run"
    add_expression_classifier_metrics(
        rows,
        Path("results/metrics/spore_classifier/human_100k_expression_mlp_metrics.json"),
    )
    get_row(rows, "scGPT frozen")["drug_sensitivity"] = (
        "blocked (raw counts missing)"
    )
    get_row(rows, "scCello frozen")["ontology"] = (
        "blocked (Pascal CUDA unsupported; 4090 busy)"
    )
    teddy_posttrain = get_row(rows, "TEDDY-G 70M full-FT post-train")
    for task in TASK_COLUMNS:
        teddy_posttrain[task] = "not evaluated (post-trained embeddings not extracted)"
    root = args.tables_dir
    add_geneformer_posttrain_comparison(rows, root / "geneformer_posttrain_vs_frozen_comparison.csv")
    add_frozen_celltype_probes(rows, read_csv(root / "sporebench_v0_1_frozen_probe_summary.csv"))
    add_corrected_raw_celltype_status(rows)
    add_sccello_posttrain_status(rows)
    add_teddy_posttrain_status(rows)
    add_scib(rows, read_csv(root / "scfm_bench_scib_lite_summary.csv"))
    add_teddy_scib_from_metric(rows)
    add_scfoundation_status(rows)
    add_uce_status(rows)
    add_ontology(rows, read_csv(root / "scfm_bench_scgraph_ontology_summary.csv"))
    add_teddy_ontology_status(rows)
    add_teddy_posttrain_ontology_status(rows)
    add_teddy_posttrain_cancer(rows)
    add_transcriptformer_status(rows)
    add_frogs(rows, read_csv(root / "scfm_bench_frogs_gene_tasks_summary.csv"))
    add_non_scfm_controls(rows, root)
    add_geneformer_posttrain_frogs(rows)
    add_geneformer_structured_pt_frogs(rows)
    add_external_teddy_frogs(rows)
    add_teddy_posttrain_frogs(rows)
    add_uce_frogs(rows)
    add_scfoundation_frogs(rows)
    add_sccello_frogs(rows)
    add_cancer(rows, root)
    add_scad_controls(rows, root)
    add_geneformer_scad_status(rows)
    add_teddy_scad_status(rows)
    add_sccello_scad_status(rows)
    add_transcriptformer_scad_status(rows)
    add_scfoundation_scad_status(rows)
    add_uce_scad_status(rows)
    # Apply the method-wise strict-search snapshot last so the fixed-config
    # historical summaries cannot overwrite a completed/current strict result.
    add_strict_scad_results(rows, root)
    add_strict_scad_nas_results(rows)
    add_ugrn(
        rows,
        read_csv(root / "grn" / "ugrn_baseline_emb_paper_non_hesc_summary.csv"),
    )
    add_geneformer_pt_ugrn_status(rows)
    add_perturbation_prediction(
        rows,
        read_csv(root / "perturbation_prediction" / "perteval_norman1_mlp_summary.csv"),
    )
    add_additional_posttrain_celltype(rows)
    add_method_tuning_candidates(rows)
    add_frozen_gene_vocabulary_controls(rows)
    add_posttrain_downstream_status(rows)
    add_geneformer_posttrain_downstream_status(rows)
    add_ontology_corrected_celltype_metrics(rows)
    # Re-apply completed artifacts after the live-progress helpers.  The
    # progress helpers intentionally initialize unfinished PT cells, but must
    # not overwrite a complete Cancer-Finder or strict-SCAD result.
    add_teddy_posttrain_cancer(rows)
    add_strict_scad_nas_results(rows)
    # scTab is intentionally reported only in Experiment 3, where its native
    # supervised head is the evaluated endpoint.
    rows[:] = [
        row for row in rows if row["method_baseline"] != "scTab supervised frozen (exploratory)"
    ]
    rows[:] = sorted(rows, key=lambda row: MAIN_ROW_ORDER.index(row["method_baseline"]))
    # Keep the complete candidate set in dedicated method tables, while the
    # root matrix remains a compact paper-facing comparison.
    write_method_tables(rows)
    write_csv(select_main_rows(rows), args.output_csv)
    write_md(select_main_rows(rows), args.output_md)
    write_experiment2_tables(rows, args.experiment2_csv, args.experiment2_md)
    experiment3_rows = [blank_row(label) for label in (*MAIN_ROW_ORDER[:-1],
                                                         "scTab supervised frozen (exploratory)",
                                                         MAIN_ROW_ORDER[-1])]
    for target in experiment3_rows:
        source = next((item for item in rows if item["method_baseline"] == target["method_baseline"]), None)
        if source is not None:
            target["cell_type"] = source["cell_type"]
    add_sctab_native_celltype_status(experiment3_rows)
    write_experiment3_table(experiment3_rows, args.experiment3_csv, args.experiment3_md)
    print(f"Wrote {args.output_csv} and {args.output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
