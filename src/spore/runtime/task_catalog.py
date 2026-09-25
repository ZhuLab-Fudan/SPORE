"""Stable task and placement vocabulary for checkpoint evaluation queues."""

from __future__ import annotations

from spore.tasks.drug_sensitivity import SCAD_DRUGS

E1_TASKS = (
    "cell_type",
    "cancer_finder",
    "drug_sensitivity",
    "frogs_go",
    "frogs_tissue",
    "ugrn",
)

# Drug Sensitivity is one E1 task family. Its SCAD upstream protocol has four
# independent drug runs followed by a macro-average collection step.

METHOD_POOLS = {
    "geneformer": "geneformer",
    "uce": "large_gpu",
    "transcriptformer": "large_gpu",
}

WORKER_POOLS = {
    "geneformer": tuple(
        {"machine": machine, "gpu": gpu}
        for machine in ("local", "local")
        for gpu in range(4)
    ),
    "large_gpu": tuple(
        {"machine": "local", "gpu": gpu} for gpu in range(4)
    ),
}


def task_ids(required: tuple[str, ...] | None = None) -> tuple[str, ...]:
    """Return the requested task vocabulary, defaulting to the E1 suite."""

    return required or E1_TASKS
