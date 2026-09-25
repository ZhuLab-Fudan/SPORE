#!/usr/bin/env bash
# Export one Geneformer checkpoint's input vocabulary and score Gene-GO/Tissue.
set -euo pipefail

ROOT="${SPORE_ROOT:-.}"
GENEFORMER_PYTHON="${GENEFORMER_PYTHON:-${ROOT}/Packages/Geneformer/.venv/bin/python}"
SPORE_PYTHON="${SPORE_PYTHON:-${ROOT}/.venv/bin/python}"
MODEL_DIR="${MODEL_DIR:?MODEL_DIR is required}"
DICT_DIR="${DICT_DIR:?DICT_DIR is required}"
GENE_EMB_DIR="${GENE_EMB_DIR:?GENE_EMB_DIR is required}"
TASK_OUTPUT_DIR="${TASK_OUTPUT_DIR:?TASK_OUTPUT_DIR is required}"
MODEL_NAME="${MODEL_NAME:?MODEL_NAME is required}"
WEIGHTS_ROOT="${WEIGHTS_ROOT:?WEIGHTS_ROOT is required}"
GENE_MAP="${GENE_MAP:?GENE_MAP is required}"

[[ -s "${MODEL_DIR}/model.safetensors" ]] || {
  echo "missing converted Geneformer checkpoint: ${MODEL_DIR}/model.safetensors" >&2
  exit 2
}

"${GENEFORMER_PYTHON}" "${ROOT}/scripts/benchmark/tasks/frogs/extract_gene_embeddings.py" \
  --weights-root "${WEIGHTS_ROOT}" \
  --gene-map "${GENE_MAP}" \
  --models geneformer_pt \
  --geneformer-model-dir "${MODEL_DIR}" \
  --geneformer-dict-dir "${DICT_DIR}" \
  --geneformer-output-name "${MODEL_NAME}" \
  --output-dir "${GENE_EMB_DIR}" \
  --report "${GENE_EMB_DIR}/report.json"

"${SPORE_PYTHON}" "${ROOT}/scripts/benchmark/tasks/frogs/run_gene_tasks.py" \
  --frogs-root "${FROGS_ROOT:-${ROOT}/Packages/scFM-Bench/FRoGS}" \
  --gene-emb-dir "${GENE_EMB_DIR}" \
  --output-dir "${TASK_OUTPUT_DIR}" \
  --seeds "${SEED:-37}" \
  --include-model "${MODEL_NAME}" \
  --n-jobs "${N_JOBS:--1}"
