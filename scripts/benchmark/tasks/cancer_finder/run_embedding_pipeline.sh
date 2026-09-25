#!/usr/bin/env bash
set -euo pipefail

# Run the common post-export Cancer-Finder path for any embedding method.
# Model-specific extraction remains in the corresponding method directory.
ROOT="${SPORE_ROOT:-$(pwd)}"
BENCH_ROOT="${BENCH_ROOT:-./external/results/scfm_bench}"
CLASSIFIER_ROOT="${CLASSIFIER_ROOT:-${ROOT}/Packages/scFM-Bench}"
PYTHON_BIN="${PYTHON_BIN:-${ROOT}/.venv/bin/python}"
EMBEDDING_ROOT="${EMBEDDING_ROOT:?EMBEDDING_ROOT is required}"
INPUT_DIR="${INPUT_DIR:?INPUT_DIR is required}"
INPUT_FEATURES="${INPUT_FEATURES:?INPUT_FEATURES is required}"
OUTPUT_ROOT="${OUTPUT_ROOT:?OUTPUT_ROOT is required}"
LOG_PREFIX="${LOG_PREFIX:?LOG_PREFIX is required}"
EXPECTED_DATASETS="${EXPECTED_DATASETS:-10}"
RUN_EVAL="${RUN_EVAL:-1}"

embedding_count="$(find "${EMBEDDING_ROOT}" -type f -path '*/model_outputs/cell_emb.npy' | wc -l)"
if [[ "${embedding_count}" -ne "${EXPECTED_DATASETS}" ]]; then
  echo "incomplete embedding export: ${embedding_count}/${EXPECTED_DATASETS}" >&2
  exit 2
fi

if [[ "${SKIP_PREPARE:-0}" != "1" ]]; then
  REPORT="${INPUT_DIR}/prepare_report.json"
  # Native TISCH embedding artifacts retain the benchmark malignancy label under
  # this column. Do not override it with the CELLxGENE cell-type convention used
  # by unrelated cell-classification tasks.
  PREPARE_ARGS=(
    --embedding-root "${EMBEDDING_ROOT}"
    --output-dir "${INPUT_DIR}"
    --embedding-key "${INPUT_FEATURES}"
    --label-col "${LABEL_COL:-Celltype (malignancy)}"
    --malignant-value "${MALIGNANT_VALUE:-Malignant cells}"
    --report "${REPORT}"
  )
  if [[ -n "${TISCH_INPUT_ROOT:-}" ]]; then
    PREPARE_ARGS+=(--input-root "${TISCH_INPUT_ROOT}")
  fi
  "${PYTHON_BIN}" "${ROOT}/scripts/benchmark/tasks/cancer_finder/prepare_tisch_inputs.py" \
    "${PREPARE_ARGS[@]}"
fi

if [[ "${RUN_EVAL}" == "0" ]]; then
  exit 0
fi

INPUT_DIR="${INPUT_DIR}" \
BENCH_ROOT="${CLASSIFIER_ROOT}" \
OUTPUT_ROOT="${OUTPUT_ROOT}" \
INPUT_FEATURES="${INPUT_FEATURES}" \
LOG_PREFIX="${LOG_PREFIX}" \
GPU_ID="${GPU_ID:-0}" \
DOMAINS="${DOMAINS:-Blood Bone Brain Eye}" \
GENE_NUM="${GENE_NUM:?GENE_NUM is required}" \
MAX_EPOCH="${MAX_EPOCH:-80}" \
PATIENCE="${PATIENCE:-12}" \
BATCH_SIZE="${BATCH_SIZE:-256}" \
LEARNING_RATE="${LEARNING_RATE:-1e-3}" \
DROPOUT="${DROPOUT:-0.1}" \
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-6}" \
  bash "${ROOT}/scripts/benchmark/tasks/cancer_finder/run_cancerfinder.sh"
