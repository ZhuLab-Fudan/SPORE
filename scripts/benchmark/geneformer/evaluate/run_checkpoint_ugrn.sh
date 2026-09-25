#!/usr/bin/env bash
# Run the reviewed UGRN Baseline-Emb endpoint for one Geneformer gene-vector artifact.
set -euo pipefail

ROOT="${SPORE_ROOT:-.}"
PYTHON_BIN="${PYTHON_BIN:-${ROOT}/Packages/UGRN/.venv/bin/python}"
GENE_CSV="${GENE_CSV:?GENE_CSV is required}"
GENELINK_ROOT="${GENELINK_ROOT:?GENELINK_ROOT is required}"
GENE_MAP="${GENE_MAP:?GENE_MAP is required}"
OUTPUT_DIR="${OUTPUT_DIR:?OUTPUT_DIR is required}"
FEATURE_DIR="${FEATURE_DIR:?FEATURE_DIR is required}"
MODEL_NAME="${MODEL_NAME:?MODEL_NAME is required}"

[[ -s "${GENE_CSV}" ]] || { echo "missing gene-vector artifact: ${GENE_CSV}" >&2; exit 2; }

PYTHONPATH="${ROOT}/src:${ROOT}/Packages/UGRN" \
  "${PYTHON_BIN}" "${ROOT}/scripts/benchmark/tasks/grn/run_ugrn_baseline_emb.py" \
    --genelink-root "${GENELINK_ROOT}" \
    --gene-embedding-csv "${GENE_CSV}" \
    --gene-id-map "${GENE_MAP}" \
    --model-name "${MODEL_NAME}" \
    --output-dir "${OUTPUT_DIR}" \
    --feature-dir "${FEATURE_DIR}" \
    --benchmark "${BENCHMARK:-all}" \
    --dataset "${DATASET:-all}" \
    --train-source "${TRAIN_SOURCE:-STRING:hESC}" \
    --runs "${RUNS:-1}" \
    --epochs "${EPOCHS:-50}" \
    --batch-size "${BATCH_SIZE:-128}" \
    --pair-mode "${PAIR_MODE:-sum}" \
    --pos-neg-ratio "${POS_NEG_RATIO:-1.0}" \
    --eval-scope "${EVAL_SCOPE:-paper_non_hesc}" \
    --no-save-features \
    --device "${DEVICE:-cuda}"
