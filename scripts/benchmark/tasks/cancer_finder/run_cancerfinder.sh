#!/usr/bin/env bash
set -euo pipefail

SPORE_ROOT="${SPORE_ROOT:-$(pwd)}"
BENCH_ROOT="${BENCH_ROOT:-${SPORE_ROOT}/Packages/scFM-Bench}"
PYTHON_BIN="${PYTHON_BIN:-${SPORE_ROOT}/.venv/bin/python}"
INPUT_FEATURES="${INPUT_FEATURES:-scGPT}"
INPUT_DIR="${INPUT_DIR:-./external/results/scfm_bench/cancerfinder_inputs/TISCH_scgpt}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./external/results/scfm_bench/cancerfinder/scgpt}"
LOG_DIR="${LOG_DIR:-./external/results/scfm_bench/logs}"
LOG_PREFIX="${LOG_PREFIX:-cancerfinder_scgpt}"
GPU_ID="${GPU_ID:-0}"
MAX_EPOCH="${MAX_EPOCH:-80}"
PATIENCE="${PATIENCE:-12}"
BATCH_SIZE="${BATCH_SIZE:-256}"
LEARNING_RATE="${LEARNING_RATE:-1e-3}"
DROPOUT="${DROPOUT:-0.1}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-6}"
DOMAINS="${DOMAINS:-Blood Bone Brain Eye}"
GENE_NUM="${GENE_NUM:-1}"

mkdir -p "${OUTPUT_ROOT}" "${LOG_DIR}"

cd "${BENCH_ROOT}/SequencingCancerFinder"
export PYTHONPATH="${BENCH_ROOT}:${PYTHONPATH:-}"

for val_domain in ${DOMAINS}; do
  log="${LOG_DIR}/${LOG_PREFIX}_${val_domain}.log"
  out="${OUTPUT_ROOT}/${val_domain}"
  mkdir -p "${out}"
  {
    echo "[cancerfinder] start ${val_domain} $(date --iso-8601=seconds)"
    "${PYTHON_BIN}" train.py \
      --gpu_id "${GPU_ID}" \
      --val_domain "${val_domain}" \
      --train_dir "${INPUT_DIR}" \
      --val_dir "${INPUT_DIR}" \
      --input_features "${INPUT_FEATURES}" \
      --lr "${LEARNING_RATE}" \
      --max_epoch "${MAX_EPOCH}" \
      --patience "${PATIENCE}" \
      --dropout "${DROPOUT}" \
      --weight_decay "${WEIGHT_DECAY}" \
      --batch_size "${BATCH_SIZE}" \
      --label_str label \
      --output "${out}" \
      --NEED_ROWS 20000 \
      --gene_num "${GENE_NUM}" \
      --num_classes 1
    echo "[cancerfinder] done ${val_domain} $(date --iso-8601=seconds)"
  } 2>&1 | tee -a "${log}"
done
