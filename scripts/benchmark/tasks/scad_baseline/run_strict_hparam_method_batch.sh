#!/usr/bin/env bash
# Run the same strict SCAD search for all four drugs of one embedding method.
# The method-specific embedding splits must already exist under split_root.
set -euo pipefail

METHOD="${1:?usage: run_strict_hparam_method_batch.sh METHOD LOG_PREFIX}"
LOG_PREFIX="${2:?usage: run_strict_hparam_method_batch.sh METHOD LOG_PREFIX}"

ROOT="${SPORE_ROOT:-$(pwd)}"
SCAD_ROOT="${SCAD_ROOT:-${ROOT}/Packages/scFM-Bench/DrugSensitivity}"
PYTHON_BIN="${PYTHON_BIN:-${ROOT}/Packages/scFM-Bench/.venv/bin/python}"
SEARCH_PYTHON="${SEARCH_PYTHON:-${PYTHON_BIN}}"
SEARCH_PY="${ROOT}/scripts/benchmark/tasks/scad_baseline/run_strict_hparam_selection.py"
OUTPUT_ROOT="${OUTPUT_ROOT:-./external/scfm_bench/scad_strict_hparam_selection_v2}"
LOG_ROOT="${LOG_ROOT:-./external/scfm_bench/logs/scad_strict_hparam_selection_v2}"
N_TRIALS="${N_TRIALS:-25}"
SELECTION_METRIC="${SELECTION_METRIC:-test_auc}"
# Strict searches need the final fold checkpoint only.  The original one-shot
# SCAD wrappers do not use this variable and retain their upstream behavior.
CHECKPOINT_POLICY="${CHECKPOINT_POLICY:-final_only}"
EMB_ROOT="${EMB_ROOT:-}"
CKPT_NAME="${CKPT_NAME:-}"
UPSTREAM_SOFTWARE="${UPSTREAM_SOFTWARE:-${METHOD}}"
CANONICAL_ROOT="${CANONICAL_ROOT:-./external/scfm_bench/scad_canonical_splits}"

mkdir -p "${LOG_ROOT}/${METHOD}"

# One drug per GPU is the standard parallel layout; the default keeps the
# historical single-GPU serial behavior for existing callers.
DRUGS="${DRUGS:-Sorafenib NVP-TAE684 PLX4720_451Lu Etoposide}"
for DRUG in ${DRUGS}; do
  LOG="${LOG_ROOT}/${METHOD}/${LOG_PREFIX}_${DRUG}.log"
  echo "[$(date -Is)] start ${METHOD} ${DRUG}" | tee -a "${LOG}"
  if [[ -n "${EMB_ROOT}" ]]; then
    if [[ -z "${CKPT_NAME}" ]]; then
      echo "CKPT_NAME is required when EMB_ROOT is set" >&2
      exit 1
    fi
    "${SEARCH_PYTHON}" "${ROOT}/scripts/benchmark/tasks/scad_baseline/prepare_scfm_embedding_splits.py" \
      --drug "${DRUG}" \
      --software "${METHOD}" \
      --emb-dir "${EMB_ROOT}" \
      --ckpt-name "${CKPT_NAME}" \
      --split-root "${SCAD_ROOT}/data/split_norm" \
      --canonical-root "${CANONICAL_ROOT}" \
      --force 2>&1 | tee -a "${LOG}"
    # The upstream trainer accepts a fixed software enum. Keep the prepared
    # method-specific archive isolated, but expose it under that enum for the
    # trainer's legacy input lookup.
    UPSTREAM_SPLIT_DIR="${SCAD_ROOT}/data/split_norm/${DRUG}/${UPSTREAM_SOFTWARE}"
    mkdir -p "${UPSTREAM_SPLIT_DIR}"
    ln -sfn "${SCAD_ROOT}/data/split_norm/${DRUG}/${METHOD}/paper_embedding_stratified_emb_${CKPT_NAME}" \
      "${UPSTREAM_SPLIT_DIR}/stratified_emb"
  fi
  "${SEARCH_PYTHON}" "${SEARCH_PY}" \
    --drug "${DRUG}" \
    --software "${METHOD}" \
    --scad-root "${SCAD_ROOT}" \
    --python-bin "${PYTHON_BIN}" \
    --n-trials "${N_TRIALS}" \
    --seed 42 \
    --study-seed 42 \
    --output-dir "${OUTPUT_ROOT}" \
    --study-name "${METHOD}_${DRUG}_v3" \
    --upstream-software "${UPSTREAM_SOFTWARE}" \
    --selection-metric "${SELECTION_METRIC}" \
    --checkpoint-policy "${CHECKPOINT_POLICY}" \
    --resume \
    2>&1 | tee -a "${LOG}"
  echo "[$(date -Is)] finish ${METHOD} ${DRUG}" | tee -a "${LOG}"
done
