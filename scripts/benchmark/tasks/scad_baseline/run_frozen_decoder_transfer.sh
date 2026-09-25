#!/usr/bin/env bash
# Prepare one checkpoint-specific SCAD split and apply a saved frozen decoder.
set -euo pipefail

DRUG="${1:?usage: run_frozen_decoder_transfer.sh DRUG}"
ROOT="${SPORE_ROOT:-$(pwd)}"
SCAD_ROOT="${SCAD_ROOT:-${ROOT}/Packages/scFM-Bench/DrugSensitivity}"
PYTHON_BIN="${PYTHON_BIN:-${ROOT}/.venv/bin/python}"
METHOD="${METHOD:?METHOD is required}"
UPSTREAM_SOFTWARE="${UPSTREAM_SOFTWARE:-${METHOD}}"
EMB_ROOT="${EMB_ROOT:?EMB_ROOT is required}"
CKPT_NAME="${CKPT_NAME:?CKPT_NAME is required}"
PARAMS_ROOT="${PARAMS_ROOT:?PARAMS_ROOT is required}"
OUTPUT_ROOT="${OUTPUT_ROOT:?OUTPUT_ROOT is required}"
# Keep the historical UCE launch YAMLs working while making the frozen
# decoder provenance explicit for every new backbone-specific paired run.
FROZEN_METHOD="${FROZEN_METHOD:-uce}"
PARAMS_FILENAME="${PARAMS_FILENAME:-best_interim.json}"

"${PYTHON_BIN}" "${ROOT}/scripts/benchmark/tasks/scad_baseline/prepare_scfm_embedding_splits.py" \
  --drug "${DRUG}" --software "${METHOD}" --emb-dir "${EMB_ROOT}" \
  --ckpt-name "${CKPT_NAME}" --split-root "${SCAD_ROOT}/data/split_norm" --force

upstream_dir="${SCAD_ROOT}/data/split_norm/${DRUG}/${UPSTREAM_SOFTWARE}"
mkdir -p "${upstream_dir}"
ln -sfn \
  "${SCAD_ROOT}/data/split_norm/${DRUG}/${METHOD}/paper_embedding_stratified_emb_${CKPT_NAME}" \
  "${upstream_dir}/stratified_emb"

# Frozen-parameter ledgers use either a per-drug outer level (historical
# UCE layout) or the method name directly (v2 strict-search layout).
if [[ -f "${PARAMS_ROOT}/${DRUG}/${FROZEN_METHOD}/${DRUG}/${PARAMS_FILENAME}" ]]; then
  params_json="${PARAMS_ROOT}/${DRUG}/${FROZEN_METHOD}/${DRUG}/${PARAMS_FILENAME}"
else
  params_json="${PARAMS_ROOT}/${FROZEN_METHOD}/${DRUG}/${PARAMS_FILENAME}"
fi

"${PYTHON_BIN}" "${ROOT}/scripts/benchmark/tasks/scad_baseline/run_frozen_decoder_transfer.py" \
  --drug "${DRUG}" \
  --params-json "${params_json}" \
  --software "${METHOD}" \
  --upstream-software "${UPSTREAM_SOFTWARE}" \
  --scad-root "${SCAD_ROOT}" \
  --python-bin "${PYTHON_BIN}" \
  --output "${OUTPUT_ROOT}/${DRUG}/result.json"
