#!/usr/bin/env bash
# Export native four-drug SCAD embeddings for an arbitrary Geneformer checkpoint.
#
# Conversion is checkpoint-specific; SCAD preprocessing and extraction remain
# in the reviewed shared Geneformer task runner.
set -euo pipefail

ROOT="${SPORE_ROOT:-./external/Spore}"
PYTHON_BIN="${GENEFORMER_PYTHON:-${ROOT}/Packages/Geneformer/.venv/bin/python}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:?CHECKPOINT_DIR is required}"
HF_DIR="${HF_DIR:?HF_DIR is required}"
OUTPUT_ROOT="${OUTPUT_ROOT:?OUTPUT_ROOT is required}"

if [[ "${SKIP_CONVERSION:-0}" == "1" ]]; then
  [[ -s "${HF_DIR}/model.safetensors" ]] || {
    echo "SKIP_CONVERSION=1 requires ${HF_DIR}/model.safetensors" >&2
    exit 2
  }
else
  "${PYTHON_BIN}" "${ROOT}/scripts/benchmark/geneformer/posttrain/convert_checkpoint.py" \
    --checkpoint-dir "${CHECKPOINT_DIR}" \
    --output-dir "${HF_DIR}" \
    --device cpu
fi

export MODEL_DIR="${HF_DIR}"
export OUTPUT_ROOT
export DICT_DIR="${DICT_DIR:-./external/scfm_bench_zenodo_17054467_extracted/data/weights/Geneformer/dicts}"
export NATIVE_ROOT="${NATIVE_ROOT:-${ROOT}/Packages/scFM-Bench/DrugSensitivity/data/native_inputs}"
export PYTHON_BIN
export MODEL_VERSION="${MODEL_VERSION:-V1}"
export MODEL_NAME="${MODEL_NAME:-Geneformer-V1-10M}"
"${ROOT}/scripts/benchmark/geneformer/scad/run_posttrain_embeddings_batch.sh"
