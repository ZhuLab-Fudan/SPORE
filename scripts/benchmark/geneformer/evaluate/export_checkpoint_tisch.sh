#!/usr/bin/env bash
# Export Cancer-Finder-native TISCH embeddings for an arbitrary Geneformer checkpoint.
#
# The Cancer-Finder preprocessing and embedding implementation remain in the
# established post-training runner. This adapter only supplies a checkpoint,
# a converted Hugging Face model directory, and an isolated output namespace.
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
export INPUT_ROOT="${INPUT_ROOT:-./external/results/scfm_bench/tisch_h5ad}"
export OUTPUT_ROOT
export DICT_DIR="${DICT_DIR:-./external/baseline_weights/geneformer/ctheodoris_Geneformer/geneformer/gene_dictionaries_30m}"
export PYTHON_BIN
export MODEL_VERSION="${MODEL_VERSION:-V1}"
export MODEL_NAME="${MODEL_NAME:-Geneformer-V1-10M}"
export MODEL_INPUT_SIZE="${MODEL_INPUT_SIZE:-2048}"
# Some package-local Geneformer environments are intentionally minimal and do
# not install the checkout as an editable wheel. Keep native imports explicit
# without changing the tokenizer or embedding implementation.
export PYTHONPATH="${ROOT}/Packages/Geneformer${PYTHONPATH:+:${PYTHONPATH}}"
"${ROOT}/scripts/benchmark/geneformer/cancer_finder/run_posttrain_tisch.sh"

embedding_count="$(find "${OUTPUT_ROOT}" -type f -path '*/model_outputs/cell_emb.npy' | wc -l)"
if [[ "${embedding_count}" -ne 10 ]]; then
  echo "expected 10 TISCH embeddings, found ${embedding_count}" >&2
  exit 2
fi
printf '{"status":"complete","checkpoint_dir":"%s","embedding_count":10}\n' "${CHECKPOINT_DIR}" \
  > "${OUTPUT_ROOT}/TISCH_EXTRACTION_COMPLETE.json"
