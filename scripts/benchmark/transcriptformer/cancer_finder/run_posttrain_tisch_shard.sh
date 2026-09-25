#!/usr/bin/env bash
set -euo pipefail

# Generated Cancer export shard. This single-domain variant shares the same
# checkpoint, preprocessing, and output root as run_posttrain_tisch.sh, but
# never writes the global completion sentinel.
ROOT="${SPORE_ROOT:-./external/Spore}"
BENCH_ROOT="${BENCH_ROOT:-./external/results/scfm_bench}"
PYTHON_BIN="${PYTHON_BIN:-${ROOT}/Packages/TranscriptFormer/.venv/bin/python}"
BASE_CONFIG="${BASE_CONFIG:-${ROOT}/src/config/backbone/transcriptformer_celltype_full_after_head_raw_100k_seed37.yaml}"
CHECKPOINT="${CHECKPOINT:-./external/sporebench_v0_1/results/transcriptformer_celltype_full_after_head_raw_100k_seed37/best_model.pt}"
INPUT_ROOT="${INPUT_ROOT:-${BENCH_ROOT}/transcriptformer_inputs/tisch}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${BENCH_ROOT}/transcriptformer/tisch_full_after_head}"

if [[ -z "${TISCH_DATASET:-}" ]]; then
  echo "TISCH_DATASET is required (relative stem without _ensembl.h5ad)" >&2
  exit 2
fi

input="${INPUT_ROOT}/${TISCH_DATASET}_ensembl.h5ad"
output="${OUTPUT_ROOT}/${TISCH_DATASET}"
if [[ ! -s "${input}" ]]; then
  echo "missing TISCH input: ${input}" >&2
  exit 1
fi
if [[ -s "${output}/model_outputs/cell_emb.npy" ]]; then
  echo "[TF PT shard] skip ${TISCH_DATASET}: embedding already exists"
  exit 0
fi

mkdir -p "${output}"
echo "[TF PT shard] run ${TISCH_DATASET}"
"${PYTHON_BIN}" -m spore.backbones.extraction.transcriptformer_posttrain \
  --config "${BASE_CONFIG}" --input-h5ad "${input}" --output-dir "${output}" \
  --posttrain-checkpoint "${CHECKPOINT}"

echo "[TF PT shard] complete ${TISCH_DATASET}"
