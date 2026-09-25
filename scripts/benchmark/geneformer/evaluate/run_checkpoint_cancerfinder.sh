#!/usr/bin/env bash
# Wait for a Geneformer TISCH export, then run the shared Cancer-Finder readout.
#
# This changes no Cancer-Finder preprocessing or classifier behavior. It only
# turns the checkpoint-specific exporter completion sentinel into a reusable
# dependency boundary for a separately scheduled downstream readout.
set -euo pipefail

ROOT="${SPORE_ROOT:-./external/Spore}"
EMBEDDING_ROOT="${EMBEDDING_ROOT:?EMBEDDING_ROOT is required}"
SENTINEL="${EMBEDDING_ROOT}/TISCH_EXTRACTION_COMPLETE.json"
MAX_WAIT_SECONDS="${MAX_WAIT_SECONDS:-43200}"
waited=0
mkdir -p "${EMBEDDING_ROOT}"
while [[ ! -f "${SENTINEL}" ]]; do
  # Older exports predate the sentinel contract; a complete ten-dataset set is
  # still an unambiguous successful handoff.
  embedding_count="$(find "${EMBEDDING_ROOT}" -type f -path '*/model_outputs/cell_emb.npy' | wc -l)"
  if [[ "${embedding_count}" -eq 10 ]]; then
    printf '{"status":"complete","embedding_count":10,"inferred_from":"cell_emb_files"}\n' > "${SENTINEL}"
    break
  fi
  if (( waited >= MAX_WAIT_SECONDS )); then
    echo "timed out waiting for ${SENTINEL}" >&2
    exit 3
  fi
  sleep 60
  waited=$((waited + 60))
done

export EMBEDDING_ROOT
export INPUT_DIR="${INPUT_DIR:?INPUT_DIR is required}"
export INPUT_FEATURES="${INPUT_FEATURES:-Geneformer}"
export OUTPUT_ROOT="${OUTPUT_ROOT:?OUTPUT_ROOT is required}"
export LOG_PREFIX="${LOG_PREFIX:-cancerfinder_geneformer_checkpoint}"
export GENE_NUM="${GENE_NUM:-256}"
export GPU_ID="${GPU_ID:-0}"
export CLASSIFIER_ROOT="${CLASSIFIER_ROOT:-${ROOT}/Packages/scFM-Bench}"
export PYTHON_BIN="${PYTHON_BIN:-${ROOT}/.venv/bin/python}"
exec "${ROOT}/scripts/benchmark/tasks/cancer_finder/run_embedding_pipeline.sh"
