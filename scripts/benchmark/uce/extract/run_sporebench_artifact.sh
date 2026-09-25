#!/usr/bin/env bash
set -euo pipefail

INPUT="${1:?usage: scripts/benchmark/uce/extract/run_sporebench_artifact.sh INPUT_H5AD OUTPUT_DIR WORK_DIR [BATCH_SIZE]}"
OUTPUT_DIR="${2:?usage: scripts/benchmark/uce/extract/run_sporebench_artifact.sh INPUT_H5AD OUTPUT_DIR WORK_DIR [BATCH_SIZE]}"
WORK_DIR="${3:?usage: scripts/benchmark/uce/extract/run_sporebench_artifact.sh INPUT_H5AD OUTPUT_DIR WORK_DIR [BATCH_SIZE]}"
BATCH_SIZE="${4:-8}"

ROOT="${SPORE_ROOT:-.}"
UCE_ROOT="${UCE_ROOT:-${ROOT}/Packages/UCE}"
UCE_ASSET_DIR="${UCE_ASSET_DIR:-./external/baseline_weights/uce/full_model}"
PYTHON_BIN="${PYTHON_BIN:-${UCE_ROOT}/.venv/bin/python}"
PREPARED="${WORK_DIR}/input_gene_symbols.h5ad"
UCE_ADATA="${WORK_DIR}/input_gene_symbols_uce_adata.h5ad"
PROTEIN_DIR="${UCE_ASSET_DIR}/protein_embeddings"

mkdir -p "${WORK_DIR}" "${OUTPUT_DIR}"
mkdir -p "${UCE_ROOT}/model_files"
if [[ ! -e "${UCE_ROOT}/model_files/protein_embeddings" ]]; then
  ln -s "${PROTEIN_DIR}" "${UCE_ROOT}/model_files/protein_embeddings"
fi

if [[ ! -f "${PREPARED}" ]]; then
  PYTHONPATH="${ROOT}/src" "${PYTHON_BIN}" "${ROOT}/scripts/benchmark/uce/data/prepare_input.py" \
    --input-h5ad "${INPUT}" \
    --output-h5ad "${PREPARED}" \
    --gene-symbol-column feature_name
fi

if [[ ! -f "${UCE_ADATA}" ]]; then
  (
    cd "${UCE_ROOT}"
    "${PYTHON_BIN}" eval_single_anndata.py \
      --adata_path "${PREPARED}" \
      --dir "${WORK_DIR}/" \
      --species human \
      --model_loc "${UCE_ASSET_DIR}/33l_8ep_1024t_1280.torch" \
      --nlayers 33 \
      --spec_chrom_csv_path "${UCE_ASSET_DIR}/species_chrom.csv" \
      --token_file "${UCE_ASSET_DIR}/all_tokens.torch" \
      --protein_embeddings_dir "${PROTEIN_DIR}/" \
      --offset_pkl_path "${UCE_ASSET_DIR}/species_offsets.pkl" \
      --batch_size "${BATCH_SIZE}" \
      --filter False
  )
fi

PYTHONPATH="${ROOT}/src" "${PYTHON_BIN}" "${ROOT}/scripts/benchmark/uce/extract/export_embeddings.py" \
  --input-h5ad "${UCE_ADATA}" \
  --source-h5ad "${INPUT}" \
  --output-dir "${OUTPUT_DIR}"
