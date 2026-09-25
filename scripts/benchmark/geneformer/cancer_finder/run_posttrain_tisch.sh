#!/usr/bin/env bash
set -euo pipefail
ROOT="${SPORE_ROOT:-.}"
INPUT_ROOT="${INPUT_ROOT:-./external/results/scfm_bench/tisch_h5ad}"
OUTPUT_ROOT="${OUTPUT_ROOT:?OUTPUT_ROOT is required}"
MODEL_DIR="${MODEL_DIR:?MODEL_DIR is required}"
DICT_DIR="${DICT_DIR:-./external/scfm_bench_zenodo_17054467_extracted/data/weights/Geneformer/dicts}"
PYTHON_BIN="${PYTHON_BIN:-${ROOT}/Packages/Geneformer/.venv/bin/python}"
MODEL_VERSION="${MODEL_VERSION:-V2}"
MODEL_NAME="${MODEL_NAME:-Geneformer-12L}"
MODEL_INPUT_SIZE="${MODEL_INPUT_SIZE:-2048}"
find "${INPUT_ROOT}" -type f -name '*.h5ad' -print0 | sort -z | while IFS= read -r -d '' h5ad; do
  relative="${h5ad#${INPUT_ROOT}/}"; tissue="${relative%%/*}"; dataset="$(basename "${h5ad}" .h5ad)"; out="${OUTPUT_ROOT}/${tissue}/${dataset}"
  if [[ -s "${out}/model_outputs/cell_emb.npy" ]]; then echo "[Geneformer PT] skip ${tissue}/${dataset}"; continue; fi
  echo "[Geneformer PT] run ${tissue}/${dataset}"
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" PYTHONUNBUFFERED=1 "${PYTHON_BIN}" \
    -m spore.backbones.extraction.geneformer_h5ad --adata "${h5ad}" \
    --model-dir "${MODEL_DIR}" --dict-dir "${DICT_DIR}" --output-dir "${out}" \
    --dataset-name "tisch_${dataset}" --layer-key X --gene-col gene_symbols \
    --label-col "Celltype (malignancy)" --batch-col dataset --batch-size 16 --nproc 4 --device cuda \
    --model-version "${MODEL_VERSION}" --model-name "${MODEL_NAME}" \
    --model-input-size "${MODEL_INPUT_SIZE}"
done
