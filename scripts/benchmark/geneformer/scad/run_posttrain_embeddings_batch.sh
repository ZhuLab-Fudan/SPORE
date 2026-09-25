#!/usr/bin/env bash
set -euo pipefail
ROOT="${SPORE_ROOT:-.}"
MODEL_DIR="${MODEL_DIR:?MODEL_DIR is required}"
OUTPUT_ROOT="${OUTPUT_ROOT:?OUTPUT_ROOT is required}"
DICT_DIR="${DICT_DIR:-./external/scfm_bench_zenodo_17054467_extracted/data/weights/Geneformer/dicts}"
NATIVE_ROOT="${NATIVE_ROOT:-${ROOT}/Packages/scFM-Bench/DrugSensitivity/data/native_inputs}"
PYTHON_BIN="${PYTHON_BIN:-${ROOT}/Packages/Geneformer/.venv/bin/python}"
MODEL_VERSION="${MODEL_VERSION:-V2}"
MODEL_NAME="${MODEL_NAME:-Geneformer-12L}"
mkdir -p "${OUTPUT_ROOT}"
for drug in Etoposide NVP-TAE684 PLX4720_451Lu Sorafenib; do
  for side in Source Target; do
    input="${NATIVE_ROOT}/${drug}/${side}_${drug}.h5ad"; out="${OUTPUT_ROOT}/${drug}/${side}"
    [[ -s "${input}" ]] || { echo "missing ${input}" >&2; exit 1; }
    if [[ -s "${out}/model_outputs/cell_emb.npy" ]]; then echo "[Geneformer PT] skip ${drug}/${side}"; continue; fi
    echo "[Geneformer PT] run ${drug}/${side}"
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" PYTHONUNBUFFERED=1 "${PYTHON_BIN}" \
      -m spore.backbones.extraction.geneformer_h5ad --adata "${input}" \
      --model-dir "${MODEL_DIR}" --dict-dir "${DICT_DIR}" --output-dir "${out}" \
      --dataset-name "scad_${drug}_${side,,}" --layer-key counts --label-col celltype \
      --batch-col batch --batch-size 16 --nproc 4 --layer -2 --device cuda \
      --model-version "${MODEL_VERSION}" --model-name "${MODEL_NAME}"
  done
done
