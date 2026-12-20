# SPORE

This repository contains the code for
**SPORE: Semantic-Aware Global Post-Training for Reusable Single-Cell Representations.**

SPORE post-trains a single-cell foundation model once using cell identity,
biological context, and gene semantics where supported. The resulting
checkpoint can be reused across studies and downstream tasks.

The repository includes post-training objectives, backbone runners,
experiment configurations, and evaluation scripts.

## Method at a glance

SPORE globally post-trains a pretrained single-cell foundation model on a
heterogeneous cell corpus, then reuses one validation-selected checkpoint
across target studies and tasks. Its semantic supervision combines
ontology-aware cell identity, biological context, and, where the backbone has
a suitable trainable gene representation, GenePT alignment. The cell objective
uses asymmetric Cell Ontology soft labels; the context objective aligns cell
representations against a fixed bank of frozen tissue and condition embeddings.
Missing supervision is masked at the corresponding branch.

Semantic heads are initialized while the backbone is frozen (Stage 1), then
jointly adapted with the permitted backbone parameters (Stage 2). Geneformer,
scCello, and TEDDY-G use all three branches. UCE and TF-Sapiens use cell and
context supervision, with GenePT alignment disabled because their native gene
interfaces remain fixed. At deployment, the selected backbone checkpoint is
frozen; downstream tasks may fit readouts on fixed representations or use the
learned semantic heads directly.

![SPORE method: global semantic post-training and checkpoint reuse](assets/spore_method.png)

## Experiments

The experiment IDs in the scripts and configuration files follow the four
experiments in the paper.

| ID | Experiment | Questions |
| --- | --- | --- |
| E1 | Frozen Downstream Transfer | **Probed Transfer:** Does post-training improve frozen representations over pretrained checkpoints across diverse downstream tasks? |
| E2 | Representation Accessibility and Geometry | **Embedding Space:** How does post-training reshape the embedding space in terms of biological structure, few-shot accessibility, and continuity? |
| E3 | Probe-Free Semantic Inference | **Direct Inference:** Can the post-trained semantic heads predict cell identity and biological context directly without training a probe? |
| E4 | Supervision Ablations and Data Efficiency | **Mechanism & Data Efficiency:** Which supervision signals, gradient/sensitivity behaviors, and data-scaling factors drive post-training performance? |

## Repository map

- `src/spore/`: objectives, backbone adapters, checkpoint and task runtime,
  task metrics, and embedding artifact contracts.
- `configs/posttraining/`: five backbone recipes and a fixed-step data efficiency recipe (E4).
- `configs/ablation/`: four Geneformer component-control recipes; Frozen is
  the no-post-training reference.
- `configs/local_profile.example.yaml`: logical resource names and example
  bindings. Replace the example paths with your local resources.
- `src/config/scientific/{suites,protocols}/`: task suites and evaluation protocols for frozen transfer (E1).
- `scripts/`: selected data preparation, evaluation, aggregation, and figure
  generation entry points.
- `assets/spore_method.png`: overview of supervision and checkpoint reuse.

## Environment and resources

Start with the upstream environment for the backbone you intend to use. Then
install SPORE while preserving the backbone's dependency versions.

```bash
uv pip install --no-deps -e .
```

Install the corresponding upstream package: [Geneformer](https://github.com/epigen/Geneformer),
[scCello](https://github.com/DeepGraphLearning/scCello),
[TEDDY-G 70M](https://huggingface.co/Merck/TEDDY),
[UCE](https://github.com/snap-stanford/UCE), or
[TranscriptFormer](https://github.com/czi-ai/transcriptformer). Their
installation instructions define the backbone dependencies. Geneformer and
the data efficiency subset script use `datasets`. TF-Sapiens uses `omegaconf`. The
included `uv.lock` provides a Python 3.10 environment for common CLI and task
utilities; backbone environments may have different dependency versions.

For UCE, set `UCE_ROOT` to the upstream checkout containing `eval_data.py`
and `model.py`, or add that checkout to `PYTHONPATH`. The example profile
uses `./external/UCE`. To use gene symbols as the variable names in a
prepared H5AD file, run:

```bash
python scripts/benchmark/uce/data/prepare_input.py \
  --input-h5ad inputs/cells.h5ad --output-h5ad inputs/uce.h5ad
```

The script reads symbols from `var["feature_name"]` by default and writes a
coverage report to `inputs/uce.mapping.json`.

TF-Sapiens uses a separate Python 3.11 environment with the
[upstream TranscriptFormer 0.6.1 dependencies](https://github.com/czi-ai/transcriptformer/blob/main/pyproject.toml),
including PyTorch 2.5.1. For example:

```bash
uv venv --python 3.11 .venv-tf
uv pip install --python .venv-tf/bin/python transcriptformer==0.6.1 omegaconf==2.3.1
uv pip install --python .venv-tf/bin/python --no-deps -e .
```

### Data and resource setup

To reproduce the paper's split, prepare 100,000 human cells from
[CELLxGENE Census LTS 2025-11-08](https://chanzuckerberg.github.io/cellxgene-census/cellxgene_census_docsite_data_release_info.html).
Assign each donor to a single partition. The paper uses 69,809 cells for
post-training, 15,001 for validation, and 15,190 for testing. Keep each
cell's `soma_joinid`, Cell Ontology label, and split assignment consistent
across backbones.

Set the paths in [the example profile](configs/local_profile.example.yaml)
to your local copies of the following resources.

| Resource | Profile binding | Purpose |
| --- | --- | --- |
| Prepared, donor-held-out 100k-cell splits or backbone-native equivalent | Backbone-specific `*_DATASET`, `*_INPUT_H5AD`, `*_WORK_DIR`, or `*_CACHE_DIR` | Shared post-training and cell-type validation/test |
| Cell Ontology `is_a` graph | `CELL_ONTOLOGY_OWL` | Ontology soft labels and hAcc |
| Frozen BioLORD context targets and cell map | `CONTEXT_EMBEDDING_DIR`, `CONTEXT_CELL_MAP` | Context supervision |
| Frozen GenePT targets | `GENEPT_TARGETS_DIR` or `GENEPT_TEDDY_TARGETS_DIR` | Gene branch where enabled |
| Backbone pretrained weights and tokenizer files | Backbone-specific checkpoint/model/token bindings | Stage 1 initialization and extraction |

## Run post-training

Validate the reference recipes:

```bash
for recipe in configs/posttraining/*.yaml; do spore config validate "$recipe"; done
```

Plan a run without starting training (replace the resource bindings and Stage 1
checkpoint first):

```bash
spore posttrain run configs/posttraining/geneformer.yaml \
  --machine-profile configs/local_profile.example.yaml \
  --run-id example_geneformer --gpu 0 \
  --resume resources/stage1_geneformer.pt \
  --run-output-dir outputs/example_geneformer \
  --output-dir outputs/plans/example_geneformer --dry-run
```

Use the same command with the other recipe files below. The `--dry-run` option
prints the resolved launch; after binding real resources and reviewing the
plan, `--execute` launches the run. Stage 1 initialization is supplied through
`--resume`. The run output contains the validation-selected checkpoint
manifest, metrics, and method-specific prediction/embedding artifacts.

| Backbone | Recipe | Runner module | Active branches | Stage 2 backbone update |
| --- | --- | --- | --- | --- |
| Geneformer | `geneformer.yaml` | `spore.posttraining.runners.geneformer` | Cell + context + GenePT | Full model |
| scCello | `sccello.yaml` | `spore.posttraining.runners.sccello` | Cell + context + GenePT | Full model |
| TEDDY-G 70M | `teddy.yaml` | `spore.posttraining.runners.teddy` | Cell + context + GenePT | Full model |
| UCE | `uce.yaml` | `spore.posttraining.runners.uce` | Cell + context | Top eight layers; gene embeddings frozen |
| TF-Sapiens | `tf_sapiens.yaml` | `spore.posttraining.runners.transcriptformer` | Cell + context | Full backbone at low learning rate; gene embeddings frozen |

The runners evaluate cell annotation on the held-out splits and write
prediction artifacts. Geneformer can additionally export embeddings from its
selected `best_model.pt` with `--extract-only`; TF-Sapiens has an `eval_only`
stage for a completed checkpoint. For downstream benchmarks, export the
selected checkpoint's fixed cell or gene representations and use the task
entry points below.

### Supervision ablations (E4)

Use the same planning command with the four recipes in `configs/ablation/`:
`cell_flat.yaml`, `cell_ontology.yaml`, `context.yaml`, and `gene_semantic.yaml`.
The context-only run selects its checkpoint by validation context loss.
The other runs use hierarchy-compatible validation macro-F1. The Table 5
collector reports Frozen, Cell (flat), Cell (ontology), Context, Gene semantic,
and SPORE.

## Evaluation and paper map

Use one checkpoint selected on post-training validation data for each backbone,
then keep it fixed across its downstream tasks. The task scripts below accept
the resulting predictions, cell embeddings, or model-level gene vectors and
the corresponding external benchmark data. See each script's `--help` for its
input schema and flags. `spore evaluate run` can coordinate a completed
checkpoint/task bundle when its manifest and resource bindings are available;
for a new installation, start with the direct task scripts.

| Paper object | Code and inputs | Output |
| --- | --- | --- |
| E1 · Table 1, frozen transfer | Task runners under `scripts/benchmark/tasks/`, using the same selected checkpoint for every applicable target task | Per-task metrics for the transfer matrix |
| Cell annotation | `scripts/results/tasks/cell_type/collect_celltype_prediction_metrics.py`; labels, predictions, ontology | hAcc and hMacro-F1 summary |
| Cancer-Finder | `scripts/benchmark/tasks/cancer_finder/run_vrex_hparam.py`; four domain embeddings and labels | Domain AUROC and decoder selection record |
| Drug Sensitivity | `scripts/benchmark/tasks/scad_baseline/run_scad_trainer.py`; four drug splits and embeddings | Validation-selected AUC summaries |
| Gene-Tissue/Gene-GO | `scripts/benchmark/tasks/frogs/run_gene_tasks.py`; gene vectors and external FRoGS data (`--frogs-root`) | Task summary CSV |
| UGRN | `scripts/benchmark/tasks/grn/run_ugrn_baseline_emb.py`; gene vectors and network inputs | Per-network AUPRC and coverage |
| Perturbation screen | `scripts/results/tasks/perturbation_prediction/collect_perteval_metrics.py`; external PertEval outputs | Compact metric table |
| E2 · Figure 3 and appendix | `scripts/experiment/experiment2/analyze/` and `scripts/experiment/experiment2/paper/plot_figure3_matched.py`; matched 256-dimensional embeddings | Few-shot and geometry CSVs, figure PDF |
| E3 · Probe-free inference | `scripts/experiment/experiment3/run/` and `scripts/experiment/experiment3/collect/collect_truth_supported_hmacro.py`; fixed candidate bank, predictions, ontology | ID/OOD annotation and context metrics |
| E4 · Table 5, component comparison | `configs/ablation/` and `scripts/experiment/experiment4/collect/collect_component_ablation_from_e1.py`; qualified task summaries | Component comparison CSV |
| E4 · Table 6, fixed-compute data efficiency | `geneformer_e4_fixedsteps.yaml`, nested 1/3/10/30/100% subsets, and `scripts/experiment/experiment4/collect/collect_table6_full_spore_scaling.py` | Five-endpoint fixed-2,000-step summary |

For example, after preparing the four Cancer-Finder domain embedding/label
inputs, run its validation-selected search:

```bash
python scripts/benchmark/tasks/cancer_finder/run_vrex_hparam.py \
  --input-dir inputs/cancer_finder --output-dir outputs/cancer_finder \
  --mode search --n-trials 20
```

The cell annotation collector consumes the runners' prediction files. The
remaining five transfer tasks consume prepared embeddings or gene vectors;
some fit a downstream readout while the SPORE checkpoint remains frozen.
Cancer-Finder search additionally requires `optuna`; acquire FRoGS and GeneLink
inputs separately and pass their locations explicitly.

UCE and TF-Sapiens use their native fixed gene interfaces for gene-level tasks.

### Fixed-compute data efficiency (E4)

Use `scripts/experiment/experiment4/prepare_nested_subsets.py` with the
prepared Geneformer training dataset to create five nested subsets.
Table 6 compares these runs with the original pretrained checkpoint,
shown separately as `0% (Frozen)`.

For each of `1pct`, `3pct`, `10pct`, `30pct`, and `100pct`, bind
`E4_TRAIN_INDICES` in the local profile to the corresponding JSON file, then
plan `configs/posttraining/geneformer_e4_fixedsteps.yaml` with a distinct run
ID. The recipe stops at 2,000 optimizer steps; its 100-epoch ceiling only
ensures the 1% subset can reach that budget. Use the same held-out validation
and test partitions and the same downstream evaluation suite for all five
fractions. The 100% run uses the same 2,000-step budget as the other
subsets. Table 1 uses a separate checkpoint trained for three epochs.
