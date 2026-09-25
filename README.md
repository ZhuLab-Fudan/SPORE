# SPORE

Anonymous implementation accompanying the ICLR 2027 submission
**“SPORE: Semantic-Aware Global Post-Training for Reusable Single-Cell Representations.”**

SPORE semantically post-trains pretrained single-cell foundation models once
and reuses the resulting checkpoint across studies and downstream tasks. The
framework combines ontology-aware cell supervision, biological-context
alignment, and gene-semantic alignment where supported.

This repository contains the post-training objectives, backbone runners,
paper configurations, and downstream evaluation code. Public datasets and
pretrained weights are obtained from their original providers.
Large derived artifacts are not included in this anonymous snapshot.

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

## Repository map

- `src/spore/`: objectives, backbone adapters, checkpoint and task runtime,
  task metrics, and embedding artifact contracts.
- `configs/posttraining/`: five backbone recipes and one fixed-step E4 template.
- `configs/ablation/`: four Geneformer component-control recipes; Frozen is
  the no-post-training reference.
- `configs/local_profile.example.yaml`: logical resource names and example
  bindings. Replace the example paths with your local resources.
- `src/config/scientific/{suites,protocols}/`: six-task E1 evaluation contract.
- `scripts/`: selected data preparation, evaluation, aggregation, and figure
  generation entry points. `MANIFEST.sha256.json` lists every shipped file.
- `assets/spore_method.png`: overview of supervision and checkpoint reuse.

## Environment and resources

Start with the upstream environment for the backbone you intend to use. Then
add this snapshot without replacing that backbone's dependency versions:

```bash
uv pip install --no-deps -e .
```

Install the corresponding upstream package: [Geneformer](https://github.com/epigen/Geneformer),
[scCello](https://github.com/DeepGraphLearning/scCello),
[TEDDY-G 70M](https://huggingface.co/Merck/TEDDY),
[UCE](https://github.com/snap-stanford/UCE), or
[TranscriptFormer](https://github.com/czi-ai/transcriptformer). Their
installation instructions define the backbone dependencies. Geneformer and
the E4 subset preparer use `datasets`; TF-Sapiens uses `omegaconf`. The
included `uv.lock` provides a Python 3.10 environment for common CLI and task
utilities; backbone environments may have different dependency versions.

For UCE, set `UCE_ROOT` to the acquired upstream checkout containing
`eval_data.py` and `model.py`, or put that checkout on `PYTHONPATH`. The example
machine profile uses `./external/UCE` as a replaceable local binding.

TF-Sapiens uses a separate Python 3.11 environment with the
[upstream TranscriptFormer 0.6.1 dependencies](https://github.com/czi-ai/transcriptformer/blob/main/pyproject.toml),
including PyTorch 2.5.1. For example:

```bash
uv venv --python 3.11 .venv-tf
uv pip install --python .venv-tf/bin/python transcriptformer==0.6.1 omegaconf==2.3.1
uv pip install --python .venv-tf/bin/python --no-deps -e .
```

No third-party source code is vendored here.

Prepare the fixed human 100,000-cell train/validation/test split from
[CELLxGENE Census LTS 2025-11-08](https://chanzuckerberg.github.io/cellxgene-census/cellxgene_census_docsite_data_release_info.html),
preserving the paper's donor and label split contract. Supply the Cell Ontology,
BioLORD context targets, GenePT targets, and each backbone's pretrained
checkpoint and native tokenizer/input resources. Public model entry points
are linked above.
Other external task data and pretrained resources must be obtained under their
original licenses. The example profile uses logical IDs; edit its paths to
match your own copies before executing a training plan.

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

The E4 component controls use `configs/ablation/cell_flat.yaml`,
`cell_ontology.yaml`, `context.yaml`, and `gene_semantic.yaml` with the same
planning command. The context-only control selects its validation context
loss; the other reference recipes select hierarchy-compatible validation
macro-F1. Internal result keys are mapped to the paper labels Frozen, Cell
(flat), Cell (ontology), Context, Gene semantic, and SPORE by the E4 collector.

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
| Table 1, frozen transfer | Task runners under `scripts/benchmark/tasks/`, using the same selected checkpoint for every applicable target task | Per-task metrics for the transfer matrix |
| Cell annotation | `scripts/results/tasks/cell_type/collect_celltype_prediction_metrics.py`; labels, predictions, ontology | hAcc and hMacro-F1 summary |
| Cancer-Finder | `scripts/benchmark/tasks/cancer_finder/run_vrex_hparam.py`; four domain embeddings and labels | Domain AUROC and decoder selection record |
| Drug Sensitivity | `scripts/benchmark/tasks/scad_baseline/run_scad_trainer.py`; four drug splits and embeddings | Validation-selected AUC summaries |
| Gene-Tissue/Gene-GO | `scripts/benchmark/tasks/frogs/run_gene_tasks.py`; gene vectors and external FRoGS data (`--frogs-root`) | Task summary CSV |
| UGRN | `scripts/benchmark/tasks/grn/run_ugrn_baseline_emb.py`; gene vectors and network inputs | Per-network AUPRC and coverage |
| Perturbation screen | `scripts/results/tasks/perturbation_prediction/collect_perteval_metrics.py`; external PertEval outputs | Compact metric table |
| Figure 3 and E2 appendix | `scripts/experiment/experiment2/analyze/` and `scripts/experiment/experiment2/paper/plot_figure3_matched.py`; matched 256-dimensional embeddings | Few-shot and geometry CSVs, figure PDF |
| E3 direct inference | `scripts/experiment/experiment3/run/` and `scripts/experiment/experiment3/collect/collect_truth_supported_hmacro.py`; fixed candidate bank, predictions, ontology | ID/OOD annotation and context metrics |
| Table 5, component comparison | `configs/ablation/` and `scripts/experiment/experiment4/collect/collect_component_ablation_from_e1.py`; qualified task summaries | Component comparison CSV |
| Table 6, fixed-compute data efficiency | `geneformer_e4_fixedsteps.yaml`, nested 1/3/10/30/100% subsets, and `scripts/experiment/experiment4/collect/collect_table6_full_spore_scaling.py` | Five-endpoint fixed-2,000-step summary |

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

E4's `0% (Frozen)` reference is outside the nested subset grid. Ontology
geometry belongs to E2, not to E4 scaling. Gene-level results for UCE and
TF-Sapiens use their native fixed gene interfaces.

The E4 fixed-compute grid uses
`scripts/experiment/experiment4/prepare_nested_subsets.py` with the prepared
Geneformer training dataset.

For each of `1pct`, `3pct`, `10pct`, `30pct`, and `100pct`, bind
`E4_TRAIN_INDICES` in the local profile to the corresponding JSON file, then
plan `configs/posttraining/geneformer_e4_fixedsteps.yaml` with a distinct run
ID. The recipe stops at 2,000 optimizer steps; its 100-epoch ceiling only
ensures the 1% subset can reach that budget. Use the same held-out validation
and test partitions and the same downstream evaluation suite for all five
fractions. The 100% E4 checkpoint is distinct from the three-epoch checkpoint
used in the main transfer table.
