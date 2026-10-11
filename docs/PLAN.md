# Project plan

Stages are ordered by dependency, not by date. Each one says what has to be true before
it starts and what has to be true before it is done.

## What determines the marks

| Block | Marks | What moves it |
|---|---:|---|
| Relative performance and efficiency, classification | 8.0 | M = 8 * U_cls / max_j U_cls,j, where U = S_cls * E * A |
| Relative performance and efficiency, segmentation | 10.0 | M = 10 * U_seg / max_j U_seg,j |
| Methodology and ablation | 2.0 + 2.5 | architecture rationale, loss, imbalance strategy, ablations, threshold selection |
| Required outputs and analysis | 2.0 + 2.5 | plots, overlays, JSON logs, checkpoints, inference, reproducibility |
| Submission and organisation | 3.0 | all-or-nothing checklist |

Nine of the 30 marks are not competitive. Methodology, outputs and submission come from
being thorough rather than from beating other groups, and they are fully in our control.
That is why the trial-log schema, the palette module and the checklist exist before any
model has been trained.

### The efficiency term is smaller than it looks

E_i = clip(1 + 0.05 * [log10(P_med) - log10(P_i)], 0.90, 1.10)

| Our parameters vs the median | E_i |
|---|---:|
| 100x smaller | 1.10 (capped) |
| 10x smaller | 1.05 |
| same | 1.00 |
| 10x larger | 0.95 |
| 100x larger | 0.90 (floored) |

The whole spread is 10 percent either way. A 10x parameter reduction buys 5 percent,
while three points of mAP usually buys more. So pick the model on performance, and prefer
the smaller one only when performance is within about 3 percent. Log trainable_params for
every trial from the start, since P_i is the trainable count of the best model.

A_i = 1.0 as long as we add no external images (r_i <= 1.5). We do not plan to: filling
the tail classes with crowd-sourced images risks a domain shift that hurts test macro-F1,
and the bookkeeping (URL, license, original label, mapped class, train-only membership,
no test duplicates) is heavy for an uncertain gain.

### The rule that can void everything

Test labels must never be used for model selection, threshold tuning, pseudo-label
acceptance or manual cleanup. Any leakage invalidates the relative score.

This is enforced by structure rather than discipline. Validation is carved from the
official train partition at board level, t* is selected on validation and written into
the checkpoint before test is read, and test is scored once, at that frozen t*, after the
run's choices are made.

## Stages

### Stage 0, repo and scaffolding (done)

Private repo, required folder structure, canonical taxonomy module, data_mapping.json,
config.yml, frozen trial-log schema, a .gitignore that blocks csisdl_* and data/raw, and
the mandatory filenames stubbed with their final CLIs. The official partition was
recovered from the .pt filenames and frozen in data/official_splits.json, with counts
verified at 37/10 and 115/47 and the split confirmed board-disjoint.

### Stage 1, data acquisition and audit (done)

See the README, section 4. Both label vocabularies are resolved from evidence and frozen in
data_mapping.json, and the Graph-W class distribution over the official split is
computed. About 323 MB was pulled locally: all annotations, all 47 Graph-W images, and 9
Graph-F boards chosen by greedy set cover so that all 25 mask colors appear.

### Stage 2, preprocessing (done)

Both sources unified into COCO instance annotations (33,445 instances, validated exactly
against GraphPCB's published counts), a validation split grouped by physical board, 64 and
128 px crops for Exercise 1 and 1024 px tiles with 256 px overlap for Exercise 2. All of it passes
`scripts/check_data.py` on the full dataset, and ground-truth overlays on train and test
boards were checked by eye.

### Stage 3, Exercise 1, classification (done)

Outcome: EfficientNet-B0 with class-weighted loss, 4.04M parameters, after about 130 runs
(docs/experiments.md, Exercise 1). The plan below is kept as written.

At least three trials, with trainable_params logged for each. The candidates double as those
trials: each is trained with the same recipe on the same crops, and validation picks the winner.

| Model | Params | ImageNet top-1 | Why it is here |
|---|---|---|---|
| Small CNN from scratch | ~0.2 M | - | designed for 64 px crops; ~10x fewer params is worth +5% on E |
| MobileNetV3-Small | 2.5 M | 67.7% | smallest pretrained option |
| RegNetY-400MF | 4.3 M | 75.8% | best accuracy per parameter in torchvision's small models |
| EfficientNet-B0 | 5.3 M | 77.7% | strongest candidate under ~5 M |

ResNet18 is left out: 11.7 M params and 69.8%, bigger and worse than the two above. The
pretrained models were trained on 224 px images, so they also get tried on enlarged crops.
The third trial is the winner plus imbalance handling and the original box size as an extra
input.

Ablations, which are where the methodology marks are: loss (cross-entropy, weighted
cross-entropy, class-balanced focal), sampler (none, sqrt inverse frequency), input size
(64 vs 128), context padding (0.0 vs 0.15), box size as an extra input, and frozen vs fully
fine-tuned backbone.

Crops are small and axis-aligned, so horizontal flip, vertical flip and 90-degree
rotation are label-safe. The tail classes are what macro-F1 depends on.

P(t), R(t) and F1(t) are swept over max-softmax confidence; t* maximises the validation
score S_cls and is frozen into the checkpoint.

### Stage 4, Exercise 2, instance segmentation (done)

Outcome: Mask R-CNN v2 with Graph-W's boxes as masks, rare-class sampling, scale jitter and 36
epochs, 45.8M trainable parameters, after 41 runs (docs/experiments.md, Exercise 2). YOLO26-seg
was not trained: its expected gain is small and uncertain for the work and the new inference
dependency (docs/experiments.md, Exercise 2). The plan below is kept as written.

Can run in parallel with Stage 3 once Stage 2 lands; the two share only the evaluation
library.

| Model | Params | COCO mask AP | Why it is here |
|---|---|---|---|
| Mask R-CNN v2 (torchvision) | 46.4 M | 41.8 | +7 mask AP over the original Mask R-CNN (34.6) for 2 M more params; Graph-W mask loss is easy to switch off |
| YOLO26s-seg / YOLO26m-seg (Ultralytics) | 10.4 / 23.6 M | 40.0 / 44.1 | YOLO26m beats Mask R-CNN v2 at half the params |

Torchvision has no pretrained small-backbone Mask R-CNN, so that trial was dropped. YOLO's
built-in training loop cannot switch off the mask loss per annotation, so for YOLO Graph-W is
either left out or its rectangles are used as masks; validation decides. Ultralytics is
AGPL-3.0 and gets cited. The third trial is the winning family plus its most important change.

Ablations: tile size 768/1024/1280, overlap 128/256, anchor or stride tuning for very
small components, mask head resolution, scale jitter, NMS IoU for cross-tile merging, and
the three box_only_supervision modes.

The risk here is tiling and stitching rather than the model. Boards are several thousand
pixels wide with hundreds of components around 20 px across, and an instance crossing a
tile border has to be merged rather than counted twice, or AP collapses. Build and
visually check the stitcher before trusting any number.

### Stage 5, evaluation, plots, overlays (done)

Scoring and plotting are done (`src/common/metrics.py`, `src/common/plots.py`, tested in
`tests/`), follow the instructor's answers (docs/notes/evaluation.md), and produced every trial's
plots and logs; the inference scripts drew the final models' test images. One evaluation
library is used by training and test evaluation, and the standalone inference files carry a
copy that `tests/test_inference.py` checks, so a number cannot differ between them.

- Classification: P(t), R(t), F1(t), train and validation loss, accuracy, confusion
  matrix, per-class table.
- Segmentation: PR curves, F1(t), AP50, mAP@[0.50:0.95], class-wise AP and F1, loss terms.
- Overlays: colored predicted boxes for Exercise 1, translucent masks at alpha 0.45 for
  Exercise 2, palette taken only from src/common/taxonomy.py.
- Stats files written only through src/common/stats.py.

### Stage 6, standalone inference and clean-environment test (done)

Fill in inference_classification.py and inference_segmentation.py with external imports
only and everything project-specific inlined. Then test properly: fresh environment,
fresh clone, checkpoints copied in, both run scripts executed exactly as documented. A
path we forgot to document is a bug to find here, not on the grader's machine.

### Stage 7, freeze and submit

README complete with versions, hardware, parameter counts, citations and reproduction
steps. Checkpoints in place, checklist green, archive CSF425_2026_04_Assignment-I.zip
built by script and verified to contain no csisdl_* key and no dataset dump. One email,
subject exactly [CSF425_2026_04_Assignment-I].

### Choosing the winner

Marks scale with score x efficiency, and E = 1 + 0.05 * log10(P_med / P). So a model with 10x
the trainable parameters must score about 5% higher (relative) on validation to be worth it.
Every candidate is trained; this rule picks the one that goes to test.

## Open risks

| Risk | Impact | Mitigation |
|---|---|---|
| Graph-W is box-only (confirmed) | Exercise 2 cannot take mask supervision from it | box_only_supervision in config.yml; annotations carry has_true_mask |
| Graph-F masks are semantic, not instance | touching same-class components merge into one blob, which caps Exercise 2 | per-color connected components, validated against GraphPCB's counts; still needs visual checking |
| Six classes exist only in Graph-F, and T has one instance, in test | macro-F1 averages over the classes present, so the tail weighs as much as the head | Graph-F is mandatory for both exercises; tail-aware loss and sampling from the first trial |
| CRA, V and QA have no test instances | caps macro-F1 at 22/25 for everyone before any modelling | the instructor's answer: averages run over the classes present, or a chosen list |
| No local GPU, one shared HPC job slot | all training is remote and queues | HPC for long runs (12 h cap per job, so runs checkpoint and resume), all trials of a stage in one resumable job |
| Extreme class imbalance | macro-F1 is dominated by the tail | class-weighted loss (Exercise 1) and repeat-factor sampling (Exercise 2), chosen by ablation; per-class reporting from the first trial |
| Tile-border double counting | quietly destroys AP | visually verify the stitcher on a full board before trusting metrics |
| Large boards make inference slow | the grader reruns our scripts | tiled inference batched and bounded; runtime documented in the README |

## Not blocking, but needed

- GitHub usernames of the two members not yet added as collaborators (three of five are).
