# CSF425_2026_04 — end-to-end project plan

Stages are ordered by dependency, not by date. Each one states what has to be true before
it starts and what has to be true before it is called done.

---

## 0. What actually determines the marks

| Block | Marks | What moves it |
|---|---:|---|
| Relative performance + efficiency (cls) | 8.0 | `M = 8 · U_cls,i / max_j U_cls,j`, `U = S_cls · E · A` |
| Relative performance + efficiency (seg) | 10.0 | `M = 10 · U_seg,i / max_j U_seg,j` |
| Methodology + ablation | 2.0 + 2.5 | architecture rationale, loss, imbalance strategy, ablations, threshold selection |
| Required outputs + analysis | 2.0 + 2.5 | plots, overlays, JSON logs, checkpoints, inference, reproducibility |
| Submission & organization | 3.0 | all-or-nothing checklist |

**9 of 30 marks are not competitive.** Methodology + outputs + submission = 9 marks that any
group gets in full simply by being thorough and organised. These are the cheapest marks on
the paper and they are fully in our control — treat them as done-by-construction, not as
something to write up in the last two days. That is why the trial-log schema, the palette
module and the checklist already exist in the repo before a single model has been trained.

### The efficiency term is smaller than it looks

`E_i = clip(1 + 0.05·[log₁₀(P_med) − log₁₀(P_i)], 0.90, 1.10)`

| our params vs the median | `E_i` |
|---|---:|
| 100× smaller | 1.10 (capped) |
| 10× smaller | 1.05 |
| same | 1.00 |
| 10× larger | 0.95 |
| 100× larger | 0.90 (floored) |

The whole efficiency spread is **±10 %**. A 10× parameter reduction buys **+5 %**; a 3-point
mAP gain is usually worth more. **Decision rule: pick the model by performance, and prefer
the smaller model only when performance is within ~3 % relative.** Do not cripple the model
chasing `E`. But do log `trainable_params` for every trial from day one — `P_i` is the
trainable count of the *best* model, so we want a small model that happens to be the best,
not a small model that is merely small.

`A_i = 1.0` as long as we add no external images (`r_i ≤ 1.5`). **Recommendation: add no
external data.** Crowd-sourcing PCB images to fill the tail classes risks a domain shift
that hurts test macro-F1, and the accounting burden (URL, license, original label, mapped
class, train-only membership, no test duplicates) is large for an uncertain gain. If we do
it, it goes in `data_mapping.json → external_data.items`, and we stay under 1.5×.

### The one rule that can void everything

> Test labels must never be used for model selection, threshold tuning, pseudo-label
> acceptance, or manual cleanup. Any leakage invalidates the relative score.

Enforced structurally, not by discipline: validation is carved from the **official train**
partition at **board level**; `t*` is selected on validation and written into the checkpoint
*before* the test split is read; the test evaluator is a separate entry point that refuses
to run without a frozen threshold.

---

## 1. Stages

### Stage 0 — repo & scaffolding ✅
Private repo `CSF425_2026_04`, required folder structure, canonical taxonomy module,
`data_mapping.json`, `config.yml`, frozen trial-log schema, `.gitignore` that blocks
`csisdl_*` and `data/raw/`, mandatory filenames stubbed with their final CLIs.
Official Graph-W/Graph-F partition recovered from the `.pt` filenames and frozen in
`data/official_splits.json` (counts verified: 37/10 and 115/47; board-disjoint).

### Stage 1 — data acquisition & audit ✅
Complete — see [`DATA_AUDIT.md`](DATA_AUDIT.md). Both label vocabularies resolved from
evidence and frozen in `data_mapping.json`; Graph-W distribution over the official split
computed; ~323 MB pulled locally (all annotations + all 47 Graph-W images + 9 Graph-F
boards chosen by greedy set-cover to contain all 25 mask colours).

<details><summary>original stage-1 plan</summary>

1. Pull the Kaggle release `irislan/graphpcb` (images + masks) — the GitHub repo has graphs only.
2. Audit, and write the answers into `docs/DATA_AUDIT.md`:
   - annotation format (COCO? VOC? per-board mask PNGs? polygons or rasters?)
   - **does Graph-W carry instance masks, or boxes only?** ← biggest open risk, see §3
   - board resolutions and per-board instance counts
   - the raw label vocabulary of each source, and its frequency
3. `scripts/enumerate_source_labels.py` → dump every raw label + count.
4. Hand-review and freeze `src/common/source_maps.py` → regenerate `data_mapping.json`.
   Every raw label maps to one of the 25 or to `ignore_id: 255`. Nothing is dropped silently.

**Exit criterion:** class-frequency table over the 25 classes, for train and test separately,
for both datasets. Everything downstream is designed against that table.
</details>

### Stage 2 — preprocessing
- One canonical intermediate format: **COCO instance JSON** per split, class ids 1..25.
- Classification: crop every annotated instance (`context_pad 0.15`, letterboxed to 64×64),
  written as a shard-based dataset + an index with board/split provenance.
- Segmentation: tile boards into 1024 px tiles with 256 px overlap; keep instance ids stable
  across tiles for the stitching step.
- Board-level train/val split, frozen once (`val_seed: 7`) and shared by **both** exercises.

**Exit criterion:** dataset loaders with a unit test asserting zero board overlap between
train / val / test, and a dry-run visualization of GT boxes + GT masks with the palette.

### Stage 3 — Exercise 1, classification
≥3 distinct trials, `trainable_params` logged for each:

| Trial | Model | ~params | Point |
|---|---|---|---|
| `cls_a_tinycnn` | PcbSegClassNet-style CNN, from scratch | ~0.2 M | efficiency anchor |
| `cls_b_mnv3s` | MobileNetV3-Small, ImageNet-pretrained, finetuned | ~1.6 M | pretrained baseline |
| `cls_c_best+imb` | winner of A/B + imbalance strategy + geometry features | – | the submission model |

Ablations (these are the 2 methodology marks, so run them deliberately):
loss `CE / weighted-CE / class-balanced focal`; sampler `none / sqrt-inverse-frequency`;
input `32 vs 64 px`; `context_pad 0.0 vs 0.15`; frozen vs fully finetuned backbone.

Crops are tiny and axis-aligned, so `hflip/vflip/rot90` are label-safe and free. The tail
classes (V, QA, M, BTN…) are what macro-F1 lives or dies on — protect them.

`P(t)`, `R(t)`, `F1(t)` are swept over max-softmax confidence; `t*` maximises validation
macro-F1 and is frozen into the checkpoint.

### Stage 4 — Exercise 2, instance segmentation

Can run in parallel with Stage 3 once Stage 2 lands; the two share only the evaluation library.
≥3 trials:

| Trial | Model | ~params | Point |
|---|---|---|---|
| `seg_a_maskrcnn_r50` | Mask R-CNN + ResNet50-FPN (torchvision) | ~44 M | strong reference |
| `seg_b_maskrcnn_mnv3` | Mask R-CNN + MobileNetV3-L-FPN | ~19 M | mid-size |
| `seg_c_yolo_seg_n` | YOLO nano-seg | ~3.4 M | efficiency play |

Ablations: tile size 768/1024/1280; overlap 128/256; anchor or stride tuning for very small
components; mask head resolution; scale jitter on/off; NMS IoU for cross-tile merging.

The engineering risk here is not the model, it is **tiling + stitching**: boards are several
thousand pixels wide with hundreds of ~20 px components. Instances crossing tile borders must
be merged, not double-counted, or AP collapses. Build and visually verify the stitcher before
trusting any number.

### Stage 5 — evaluation, plots, overlays
Shared evaluation library used identically by training, test eval and the standalone
inference files, so a number can never differ between them.
- Classification: `P(t)/R(t)/F1(t)`, train/val loss, accuracy, confusion matrix, per-class table.
- Segmentation: PR curves, `F1(t)`, AP50, mAP@[.50:.95], class-wise AP and F1, loss terms.
- Overlays: colored predicted boxes (Ex. 1), translucent masks at `alpha 0.45` (Ex. 2), palette
  from `src/common/taxonomy.py` only.
- `classification_stats.json` / `segmentation_stats.json` written only through
  `src/common/stats.py`.

### Stage 6 — standalone inference + clean-environment test
Fill `inference_classification.py` and `inference_segmentation.py` — **external imports only**,
everything project-specific inlined. Then the real test: fresh venv, fresh clone, checkpoints
copied in, run both `run_*.sh` exactly as documented. Anything that needs a path we forgot to
document is a bug now, not on the grader's machine.

### Stage 7 — freeze & submit
README complete (versions, hardware, parameter counts, citations, reproduction), checkpoints
in place, checklist all green, archive `CSF425_2026_04_Assignment-I.zip` built by script and
verified to contain **no** `csisdl_*` key and **no** dataset dump, **one** email with subject
exactly `[CSF425_2026_04_Assignment-I]`.

---

## 2. Open risks

| Risk | Impact | Mitigation |
|---|---|---|
| ~~Graph-W may have boxes but no instance masks~~ **CONFIRMED box-only** | Ex. 2 cannot take mask supervision from Graph-W | `box_only_supervision` in `config.yml`; annotations carry `has_true_mask` |
| **Graph-F semantic masks ≠ instance masks** | touching same-class components merge into one blob; caps Ex. 2's ceiling | per-colour connected components, validated exactly against GraphPCB's published counts; still needs visual verification |
| **6 classes exist only in Graph-F; T has 1 instance, in test** | macro-F1 is an average over 25 classes, so the tail decides the score | Graph-F is mandatory for both exercises; tail-aware loss and sampling from trial one |
| **CRA, V, QA have zero test instances** | caps macro-F1 at 22/25 for everyone, before any modelling | report the 25-class metric as primary, a 22-class figure as a labelled diagnostic |
| No local GPU (`nvidia-smi` absent here) | all training is remote | Kaggle (T4 ×2, 30 h/week) from day one; HPC when the `csisdl_04` key arrives |
| Extreme class imbalance (tail classes have tens of instances) | macro-F1 is dominated by the tail | class-balanced focal loss + sqrt-inverse-frequency sampling + per-class reporting from the first trial |
| Tile-border double counting | silently destroys AP | visually verify the stitcher on a full board before trusting metrics |
| Huge boards → slow inference | grader reruns our scripts | keep tiled inference batched and bounded; document expected runtime |

## 3. Not blocking, but needed

- **HPC**: `csisdl_04` key not yet received. `chmod 600 csisdl_04`, then
  `ssh -X -i ./csisdl_04 csisdl_04@hpc.bits-hyderabad.ac.in`. The key never enters the repo.
- **GitHub usernames** of the other five members, to add as collaborators on the private repo.
