# Zero-Shot PCB Segmentation with a Compact Mask2Former

**Group 04:** Keyal Chaitanya (2023B4A70727H), Kejriwal Yash (2023B4A70770H),
Dasireddy Sai Shrijhari Reddy (2023B4A70574H), Badrinarayanan S P (2023B3A70756H),
Anumula Srihitha Sowgandhi (2023B3A70578H)

The report of Assignment II: semantic segmentation (Question 1) and instance segmentation
(Question 2) of the PCB DSLR photos, by one model trained and selected on the Assignment I source
data only. Assignment I (crop classification and instance segmentation on the source data) is
reported in `docs/assignment1.md`; its files are marked A1 below.

## 1. Layout

The files Sec. 7 names sit at the root, with the folders it asks for; they are marked M.

```
README.md                M    src/instance/      the model, its loss, data, training and prediction (both questions)
config.yml               M    src/semantic/      the semantic map from the shared model's output
data_mapping.json        M    src/common/        taxonomy, palette, label maps, Sec. 6 scoring, stats, plots
semantic_stats.json      M    scripts/           a2_*.py (step list, SAM masks, re-scoring, freeze, DSLR sample, plots), fetch_*.sh, slurm/
instance_stats.json      M    checkpoints/       M  best_semantic.ckpt, best_instance.ckpt (one model, the same file twice)
inference_semantic.py    M    results/           M  semantic/, instance/ (DSLR boards), plots/
inference_instance.py    M    data/              split files (raw/ and interim/ are built by section 11)
run_semantic.sh          M    docs/              assignment1.md, experiments.md, evidence/ (label scans, SAM mask counts)
run_instance.sh          M    tests/             loss, augmentation, scoring, step list, and the standalone code against src/
pyproject.toml, uv.lock       .python-version    Python 3.12
A1: inference_classification.py, inference_segmentation.py, run_classification.sh, run_segmentation.sh,
    classification_stats.json, segmentation_stats.json, src/classification/, src/segmentation/, src/data/,
    checkpoints/best_classification.ckpt, checkpoints/best_segment.ckpt (the Question 1 and 2 baseline)
```

## 2. Environment

```bash
uv sync --extra cpu      # laptop: PyTorch CPU build
uv sync --extra cu130    # HPC: PyTorch CUDA 13.0 build for the RTX PRO 6000 (Blackwell)
uv sync --group data     # adds the kaggle CLI (source data) and segment-anything (source masks)
uv sync --group dev      # adds pytest and ruff
```

`pyproject.toml` declares the dependencies and `uv.lock` pins exact versions; `.python-version`
pins Python 3.12. Resolved versions: PyTorch 2.14.0 and torchvision 0.29.0 (CPU or CUDA 13.0
build), transformers 5.23.0 and timm 1.0.31 (the Mask2Former and its backbone), safetensors
0.8.0, SciPy 1.18.1 (Hungarian matching), NumPy 2.5.3, OpenCV 5.0.0 (headless), Pillow 12.3.0,
pycocotools 2.0.11, Matplotlib 3.11.2, PyYAML 6.0.3; segment-anything 1.0 for the source masks;
pytest 9.1.1 and ruff 0.17.0 for tests and lint.

```bash
uv run ruff format . && uv run ruff check . && uv run python -m pytest tests
```

Hardware: every training run used half of one NVIDIA RTX PRO 6000 Blackwell Server Edition (an
MPS share of the institute HPC's GPU node), 4 CPU cores and 48 GB of memory, one job at a time.
Each run's times and peak memory are in the `runtime` field of the stats files.

## 3. Data

**Source (training, validation, every choice).** The Assignment I data, unchanged: Graph-W and
Graph-F from GraphPCB, the same 25 class ids and the same label mapping (`data_mapping.json`;
the mapping tables and their checks are in `docs/assignment1.md`, section 4). 152 official train
images with 27,621 component instances, 57 official test images. 28 train boards are held out
for validation, grouped by physical board so that two photos of one board never land on both
sides (`data/val_split.json`). No external images were added (r_i = 1.0).

**Target (inference only).** The PCB DSLR dataset (Pramerdorfer and Kampel, MVA 2015; Zenodo
record 3886553): 748 photos of 165 boards, 4928 x 3280, a Nikon D4 at about 220 ppi.
`./scripts/fetch_dslr.sh` downloads the eight archives (6.2 GB), checks each against Zenodo's
MD5 and unpacks them to `data/raw/pcb_dslr/part_<1-8>/pcb<N>/rec<M>.jpg`. A board folder holds 3
to 5 photos (23, 31 and 111 boards have 3, 4 and 5). A photo's id in our outputs is
`pcb<N>_rec<M>`.

**What is never used.** No DSLR component label exists. The dataset's whole-board masks
(`rec<M>-mask.png`) and IC boxes (`rec<M>-annot.txt`) are never read by any code here, and no
teacher output was available to us. The model, its thresholds and every setting are fixed on
source data before a DSLR photo is predicted (section 6). We did look at a few DSLR photos
themselves, unlabeled, to learn how they were taken (a board at some angle on a dark cloth,
filling a small part of the frame); section 5 says what follows from that.

## 4. The model

One network answers both questions (Sec. 4 allows a shared backbone and decoder): Hugging Face's
`Mask2FormerForUniversalSegmentation` (Cheng et al., CVPR 2022), built small
(`src/instance/model.py`).

| Part | What it is | Parameters |
|---|---|---|
| Backbone | timm EfficientNet-B0, its stages at strides 4, 8, 16, 32 | 3,595,388 |
| Pixel decoder | 6 layers of multi-scale deformable attention over strides 8 to 32, then a lateral step to stride 4 | 5,179,840 |
| Transformer decoder | 100 queries, 6 masked-attention layers | 9,722,368 |
| Class head | 25 classes and "no object" | 6,682 |
| **Total, all used at inference** | | **18,504,278** |

- **How it works.** Each of 100 learned queries proposes one component: a class (or "no
  object") and a mask, read as the query's embedding dotted with the stride-4 pixel features.
  In each decoder layer a query attends only where its previous mask is on (masked attention),
  then to the other queries.
- **How it fits the budget.** The ceiling is YOLO26m-seg's count, about 23.6M (Sec. 3), and the
  efficiency factor E = sqrt(P_max / P) is capped at 1.10, which needs P <= 19.5M. A standard
  Mask2Former decoder alone is about 20M, so the backbone is EfficientNet-B0 (3.6M against
  Swin-T's 28M) and the transformer decoder keeps 6 of the 9 layers. The pixel decoder keeps
  all 6 of its layers.
- **Pretrained start.** The backbone loads ImageNet weights; the pixel decoder and the six
  decoder layers load the COCO instance Mask2Former (`facebook/mask2former-swin-tiny-coco-instance`).
  Only 133,658 parameters start fresh: the 1x1 projections of the new backbone's features and
  the 25-class head. Loading fails loudly if any other layer finds no weights.
- The backbone's BatchNorm layers are frozen (statistics, scale and shift), as Mask2Former's
  recipe does for its ResNet backbones, so 18,464,822 of the parameters are trainable.

### What we re-engineered, and why (Q1(a), Q2)

**Matching and mask losses on every pixel, with area-averaged targets** (`src/instance/loss.py`,
settings `match` and `loss`).

- Mask2Former trains by first matching each labeled component to one query (Hungarian matching
  on a class cost and two mask costs), then training the matched queries on that component.
  To keep COCO training cheap it evaluates both the matching cost and the mask losses on 12,544
  sampled points per tile.
- A PCB tile is mostly background around many small parts. Uniform sampling puts a median of
  about 22 points on a component of our training set, and fewer than 10 on 29% of them, so the
  cost that decides which query learns which component is largely noise for the small parts,
  which are most of the instances.
- Ours ("dense") computes both on every pixel of the predicted mask. The target is averaged
  over each mask pixel's area, so a part covering half a mask pixel counts as 0.5 there instead
  of vanishing.
- **The ablation is exact.** With both settings at "points" the code is Hugging Face's stock
  loss, and a unit test checks every term against `Mask2FormerLoss`. The ablation run changes
  nothing else.

Smaller changes to the stock model, each a setting in `config.yml`:
- **Size**: the compact backbone and the shortened decoder above, seeded from COCO.
- **Queries**: 100. The busiest 1% of training tiles hold 66 components or fewer.
- **Class imbalance**: repeat-factor sampling (Gupta et al., CVPR 2019) draws tiles holding
  rare classes more often, as in Assignment I.
- **Finer masks** (a run, not the default): `mask_stride: 2` adds a stride-2 level to the pixel
  decoder, so masks come at half instead of quarter resolution (19,099,222 parameters).

### One output, two answers (`src/instance/infer.py`, `src/semantic/infer.py`)

- **Instances (Question 2).** Each query gives one candidate: its most likely class, its mask
  (probability above 0.5) and a score, the class probability times the mask's mean probability
  inside itself. A photo is predicted in overlapping 1024 px tiles; pieces of one component from
  two tiles are joined when their masks agree in the area the tiles share (Assignment I's
  stitching).
- **Semantic map (Question 1).** Mask2Former's own semantic inference: a pixel's score for a
  class is the sum over queries of (the query's probability of that class) x (its mask
  probability at the pixel). The pixel keeps its best class where that score passes the
  semantic threshold.
- **Unknown and void.** Background is id 0 and is not a 26th class. A pixel whose best score
  stays under the threshold is left at 0, which also stands for "not sure": the model never
  invents a class. In the source data, Graph-W's silkscreen text, pads and part types outside
  the 25 classes map to ignore (255) and are not trained as components.

## 5. Training on source data only

**Masks from SAM, on source boxes** (`scripts/sam_masks.py`). The grading reference is made by
SAM from detector boxes (Sec. 3, T2), and Sec. 3 permits the teacher on source-domain training
data. So every source component's box is given to the same SAM (ViT-H) and its mask replaces
the annotation where it can be trusted: on Graph-W, which has boxes only, when it covers at
least 15% of the box and spills at most 30% outside it; on Graph-F, when it is the same object
as the human mask (IoU at least 0.5 with it, and 80% of it covered). Otherwise the box or the
human mask stays. SAM only supplies shape, never a class. On the training boards SAM's mask is
kept for 4,959 of Graph-W's 4,974 components and 18,569 of Graph-F's 22,647; against Graph-F's
human masks its median IoU is 0.82 (`docs/evidence/sam_masks.json`). Training on the annotated
masks instead is one of the runs.

**Tiles.** Assignment I's 1024 px tiles (256 px overlap), 3,849 of them from the boards not held
out. Training shows the model a 768 px frame of each; prediction always runs on whole tiles.

**Closing the gap to the DSLR photos** (`src/instance/data.py`). What differs is known from the
dataset's documentation and from looking at a few photos, not from any label:

| Difference | What we do | Where it comes from |
|---|---|---|
| About 3x coarser: 220 ppi is 8.7 px/mm, where a median source resistor is 52 px long | photos are enlarged 3x before tiling; half the training tiles are shrunk 1 to 4x and enlarged back | the dataset's stated resolution and source measurements |
| Unknown exact scale (2.4x to 4.4x by board) | each training tile is zoomed by a factor drawn log-uniformly from 0.5 to 2 | source measurements |
| Boards lie at any angle | half the training tiles are turned by a random angle | 3 to 5 orientations per board (Sec. 2) |
| Most of the frame is surface, not board | where a tile leaves the frame empty, a random backdrop (a colour, dark more often than light, with blotches, noise, specks, sometimes a straight edge); 1 tile in 20 is backdrop alone | photos looked at, unlabeled |
| Different camera and light | brightness, contrast, saturation, hue, slight blur | - |

The teacher removes detections off the board with the dataset's board mask (Sec. 3, T3). We may
not use that mask, so the model itself has to learn that components sit on boards.

**Recipe** (Mask2Former's own, `config.yml`): AdamW, learning rate 1e-4, backbone at 0.1x,
weight decay 0.05 (none on norms, biases and embeddings), 250 warmup steps then polynomial
decay, gradient norm clipped at 0.01, bfloat16 mixed precision, 8 tiles per step, 30 epochs. An
exponential moving average of the weights (decay 0.999) is what is validated and kept. Deep
supervision: the loss is applied to the prediction of every decoder layer. Seed 1337.

## 6. Validation, thresholds and the final model

Everything here is decided on the 28 held-out source boards; the source test boards are scored
once per run and only reported.

**Two conditions.** Each validation board is predicted whole (tiled, predicted, stitched) and
scored with the Sec. 6 measures (`src/common/scoring.py`), twice:
- *sharp*: the board as it is;
- *lowres*, the stand-in for a DSLR photo: the board is turned by an angle fixed by its name on
  a black frame and shrunk 3x with its reference masks, then predicted exactly as a photo will
  be (enlarged 3x, tiled, stitched, mapped back) and scored at the small size. A resistor's mask
  is then about 17 x 9 px, so a 2 px error already breaks the IoU 0.5 match.

**One number.** A run's selection score is 12 x C1 + 16 x C2, the weights the benchmark gives
the two questions, averaged over sharp and lowres. The checkpoint with the best score is kept
(validated at epochs 15, 20, 25 and 30). C1 = 0.75 x macro F1 + 0.25 x mIoU over pixels;
C2 = 0.75 x instance F1 + 0.25 x AP50, with instances matched one-to-one within a class at mask
IoU 0.5.

**Thresholds.** Both come from the lowres boards: the instance threshold with the best instance
F1 (searched from 0.10 to 1.00), the semantic threshold with the best C1.

**Rules fixed before any run finished** (`scripts/a2_runs.py`, `scripts/a2_freeze.py`). Each
keeps the planned choice unless an alternative scores better by 0.14 of 28 (half a percent of
the scale, the band Assignment I used), since one run's noise is larger than smaller gains.
- *Final model*: the planned model, unless a run that changes one thing beats it by the band.
  The winner is trained again on every train board, validation boards included, with the same
  settings, stopped at its best epoch.
- *Enlargement of a photo*: 3x, unless 1.5x, 2x or 4x beats it on the lowres boards.
- *Same-class mask NMS* (IoU 0.5): off, unless it beats the plain output.
- *Semantic map*: the model's own, unless the map painted from the instances beats it.

The final weights, the model's settings, these inference settings and both thresholds are
frozen into `checkpoints/best_instance.ckpt` and `checkpoints/best_semantic.ckpt`, which are
the same file (one model); inference reads everything from the checkpoint.
`results/plots/final_choice.json` and `results/plots/freeze.json` record the scores each choice
was made from.

## 7. Results on source data

Filled from `instance_stats.json` and `semantic_stats.json` when the runs finish: the planned
model, the stock-loss ablation, the masks-as-annotated and stride-2 runs and the Assignment I
Mask R-CNN under the same protocol, with parameters, training and inference time, memory,
losses, and the sharp and lowres validation scores; the source test scores for reporting.

## 8. DSLR outputs, Grad-CAM and failures

Filled when the final model is frozen: the sample of DSLR boards (fixed by rule: the boards in a
seeded order, the first photo of each), the four images and the instance file per board, the
run manifest, Grad-CAM, and the failure cases.

## 9. Parameter audit

| | Parameters |
|---|---|
| YOLO26m-seg ceiling (Sec. 3) | about 23,600,000 |
| Largest count with the full efficiency factor (P_max / 1.21) | about 19,500,000 |
| Our model, every weight used at inference | 18,504,278 |
| of which trainable (the rest are the frozen BatchNorm scales and shifts) | 18,464,822 |
| BatchNorm running statistics (buffers, not parameters) | 39,530 |

`best_semantic.ckpt` and `best_instance.ckpt` hold the same weights, so the deployed system is
one 18.5M model for both questions. No second network runs at inference: SAM is used once, to
make source training masks, and the Assignment I Mask R-CNN (46.0M) appears only as the
comparison baseline.

## 10. Inference

Filled with the launchers: `run_semantic.sh` and `run_instance.sh` take a sample input, a
checkpoint, an output folder and an optional `-gradcam`, and each runs one standalone Python
file.

## 11. Reproduction

```bash
uv sync --extra cu130 --group data         # or --extra cpu
./scripts/fetch_data.sh                    # 1. source data (needs a Kaggle API token in ~/.kaggle/)
python -m src.common.make_data_mapping     #    label map
python -m scripts.build_annotations        #    COCO annotations of the source boards
python -m scripts.build_tiles              #    1024 px training tiles
./scripts/fetch_weights.sh                 # 2. ImageNet and COCO weights, and SAM ViT-H
python -m scripts.sam_masks                # 3. SAM's masks of the source boxes (GPU)
python -m scripts.build_tiles --sam        #    the same tiles with those masks
tar -cf data/interim/tiles_train.tar -C data/interim/tiles train   # packed for Slurm jobs
./scripts/fetch_dslr.sh                    # 4. the DSLR photos, MD5-checked
sbatch scripts/slurm/a2_round1.sh          # 5. every run below, in order, on the HPC; or one by one:
python -m src.instance.train --name m2f_sam                     #    the planned model
python -m src.instance.train --name m2f_sam_points --set match=points --set loss=points
python -m scripts.a1_baseline              #    Assignment I's model under the same protocol
python -m scripts.a2_runs 4 sam            #    prints the final run's command (the rule of section 6)
python -m scripts.a2_freeze                # 6. the two checkpoint files
python -m scripts.a2_plots                 # 7. comparison plots from the stats files
```

`python -m src.instance.train --probe` runs a few timed steps of every stage on the two smallest
boards, on a CPU too.

## 12. Zero-shot, the teacher, and what the numbers mean

- **Zero-shot.** Weights, checkpoint, thresholds, enlargement and every other setting come from
  source data. No DSLR label, board mask, IC box or teacher output was used for any of them, and
  no model was changed after its DSLR predictions were seen.
- **The teacher.** The grading reference is the instructor's frozen YOLO26-L + SAM pipeline. We
  have none of its outputs, so the stats files carry `teacher_version: none` and no
  `pseudo_metrics`. Of the teacher's parts we used only SAM, and only on source boxes.
- **Names.** Scores against the teacher's masks are pseudo-reference agreement, not accuracy
  against human labels. Every number in this report is measured on source boards against the
  source annotations (SAM-shaped, section 5). The lowres validation boards imitate the DSLR
  photos' resolution and angle; they are not DSLR results.

## 13. Citations

Completed from the related-work and data survey (issue #42).
