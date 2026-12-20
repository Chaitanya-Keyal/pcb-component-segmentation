# Zero-Shot PCB Segmentation with a Compact Mask2Former

**Group 04:** Keyal Chaitanya (2023B4A70727H), Kejriwal Yash (2023B4A70770H),
Dasireddy Sai Shrijhari Reddy (2023B4A70574H), Badrinarayanan S P (2023B3A70756H),
Anumula Srihitha Sowgandhi (2023B3A70578H)

The report of Assignment II, as submitted (it was the root `README.md` of the submission zip,
which also held the checkpoints). Paths are from the repository root.

Semantic segmentation (Question 1) and instance segmentation (Question 2) of the PCB DSLR photos,
by one model trained and selected on the Assignment I source data only. Assignment I (crop
classification and instance segmentation on the source data) is reported in
`docs/assignment1.md`; its files are marked A1 below.

## Start here: running the model, step by step

What it does: give it a photo of a printed circuit board (PCB) and it finds the electronic
components on it, in two ways. Question 1 colours every pixel by the kind of component it
belongs to (resistor, capacitor, chip and so on). Question 2 outlines each component on its own,
gives it a number, and says how sure it is. With `-gradcam` it also draws a heat map of the parts
of the photo that led to the answer. To use it you need only this folder: no data download, no
training and no graphics card. Type the commands below in a terminal, inside this folder, on
Linux or on Windows through WSL (both tested).

1. **Install uv**, the tool that sets up Python and the exact package versions we used. Once per
   computer (other ways: <https://docs.astral.sh/uv/getting-started/installation/>):

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   Then open a new terminal, so that the `uv` command is found.

2. **Set up the environment.** One command, a few minutes the first time; it puts Python 3.12
   and every package, at the versions in `uv.lock`, into `.venv/` (about 1.5 GB):

   ```bash
   uv sync --extra cpu       # on any computer
   uv sync --extra cu130     # instead, on a computer with an NVIDIA graphics card (CUDA 13)
   ```

3. **Check the model file** (optional). It must print the code below, which is also in
   `results/plots/freeze.json`; `checkpoints/best_semantic.ckpt` is the same file:

   ```bash
   sha256sum checkpoints/best_instance.ckpt
   # 76340b7ba15ab8058b101fbfd7ba62867c0943e1127223fd79183a19eff04931
   ```

4. **Run both questions on the two sample photos** in `samples/`:

   ```bash
   ./run_semantic.sh -gradcam     # Question 1, written to results/semantic/
   ./run_instance.sh -gradcam     # Question 2, written to results/instance/
   ```

   With a graphics card a photo takes under a minute. Without one it takes much longer: on a
   4-core processor, 30 to 80 minutes a photo with the heat maps, and about 8 GB of free memory
   (16 GB in the computer is safe). Leave out `-gradcam` to skip the heat maps and save time.

5. **Look at the results.** Each photo gets a name from its folder and file (`pcb153_rec1`) and
   four pictures: `_rgb.png` (the photo), `_overlay.png` (the answer drawn over the photo, with a
   legend of what was found), `_black_masks.png` (the answer alone on black) and `_gradcam.png`
   (the heat map). Question 2 also writes `_instances.json`: every component with its number,
   class, score, box and outline. `summary.json` counts what was found in each photo, and
   `run_manifest.json` records the model, its settings, the command and the times. The colour
   of each class is in `data_mapping.json`.

6. **Your own photos:** give a photo or a folder of photos, then `""` to keep the model file,
   then a folder for the results:

   ```bash
   ./run_semantic.sh path/to/photos "" my_results/semantic -gradcam
   ./run_instance.sh path/to/photos "" my_results/instance -gradcam
   ```

7. **Everything else** (downloading the data and checking it, training, the plots and every
   score in this report) is in section 11, one command per step. Training needs a large NVIDIA
   graphics card (the final model alone takes about 6 hours on half of one) and is not needed to
   use the model.

If `./run_semantic.sh` answers "Permission denied", run `chmod +x run_*.sh` once. The rest of
this README explains how the model was built, chosen and checked.

## 1. Layout

The files Sec. 7 names sit at the root, with the folders it asks for; they are marked M.

```
README.md, config.yml          M  this report; the training settings (inference: the checkpoint)
data_mapping.json              M  the 25 classes, colours, background 0, ignore 255
semantic_stats.json            M  one row per run, with Sec. 7's keys
instance_stats.json            M
inference_semantic.py          M  standalone inference, one file per question
inference_instance.py          M
run_semantic.sh                M  one-command launchers
run_instance.sh                M
checkpoints/                   M  best_semantic.ckpt, best_instance.ckpt (one model, the file twice)
results/                       M  semantic/, instance/ (the 12 DSLR sample photos, section 8),
                                  plots/ (every plot, records and evidence; source_example/)
src/instance/                  M  the model, loss, data, training, prediction (both questions)
                                  and finding the board in a photo (board.py)
src/semantic/                  M  the semantic map from the shared model's output
src/common/                       taxonomy, palette, label maps, Sec. 6 scoring, stats, plots,
                                  the renderer, Grad-CAM, and the inference scripts' core
samples/                          two DSLR photos, the launchers' sample input (source, licence)
scripts/                          a2_*.py (step list, SAM masks, teacher copies, re-scoring,
                                  freeze, board evidence, DSLR sample, plots),
                                  build_inference.py (writes the two standalone scripts),
                                  fetch_*.sh, slurm/
data/                             split files (raw/ and interim/ are built by section 11)
docs/                             assignment1.md, experiments.md, evidence/
tests/                            loss, augmentation, scoring, step list, board step, renderer,
                                  Grad-CAM, launchers, standalone scripts
pyproject.toml, uv.lock, .python-version   the Python 3.12 environment
A1: inference_classification.py, inference_segmentation.py, run_classification.sh,
    run_segmentation.sh, classification_stats.json, segmentation_stats.json,
    src/classification/, src/segmentation/, src/data/, checkpoints/best_classification.ckpt,
    checkpoints/best_segment.ckpt (the Question 1 and 2 baseline)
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

**What is never used.** No DSLR component label exists, and no output of the instructor's
teacher was available to us. The dataset's IC boxes (`rec<M>-annot.txt`) are never read. Its
whole-board masks (`rec<M>-mask.png`) are read for no training and no choice: only after the
final freeze, for two reported checks, how well the board found in each photo matches them
(section 7.6), and cleaning our own teacher copy's reference the way the instructor's T3 cleans
the teacher's (section 8). The model, its thresholds and every setting are fixed on source data
before a DSLR photo is predicted (section 6). We did look at DSLR photos themselves, unlabeled:
a few to learn how they were taken (a board at some angle on a dark cloth, filling a small part
of the frame; section 5 says what follows), and sixteen photos of boards outside the fixed
sample, on which the board step's settings were set by eye (section 7.6).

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
  decoder layers load the COCO instance Mask2Former
  (`facebook/mask2former-swin-tiny-coco-instance`).
  Only 133,658 parameters start fresh: the 1x1 projections of the new backbone's features and
  the 25-class head. Loading fails loudly if any other layer finds no weights.
- The backbone's BatchNorm layers are frozen (statistics, scale and shift), as Mask2Former's
  recipe does for its ResNet backbones, so 18,464,822 of the parameters are trainable.

### What we re-engineered, and why (Q1(a), Q2)

**1. A compact backbone and a shorter decoder** (`src/instance/model.py`). The full efficiency
factor needs at most 19.5M parameters, and a standard Mask2Former decoder alone is about 20M.
The backbone becomes timm's EfficientNet-B0 (3.6M, against Swin-T's 28M), whose four stages
feed the pixel decoder through new 1x1 projections; the pixel decoder keeps all 6 of its
layers and the masked-attention decoder 6 of its 9; everything but the projections and the
class head is seeded from the COCO model. The result has 18.5M parameters, and on source boards
made to look like DSLR photos it beats Assignment I's 46M Mask R-CNN by a wide margin (C1 0.23
against 0.07 and C2 0.53 against 0.25 at the frozen protocol; with the baseline at the 3x that
suits it better, 0.10 and 0.35; section 7.3).

**2. Matching and mask losses on every pixel, with area-averaged targets**
(`src/instance/loss.py`, settings `match` and `loss`).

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
- **Outcome: no measurable difference** (section 7.1): 13.94 against the stock loss's 13.95
  of 28, inside the noise of one run. A likely reason is that the stock loss already draws
  three quarters of its points where the masks are least certain, which is where small parts
  are. We keep the every-pixel version, as planned, and claim no gain from it.

**3. Small parts and boundaries** (Question 2):
- every pixel counts in matching and in the mask loss, with area-averaged targets (2. above);
- the masks the model learns are SAM's, the shape the reference has (section 5);
- coarse-detail augmentation in training and a 4x enlargement of each photo at inference, so a
  resistor in a DSLR photo has about the size it had in training (sections 5 and 7.2);
- finer masks, as a run: `mask_stride: 2` feeds the backbone's stride-2 stage to the pixel
  decoder as an extra level, so masks come at half instead of a quarter of the tile's
  resolution (19,099,222 parameters, still within the full efficiency factor). It lost to the
  planned model on sharp and coarse boards alike (section 7.1), so the final model keeps
  quarter-resolution masks.

**4. Class imbalance and queries.** Repeat-factor sampling (Gupta et al., CVPR 2019) draws tiles
holding rare classes more often, as in Assignment I. 100 queries: the busiest 1% of training
tiles hold 66 components or fewer.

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
- **Only what lies on the board** (`src/instance/board.py`, section 7.6). A DSLR photo is mostly
  background: a dark cloth with lint, a metal rail and a light strip. The reference keeps
  nothing off the board (Sec. 3, T3) and a component predicted on background is a false
  positive (Sec. 6), so the board is found in the photo itself, with no learned weight: the
  colour of the surface along the photo's edge, the parts that differ from it in colour or are
  densely textured, the largest of them and those near it, their convex hull widened by 3% of
  the photo. Tiles more than a tile's width from it are not predicted; of the rest, only
  instances with at least half their mask on the board, and the map on the board, are kept.
  When the photo shows no board lying on a plain surface (one that fills the photo, as every
  source photo does), nothing is filtered.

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
| About 3x coarser: 220 ppi is 8.7 px/mm, where a median source resistor is 52 px long | photos are enlarged before tiling (3x as planned, 4x as frozen: section 7.2); half the training tiles are shrunk 1 to 4x and enlarged back | the dataset's stated resolution and source measurements |
| Unknown exact scale (2.4x to 4.4x by board) | each training tile is zoomed by a factor drawn log-uniformly from 0.5 to 2 | source measurements |
| Boards lie at any angle | half the training tiles are turned by a random angle | 3 to 5 orientations per board (Sec. 2) |
| Most of the frame is surface, not board | where a tile leaves the frame empty, a random backdrop (a colour, dark more often than light, with blotches, noise, specks, sometimes a straight edge); 1 tile in 20 is backdrop alone | photos looked at, unlabeled |
| Different camera and light | brightness, contrast, saturation, hue, slight blur | - |

The teacher removes detections off the board with the dataset's board mask (Sec. 3, T3). We may
not use that mask, so the model has to learn that components sit on boards; after the first
freeze, a step that finds the board in the photo itself also keeps the answer on it (section 7.6).

**Recipe** (Mask2Former's own, `config.yml`): AdamW, learning rate 1e-4, backbone at 0.1x,
weight decay 0.05 (none on norms, biases and embeddings), 250 warmup steps then polynomial
decay, gradient norm clipped at 0.01, bfloat16 mixed precision, 8 tiles per step, 30 epochs
(45 for the final model: section 7.1). An
exponential moving average of the weights (decay 0.999) is what is validated and kept. Deep
supervision: the loss is applied to the prediction of every decoder layer. Seed 1337.

## 6. Validation, thresholds and the final model

Everything here is decided on the 28 held-out source boards; the source test boards are scored
once per run and only reported.

**Two conditions.** Each validation board is predicted whole (tiled, predicted, stitched) and
scored with the Sec. 6 measures (`src/common/scoring.py`), twice:
- *sharp*: the board as it is;
- *lowres*, the stand-in for a DSLR photo: the board is turned by an angle fixed by its name on
  a black frame and shrunk 3x with its reference masks, then predicted the way a photo is
  (enlarged 3x while runs are chosen, 4x once frozen; tiled, stitched, mapped back) and scored
  at the small size. A resistor's mask
  is then about 17 x 9 px, so a 2 px error already breaks the IoU 0.5 match.

**One number.** A run's selection score is 12 x C1 + 16 x C2, the weights the benchmark gives
the two questions, averaged over sharp and lowres. The checkpoint with the best score is kept
(validated every 5 epochs from epoch 15). C1 = 0.75 x macro F1 + 0.25 x mIoU over pixels;
C2 = 0.75 x instance F1 + 0.25 x AP50, with instances matched one-to-one within a class at mask
IoU 0.5.

**Thresholds.** Both come from the lowres boards: the instance threshold with the best instance
F1 (searched from 0.10 to 1.00), the semantic threshold with the best C1. Each run's row in the
stats files keeps the pair chosen at its own settings (the 45-epoch run: 0.79 and 0.7, enlarged
3x); the pair deployed, chosen again under the frozen settings, is in `results/plots/freeze.json`
(0.83 and 0.55). The selection score takes each condition at the thresholds that suit it best,
so that no checkpoint is chosen through its threshold.

**Rules fixed before any run finished** (`scripts/a2_runs.py`, `scripts/a2_freeze.py`). Each
keeps the planned choice unless an alternative scores better by 0.14 of 28 (half a percent of
the scale, the band Assignment I used), since one run's noise is larger than smaller gains.
- *Final model*: the planned model, unless a run that changes one thing beats it by the band.
  The winner is trained again on every train board, validation boards included, with the same
  settings, stopped at its best epoch.
- *Enlargement of a photo*: 3x, unless 1.5x, 2x or 4x beats it on the lowres boards; a later
  freeze starts from the factor frozen before it.
- *Same-class mask NMS* (IoU 0.5): off, unless it beats the plain output.
- *Semantic map*: the model's own, unless the map painted from the instances beats it.

**Training toward the teacher (a pilot).** Two copies of our own YOLO26-L + SAM teacher (section
7.4) agree with each other far more than our model agrees with either: on the sharp validation
boards C2 0.75 against 0.58. The benchmark rewards agreement with such a teacher, and Sec. 3
allows the teacher on source training data, so two runs change only what the model learns from:
- `samall`: SAM's mask of every component's box, kept by the teacher pipeline's own rule (it
  fits the box, else the box itself), with no check against the human mask;
- `teacher`: the instances a teacher copy predicts on the sharp training boards. The training
  boards are dealt into five groups of whole physical boards, and each group is labelled by a
  copy trained without it, so no board is labelled by a copy that has seen a photo of it.

The annotations cannot judge these runs, since they no longer follow them. A run is adopted
(`scripts/a2_adopt.py`) only if, on the sharp validation boards, it agrees better than the
chosen model with a third copy trained with another recipe (640 px, 100 epochs) that made none
of the labels, by more than the 95% interval of a paired bootstrap over the boards, also when
that copy's box fallbacks are left out; and if it keeps at least as much of its recall on
coarse boards, within 0.05. A gate came first: that copy, and the first labelling copy, had to
agree with the first copy at C2 0.662 or more, half-way between our model and two same-recipe
copies. Thresholds still come from the annotations. These rules were fixed before any of the
runs existed. Neither run passed (section 7.4), so the final model learns from the annotated
boxes with SAM's masks, as planned.

The final weights, the model's settings, these inference settings and both thresholds are
frozen into `checkpoints/best_instance.ckpt` and `checkpoints/best_semantic.ckpt`, which are
the same file (one model); inference reads everything from the checkpoint.
`results/plots/final_choice.json` and `results/plots/freeze.json` record the scores each choice
was made from.

## 7. Results on source data

Every number here is measured on source boards against their annotations, except those against
our teacher copies (section 7.4) and the board region against the DSLR board masks (end of 7.6).
Validation is the 28 held-out training boards,
scored sharp and lowres (shrunk 3x and predicted enlarged: the stand-in for a DSLR photo). The
57 official test boards are scored once per run and only reported. The full record is in
`instance_stats.json` and `semantic_stats.json`, the plots in `results/plots/`.

### 7.1 The runs, and the controlled ablation (Q1(c), Q2(a))

| Run | Parameters (trainable) | Train time | Peak GPU, training | Time per tile, inference | Peak GPU, inference | Final train loss | Val loss |
|---|---|---|---|---|---|---|---|
| planned model (every-pixel loss) | 18,504,278 (18,464,822) | 2.8 h | 20.7 GB | 56 ms | 4.8 GB | 10.03 | 16.34 |
| ablation: stock sampled loss | 18,504,278 (18,464,822) | 3.5 h | 20.5 GB | 57 ms | 4.6 GB | 10.64 | 17.02 |
| ablation: masks as annotated, not SAM's | 18,504,278 (18,464,822) | 3.0 h | 20.5 GB | 57 ms | 4.6 GB | 10.01 | 15.96 |
| finer masks (stride 2) | 19,099,222 (19,059,766) | 3.9 h | 28.8 GB | 71 ms | 6.8 GB | 9.39 | 16.66 |
| pilot: SAM's mask for every component | 18,504,278 (18,464,822) | 3.1 h | 20.7 GB | 58 ms | 4.8 GB | 9.86 | 17.35 |
| pilot: teacher copies' labels | 18,504,278 (18,464,822) | 3.2 h | 20.5 GB | 66 ms | 4.6 GB | 14.55 | 20.29 |
| a longer schedule: 45 epochs | 18,504,278 (18,464,822) | 3.6 h | 20.6 GB | 40 ms | 4.6 GB | 9.15 | 16.66 |

The two losses are summed over different points, so their values do not compare across the
first two rows, and the runs on other labels have other targets; the scores below compare.
Times include other jobs on the same GPU. Each run's losses per epoch and its scores over the
thresholds are drawn in `results/plots/<run>/loss.png`, `instance_threshold.png` and
`semantic_threshold.png`.

Validation (`results/plots/ablation_*.png`). The first column is the selection score, each
condition at the thresholds that suit it best; the others are at the thresholds chosen on the
lowres boards, which the run keeps:

| | 12 C1 + 16 C2 | sharp C1 | sharp C2 | lowres C1 | lowres C2 | lowres F1 | lowres AP50 | mAP50:95 |
|---|---|---|---|---|---|---|---|---|
| planned model | 13.94 | 0.319 | 0.643 | 0.322 | 0.616 | 0.726 | 0.287 | 0.185 |
| stock loss | 13.95 | 0.324 | 0.644 | 0.325 | 0.609 | 0.719 | 0.280 | 0.181 |
| masks as annotated | 13.73 | 0.316 | 0.632 | 0.310 | 0.613 | 0.721 | 0.287 | 0.160 |
| stride 2 | 13.47 | 0.313 | 0.619 | 0.307 | 0.596 | 0.704 | 0.273 | 0.174 |
| SAM masks for all | 13.71 | 0.313 | 0.634 | 0.325 | 0.597 | 0.704 | 0.278 | 0.168 |
| teacher labels | 12.67 | 0.265 | 0.593 | 0.279 | 0.579 | 0.698 | 0.224 | 0.135 |
| 45 epochs | 14.19 | 0.337 | 0.652 | 0.323 | 0.621 | 0.732 | 0.288 | 0.185 |

Once the first model was frozen with photos enlarged 4x (section 7.2), runs were compared with
the lowres boards enlarged 4x as well: planned 14.02, stock loss 13.97, masks as annotated
13.79, stride 2 13.54, and the planned model trained for 45 epochs 14.23. That one beat the
planned model by more than the band, so it was trained again on every board and frozen: it is
the final model (`results/plots/final_choice.json`). The two pilot runs are judged against a
teacher copy instead (section 7.4).

- **The longer schedule** gains on the sharp boards only (the two halves of the score that chose
  it: sharp 14.58 against 14.15); on the lowres ones at 4x, the DSLR stand-in, it is level
  (13.89 against 13.90). Its validation loss was lowest
  near epoch 25 and rose after, while the score kept rising to the last epoch: the loss
  punishes over-confident probabilities, the score counts thresholded decisions, and a
  schedule that decays to zero at its last epoch lifts every run's score at the end. So more
  epochs fit the source boards better without transferring better, and no longer schedule was
  tried.

- **The loss change** does not help, and does not hurt: the gap is 0.013 of 28.
  Drawing the 28 boards again with replacement 2,000 times, the same boards for both runs
  (`scripts/a2_compare.py`), puts it between -0.33 and +0.23. The same resampling says a single
  run is only known to about +-0.3 on these boards, so no run is believed on a smaller gain.
- **SAM's masks against the annotated ones.** Training on the annotated masks (Graph-F's human
  masks, Graph-W's boxes) loses 0.23 against SAM's at 4x. Each model agrees best with the mask
  style it learned: scored against the annotated masks instead, the run trained on them leads
  (14.27 against 14.01 sharp). The grading reference is SAM-shaped, hence SAM's masks.
- **Finer masks** (stride 2, masks at half the tile's resolution) lose 0.48, on sharp and
  lowres boards alike: mask resolution is not what limits the model.

### 7.2 Inference settings, chosen on validation

The final model's freeze, from the validated run it repeats (`results/plots/freeze.json`,
drawn in `results/plots/enlarge.png`):

| Photo enlarged by | 1.5x | 2x | 3x | 4x |
|---|---|---|---|---|
| lowres 12 C1 + 16 C2 | 11.46 | 12.91 | 13.80 | 13.89 |
| lowres instance recall | 0.51 | 0.62 | 0.71 | 0.72 |

The first freeze chose 4x over the planned 3x (13.90 against 13.73 for the planned model); the
final model's freeze starts from 4x, and no other factor beats it. Same-class mask NMS adds
0.008 and stays off. The semantic map painted from the kept instances scores 13.18 (C1 0.258
against 0.317), so the model's own map is used. Thresholds under these settings: 0.83 for
instances, 0.55 for the semantic map. The board step (section 7.6) is frozen on with its
settings. It finds no board on any lowres validation board or any source test photo, so it
changes none of the numbers in this section or the next.

### 7.3 The final model against Assignment I's (source test, reported only)

Both at the frozen DSLR protocol: lowres boards enlarged 4x, each model at its own source-chosen
thresholds (`scripts/a2_report.py`, `results/plots/frozen_source_test.json`). The board step
finds no board on any test photo, so these numbers hold with it on.

Assignment I's model has no semantic output: its semantic map is painted from its instances,
each pixel taking the class of the highest-scored instance over it (`paint` in
`src/common/scoring.py`). It was trained in Assignment I on every train board
(`docs/assignment1.md`), so it has no losses or scores on our validation split and is compared
on the test boards only.

| | Assignment I Mask R-CNN | Final model |
|---|---|---|
| Parameters at inference (trainable) | 46,009,579 (46,009,579) | 18,504,278 (18,464,822) |
| Time per 1024 px tile (half a GPU, at times shared) | 108 ms | 40 ms (32 ms in the final run) |
| Peak GPU memory at inference | 5.4 GB | 4.6 GB |
| Sharp boards: C1 / C2 | 0.207 / 0.496 | 0.262 / 0.530 |
| Sharp: instance F1, precision, recall | 0.579, 0.452, 0.804 | 0.628, 0.558, 0.718 |
| Sharp: AP50 / mAP50:95 | 0.249 / 0.145 | 0.237 / 0.158 |
| Lowres boards: C1 / C2 | 0.068 / 0.254 | 0.230 / 0.529 |
| Lowres: instance F1, precision, recall | 0.303, 0.277, 0.334 | 0.632, 0.549, 0.743 |
| Lowres: AP50 / mAP50:95 | 0.108 / 0.052 | 0.222 / 0.151 |
| Lowres: IoU / Dice of matched masks | 0.781 / 0.873 | 0.833 / 0.905 |

At 3x the baseline does better on lowres boards (C1 0.102, C2 0.355): it was trained at one
scale and suffers from the larger enlargement our model was chosen for, but it stays far
behind either way. The plots `results/plots/final_vs_baseline_<sharp|lowres>.png`,
`by_size.png`, `precision_recall.png`, `per_class.png` and `final_threshold_<sharp|lowres>.png`
draw the runs' own test rows, the lowres boards enlarged 3x as each run was trained.

Recall by component size, lowres boards at 3x (the runs' own test rows): the baseline 0.28 /
0.54 / 0.17 for small / medium / large components, the final model 0.65 / 0.86 / 0.43.

- **Small components.** On sharp boards the old model finds more of them (recall 0.76 against
  0.69); once the boards look like DSLR photos it loses most (0.28) and the new one keeps
  nearly all it found (0.65). The new model was trained on coarse and turned boards; the old
  one was not.
- **Boundaries.** Matched masks are as tight on sharp boards (IoU 0.84 and 0.83) and tighter
  on lowres ones (0.83 against 0.78).
- **False positives.** The new model is the more precise on both (0.56 against 0.45, 0.55
  against 0.28). Precision is low for both on these boards because many real components are
  not annotated (section 7.5).
- **Cost.** 2.5 times fewer parameters, about a third of the time per tile, less memory.
- The old model keeps two leads on sharp boards: recall (0.80 against 0.72) and AP50 (0.249
  against 0.237).

### 7.4 Our own copy of the teacher, on source validation

The benchmark's reference is a YOLO26-L + SAM teacher adapted on the source data. We built one
the same way (`scripts/a2_teacher.py`: YOLO26-L trained on our training boards, SAM ViT-H on
each of its boxes) and ran it on the 28 validation boards it had not seen. It is not the
instructor's teacher, and nothing was chosen with it. "Our model" in this section is the planned
model (`m2f_sam_s1337`, `results/plots/teacher/m2f_sam_s1337.json`), and each score is at the
thresholds that suit it best.

| Scored as Sec. 6 scores a student | sharp C1 | sharp C2 | lowres C1 | lowres C2 |
|---|---|---|---|---|
| our model against the annotations | 0.320 | 0.644 | 0.322 | 0.616 |
| the teacher copy against the annotations | 0.272 | 0.630 | 0.197 | 0.449 |
| our model against the teacher copy | 0.343 | 0.578 | 0.280 | 0.478 |

- On sharp boards the copy and our model are about equally good, but they err differently, so
  they agree with each other less than either agrees with the annotations.
- On DSLR-like boards the copy finds far fewer components (recall 0.47 against 0.69): it was
  trained with its library's default augmentation, which has no step for coarse detail. What
  our model finds and the copy misses counts as false positives against the copy.
- Agreement with a teacher is therefore a different quantity from accuracy, and lower. That is
  the caveat on every pseudo-reference score (section 12).
- How the teacher is shown a coarse photo matters a lot: enlarged 1x, 2x or 4x instead of 3x,
  the copy's output on the lowres boards agrees with its own 3x output at C2 0.47, 0.60 and
  0.61, and it finds 3,151, 3,796 and 4,516 components. The instructor's sizing of the DSLR
  photos therefore shapes his reference, and every group's score against it.

**The pilot: training toward the teacher** (rules in section 6). A second copy (another seed)
agrees with the first at C2 0.75 on sharp boards, where our model reaches 0.58: a teacher of
this kind is consistent, and our model is consistently elsewhere. Both gates passed (the judge,
a copy trained at 640 px, at 0.723; the first labelling copy at 0.732), and the two runs were
judged against the judge on the sharp validation boards:

| Run | Against the judge (12 C1 + 16 C2) | Gain, 95% interval | Adopted |
|---|---|---|---|
| planned model | 13.99 | | |
| SAM's mask for every component | 14.03 | +0.04 (-0.51 to +0.48) | no |
| teacher copies' labels | 13.09 | -0.90 (-1.81 to -0.19) | no |

Against all three copies the SAM-mask run is a little ahead (+0.04 to +0.31) and the
teacher-label run behind, the first always inside the noise
(`results/plots/teacher/agreement_table.json`).
Why imitation fails, as far as the numbers say: the copies agree
because they share YOLO's way of placing boxes, SAM's way of drawing a mask in a box, and their
training data; their mistakes on unseen boards are mostly particular to the board. Trained on
five copies' labels, our model learns that noise (its training loss stays near 14.5, against
10) without the part it lacks.

### 7.5 What limits the scores

From the kept validation predictions of the planned model (`scripts/a2_valdump.py` keeps them;
the counts below come from one-off analyses of those files, not kept as scripts):

- **Naming, not outlining.** A predicted mask of some class fits (IoU 0.5 or more) 81% of the
  small annotated components, 93% of the medium and 84% of the large. The class is what fails:
  IC is taken for U half the time (the two legacy labels for one kind of part), resistor coils
  for resistor networks, thyristors for transistors, motors for connectors.
- **Rare classes.** 7 of the 23 classes on the validation boards score under 0.1 (RA, M, F,
  CR, TP, S, QA), and each counts as much as R or C in a macro average. The teacher copy does
  no better on them, so no run was spent there.
- **Sparse annotation.** About a third of the pixels the model labels as a component lie where
  nothing is annotated, half for connectors, and most of those are real components. Test
  points show it best: our model and the teacher copy each predict over a hundred that are not
  annotated, and 60 of them are the same pads.
- **One threshold is enough.** Per-class thresholds, chosen on half the boards and scored on
  the other half, do worse than one shared threshold (pooled F1 0.728 against 0.746).

### 7.6 Keeping the answer on the board (added after the first freeze)

Our DSLR stand-in shows each board on a plain black frame, while a DSLR photo is 60 to 95%
cloth, rail and strip. Before anything was built or any DSLR output opened, rules were written
down and committed (in the group's notes, `docs/notes/assignment2.md`, which the zip leaves out;
they are summed up here): the step is adopted only if it is harmless on source data, the
dataset's board masks are never used to design or tune it, and on and off are never compared
on DSLR predictions. The finder's settings (`BOARD` in `src/instance/board.py`: its texture
density, its margin and the rest) were then set by eye on 16 unlabeled DSLR photos of boards
outside the fixed sample (the 13th to 28th boards of its order), from the region drawn on each
photo: no label, board mask or prediction was looked at. The region held 15 of the 16 boards;
on the 16th, whose board touches the photo's edge, it fails open.
The evidence (`results/plots/board/`, `scripts/a2_board.py`) was gathered
with the planned model (`m2f_sam_s1337`, its validation boards held out) at the thresholds then
frozen (0.8 and 0.5), before the 45-epoch model replaced it; the step has no learned part, so
the decision carries over:

| Check | Result |
|---|---|
| Every training-board photo (152 boards, the 28 validation boards among them; sharp and lowres): annotated instances off the region | 0 (300 of the 304 photos fail open: their boards fill the frame; a board is found on three sharp photos, ArduinoMega_Bottom, ArduinoMega_Top and RPI3B_Bottom, and one lowres, DigitalDiscovery: `filtered` in `source.json`) |
| The 28 lowres validation boards on a DSLR-like canvas: reference pixels off the region | 0 |
| Skipping tiles far from the board: anything kept that changes | nothing, on all 28 boards |
| The same canvases at the frozen thresholds, without / with the step | 13.360 / 13.505 (C1 0.279 / 0.289, C2 0.626 / 0.627) |
| The boards alone / shifted against the tile grid on black | 13.896 / 13.735 |

The first canvas gate failed as written and stays on record: it asked the canvas with the step
to score within 0.05 of the shifted boards, and it scored 13.63 against 13.87. It compared
against boards on plain black, so it measured what the cloth does inside the region (its
margin, and the board's own edge), not what the step does, which can only take away pixels and
instances where no reference is. It was replaced, before any new run, by the gate in the table,
which chance cannot decide.

What the canvas also showed: without the step, the model's semantic map paints 49.6% of the
canvas pixels as components; with it, 2.2% remain, in the margin. That flood comes with the
drawn cloth's fine noise and lint: 48 to 60% of the canvas on it, none on the same cloth
without them, none on black, at most 1.4% on the training backdrop. Instances hardly react
(about one per board off the board at 0.8). Whether real cloth behaves like the drawn noise
cannot be told on source data; the step removes whatever lies off the board either way.

After the final freeze, the region was compared once with the dataset's board masks, over all
748 DSLR photos (`python -m scripts.a2_board masks`, `results/plots/board/masks.json`). On 149
photos the step fails open. On the other 599 the region holds at least 99.5% of the board mask
(the median is 100%), so it never cuts a board; it is wider than the board on purpose (the hull
of the parts, plus a margin), an IoU of 0.63 at the median. The masks were also used, after the
freeze, to clean our teacher copy's reference for the diagnostic of section 8.

## 8. DSLR outputs, Grad-CAM and failures

### 8.1 The sample and the outputs

The sample was fixed by rule before any prediction (`scripts/a2_dslr.py`): the dataset's boards
in an order shuffled with seed 1337, the first photo of each, the first 12 boards: pcb3, pcb153,
pcb62, pcb60, pcb158, pcb76, pcb107, pcb35, pcb89, pcb132, pcb123 and pcb27, `rec1` of each.
Both launchers ran on them with `-gradcam` on the course GPU (`scripts/slurm/a2_outputs.sh`),
with the frozen checkpoint (SHA-256 `76340b7b...`):

- `results/semantic/` and `results/instance/`: per photo the four images of section 10 and, for
  Question 2, `<board_id>_instances.json`; per question `run_manifest.json` (boards and sizes,
  checkpoint hash, threshold, command, versions, times) and `summary.json` (each class's share
  of the photo or count, its mean score, and what the Grad-CAM map explains);
- `results/plots/gradcam_semantic.png` and `gradcam_instance.png`: every map on one page,
  cropped to the board;
- `results/plots/source_example/`: the same for a source photo (section 8.6).

A photo took 11 to 35 s with Grad-CAM for Question 1 and 9 to 28 s for Question 2. The board
step found the board on 11 of the 12 photos (11 to 47% of the photo); on pcb3_rec1 it filtered
nothing (section 8.5). Question 2 kept 3,740 instances at 0.83, with mean scores of 0.84 to 0.93
by class: 1,569 resistors, 1,122 capacitors, 394 LEDs, 232 resistor networks, 203 ICs (U), 85
connectors, and 11 other classes with 37 or fewer. Of the component pixels of Question 1's map,
61% are connector, 14% IC (U), 11% plug, 6% capacitor and 3% resistor.

### 8.2 Against our teacher copy (Q1(e), Q2(d))

No teacher masks were released, so the diagnostic (`python -m scripts.a2_teacher diagnostic`,
`results/plots/teacher/dslr_m2f_sam_longer_final_s1337.json`, `dslr_pseudo_reference.png`)
scores the 12 photos against our own first copy of the teacher (section 7.4): its instances at
confidence 0.25 on the photo enlarged 4x as ours is, without those with less than half of their
mask on the dataset's board mask, as the instructor's T3 cleans the teacher's (3,608 of them, on
the cloth). Every number here is pseudo-reference agreement with a copy we built: not accuracy
against human labels, and not the benchmark score. Both models at their own source-chosen
thresholds, as deployed, the board step on for both:

| DSLR sample, against our teacher copy | Final model | Assignment I Mask R-CNN |
|---|---|---|
| C1 (semantic F1 / mIoU) | 0.168 (0.186 / 0.114) | 0.089 (0.100 / 0.057) |
| C2 | 0.265 | 0.165 |
| Instance F1, precision, recall | 0.327, 0.360, 0.299 | 0.201, 0.284, 0.156 |
| AP50 / mAP50:95 (pseudo-reference) | 0.079 / 0.052 | 0.054 / 0.027 |
| Instances off the board mask | 1 of 3,738 | 3 of 2,478 |

- **The frozen thresholds hold.** 0.83, chosen on source boards, is also the instance threshold
  that suits this reference best, and F1 is flat from 0.7 to 0.9 (`dslr_pseudo_reference.png`).
  The semantic map would gain 0.007 in C1 at 0.75.
- **By class** (reference / predicted / matched, at 0.83): capacitors 1,328 / 1,122 / 582
  (precision 0.52, recall 0.44) and resistors 1,142 / 1,569 / 544 (0.35, 0.48) carry the
  agreement. Connectors (514 / 83 / 10), transistors (315 / 30 / 10) and jumpers (127 / 5 / 1)
  are hardly matched, and LEDs are over-predicted (306 / 394 / 32).
- **Against Assignment I's model** (Q2(a) under the frozen DSLR protocol): better on every
  measure, small parts most. The old model finds 91 of the copy's 1,142 resistors (recall 0.08),
  ours 544 (0.48). False positives: precision 0.36 against 0.28. Boundaries: matched masks have
  an IoU of 0.84 against 0.75, each at its best threshold for this reference. Cost: section 7.3.
- **At the copy's own size**, the photo not enlarged, as a teacher may well run it: our C1 is
  0.142 and C2 0.294, and only 80 of the copy's instances lie off the board.

The diagnostic scores the predictions of the training job's GPU pass, kept where the board step
keeps them (section 11). The launchers' outputs, a second GPU pass with the step on, agree with
them up to the GPU's rounding: the same number of instances on 10 of the 12 photos and one more
on the other two (`summary.json` against the record's per-photo counts). One merge differs:
pcb27's largest connector covers 4% of the photo in one pass and 11% in the other.

### 8.3 How the Grad-CAM maps are made (Q1(d), Q2(c))

The code: `src/common/gradcam.py` and `src/common/inference.py`.

Grad-CAM (Selvaraju et al.) weights each channel of a spatial layer's activation A by the mean
gradient of a score with respect to it, sums, and keeps the positive part:
cam = ReLU(sum over c of mean(dy/dA_c) x A_c), upsampled to the input. It uses activations and
their gradients only, never the transformer decoder's attention weights: a gradient map is not
an attention matrix.

- **Layer.** `model.pixel_level_module.decoder.mask_projection`, the pixel decoder's output at a
  quarter of the tile's resolution, which every mask is read from (a dot product with each
  query's embedding). Its stride keeps 40 to 60 px parts visible; the last backbone stage
  (`...encoder._backbone.blocks.6`, stride 32) is too coarse for them, and the decoder's first
  adapter (`adapter_1`) sees only the earliest backbone level. `--layer` takes any of the three.
- **Question 1: a class-mask score.** The class covering most of the photo is explained. On each
  tile where it is predicted, the score is that class's semantic evidence (the sum over queries
  of the class probability times the mask probability, Mask2Former's own semantic map) averaged
  over the pixels predicted as the class in that tile. An average, so a tile that shows more of
  the class does not outweigh the others. A photo is predicted tile by tile, so its map is the
  tiles' maps blended with weights that rise across their 256 px overlap, as sliding-window
  predictions are, and normalised once per photo, so the tiles stay comparable.
- **Question 2: a mask-conditioned instance score.** The five highest-scored instances are
  explained, each on the tile and query that predicted it: the query's logit for the
  instance's class plus the mean of its mask logits over its own mask. Where two maps overlap
  the larger value is kept; each box carries its number, and one caption line says which
  instance each number is.

### 8.4 What the maps show (Q1(d), Q2(c))

Question 1 explains the class with the most pixels in each photo: connector on 10 of the 12,
plug on pcb27 and IC on pcb76 (`results/plots/gradcam_semantic.png`).

1. **Connector evidence lies on rows of parallel contacts**: memory and expansion slots (pcb123,
   pcb132), flat-cable connectors along a board's edge (pcb35, pcb60, pcb62), the stacked I/O
   connectors of pcb89. The same cue fires on look-alikes the source boards hold few of: the
   fins of a heatsink (pcb107), a row of transformers (pcb153), transformers and relays (pcb158).
2. **The cloth along a board's edge drives it too.** On pcb153 the strongest connector evidence
   is a band of cloth just above the board, where the map paints connector (failure 1).
3. **Other classes stay local.** The IC (U) map of pcb76 stays on its one chip; the plug map of
   pcb27 on the chipset's heatsink and one slot.

Question 2 explains the five highest-scored instances of each photo, 60 over the 12 photos
(`results/plots/gradcam_instance.png`; each number is listed in `summary.json` with the tile and
query that predicted it).

4. **Small parts are explained by their own body**: the test points of pcb62, the ICs and
   resistor networks of pcb35 and pcb60. Little evidence comes from around them, as befits masks
   read at a quarter of the tile's resolution from local features.
5. **Large connector instances are explained by one real connector**: single expansion slots on
   pcb27, the first transformer of the row on pcb153, while the box spans a quarter of the board
   or more. The class comes from that part, the extent from stitching (failure 2).

### 8.5 Failures (Q1(d), Q2)

Measured against the dataset's board masks after the freeze, for reporting only (`off_the_board`
in the diagnostic's record):

1. **Connector paint around the board (Question 1).** 29% of the semantic map's component
   pixels on the 12 photos lie off the board. On the 11 photos where the step found the board
   it is 24%, all in the margin the step keeps around the board's parts (3% of the photo's longer
   side), and most on thin boards, where that margin is large against the board (69% on pcb76,
   65% on pcb60). 82% of the off-board pixels are connector: 38% of all connector pixels lie off
   the board, 23% of IC's (U) and 16% of plug's, while capacitors and resistors stay on it. Grad-CAM
   finds the evidence in the cloth along the board's edge (section 8.4, point 2). On the canvas
   of section 7.6 only 2.2% of the pixels stayed painted, in the margin; real cloth beside a real
   board paints far more. A reference cleaned with the board mask counts all of it as false
   positives of those three classes. The instances hardly react: one of 3,738 lies off the board.
2. **Few, merged connector instances (Question 2).** The copy finds 514 connectors on the 12
   photos; our model keeps 83 and matches 10. Many are merged: the largest instance covers 4% of
   pcb27's photo (11% in the launchers' pass), and others span a quarter of a board (pcb153,
   pcb158). Stitching joins same-class pieces whose masks agree where tiles overlap, so a
   connector row or a field of slots running across tiles becomes one instance, which matches
   nothing.
3. **The board step can fail open.** On pcb3_rec1 the board lies 30 px from the photo's top edge
   on the 1024 px copy the step works on, closer than its 31 px margin, so the widened region
   reaches the edge and, by the step's rule, nothing is filtered. The model then predicts on the
   cloth: 54% of the map's component pixels lie off the board, and one connector instance, joined
   across the cloth's tiles, covers 68% of the photo at score 0.96. Over the whole DSLR set the
   step fails open on 149 of the 748 photos (section 7.6), where the same can happen.
4. **Unfamiliar parts.** Heatsinks, transformers and relays, rare on the source boards, take the
   connector label (section 8.4, point 1), or become one large IC (U) instance, as the heatsink of
   pcb107 does.

### 8.6 Source against target (Q1(e))

`results/plots/source_example/` holds both launchers' outputs for the first source test board by
name (Arty_Bottom), made into the lowres stand-in (turned on black and shrunk 3x). There the
model paints resistors, capacitors, transistors and connectors on the parts themselves and
nothing on the black frame, and each instance's evidence lies on its own body. A DSLR photo
differs in three ways the stand-in does not show: the board lies on textured cloth instead of
black (failures 1 and 3), it carries large parts the source boards rarely do (failure 4), and its
connector rows and fields of slots run longer than a tile (failure 2). Scale and angle, which
the stand-in does imitate, cause no failure we can see: the masks that match are as tight as on
source boards (IoU 0.84 against our copy here, 0.83 on the lowres source test boards).

## 9. Parameter audit

| | Parameters |
|---|---|
| YOLO26m-seg fused for inference, Sec. 3's ceiling P_max | 23,569,148 |
| Largest count with the full efficiency factor (P_max / 1.1^2) | 19,478,634 |
| Our model, every weight used at inference | 18,504,278 |
| of which trainable (the rest are the frozen BatchNorm scales and shifts) | 18,464,822 |
| BatchNorm running statistics (buffers, not parameters) | 39,530 |

The ceiling is counted with `python -m scripts.a2_teacher ceiling` from the Ultralytics library's
own model file, no weights needed (`docs/evidence/parameter_ceiling.json`): YOLO26m-seg has
27,112,072 parameters as built and 23,569,148 with every BatchNorm folded into its convolution,
the published inference count. Ours keeps its BatchNorm scales and shifts, which folding would
only reduce. The stride-2 variant (19,099,222) is under the bound too.

`best_semantic.ckpt` and `best_instance.ckpt` hold the same weights, so the deployed system is
one 18.5M model for both questions. Finding the board in a photo (section 4) has no learned
weight: 0 parameters. No second network runs at inference: SAM is used once, to
make source training masks, and the Assignment I Mask R-CNN (46.0M) appears only as the
comparison baseline.

## 10. Inference

```bash
./run_semantic.sh [photos] [checkpoint] [output folder] [-gradcam]   # Question 1
./run_instance.sh [photos] [checkpoint] [output folder] [-gradcam]   # Question 2
```

With no arguments they run on the sample photos in `samples/` with
`checkpoints/best_semantic.ckpt` or `checkpoints/best_instance.ckpt` and write to
`results/semantic/` or `results/instance/`; `""` keeps a default. `photos` is a photo or a
folder of photos (the whole DSLR set: `data/raw/pcb_dslr`, whose `-mask.png` files are passed
over). `-gradcam` may also be written `--gradcam`; further options, such as `--device cpu`, go
to the Python file. Each launcher runs one Python file,
`inference_semantic.py` or `inference_instance.py`, which imports only installed packages: both
are put together from the project's own code by `scripts/build_inference.py`, and
`tests/test_standalone.py` checks that they predict exactly what `src/` predicts.

Each photo is predicted as the checkpoint was frozen: the board found in it (section 4),
enlarged 4x, cut into 1024 px tiles that overlap by 256 px, each tile within a tile's width of
the board predicted, the pieces stitched and mapped back to the photo's pixels, and only what
lies on the board kept. Then, with the thresholds frozen beside the weights:
- Question 1: a pixel keeps its class where that class's score is at least 0.55, and is
  background (0) elsewhere, which also stands for "not sure";
- Question 2: the instances scoring at least 0.83, numbered 1, 2, ... from the highest score.

Per board, where `<board_id>` is the photo's file name, with its folder's name in front when two
photos share a name (`pcb3/rec1.jpg` gives `pcb3_rec1`):

| File | What it holds |
|---|---|
| `<board_id>_rgb.png` | the photo |
| `<board_id>_overlay.png` | the answer drawn on the photo, with a legend: each class with its share of the photo (Question 1) or its number of instances (Question 2), and its mean score |
| `<board_id>_black_masks.png` | the answer alone on black, at the photo's own size: the full-board semantic map, one colour per class id (`data_mapping.json`; Question 1); every instance in its class colour, outlined, with its id, the higher score keeping a pixel where two overlap (Question 2) |
| `<board_id>_gradcam.png` | with `-gradcam`: the Grad-CAM map on the photo (section 8) |
| `<board_id>_instances.json` | Question 2: each instance's id, class, score, box, area and mask (COCO RLE) |

Per run, `run_manifest.json` lists the boards and their sizes, the checkpoint's SHA-256, the
threshold, the command, the package versions and the times, and `summary.json` each board's
classes with their size or count and mean score and, with `-gradcam`, what its map explains
(the layer, the score, and the class or each instance with the tile and query that found it).

Time: a 4928 x 3280 photo enlarged 4x is 442 tiles; where the board is found, only the tiles
near it are predicted. On half of the HPC's GPU a photo took 9 to 35 seconds with Grad-CAM
(section 8.1). On a CPU with four ARM cores it took 28 to 80 minutes, the longest where no board
is found and every tile is predicted, and a run needed about 8 GB of memory; so the launchers
use the GPU when there is one.

Both launchers were run exactly as above, with no arguments and `-gradcam`, from a fresh
environment on that CPU (`uv sync --extra cpu` from `uv.lock`, nothing else installed, the
final checkpoint): both finished, with the outputs of section 8 up to the CPU's rounding (171
and 475 instances on the two sample photos, against 167 and 482 on the GPU).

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
sbatch scripts/slurm/a2_round1.sh          # 5. every step of scripts/a2_runs.py, in order,
                                           #    on the HPC; or by hand, for example:
python -m src.instance.train --name m2f_sam                     #    the planned model
python -m src.instance.train --name m2f_sam_points --set match=points --set loss=points
python -m scripts.a1_baseline              #    Assignment I's model under the same protocol
python -m src.instance.train --name m2f_sam_longer --set epochs=45   # the 45-epoch run
python -m src.instance.train --name m2f_sam_longer_final --set epochs=45 --set final=true \
    --set stop_epoch=45 --set instance_threshold=0.79 --set semantic_threshold=0.7  # final
python -m scripts.a2_board source          # 6. the board step's evidence (section 7.6):
python -m scripts.a2_board padded          #    every source photo, the boards on a canvas,
python -m scripts.a2_board amended         #    the replacement gate,
python -m scripts.a2_board decide          #    and the decision the freeze reads
python -m scripts.a2_freeze                # 7. the two checkpoint files
python -m scripts.a2_board masks           #    after the freeze: the region against board masks
python -m scripts.a2_dslr                  # 8. the fixed sample of DSLR photos, both models
python -m scripts.a2_report                #    the frozen model on source test (reported only)
python -m scripts.a2_teacher diagnostic m2f_sam_longer_final_s1337   # 9. against our copy
python -m scripts.a2_plots                 #    comparison plots from the stats files
python -m scripts.build_inference          # 10. inference_semantic.py, inference_instance.py
sbatch scripts/slurm/a2_outputs.sh         #    both launchers with Grad-CAM on the DSLR sample
./run_semantic.sh -gradcam                 #    or on the sample photos in samples/ (section 10)
./run_instance.sh -gradcam
```

Our copies of the teacher (section 7.4) need Ultralytics, which is kept out of the environment
(its own dependencies would replace our OpenCV build):

```bash
uv pip install --no-deps --target .teacher --python .venv/bin/python \
    ultralytics ultralytics-thop psutil polars polars-runtime-32
python -m scripts.a2_teacher train         # a copy, on the source training tiles (GPU)
python -m scripts.a2_teacher predict       # its instances on the validation boards
python -m scripts.a2_teacher score m2f_sam_s1337   # a validated run against it
python -m scripts.a2_teacher dslr          # its instances on the DSLR sample (for step 9)
python -m scripts.a2_teacher ceiling       # the parameter ceiling of section 9
```

The job's step list (`scripts/a2_runs.py`) runs these too, with the other copies and the pilot
of section 6: `python -m scripts.a2_runs <i> sam` prints the command of step i while it has work
to do (the final model's steps are 59 to 65). The stats files and `results/plots/` already hold
every run, so all of these skip what is recorded: a run logged in `instance_stats.json` is not
trained again, and a step that is done prints nothing. To redo one, move its rows and records
aside first. The final model was first frozen and run on the DSLR sample by that job, whose
code predates the board step (SHA-256 `c1bed169...`, `results/plots/freeze_without_board.json`),
then frozen again with the step on, which only adds its settings to the checkpoint.
Its DSLR predictions were not made again:
`python -m scripts.a2_dslr --board-from m2f_sam_longer_final_s1337` keeps them where the step
keeps them, the same as predicting with it up to the GPU's rounding (section 8.2), for both
models.

`python -m src.instance.train --probe` runs a few timed steps of every stage on the two smallest
boards, on a CPU too.

## 12. Zero-shot, the teacher, and what the numbers mean

- **Zero-shot.** Weights, checkpoint, thresholds, enlargement and every other setting come from
  source data. No DSLR label, board mask, IC box or teacher output was used for any of them, and
  no model was changed after its DSLR predictions were seen. The board is found from the photo
  alone; the dataset's board masks were read only after the last freeze: to report how well the
  region matches them (section 7.6), and to clean our teacher copy's reference (section 8).
- **The teacher.** The grading reference is the instructor's frozen YOLO26-L + SAM pipeline, and
  we have none of its outputs. To learn what a teacher of this kind does, we built our own
  copies the same way on the source data (`scripts/a2_teacher.py`) and ran them on source
  boards (section 7.4). A copy also predicted the sample of DSLR photos once a model was
  frozen, for the teacher-reference diagnostic of Q1(e); like our own DSLR predictions, those
  files stayed unopened until the last model was frozen. Our copies are not the instructor's
  teacher, so no score against them is presented as a benchmark score. Runs trained on the
  annotations carry `teacher_version: none`; a run trained on a copy's labels names that copy.
  No teacher masks were released, so `pseudo_metrics` hold only the final model's agreement
  with our own first copy on the public sample of DSLR photos (the diagnostic Sec. 7 allows),
  with that copy's instances cleaned by the dataset's board masks as T3 cleans the teacher's.
- **Names.** Scores against the teacher's masks are pseudo-reference agreement, not accuracy
  against human labels. Every number in this report is measured on source boards against the
  source annotations (SAM-shaped, section 5), except the scores against our teacher copies
  (sections 7.4 and 8.2) and the board region against the DSLR board masks (section 7.6). The
  lowres validation boards imitate the DSLR photos' resolution and angle; they are not DSLR
  results.

## 13. Citations

Data:

- GraphPCB: <https://github.com/BlueSkyLT/GraphPCB>, images and masks via
  <https://www.kaggle.com/datasets/irislan/graphpcb> (MIT). Official partitions; the source
  training, validation and test boards.
- WACV 2019 PCB: <https://sites.google.com/view/chiawen-kuo/home/pcb-component-detection>.
  Source behind Graph-W.
- FPIC-component: <https://datasetninja.com/fpic-component>, palette via
  <https://github.com/dataset-ninja/fpic-component>. Canonical taxonomy, source behind Graph-F.
- PCB DSLR dataset: C. Pramerdorfer and M. Kampel, "A Dataset for Computer-Vision-Based PCB
  Analysis", MVA 2015, 378-381, doi:10.1109/MVA.2015.7153209; Zenodo record
  <https://zenodo.org/records/3886553> (doi:10.5281/zenodo.3886553), CC BY 4.0,
  non-commercial research use; code <https://github.com/cpra/mva15>. The target domain: its
  photos are read for inference, and its board masks after the freeze for the two reported
  uses of sections 7.6 and 8; two of its photos ship in `samples/`.
- No external labeled data is used (r_i = 1.0). The candidates checked and why none was used
  (no download or licence, or built from our own or the target boards) are listed in
  `docs/assignment1.md` (Candidates).

Pretrained weights, downloaded by `scripts/fetch_weights.sh`:

- EfficientNet-B0 ImageNet-1k weights from timm (`efficientnet_b0.ra_in1k`, Apache 2.0): the
  backbone. ImageNet: Deng et al., "ImageNet: A Large-Scale Hierarchical Image Database", CVPR
  2009.
- Mask2Former COCO instance weights (`facebook/mask2former-swin-tiny-coco-instance`), for every
  pixel-decoder and transformer-decoder weight that keeps its shape. COCO: Lin et al.,
  "Microsoft COCO: Common Objects in Context", ECCV 2014.
- SAM ViT-H (`sam_vit_h_4b8939.pth`, Apache 2.0): offline, to make source training masks; not
  part of the model.
- YOLO26-L and YOLO26-N (Ultralytics, AGPL-3.0): offline, for our own teacher copies and the
  parameter ceiling; not part of the model.
- COCO Mask R-CNN v2 from torchvision (BSD-3-Clause): the Assignment I baseline.

Models and methods:

- Cheng et al., "Masked-Attention Mask Transformer for Universal Image Segmentation", CVPR 2022,
  doi:10.1109/CVPR52688.2022.00135; reference implementation
  <https://github.com/facebookresearch/Mask2Former>. We build on the Hugging Face Transformers
  implementation (`Mask2FormerForUniversalSegmentation`) and change it as section 4 lists.
- Zhu et al., "Deformable DETR: Deformable Transformers for End-to-End Object Detection", ICLR
  2021: the multi-scale deformable attention of the pixel decoder.
- Carion et al., "End-to-End Object Detection with Transformers", ECCV 2020: set prediction with
  one-to-one (Hungarian) matching.
- Tan and Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks", ICML
  2019; R. Wightman, PyTorch Image Models (timm),
  <https://github.com/huggingface/pytorch-image-models>.
- Kirillov et al., "Segment Anything", ICCV 2023,
  <https://github.com/facebookresearch/segment-anything>.
- Ultralytics YOLO26, <https://docs.ultralytics.com/tasks/segment/>: the teacher's detector and
  the published parameter counts.
- Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based
  Localization", ICCV 2017.
- He et al., "Mask R-CNN", ICCV 2017: the Assignment I baseline.
- Gupta, Dollar and Girshick, "LVIS: A Dataset for Large Vocabulary Instance Segmentation", CVPR
  2019: repeat-factor sampling of tiles with rare classes.

Considered, not used (from the related-work survey): RobustNet (Choi et al., CVPR 2021) and
Rein (Wei et al., CVPR 2024) for domain generalization, the second built for backbones far over
our budget; SAHI (Akyon et al., ICIP 2022), whose sliced inference our tiling already does;
PointRend (Kirillov et al., CVPR 2020), whose point sampling Mask2Former's stock loss uses and
our ablation tests (section 7.1); EoMT (Kerssies et al., CVPR 2025) and PEM (Cavagnero et al.,
CVPR 2024), lighter Mask2Former-style designs whose gains are shown at larger scales.

Software: PyTorch, Hugging Face Transformers, timm, SciPy (`linear_sum_assignment` for the
matching), pycocotools (RLE, AP), OpenCV, Pillow, NumPy, Matplotlib, PyYAML; Ultralytics and
segment-anything offline only.
