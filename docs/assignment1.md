# PCB Component Classification & Instance Segmentation

The report of Assignment I, as submitted. Paths are from the repository root; Assignment II is
reported in `docs/assignment2.md`.

**Group 04:** Keyal Chaitanya (2023B4A70727H), Kejriwal Yash (2023B4A70770H),
Dasireddy Sai Shrijhari Reddy (2023B4A70574H), Badrinarayanan S P (2023B3A70756H),
Anumula Srihitha Sowgandhi (2023B3A70578H)

## 1. Layout

The nine files the assignment names (Sec. 7) sit at the root, with the folders it asks for; they
are marked M.

```
README.md                    M    src/common/            taxonomy, palette, stats, label maps, scoring, plots
config.yml                   M    src/data/              instance recovery from raw sources
data_mapping.json            M    src/classification/    Exercise 1
classification_stats.json    M    src/segmentation/      Exercise 2
segmentation_stats.json      M    scripts/               data and weight fetch, annotations, splits, crops, tiles, checks, packaging, slurm/
inference_classification.py  M    checkpoints/           M  best_classification.ckpt, best_segment.ckpt
inference_segmentation.py    M    results/               M  <task>/*.png test images; each final run and its 5 CV folds
run_classification.sh        M    data/                  official_splits.json, val_split.json, cv_folds.json (raw/, interim/ built by section 9)
run_segmentation.sh          M    docs/                  experiments.md (every trial), evidence/ (raw label scans)
pyproject.toml, uv.lock           tests/                 scoring, stitching, models, augmentation, and the inference scripts' copies
.python-version                   Python 3.12
```

## 2. Environment

```bash
uv sync --extra cpu      # laptop: PyTorch CPU build, about 200 MB
uv sync --extra cu130    # HPC: PyTorch CUDA 13.0 build for the RTX PRO 6000 (Blackwell)
uv sync --group data     # adds the kaggle CLI, for scripts/fetch_data.sh
uv sync --group dev      # adds pytest and ruff (see below)
```

`pyproject.toml` declares the dependencies and `uv.lock` pins exact versions. Both extras
resolve to the same PyTorch version (2.14.0, torchvision 0.29.0), so a checkpoint trained on
the HPC behaves the same when evaluated on a laptop. Both builds come from the PyTorch indexes
rather than PyPI, whose default wheels bundle CUDA and pull roughly 6 GB.

Lint, formatting (ruff, settings in `pyproject.toml`) and tests:

```bash
uv run ruff format . && uv run ruff check . && uv run python -m pytest tests
```

Resolved versions (`uv.lock`; Python pinned in `.python-version`, so `uv sync` picks it even when
the system Python is newer): Python 3.12, PyTorch 2.14.0 and torchvision 0.29.0 (CPU build or
CUDA 13.0 build), NumPy 2.5.3, OpenCV 5.0.0 (headless), Pillow 12.3.0, pycocotools 2.0.11,
Matplotlib 3.11.2, PyYAML 6.0.3; for tests and lint pytest 9.1.1, scikit-learn 1.9.1, ruff 0.17.0.

Hardware: every training and evaluation run used half of one NVIDIA RTX PRO 6000 Blackwell
Server Edition (an MPS share of the institute HPC's GPU node), 4 CPU cores and 48 GB of memory,
one job at a time; the GPU and run times of each trial are in the `runtime` field of the stats
files. The inference scripts were also run on a laptop CPU.

## 3. Canonical 25-class taxonomy

`src/common/taxonomy.py` is the source of truth in code; `data_mapping.json` is the
machine-readable form. Every script imports the palette from there, so plots, overlays
and JSON stay consistent.

| ID | Abbr | Class | Color | ID | Abbr | Class | Color |
|---:|---|---|---|---:|---|---|---|
| 1 | R | Resistor | `#E53935` | 2 | C | Capacitor | `#1E88E5` |
| 3 | U | Integrated Circuit | `#00ACC1` | 4 | Q | Discrete Transistor | `#8E24AA` |
| 5 | J | Connector | `#FB8C00` | 6 | L | Inductor | `#43A047` |
| 7 | RA | Resistor Coil | `#6D4C41` | 8 | D | Diode | `#D81B60` |
| 9 | RN | Resistor Network | `#3949AB` | 10 | TP | Test Point | `#C0CA33` |
| 11 | IC | Integrated Circuit | `#00897B` | 12 | P | Plug | `#FFB300` |
| 13 | CR | Thyristor | `#5E35B1` | 14 | M | Motor | `#039BE5` |
| 15 | BTN | Button | `#757575` | 16 | FB | Ferrite Bead | `#FDD835` |
| 17 | CRA | CRA | `#212121` | 18 | SW | Switch | `#7E57C2` |
| 19 | T | Transformer | `#F4511E` | 20 | F | Fuse | `#2E7D32` |
| 21 | V | Vacuum Tube | `#283593` | 22 | LED | Light Emitting Diode | `#7CB342` |
| 23 | S | Switch | `#546E7A` | 24 | QA | QA | `#C2185B` |
| 25 | JP | Jumper Link | `#F9A825` | | | | |

Two names repeat, exactly as printed in the assignment: U (3) and IC (11) are both
"Integrated Circuit", and SW (18) and S (23) are both "Switch". Since the names are not
unique, the abbreviation is what we key on and label with. Class ids are 1 to 25 as in
the assignment; model outputs are 0-indexed, so output i is class i + 1.

## 4. Data and label mapping

GraphPCB's GitHub repository has only `*.pt` graph tensors; the images and annotations are in its
Kaggle release `irislan/graphpcb` (MIT, 6.15 GB), which `./scripts/fetch_data.sh` downloads. The
two sources are annotated differently:

| | Graph-W | Graph-F |
|---|---|---|
| Origin | WACV 2019 PCB | FPIC-component |
| Boards (train / test) | 47 (37 / 10) | 162 images of 77 boards (115 / 47) |
| Images | JPG, 560x701 to 5985x3990 | PNG, 2266x3210 to 8291x4968 |
| Annotation | PASCAL VOC XML, boxes only | color-coded semantic mask PNGs |
| Label carrier | `"<type> <designator>"` string | RGB color |

Graph-W has no masks at all (its `mask_dir` holds the box XML), and Graph-F's masks are semantic:
one flat color per class, so instances are recovered as per-color connected components, and two
touching parts of the same class form one instance.

**Graph-F mapping.** The 25 non-background mask colors are an exact set match for the
FPIC-component palette, and FPIC's abbreviations are the assignment's, so the mapping is a
bijection with no judgement calls. Two cross-checks against the example mask in the assignment PDF:
`#00EAFF`, the largest area, maps to U, and `#FF7F00` to J.

**Graph-W mapping.** 18,201 objects over 33 types, 61.7% of them void: silkscreen and footprints
(`text` alone is 9,190 objects, plus `component text`, `pads`, `pins`, `unknown`) and real parts
with no counterpart in the 25 classes (`clock`, `emi filter`, `potentiometer`, `display`,
`heatsink`, `battery`, `buzzer`) map to `ignore_id: 255` rather than a 26th class or a forced
neighbour. The type alone is ambiguous, so the map is two-level, (type, designator prefix) with a
type fallback: `connector` covers J, P and JP (231, 101 and 45 objects), `ic` covers U and IC,
`switch` covers SW and S. Loaders raise on a label absent from the map, so nothing is relabelled
unnoticed.

**Validation.** Both mappings reproduce GraphPCB's own published counts exactly: on Graph-W, IC
386 = U 304 + IC 82, discrete transistors 84 = Q, diodes 77 = diode 69 + zener 5 + zener array 3;
on Graph-F, 22,647 train and 3,818 test instances, and per class (e.g. its "IC" 1,059 = U 788 + IC
271). So the connected-component recovery matches the dataset authors' own definition of an
instance. `python -m scripts.enumerate_source_labels` writes the raw label scans behind these
numbers to `docs/evidence/`.

```bash
python -m src.common.make_data_mapping     # regenerate data_mapping.json
python -m scripts.build_annotations        # raw sources to COCO instance annotations
```

### Label mapping tables

Generated from `src/common/source_maps.py`; the same maps are in `data_mapping.json`.

Graph-F mask color to class (FPIC-component palette):

| | | | | |
|---|---|---|---|---|
| `#FF0000` R | `#FFFF00` C | `#00EAFF` U | `#AA00FF` Q | `#FF7F00` J |
| `#BFFF00` L | `#0095FF` RA | `#6AFF00` D | `#0040FF` RN | `#EDB9B9` TP |
| `#B9D7ED` IC | `#E7E9B9` P | `#DCB9ED` CR | `#B9EDE0` M | `#8F2323` BTN |
| `#23628F` FB | `#8F6A23` CRA | `#6B238F` SW | `#4F8F23` T | `#737373` F |
| `#CCCCCC` V | `#F58230` LED | `#DCBEFF` S | `#AAFFC3` QA | `#FFFAC8` JP |

Background `#000000` is not a class.

Graph-W annotation type to class. Where a type spans several classes, the part number's
prefix decides; otherwise the type's class applies.

| Graph-W type | Class | By designator |
|---|---|---|
| resistor | R |  |
| capacitor | C |  |
| electrolytic capacitor | C |  |
| inductor | L |  |
| diode | D |  |
| zener diode | D |  |
| diode zener array | D |  |
| transistor | Q |  |
| led | LED |  |
| test point | TP |  |
| resistor network | RN |  |
| button | BTN |  |
| fuse | F |  |
| transformer | T |  |
| ferrite bead | FB |  |
| resistor jumper | JP |  |
| capacitor jumper | JP |  |
| ic | U | IC* -> IC, U* -> U, FPGA* -> U |
| switch | SW | S* -> S, SW* -> SW, DSW* -> SW, DIP* -> SW |
| connector | J | J* -> J, CN* -> J, X* -> J, P* -> P, JP* -> JP, TP* -> TP |
| jumper | JP | JP* -> JP, J* -> JP, P* -> P |

Void (ignored): text, component text, pads, pins, unknown, clock, emi filter, potentiometer, display, heatsink, battery, buzzer.

### Instances per class: 33,445

GW is Graph-W, GF Graph-F.

| id | cls | GW train | GW test | GF train | GF test | total |
|---:|---|---:|---:|---:|---:|---:|
| 1 | R | 1480 | 631 | 9113 | 1402 | 12626 |
| 2 | C | 1983 | 795 | 7802 | 1785 | 12365 |
| 3 | U | 197 | 107 | 788 | 198 | 1290 |
| 4 | Q | 43 | 41 | 768 | 52 | 904 |
| 5 | J | 381 | 88 | 632 | 67 | 1168 |
| 6 | L | 47 | 22 | 637 | 70 | 776 |
| 7 | RA | 0 | 0 | 433 | 5 | 438 |
| 8 | D | 53 | 24 | 421 | 40 | 538 |
| 9 | RN | 53 | 21 | 339 | 35 | 448 |
| 10 | TP | 203 | 95 | 272 | 1 | 571 |
| 11 | IC | 50 | 32 | 271 | 29 | 382 |
| 12 | P | 88 | 27 | 250 | 10 | 375 |
| 13 | CR | 0 | 0 | 224 | 31 | 255 |
| 14 | M | 0 | 0 | 14 | 65 | 79 |
| 15 | BTN | 69 | 16 | 72 | 0 | 157 |
| 16 | FB | 22 | 8 | 101 | 3 | 134 |
| 17 | CRA | 0 | 0 | 54 | 0 | 54 |
| 18 | SW | 44 | 12 | 49 | 2 | 107 |
| 19 | T | 0 | 1 | 49 | 6 | 56 |
| 20 | F | 2 | 5 | 56 | 13 | 76 |
| 21 | V | 0 | 0 | 41 | 0 | 41 |
| 22 | LED | 158 | 56 | 44 | 1 | 259 |
| 23 | S | 2 | 0 | 36 | 3 | 41 |
| 24 | QA | 0 | 0 | 37 | 0 | 37 |
| 25 | JP | 99 | 25 | 144 | 0 | 268 |
| | ALL | 4974 | 2006 | 22647 | 3818 | 33445 |

What this means for the two models:

- **Graph-W cannot supply masks**, so for Exercise 2 its boxes either teach only detection and
  classification (the default, the mask loss skipped) or serve as rectangle masks (the final
  model). On its 10 test boards a predicted mask is scored against the box rectangle; the reported
  numbers use the whole test split as annotated, with a per-source breakdown beside them.
- **The tail lives in Graph-F.** RA, CR, M, CRA, V and QA have no Graph-W instances and T has one,
  so only Graph-F can train them. Imbalance spans three orders of magnitude, from C (12,365) to QA
  (37).
- **CRA, V and QA have no test instances** (S has 3, and TP 1 in Graph-F). As the instructor
  confirmed, macro averages run over the classes present in the evaluated ground truth (22 on
  test) rather than counting absent classes as 0, which would cap macro F1 at 22/25; `--classes`
  scores a chosen list. Class presence is public dataset structure; no choice uses test labels.
- **Boards reach 8291x4968**, so Exercise 2 works on tiles and stitches them back.

### Splits and the no-leakage rule

`data/official_splits.json` freezes the official partition, recovered from the `.pt`
filenames and verified board-disjoint. Validation is carved out of the official train
split only, at board level, with `val_fraction` and `val_seed` frozen in `config.yml`.
Test annotations are never used for model selection, threshold tuning, pseudo-labelling
or cleanup; t* is chosen on validation and frozen before test is read.

No external images are used, so r_i = 1.0 and A_i = 1.0.

## 5. Exercise 1, classification

Final model (below): 5-fold CV S_cls 0.495 +- 0.042; test S_cls 0.489 (P 0.523, R 0.471, F1 0.483),
accuracy 89.2%, 4,040,473 trainable parameters. Every trial: `docs/experiments.md`, Exercise 1.

Per class on the test split, at t* = 0.24 (CRA, V and QA have no test instances and are left out
of the averages, as the instructor confirmed):

| class | test boxes | precision | recall | F1 |
|---|---:|---:|---:|---:|
| R | 2033 | 0.960 | 0.964 | 0.962 |
| C | 2580 | 0.977 | 0.970 | 0.974 |
| U | 305 | 0.639 | 0.777 | 0.701 |
| Q | 93 | 0.608 | 0.699 | 0.650 |
| J | 155 | 0.799 | 0.716 | 0.755 |
| L | 92 | 0.518 | 0.478 | 0.497 |
| RA | 5 | 0.000 | 0.000 | 0.000 |
| D | 64 | 0.404 | 0.297 | 0.342 |
| RN | 56 | 0.851 | 0.714 | 0.777 |
| TP | 96 | 0.860 | 0.510 | 0.640 |
| IC | 61 | 0.154 | 0.131 | 0.142 |
| P | 37 | 0.651 | 0.757 | 0.700 |
| CR | 31 | 0.487 | 0.613 | 0.543 |
| M | 65 | 0.000 | 0.000 | 0.000 |
| BTN | 16 | 0.889 | 0.500 | 0.640 |
| FB | 11 | 1.000 | 0.364 | 0.533 |
| SW | 14 | 0.350 | 0.500 | 0.412 |
| T | 7 | 0.000 | 0.000 | 0.000 |
| F | 18 | 0.000 | 0.000 | 0.000 |
| LED | 57 | 0.982 | 0.930 | 0.955 |
| S | 3 | 0.000 | 0.000 | 0.000 |
| JP | 25 | 0.379 | 0.440 | 0.407 |

The zero rows are the classes the data gives almost nothing to learn from: M has 14 training
examples (and 65 in test) and is mostly called U, F (58) is mostly called R, T (49) is spread
over L, U and J, S has 38. RA has 433 training examples but only 5 in test, all called RN, its
look-alike (test confusion matrix in the final run's folder). Common classes
reach F1 0.96 to 0.97 (R, C); macro averaging weighs every class equally, so these few rare ones
account for much of the gap.

Plots of the final run and its 5 cross-validation folds (P(t), R(t), F1(t), loss, accuracy,
confusion matrices, per-class scores) are in `results/classification/<run>/`, and every test board
with its boxes in the predicted class's color in `results/classification/<board>.png` (white:
no prediction, top probability below t*).

### Candidates

| Model | Weights | Total / trainable params | Input |
|---|---|---|---|
| `small_cnn` (ours, `src/classification/models.py`) | none, trained from scratch | 297,225 / 297,225 | 64 px |
| MobileNetV3-Small (torchvision) | `MobileNet_V3_Small_Weights.IMAGENET1K_V1` | 1,543,481 / 1,543,481 | 128 px |
| RegNetY-400MF (torchvision) | `RegNet_Y_400MF_Weights.IMAGENET1K_V2` | 3,914,169 / 3,914,169 | 128 px |
| EfficientNet-B0 (torchvision) | `EfficientNet_B0_Weights.IMAGENET1K_V1` | 4,039,573 / 4,039,573 | 128 px |
| EfficientNet-B2 (torchvision) | `EfficientNet_B2_Weights.IMAGENET1K_V1` | 7,737,119 / 7,737,119 (with size input) | 128 px |
| ConvNeXt-Tiny (torchvision) | `ConvNeXt_Tiny_Weights.IMAGENET1K_V1` | 27,840,253 / 27,840,253 (with size input) | 224 px |

Pretrained models have their 1000-class ImageNet layer replaced by a new 25-class layer, and
every layer is fine-tuned, so trainable equals total.

### Training

`python -m src.classification.train --model <name>` (on the HPC,
`sbatch scripts/slurm/train_cls.sh --model <name>`). Settings come from
`classification.train` in `config.yml`, then the model's entry under `classification.models`,
then `--set key=value`. Defaults: AdamW, lr 5e-4 (3e-3 for `small_cnn`), weight decay 0.05,
one warmup epoch then cosine decay, 30 epochs (60 for `small_cnn`), batch 256, label smoothing 0.1, bfloat16 on the
GPU. Classes are sampled with weight n_class^-0.5 against the imbalance, and train crops get
random 90-degree rotations, flips, brightness and contrast.

Crops are stored at 64 and 128 px (`crop_size` picks one; the model sees `input_size`). With
`use_size: true` the box's longer and shorter side (log scale) are fed into the last layer
beside the image features, since resizing every crop to one square hides a component's size;
`relative_size: true` adds the same sides relative to the board's median box.
With `tta: true`, predictions are averaged over the 8 flips and right-angle turns of each crop.
Every trial is listed in `docs/experiments.md`, and
`python -m scripts.summarize_trials classification` rebuilds the results table from the log.

### Trials and the final model

About 130 runs, each step decided on validation by a rule set before it ran (scores below in the
first scoring, macro over all 25 classes; `docs/experiments.md` has every run):

- **Architecture**: EfficientNet-B0 tied RegNetY-400MF on 5-fold CV (0.389 vs 0.388) and was far
  steadier across seeds; it is the strongest ImageNet model under about 5M parameters, and the
  small CNN from scratch and MobileNetV3-Small trailed. 128 px crops with the box size as an
  extra input (+0.017), shown at 224 px (+0.006).
- **Imbalance**: weighting each class's loss by n^-0.5 beat resampling the crops (natural 0.445,
  square-root 0.441, equal 0.428 on the fixed split; the weighted loss best on CV, 0.406), with
  label smoothing 0.1. Retraining the head on balanced data (cRT), per-class logit biases and a
  board-wide vote over look-alike letters did not help.
- **Not kept**: test-time flips (+0.002), 50% context (-0.014), EfficientNet-B2 (-0.005), box size
  relative to the board (+0.007 on CV, but it needs every box of a board at inference), and
  ConvNeXt-Tiny, 6.9x bigger, +1.8% on S x E after the efficiency term, inside the 3% margin set
  in advance for preferring the smaller model.
- **Selection**: close calls went to 5-fold cross-validation by board, since the 28-board split
  once misranked the top two. A last check doubled the learning rate (CV 0.495 against 0.487 in
  the present-class averages).
- **Threshold**: t* maximises S_cls on validation; the final model, trained on every board, uses
  the mean of its 5 folds' t* and stops at the median of their best epochs.

**Final model**: EfficientNet-B0 with class-weighted loss (weight n_class^-0.5, natural sampling),
128 px crops at 224 px, box size input, learning rate 1e-3 (double the default, chosen by
cross-validation, `docs/experiments.md` 20), 4,040,473 trainable parameters, trained on all 152
training boards, stopped at epoch 24 (the median best epoch of its 5 cross-validation folds),
t* = 0.24 (their mean):

```bash
python -m src.classification.train --model efficientnet_b0 --name efficientnet_crop128_size_224_weighted_loss_lrdouble_final --set crop_size=128 --set use_size=true --set input_size=224 --set class_balance=0 --set class_weight=0.5 --set lr=0.001 --set final=true --set stop_epoch=24 --set threshold=0.24
```

Its weights are `checkpoints/best_classification.ckpt`: that run's `best.pt`, renamed. It holds
`state_dict`, `threshold` (t* = 0.24), `model`, `input_size` and the training `settings`.

After every epoch the model is scored on validation at its best threshold, and the best epoch is
kept. That epoch's t* is picked on validation and saved in the checkpoint; the test split is then
scored once at t*. Each run writes `checkpoints/cls/<run>/`, plots in
`results/classification/<run>/` (loss, P(t)/R(t)/F1(t) on val and test, macro P vs R, per-class
P/R/F1, confusion matrix) and a row in `classification_stats.json`.

S_cls = 0.20 * P_macro + 0.20 * R_macro + 0.60 * F1_macro

Scored by `src/common/metrics.py`. A crop gets its top class when that class's probability
reaches t, and no prediction otherwise. Macro averages run over the classes present in the
evaluated ground truth, as the instructor confirmed (CRA, V and QA have no test instances), or
over a chosen list of classes. Under this rule the final model scores CV S_cls 0.495 and test
S_cls 0.489. Numbers logged before the instructor's answer averaged over all 25 classes (for the
configuration at lr 5e-4, CV 0.406 and test 0.435, now 0.487 and 0.494).

## 6. Exercise 2, instance segmentation

Final model (below): 5-fold CV S_seg 0.308 +- 0.051; test S_seg 0.225 (AP50 0.253, mAP 0.180,
mask F1 0.280), 45,784,235 trainable parameters. Every trial: `docs/experiments.md`, Exercise 2.

Per class on the test split (mask P, R and F1 at IoU 0.5 and t* = 0.69):

| class | test instances | AP50 | mAP | mask P | mask R | mask F1 |
|---|---:|---:|---:|---:|---:|---:|
| R | 2033 | 0.801 | 0.542 | 0.665 | 0.921 | 0.772 |
| C | 2580 | 0.725 | 0.534 | 0.418 | 0.911 | 0.573 |
| U | 305 | 0.331 | 0.252 | 0.311 | 0.587 | 0.406 |
| Q | 93 | 0.349 | 0.248 | 0.386 | 0.602 | 0.471 |
| J | 155 | 0.358 | 0.261 | 0.275 | 0.490 | 0.353 |
| L | 92 | 0.186 | 0.149 | 0.219 | 0.424 | 0.289 |
| RA | 5 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| D | 64 | 0.109 | 0.080 | 0.151 | 0.234 | 0.184 |
| RN | 56 | 0.540 | 0.386 | 0.540 | 0.607 | 0.571 |
| TP | 96 | 0.007 | 0.005 | 0.023 | 0.052 | 0.032 |
| IC | 61 | 0.021 | 0.019 | 0.074 | 0.147 | 0.099 |
| P | 37 | 0.449 | 0.344 | 0.371 | 0.622 | 0.465 |
| CR | 31 | 0.182 | 0.165 | 0.353 | 0.194 | 0.250 |
| M | 65 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| BTN | 16 | 0.257 | 0.137 | 1.000 | 0.250 | 0.400 |
| FB | 11 | 0.310 | 0.212 | 0.333 | 0.273 | 0.300 |
| SW | 14 | 0.125 | 0.111 | 0.167 | 0.214 | 0.188 |
| T | 7 | 0.174 | 0.028 | 0.095 | 0.286 | 0.143 |
| F | 18 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| LED | 57 | 0.628 | 0.483 | 0.702 | 0.579 | 0.635 |
| S | 3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| JP | 25 | 0.009 | 0.004 | 0.033 | 0.040 | 0.036 |

As for Exercise 1, RA, M, F and S score zero (too few examples to learn, or a look-alike takes
them), and test points (TP) and jumpers (JP) score near zero. Most of the lost score is naming
look-alike parts rather than finding them: with every class merged into one, the baseline's
validation AP50 rises from 0.33 to 0.83 (`docs/experiments.md`, Exercise 2, 2).

Mask F1 at stricter IoU: 0.280 at 0.5, 0.275 at 0.6, 0.262 at 0.7, 0.021 at 0.95. By source:
Graph-W boards S_seg 0.325, Graph-F boards 0.197. Plots of the final run and its 5 folds (PR,
F1(t) at IoU 0.5/0.6/0.7/0.95, losses, class-wise AP and F1) are in `results/segmentation/<run>/`,
and every test board with its translucent predicted masks in `results/segmentation/<board>.png`.

Per trial: AP50, mAP@[0.50:0.95], mask F1, class-wise AP and F1, PR behaviour and F1(t), loss
terms, and parameter counts.

S_seg = 0.20 * AP50 + 0.50 * mAP@[0.50:0.95] + 0.30 * F1_mask

AP50 and mAP come from pycocotools' mask evaluation, with the per-image detection cap raised
from 100 to 10,000 because boards hold up to 1,064 components. Mask F1 (macro over the classes
present, as the instructor advised; micro logged too) counts COCO's matches at IoU 0.5 for
predictions scoring at least t. Reported on the entire test split, plus a per-source breakdown,
since Graph-W's test ground truth is box rectangles (section 4).

Graph-W has no ground-truth masks, so its annotations carry `has_true_mask: false` and a
box rectangle. The default `box_only_supervision: both_mask_loss_gated` trains detection
and classification on both sources but applies the mask loss only to Graph-F, so Graph-W
teaches localisation without teaching the mask head that components are rectangles.
`both_naive` (rectangles as masks) and `graph_f_only` are the alternatives; the final model uses
`both_naive`, which scored better on validation, since Graph-W's validation and test parts are
rectangles too.

### Training

`python -m src.segmentation.train [--name NAME] [--set key=value]` (on the HPC,
`sbatch scripts/slurm/train_seg.sh`). Model: torchvision `maskrcnn_resnet50_fpn_v2` with
`MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1`, new 26-way (25 classes + background) box and mask
predictors, tiles at their native 1024 px. SGD (momentum 0.9, lr 0.005, weight decay 1e-4),
300 warmup steps then cosine decay, 12 epochs, 4 tiles per step, bfloat16 on the GPU, random flips
and right-angle turns. Every 2 epochs the validation boards are tiled, predicted and stitched,
and scored with COCO evaluation; the best validation S_seg picks the checkpoint and t*. Test is
scored once, overall and per source. Each run writes `checkpoints/seg/<run>/`, plots and
predicted-mask overlays in `results/segmentation/<run>/`, and a row in `segmentation_stats.json`
with all five loss terms per epoch.

### Trials and the final model

41 runs, by one rule fixed beforehand (`scripts/pick_final_seg.py`, run as one resumable job:
`sbatch scripts/slurm/seg_trials.sh`); validation S_seg, every run in `docs/experiments.md`:

- **Baseline**: Mask R-CNN v2 from COCO weights, mask loss skipped for Graph-W, 12 epochs: 0.283.
  Mask R-CNN v2 was chosen for its COCO mask AP and because its mask loss can skip box-only
  instances, which Graph-W needs.
- **Round 1**, six changes screened, the useful ones combined, the best two 5-fold
  cross-validated:
  - Graph-W's rectangles as masks +0.013, since Graph-W's test parts are scored as rectangles;
    leaving Graph-W out -0.074.
  - Rare classes: repeat-factor sampling +0.011 beat a class-weighted loss (+0.007).
  - Scale jitter +-25% and 24 epochs also helped.
  - Winner, on CV: boxes as masks + sampling + jitter + 24 epochs, 0.290 +- 0.041.
- **Round 2**, settings around the winner: 36 epochs 0.341 against 0.321 on the fixed split,
  confirmed on CV (0.308 against 0.290). Learning rate 0.01, sampling 0.2 and jitter +-50% did not
  beat it.
- **Round 3** (round 2's gains together) and brightness and contrast jitter did not beat it
  either. Reading the printed designators (OCR) was checked and not built: the printed letters
  rarely give the classes the model confuses.
- **Threshold**: t* maximises S_seg on validation (only mask F1 depends on it); the final model uses the mean of its 5 folds' t* and stops at the median of their best
  epochs.

Slurm jobs unpack the training tiles from `data/interim/tiles_train.tar` to the node's own disk
first, because the shared filesystem reads small files slowly.

**Final model**: Graph-W rectangles as masks (`both_naive`), repeat-factor sampling (t = 0.1),
scale jitter +-25% and a 36-epoch schedule, 45,784,235 trainable parameters (46,009,579 total),
trained on all 152 training boards, stopped at epoch 28 (the median best epoch of its 5
cross-validation folds), t* = 0.69 (their mean). 5-fold CV S_seg 0.308 +- 0.051; test S_seg
0.225 (AP50 0.253, mAP 0.180, mask F1 0.280). Every trial, its result and the reasons are in
`docs/experiments.md` (Exercise 2); reading the printed designators (OCR) was checked there and
not built.

```bash
python -m src.segmentation.train --name maskrcnn_v2_naive_rfs_jitter_24ep_36ep_final --set box_only_supervision=both_naive --set repeat_threshold=0.1 --set scale_jitter=0.25 --set epochs=36 --set final=true --set stop_epoch=28 --set threshold=0.69
```

Its weights are `checkpoints/best_segment.ckpt`, that run's `best.pt` renamed (184 MB, so it ships
in the submission zip rather than the repository). It holds `state_dict`, `threshold` (t* = 0.69),
`model` and the training `settings` (tiling, detection limits, stitching).

### Stitching

The model predicts on overlapping 1024 px tiles, and `src/segmentation/stitch.py` turns those
predictions back into whole-board instances. Predictions from two tiles are the same component
when their masks reach IoU >= 0.5 inside the area the two tiles share; joined predictions become
one instance with the union of their masks and the class and score of the most confident one.
This removes the duplicates the overlap creates and rebuilds components bigger than a tile.
`python -m scripts.check_stitching` feeds the ground-truth tiles through the stitcher as if they
were predictions: on a local subset of training boards the rebuilt boards score AP50 0.9996 and mAP 0.9996 against the board ground
truth (1.0000 on Graph-F), against 0.58 and 0.57 for the unstitched tiles.

Graph-F masks are stored as COCO RLE, which keeps the exact pixels. A polygon traced through
pixel centres comes out about half a pixel smaller when COCO fills it, which lowered small
components' IoU against their own true mask by up to 10%.

## 7. Trial log schema

`classification_stats.json` and `segmentation_stats.json` share one key schema, enforced
by `src/common/stats.py`. A row missing a key, or carrying one outside the schema, is
rejected rather than written:

`config_name`, `seed`, `epochs`, `total_params`, `trainable_params`, `train_loss`,
`val_loss`, `val_metrics`, `test_metrics`, `threshold`, `data_ratio`, `runtime`,
`checkpoint_name`.

`trainable_params` of the best model is the P_i in the efficiency term
E_i = clip(1 + 0.05 * [log10(P_med) - log10(P_i)], 0.90, 1.10). The final rows' `checkpoint_name`
is the run's `checkpoints/<task>/<run>/best.pt`; the submitted checkpoints are those files renamed
(sections 5 and 6). Metric fields inside `val_metrics` and `test_metrics` grew as the scoring was
extended (per-IoU mask scores, re-scoring notes), so older rows carry fewer of them.

Seeds: 1337 for every run (`project.seed` in `config.yml`); Exercise 1's multi-seed comparisons
add 1338 and 1339 and report mean +- standard deviation. Cross-validated configurations report
the mean +- standard deviation over their 5 folds.

## 8. Inference

Each script is standalone: it imports only external packages and rebuilds the model, pre- and
post-processing, scoring and drawing itself. The run scripts call it with the project environment
(`.venv`, after `uv sync`) or `python3` from PATH (override with `CSF425_PYTHON`).

```bash
./run_classification.sh [images_root] [annotations_json] [out_dir] [options]
./run_segmentation.sh   [images_root] [annotations_json|none] [out_dir] [options]
```

- With no paths they run on the official test split: images in `data/raw/graphpcb/GraphPCB`, the
  COCO annotations `data/interim/combined_test.json` (built by `scripts.build_annotations`,
  section 9), outputs to `results/<task>/`.
- `images_root` is the folder the annotation `file_name` paths are relative to. Classification
  needs the boxes (the task gives them); category ids are optional, and without them it predicts
  and draws only. For segmentation, `none` predicts and draws every image in `images_root`.
- Options: `--threshold t` (default: t* from the checkpoint), `--classes R,C,U` (the classes the
  macro averages run over; default: those present in the ground truth), `--device cpu` (CUDA is
  used when available, else the CPU), `--no-eval`, `--max-side` (saved image size).
- Outputs: `<board>.png` for every board, `predictions.json`, and with ground truth `metrics.json`
  (S, macro and micro P/R/F1, per class; for segmentation AP50, mAP, mask P/R/F1 at IoU 0.50 to
  0.95 and per source).
- Checkpoints: `checkpoints/best_classification.ckpt` and `checkpoints/best_segment.ckpt` (or
  `CSF425_CLS_CKPT` / `CSF425_SEG_CKPT`).

On the official test split they reproduce the logged test scores: segmentation exactly (S_seg
0.2246), classification S_cls 0.4895 against 0.4887 (4 of 5,824 boxes change class under bfloat16
rounding with different batches). Runtime for the 57 test boards on half an RTX PRO 6000: 3.4
minutes (classification, mostly reading the images) and 2 minutes (segmentation). On a CPU, about
10 seconds per board for classification; for segmentation seconds for a small board and minutes
for the largest.

## 9. Reproduction

```bash
uv sync --extra cu130 --group data         # or --extra cpu; then source .venv/bin/activate
./scripts/fetch_data.sh                    # 1. data (needs a Kaggle API token in ~/.kaggle/)
python -m src.common.make_data_mapping     # 2. label map
python -m scripts.build_annotations        # 3. COCO annotations
python -m scripts.make_val_split           # 4. validation boards (already in data/)
python -m scripts.make_cv_folds            #    5 board folds for cross-validation (already in data/)
python -m scripts.build_crops              # 5. Exercise 1 crops, at 64 and 128 px
python -m scripts.build_tiles              # 6. Exercise 2 tiles
tar -cf data/interim/tiles_train.tar -C data/interim/tiles train   # packed for Slurm jobs
python -m scripts.check_stitching          #    stitch the ground-truth tiles back into boards
python -m scripts.check_data               #    verify all of the above (needs the full dataset)
./scripts/fetch_weights.sh                 # 7. ImageNet and COCO weights for the pretrained models
python -m src.classification.train --model efficientnet_b0   # 8. one Exercise 1 trial
python -m src.segmentation.train           #    one Exercise 2 trial
# the final models: the two commands in sections 5 and 6, then copy each run's best.pt to
# checkpoints/best_classification.ckpt and checkpoints/best_segment.ckpt
./run_classification.sh                    # 9. standalone inference, Exercise 1
./run_segmentation.sh                      #    standalone inference, Exercise 2
```

## 10. Citations

- GraphPCB: <https://github.com/BlueSkyLT/GraphPCB>, images and masks via
  <https://www.kaggle.com/datasets/irislan/graphpcb> (MIT). Official partitions.
- WACV 2019 PCB: <https://sites.google.com/view/chiawen-kuo/home/pcb-component-detection>.
  Source behind Graph-W.
- FPIC-component: <https://datasetninja.com/fpic-component>, palette via
  <https://github.com/dataset-ninja/fpic-component>. Canonical taxonomy, source behind
  Graph-F.
- PcbSegClassNet, Makwana et al.:
  <https://www.researchgate.net/publication/364257730_Pcbsegclassnet_-_a_Light-Weight_Network_for_Segmentation_and_Classification_of_Pcb_Component>.
  Reference point for the parameter-efficient target.

No external images were used (r_i = 1.0).

Pretrained weights, all from torchvision (BSD-3-Clause), downloaded by `scripts/fetch_weights.sh`:

- ImageNet-1k classifiers: EfficientNet-B0 (`IMAGENET1K_V1`, the final Model 1) and, in the
  trials, MobileNetV3-Small, RegNetY-400MF, EfficientNet-B2 and ConvNeXt-Tiny. ImageNet: Deng et
  al., "ImageNet: A Large-Scale Hierarchical Image Database", CVPR 2009.
- COCO Mask R-CNN v2 (`MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1`, the final Model 2). COCO: Lin et
  al., "Microsoft COCO: Common Objects in Context", ECCV 2014.

Models and methods:

- Tan and Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks", ICML 2019.
- Howard et al., "Searching for MobileNetV3", ICCV 2019. Radosavovic et al., "Designing Network
  Design Spaces" (RegNet), CVPR 2020. Liu et al., "A ConvNet for the 2020s" (ConvNeXt), CVPR 2022.
- He et al., "Mask R-CNN", ICCV 2017; the v2 recipe from Li et al., "Benchmarking Detection
  Transfer Learning with Vision Transformers", 2021.
- Gupta, Dollar and Girshick, "LVIS: A Dataset for Large Vocabulary Instance Segmentation", CVPR
  2019 (repeat-factor sampling).
- Kang et al., "Decoupling Representation and Classifier for Long-Tailed Recognition", ICLR 2020
  (cRT, tried in Exercise 1).

Software and adapted code:

- PyTorch and torchvision. `src/segmentation/model.py` adapts torchvision's Mask R-CNN mask and
  box-head losses (`roi_heads.maskrcnn_loss`, `fastrcnn_loss`) to skip box-only instances and to
  weight classes.
- pycocotools (the COCO API) for AP50 and mAP, NumPy, OpenCV, Pillow, Matplotlib, PyYAML.
- docTR (Mindee) for the OCR feasibility check only; not part of either model.
