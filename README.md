# PCB Component Classification & Instance Segmentation

> Work in progress. Sections marked _TBD_ are filled as the corresponding stage lands.

**Group 04:** Keyal Chaitanya (2023B4A70727H), Kejriwal Yash (2023B4A70770H),
Pratap Punya (2023B3A70280H), Dasireddy Sai Shrijhari Reddy (2023B4A70574H),
Badrinarayanan S P (2023B3A70756H), Anumula Srihitha Sowgandhi (2023B3A70578H)

## 1. Layout

Nine files sit at the root because the assignment names them exactly (Sec. 7) and a
grader looks for them there. They are marked M.

```
README.md                    M    src/common/            taxonomy, palette, stats, label maps, scoring, plots
config.yml                   M    src/data/              instance recovery from raw sources
data_mapping.json            M    src/classification/    Exercise 1
classification_stats.json    M    src/segmentation/      Exercise 2
segmentation_stats.json      M    scripts/               data and weight fetch, annotations, split, crops, tiles, checks, slurm/
inference_classification.py  M    checkpoints/           M  best_classification.ckpt, best_segment.ckpt
inference_segmentation.py    M    results/               M  classification/*.png, segmentation/*.png
run_classification.sh        M    data/                  official_splits.json, plus untracked raw/ and interim/
run_segmentation.sh          M    docs/                  DATA_AUDIT.md, PLAN.md, evidence/
pyproject.toml, uv.lock           tests/                 scoring, stitching, model, batching, mask-loss gating and augmentation checks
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

Code is linted and formatted with ruff (settings in `pyproject.toml`); before a PR:

```bash
uv run ruff format . && uv run ruff check . && uv run python -m pytest tests
```

_TBD: resolved versions and per-run hardware, before submission._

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
the assignment; model logits are 0-indexed, converted with `to_model_index` and
`to_class_id`.

## 4. Data and label mapping

| Dataset | Train | Test | Annotation |
|---|---:|---:|---|
| Graph-W, from WACV 2019 PCB | 37 | 10 | VOC XML, boxes only |
| Graph-F, from FPIC-component | 115 | 47 | color-coded semantic masks |

The GraphPCB GitHub repo has only `*.pt` graph tensors; the images and annotations are
in the Kaggle release, which `uv run ./scripts/fetch_data.sh` downloads (about 6 GB).

Graph-F: its 25 non-background mask colors match the FPIC-component palette exactly, and
FPIC's abbreviations match the assignment's, so the mapping is a bijection. Instances
come from per-color connected components.

Graph-W: 18,201 objects over 33 types, 61.7% of them void (`text` alone is 9,190 objects
of silkscreen). The mapping is two-level, (type, designator prefix) with a type fallback,
because `connector` covers J, P and JP, `ic` covers U and IC, and `switch` covers SW and S.

Loaders raise on a label absent from the map, so nothing gets relabelled unnoticed.

Both mappings reproduce GraphPCB's own published counts exactly. There are 33,445
instances in total. The evidence, the per-class distribution and three findings that
shape the project (Graph-W has no masks, six classes exist only in Graph-F, and CRA, V
and QA have no test instances at all) are in [docs/DATA_AUDIT.md](docs/DATA_AUDIT.md).

```bash
python -m src.common.make_data_mapping     # regenerate data_mapping.json
python -m scripts.build_annotations        # raw sources to COCO instance annotations
```

### Label mapping tables

Generated from `src/common/source_maps.py`; the same maps are in `data_mapping.json`.

Graph-F mask colour to class (FPIC-component palette):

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
Per-class tables: _TBD_ before submission.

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
Trials can also run on a Kaggle T4 (`scripts/kaggle/push.sh`), which uses float16 with loss
scaling instead of bfloat16. Every trial is listed in `docs/experiments.md`, and
`python -m scripts.summarize_trials classification` rebuilds the results table from the log.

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
S_cls 0.489. Numbers logged before the instructor's answer averaged over all 25 classes (for the configuration at
lr 5e-4, CV 0.406 and test 0.435, now 0.487 and 0.494), see docs/notes/evaluation.md.

## 6. Exercise 2, instance segmentation

Final model (below): 5-fold CV S_seg 0.308 +- 0.051; test S_seg 0.225 (AP50 0.253, mAP 0.180,
mask F1 0.280), 45,784,235 trainable parameters. Every trial: `docs/experiments.md`, Exercise 2.
Per-class tables: _TBD_ before submission.

Per trial: AP50, mAP@[0.50:0.95], mask F1, class-wise AP and F1, PR behaviour and F1(t), loss
terms, and parameter counts.

S_seg = 0.20 * AP50 + 0.50 * mAP@[.50:.95] + 0.30 * F1_mask

AP50 and mAP come from pycocotools' mask evaluation, with the per-image detection cap raised
from 100 to 10,000 because boards hold up to 1,064 components. Mask F1 (macro over the classes
present, as the instructor advised; micro logged too, see docs/notes/evaluation.md) counts
COCO's matches at IoU 0.5 for predictions scoring at least t. Reported on the entire test split, plus a
per-source breakdown, since Graph-W's test ground truth is box rectangles (see
docs/DATA_AUDIT.md).

Graph-W has no ground-truth masks, so its annotations carry `has_true_mask: false` and a
box rectangle. The default `box_only_supervision: both_mask_loss_gated` trains detection
and classification on both sources but applies the mask loss only to Graph-F, so Graph-W
teaches localisation without teaching the mask head that components are rectangles.
`both_naive` (rectangles as masks) and `graph_f_only` are the alternatives; the final model uses
`both_naive`, which scored better, since Graph-W's validation and test parts are rectangles too.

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

Six changes to the baseline, each trained once on the fixed validation split: Graph-W left out
(`graph_f_only`), Graph-W rectangles as masks (`both_naive`), repeat-factor sampling for rare
classes, a class-weighted class loss, scale jitter, and 24 epochs. Those beating the baseline by
0.005 are combined, the best two get 5-fold cross-validation by board, the highest mean among
every configuration with all 5 folds wins (fewer changes preferred within 0.005), a second round
tunes the winner (learning rate and a stronger version of its changes, under the same rule), a
third and last combines the tunes that helped, one more candidate adds brightness and contrast
jitter (`scripts/slurm/seg_colour.sh`), and the result is retrained on all 152 training boards
at its folds' median best epoch and mean t*. The rule is `scripts/pick_final_seg.py`; one job
runs it all: `sbatch scripts/slurm/seg_trials.sh`. Slurm jobs unpack the training tiles from
`data/interim/tiles_train.tar` to the node's own disk first, because the shared filesystem reads
small files slowly.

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

Its weights will be `checkpoints/best_segment.ckpt`, that run's `best.pt` renamed (about 180 MB,
so it ships in the submission zip rather than the repository).

### Stitching

The model predicts on overlapping 1024 px tiles, and `src/segmentation/stitch.py` turns those
predictions back into whole-board instances. Predictions from two tiles are the same component
when their masks reach IoU >= 0.5 inside the area the two tiles share; joined predictions become
one instance with the union of their masks and the class and score of the most confident one.
This removes the duplicates the overlap creates and rebuilds components bigger than a tile.
`python -m scripts.check_stitching` feeds the ground-truth tiles through the stitcher as if they
were predictions: the rebuilt boards score AP50 0.9996 and mAP 0.9996 against the board ground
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
E_i = clip(1 + 0.05 * [log10(P_med) - log10(P_i)], 0.90, 1.10).

## 8. Reproduction

```bash
uv sync --extra cu130 --group data
uv run ./scripts/fetch_data.sh             # 1. data
python -m src.common.make_data_mapping     # 2. label map
python -m scripts.build_annotations        # 3. COCO annotations
python -m scripts.make_val_split           # 4. validation boards (already committed)
python -m scripts.build_crops              # 5. Exercise 1 crops, at 64 and 128 px
python -m scripts.build_tiles              # 6. Exercise 2 tiles
tar -cf data/interim/tiles_train.tar -C data/interim/tiles train   # packed for Slurm jobs
python -m scripts.check_stitching          #    stitch the ground-truth tiles back into boards
python -m scripts.check_data               #    verify all of the above (needs the full dataset)
./scripts/fetch_weights.sh                 # 7. ImageNet weights for the pretrained models
python -m src.classification.train --model efficientnet_b0   # 8. one Exercise 1 trial
python -m src.segmentation.train           #    one Exercise 2 trial
./run_classification.sh                    # 9. standalone inference, Exercise 1
./run_segmentation.sh                      #    standalone inference, Exercise 2
```

Seeds are set and reported; multi-seed runs report mean and standard deviation.

## 9. Citations

- GraphPCB: <https://github.com/BlueSkyLT/GraphPCB>, images and masks via
  <https://www.kaggle.com/datasets/irislan/graphpcb> (MIT). Official partitions.
- WACV 2019 PCB: <https://sites.google.com/view/chiawen-kuo/home/pcb-component-detection>.
  Source behind Graph-W.
- FPIC-component: <https://datasetninja.com/fpic-component>, palette via
  <https://github.com/dataset-ninja/fpic-component>. Canonical taxonomy, source behind
  Graph-F.
- PcbSegClassNet, Makwana et al. Reference point for the parameter-efficient target.

_TBD: pretrained weights and adapted third-party code, before submission._

## 10. Submission checklist (Sec. 8, all or nothing)

- [x] Private repo named exactly `CSF425_2026_04`, required folders present
- [x] No private SSH key or dataset dump tracked (`.gitignore` blocks `csisdl_*`, `data/raw/`, archives)
- [ ] `best_classification.ckpt` and `best_segment.ckpt` exist and are readable
- [ ] Both inference shell scripts run from a clean environment
- [ ] Plots and overlays use the required colors; JSON valid and consistent across ablations
- [ ] README has full reproduction instructions, versions and parameter counts
- [ ] External data, pretrained weights and third-party code cited
- [ ] Archive is exactly `CSF425_2026_04_Assignment-I.zip`, with no key, no dataset and no `docs/notes/`
- [ ] One email, subject exactly `[CSF425_2026_04_Assignment-I]`, one attachment (or a Drive
      link to it if the archive is too large to attach)

### Packaging the archive

Build it from tracked files only (`git archive`) plus the two checkpoints, so nothing untracked
can slip in: `.venv/`, `data/raw/`, `data/interim/`, SSH keys and API tokens are never committed.
Then remove:

- `docs/notes/` (study notes for the group, not part of the deliverable)

Before sending, unzip into an empty folder and check that it holds no `csisdl_*`, `kaggle*`,
`*.npz` or raw board images, and that both `run_*.sh` scripts work from there.

Plan and open risks: [docs/PLAN.md](docs/PLAN.md).
