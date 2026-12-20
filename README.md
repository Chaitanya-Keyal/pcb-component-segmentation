# PCB Component Segmentation: Classification, Instance Segmentation and Zero-Shot Transfer

Finding the electronic components on photos of printed circuit boards, in two course
assignments. The first trains on GraphPCB's labeled boards: a classifier for component crops and
a Mask R-CNN that outlines every component. The second takes one compact Mask2Former, trained on
those boards alone, to the PCB DSLR photos it never saw labels for (zero-shot), and answers both
semantic and instance segmentation with it.

| Part | What it does |
|------|--------------|
| A1, Exercise 1 | EfficientNet-B0 classifies a component crop into 25 classes |
| A1, Exercise 2 | Mask R-CNN v2 outlines every component, on 1024 px tiles stitched together |
| A2, Question 1 | A semantic map of a DSLR photo: every pixel's component class, or background |
| A2, Question 2 | The components of a DSLR photo one by one: class, score, box and mask |
| A2, both | Grad-CAM maps of what drove each answer; a comparison with Assignment I's model |

A2's model has 18.5M parameters, under the 19.5M that earns the handout's full efficiency
factor. It finds the board in the photo, enlarges it 4x, predicts 1024 px tiles and stitches
them; one output gives both questions' answers.

## 1. Layout

```
assignment1.pdf, assignment2.pdf   the two handouts
docs/assignment1.md                Assignment I's report, as submitted
docs/assignment2.md                Assignment II's report, as submitted (with a step-by-step guide)
docs/experiments.md                every Assignment I training run, in order, and why
docs/evidence/                     raw label scans, SAM mask checks, the parameter ceiling
docs/notes/                        study notes: the ideas in plain language, the maths, the code
src/common/                        taxonomy, palette, label maps, scoring, stats, plots,
                                   the renderer, Grad-CAM
src/classification/, src/segmentation/, src/data/    Assignment I
src/instance/, src/semantic/       Assignment II: the model, loss, data, training, prediction,
                                   the board step; the semantic map from the shared output
scripts/                           data and weight downloads, annotations, tiles, SAM masks,
                                   A2's step list, freeze, reports and plots; slurm/ (the jobs)
inference_*.py, run_*.sh           standalone inference and a launcher for each of the 4 tasks
*_stats.json                       one row per training run, with every score and its settings
results/                           A1: test images and each final run's plots and folds;
                                   A2: semantic/ and instance/ (12 DSLR photos), plots/
checkpoints/                       best_classification.ckpt; the others from the release (section 4)
samples/                           two DSLR photos, the A2 launchers' default input
data/                              split files (raw/ and interim/ are built by the scripts)
tests/                             scoring, stitching, models, loss, board step, Grad-CAM,
                                   the launchers and the standalone scripts
config.yml, data_mapping.json      training settings; the 25 classes and their colours
pyproject.toml, uv.lock            dependencies; .python-version pins Python 3.12
```

The root holds the files each submission zip was made of, so a command run here is the same as
in the unzipped submission. `docs/notes/` was left out of both zips.

## 2. Environment

```bash
uv sync --extra cpu          # PyTorch CPU build
uv sync --extra cu130        # instead, PyTorch with CUDA 13.0 (an NVIDIA GPU)
uv sync --group data         # adds the kaggle CLI and segment-anything, to rebuild the data
uv sync --group dev          # adds pytest and ruff
```

`uv.lock` pins every version (PyTorch 2.14.0, transformers 5.23.0, timm 1.0.31). Tests, then
formatting and lint:

```bash
uv run python -m pytest tests
uv run ruff format . && uv run ruff check .
```

Every model was trained on half of one NVIDIA RTX PRO 6000 Blackwell on the institute's HPC;
inference runs on a CPU too.

## 3. Data

| Dataset | Used for | Size |
|---|---|---|
| GraphPCB (Graph-W, Graph-F) | training, validation and test | 209 images, 33,445 components |
| PCB DSLR | A2's target: inference only, no labels | 748 photos of 165 boards |

GraphPCB: <https://github.com/BlueSkyLT/GraphPCB>, downloaded from
<https://www.kaggle.com/datasets/irislan/graphpcb>. PCB DSLR: Pramerdorfer and Kampel, MVA 2015,
<https://zenodo.org/records/3886553>.

```bash
./scripts/fetch_data.sh      # GraphPCB, into data/raw/ (needs a Kaggle API token)
./scripts/fetch_dslr.sh      # the DSLR photos (6.2 GB), MD5-checked
```

Models and settings were chosen on validation boards (28 held out, grouped so that two photos of
one board never land on both sides, and 5-fold cross-validation in Assignment I); the test boards
were only reported. No DSLR label, board mask or teacher output was used to train or choose
anything in Assignment II.

## 4. Running

The A2 model and A1's Mask R-CNN are too large for the repository; they are attached to the
[`checkpoints` release](../../releases/tag/checkpoints):

```bash
gh release download checkpoints -R Chaitanya-Keyal/pcb-component-segmentation -D checkpoints
sha256sum checkpoints/*.ckpt    # best_instance and best_semantic: 76340b7b... (freeze.json)
```

Without `gh`, download the three files from the release page into `checkpoints/`.

```bash
./run_semantic.sh -gradcam   # A2 Question 1 on samples/, into results/semantic/
./run_instance.sh -gradcam   # A2 Question 2 on samples/, into results/instance/
./run_semantic.sh path/to/photos "" out/semantic -gradcam    # your own photos
./run_classification.sh      # A1 Exercise 1 on the test boards (needs the data, section 3)
./run_segmentation.sh        # A1 Exercise 2 on the test boards
```

Each launcher runs one `inference_*.py`, which needs only the installed packages.
`best_semantic.ckpt` and `best_instance.ckpt` are the same 74 MB file (one model answers both
questions); `best_segment.ckpt` (184 MB) is also the baseline A2 compares against. Without a
GPU, an A2 photo takes 30 to 80 minutes with Grad-CAM and about 8 GB of memory; with one, under
a minute. Training and every score: `docs/assignment1.md` section 9
and `docs/assignment2.md` section 11, one command per step.

## 5. Results

Assignment I, on GraphPCB's 57 test boards:

| Exercise | Final model | Parameters | Test score |
|---|---|---|---|
| 1, classification | EfficientNet-B0, class-weighted loss | 4.0M | S_cls 0.489 (accuracy 89.2%) |
| 2, segmentation | Mask R-CNN v2, repeat-factor sampling | 45.8M | S_seg 0.225 (AP50 0.253) |

S_cls = 0.2 P + 0.2 R + 0.6 F1 (macro); S_seg = 0.2 AP50 + 0.5 mAP + 0.3 mask F1.

Assignment II, the final Mask2Former against Assignment I's Mask R-CNN. On the source test
boards, sharp and degraded to look like DSLR photos (lowres):

| | Assignment I Mask R-CNN | Final Mask2Former |
|---|---|---|
| Parameters at inference | 46.0M | 18.5M |
| Sharp boards, C1 / C2 | 0.207 / 0.496 | 0.262 / 0.530 |
| Lowres boards, C1 / C2 | 0.068 / 0.254 | 0.230 / 0.529 |
| DSLR photos against our teacher copy, C1 / C2 | 0.089 / 0.165 | 0.168 / 0.265 |

C1 = 0.75 macro F1 + 0.25 mIoU (pixels, Question 1); C2 = 0.75 instance F1 + 0.25 AP50
(Question 2). The course graded the DSLR answers against an instructor's teacher model
(YOLO26-L + SAM) whose outputs were never released; the last row is against a copy we built the
same way, a diagnostic and not that benchmark. Every number, the ablation, the Grad-CAM maps and
the failures are in `docs/assignment2.md`.

## 6. Submission

```bash
./scripts/package.sh         # CSF425_2026_04_Assignment-II.zip
```

It zips the committed files (`git archive`) without `docs/notes/`, adds the three checkpoints
from the release, and checks that the A2 checkpoint is the frozen one.
