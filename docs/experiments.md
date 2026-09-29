# Experiment log

Every training job, in the order it ran, with what it changed and why. The numbers come from
`classification_stats.json` and `segmentation_stats.json`; `python -m scripts.summarize_trials
<task>` rebuilds the tables. Each run's resolved settings are in
`results/<task>/<run>/settings.json`. Choices are made on validation only; test numbers are
recorded, never used to choose.

## Exercise 1, classification

Defaults unless a run says otherwise: 64 px crops, no size input, AdamW, label smoothing 0.1,
square-root class-balanced sampling, 30 epochs (60 for small_cnn), seed 1337.

### 1. Candidate comparison (HPC job 371867, about 15 min)

Which architecture? One run each of small_cnn (ours, from scratch), MobileNetV3-Small,
RegNetY-400MF and EfficientNet-B0 (ImageNet weights, fine-tuned).

Result: RegNetY-400MF best on validation (S 0.428), EfficientNet-B0 0.418, MobileNet 0.394,
small_cnn 0.385. Accuracy 85-87%. The per-class breakdown showed the rare classes being taken
for common look-alikes (RA as RN, IC as U, P as TP, FB as C, L as R), and correcting the
probabilities for class frequency did not help, so the model was missing information rather than
being biased. Two candidates for that information: the component's size, which resizing every crop
to one square hides, and resolution for big parts.

### 2. Crop resolution and box size (HPC job 372092, 11 min)

Does 128 px crops (`crop_size=128`) or the box size as an extra input (`use_size=true`) help?

| Run | Val S | Change from its baseline |
|---|---|---|
| regnet_crop128 | 0.412 | -0.016 |
| regnet_size | 0.423 | -0.005 |
| regnet_crop128_size | 0.413 | -0.015 |
| efficientnet_crop128_size | 0.435 | +0.017 |
| mobilenet_crop128_size | 0.401 | +0.007 |
| small_cnn_size | 0.393 | +0.008 |

Mixed, and the differences were about the size one or two rare crops can swing, so seeds were
needed before trusting any of them.

### 3. Seeds (HPC job 372200, 9 min)

Are the leading configurations really different? Seeds 1338 and 1339 for the three that matter.

| Configuration | Seeds | Val S |
|---|---|---|
| efficientnet_crop128_size | 3 | 0.435 +- 0.001 |
| regnet_y_400mf | 3 | 0.423 +- 0.007 |
| small_cnn_size | 3 | 0.381 +- 0.009 |

EfficientNet with 128 px crops and the size input is best and very stable. The efficiency term
does not change the order: small_cnn_size has 13.6x fewer parameters, worth about 5.5% on E, so it
would need about 0.412 to tie.

Validation is only 28 boards (11 Graph-W, 17 Graph-F), with 1 to 30 crops in many rare classes, so a single
validation split is a noisy judge between close configurations.

### 4. Kaggle attempt (Kaggle kernel, failed twice, no results)

Test-time augmentation (3 seeds), 224 px input and a no-TTA control, on a Kaggle T4. The first
push failed because the dataset is mounted at `/kaggle/input/datasets/irislan/graphpcb`, not
where assumed (fixed: the kernel now searches for it, and `build_annotations` stops when it finds
no boards). The second built the data but every run failed downloading ImageNet weights: the
account's kernels have no internet until its phone number is verified. The same runs were moved
to the HPC (7).

### 5. Cross-validation (HPC job 372244, about 30 min)

Is EfficientNet (128 px + size) really ahead of RegNet? 5 board folds each (data/cv_folds.json).

| Configuration | Folds 0-4 | Mean |
|---|---|---|
| efficientnet_crop128_size | 0.393, 0.427, 0.354, 0.388, 0.382 | 0.389 +- 0.023 |
| regnet_y_400mf | 0.381, 0.387, 0.371, 0.420, 0.381 | 0.388 +- 0.017 |

Tied. EfficientNet's lead on the fixed split was partly down to which boards are in it, and the
spread across folds (0.35 to 0.43) shows how much the score depends on the boards held out. With
the same parameter count, the efficiency term does not separate them either. EfficientNet is kept
for its much smaller spread across seeds on the fixed split (0.001 vs 0.007).

### 6. Decoupled head retraining, cRT (HPC jobs 372244, failed, and 372249)

From each EfficientNet seed's best checkpoint, retrain only the last layer for 10 epochs with every
class sampled equally (lr 1e-3). The first attempt failed before training: `--set lr=1e-3` was read
as text, since YAML only reads `1.0e-3` as a number (fixed). Result: 0.436 +- 0.003, no real change.

### 7. Test-time augmentation and 224 px input (HPC job 372254, 45 min)

| Change | Val S (3 seeds) |
|---|---|
| TTA, 8 flips and turns averaged | 0.437 +- 0.001 (+0.002) |
| 224 px input (128 px crops enlarged) | 0.441 +- 0.004 (+0.006) |

### 8. Per-class bias, 50% context and EfficientNet-B2 (HPC job 372301, 24 min)

- **Per-class bias** (scripts/tune_class_bias.py), tuned on the cross-validation runs' out-of-fold
  predictions. Nested estimate (tune on four folds, measure on the fifth): -0.0117, -0.0393,
  -0.0054, -0.0183, -0.0032, mean **-0.016 +- 0.013**: the biases fit the boards they are tuned on
  and hurt on others. Rejected. Its runs on the fixed split show 0.457 +- 0.009, but that number is
  not fair: the biases were tuned on predictions for all 152 training boards, which include the 28
  validation boards.
- **50% context** around each crop: 0.421 +- 0.003 (-0.014). Rejected.
- **EfficientNet-B2** (7.74M parameters): 0.430 +- 0.001 (-0.005) at 1.9x the size. Rejected.

## Exercise 2, segmentation

### 1. Mask R-CNN v2 baseline (HPC job 372193)

Default settings: gated mask loss for Graph-W, 12 epochs, tiles at 1024 px, 45.8M trainable
parameters. 29 minutes (2 min per epoch, 30 s per whole-board validation).

| | S_seg | AP50 | mAP | mask F1 |
|---|---|---|---|---|
| Validation (best epoch 10) | 0.276 | 0.325 | 0.224 | 0.328 |
| Test | 0.171 | 0.211 | 0.128 | 0.217 |
| Test, Graph-W / Graph-F | 0.196 / 0.141 | 0.287 / 0.173 | 0.136 / 0.127 | |

Validation S rose every validated epoch (0.221, 0.256, 0.259, 0.271, 0.276, then 0.272 at 12), so
longer training may help. Strong classes: R, C, RN, LED, BTN, U. Near zero: test points (tiny),
IC, D, FB and the rare classes. The drop from validation to test is large even for R and C (AP50
0.90 to 0.73), to be investigated.
