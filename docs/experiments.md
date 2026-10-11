# Experiment log

Every training job, in the order it ran, with what it changed and why. The numbers come from
`classification_stats.json` and `segmentation_stats.json`; `python -m scripts.summarize_trials
<task>` rebuilds the tables. Each run writes its plots and resolved settings to
`results/<task>/<run>/`; the repository keeps only what the assignment asks for, the final
models' runs and the cross-validation folds their t* and stop epoch come from. Choices are made on
validation only; test numbers are recorded, never used to choose.

## Exercise 1, classification

### At a glance: everything tried for Model 1

Numbers here were computed at the time with P, R and F1 averaged over all 25 classes, absent
classes counting as 0. Later the instructor confirmed that classes absent from the evaluated
split are left out. On one split the old average is the new one times (classes present / 25),
so every choice below stands (best epochs, t*, and the cross-validation ranking were checked);
only the values rise: the final model's CV S_cls 0.406 becomes 0.487, its test S_cls 0.435
becomes 0.494. `classification_stats.json` holds the new values (`scripts/rescore_cls.py`). The
numbered sections 1 to 19 below use the old averages too; the learning-rate check (20) ran after
the answer, with the new ones. Doubling the learning rate was adopted, so the final Model 1 is
that run: CV S_cls 0.495, test S_cls 0.489.

Validation scores (S_cls); "fixed split" is the 28-board validation split, 3 seeds unless noted;
"CV" is the 5-fold board cross-validation. The numbered sections below have the details.

| Idea | What it changes | Result | Verdict | Section |
|---|---|---|---|---|
| Architecture | small CNN from scratch, MobileNetV3-Small, RegNetY-400MF, EfficientNet-B0 | RegNet and EfficientNet tied on CV (0.388 vs 0.389); EfficientNet far steadier across seeds | **EfficientNet-B0** | 1, 3, 5 |
| 128 px crops + box size input | more detail for big parts; the box's sides beside the image | +0.017 for EfficientNet (0.435) | **kept** | 2, 3 |
| 224 px input | 128 px crops enlarged to ImageNet's size | +0.006 | **kept** | 7 |
| Test-time augmentation | average over 8 flips and turns | +0.002 fixed split; at 128 px +0.006 on CV (0.395), still below the 224 px configurations (0.400 to 0.406) | not used | 7, 14 |
| cRT | retrain only the last layer with balanced classes | no change | rejected | 6 |
| Per-class logit bias | shift decisions toward rare classes | -0.016 on nested CV | rejected | 8 |
| 50% context | more board around each crop | -0.014 | rejected | 8 |
| EfficientNet-B2 | 1.9x bigger | -0.005 | rejected | 8 |
| Class sampling | natural / square-root / equal | natural 0.445, square-root 0.441, equal 0.428 | natural, with the loss below | 9 |
| No label smoothing | plain cross-entropy | best on the fixed split (0.450) but second on CV (0.402) | not used | 10, 14 |
| **Class-weighted loss** | each class's loss scaled by n^-0.5, natural sampling | best on CV, **0.406** | **kept** | 10, 14 |
| Board sides counted once | down-weight boards photographed many times | -0.011 to -0.013 | rejected | 11, 13 |
| Choosing by CV | 5-fold CV for close calls instead of the 28-board split | the fixed split's leader dropped to second | **rule used** | 14 |
| ConvNeXt-Tiny | 6.9x bigger, newer backbone | CV 0.431 (+0.025), only +1.8% after the efficiency term | not adopted: within the plan's 3% margin for the smaller model | 15-17 |
| Board vote | letters that never share a board (IC/U, CR/D, S/SW, RA/RN) decided board-wide | -0.002 on nested CV | rejected | 18 |
| Relative box size | box size divided by the board's median box | CV +0.007 | not adopted: small, and needs every box of a board | 19 |
| Paper protocol check | random crop split, as the reference paper likely used | 98.2% accuracy vs 87.4% on unseen boards | diagnostic only | 12 |
| **Learning rate** (new averages) | 2.5e-4, 5e-4 (before), 1e-3, 2e-3 | 1e-3 best on the fixed split (0.495 vs 0.481) and on CV (**0.495** vs 0.487); 2e-3 0.489 | **1e-3 kept: final** | 20 |

Final model (17, 20): EfficientNet-B0 with class-weighted loss, 128 px crops at 224 px with the box
size input, learning rate 1e-3, 4,040,473 trainable parameters. 5-fold CV S_cls **0.495 +- 0.042**.
Test, scored once: S_cls 0.489, accuracy 89.2%.

Considered but not run, with the reason:

- **More data for rare classes** (allowed up to 1.5x the official data): the one lever for M, F, S
  and T, but it means collecting and labelling photos, and web photos look unlike GraphPCB boards.
- **Distillation from ConvNeXt-Tiny into EfficientNet-B0**: might recover part of ConvNeXt's +0.025
  at B0's size; a few hours of work for maybe +0.005 to +0.015.
- **Ensembles**: several models multiply the parameter count; the efficiency term takes back most
  of the gain.
- **A second-stage model on board context** (neighbours, board-wide class mix): the board vote
  showed the model's mistakes are board-wide, so pooling a board reinforces them.
- **Reading the printed designator with OCR**: it is the label itself, but often unreadable at
  photo resolution and needs an extra model. Checked later for Exercise 2 and not built (Exercise 2, 8).
- **A graph network over components**: a full rewrite for a gain the board-context results suggest
  is small.
- **ConvNeXt-Small**: about 1 point above Tiny on ImageNet, at 1.8x Tiny's parameters.

### Run by run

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

The runs of 7 were first tried on a Kaggle T4: one push failed on the dataset's mount path, the
next because the account's kernels had no internet to fetch ImageNet weights. They moved to the
HPC (7), and the Kaggle scripts were later removed.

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

### 9. Class imbalance: sampling (HPC job 372357, 37 min)

On the 224 px configuration, 3 seeds each:

| Sampling | Val S |
|---|---|
| natural class mix | 0.445 +- 0.003 |
| square-root balancing (default until now) | 0.441 +- 0.004 |
| every class equally likely | 0.428 +- 0.015 |

With the size input and 224 px, oversampling rare classes no longer helps; full balancing hurts.

### 10. Loss (HPC job 372391, 42 min)

| Loss | Val S |
|---|---|
| no label smoothing (square-root sampling) | 0.450 +- 0.010 |
| class-weighted cross-entropy, weight n^-0.5, natural sampling | 0.442 +- 0.004 |
| label smoothing 0.1 (default) | 0.441 +- 0.004 |

### 11. Per-board accuracy and repeated captures (no GPU)

Out-of-fold predictions from the cross-validation runs give every training board a prediction
from a model that never saw it: median board accuracy 84%, 13 of 152 boards under 60%. Board
accuracy follows the share of resistors and capacitors on the board (correlation 0.62): weak
boards are the ones full of look-alike or rare classes (e.g. 43 plugs on ML365_Top, 45 resistor
arrays on pcb_8f).

Graph-F's 115 training graphs show only 49 board sides: 9 sides were captured 7 to 9 times
(pcb_1f_cc_2 ... cc_10), so two thirds of Graph-F training crops come from 9 sides. `board_once`
weights each crop by 1 / (captures of its side). Captures of one side always share a split, so
this is a weighting question, not leakage.

### 12. Comparison with the reference paper's protocol (diagnostic, HPC job 372391)

PcbSegClassNet reports 95.2% accuracy on FPIC crops, most likely with crops split at random. The
same model here (224 px, size input), trained on Graph-F crops with a random 20% of crops held
out: **98.2% accuracy**, S 0.952. On board-held-out validation the same kind of model reaches
87.4% on Graph-F. The gap is the split: with a random split the held-out crops come from boards,
often from other captures of the same side, that are in training. Not used for any choice.

### 13. Last ablations (HPC job 372436, 54 min)

| Variant (224 px) | Val S (3 seeds) |
|---|---|
| natural sampling, no label smoothing | 0.443 +- 0.009 |
| natural sampling, board sides counted once | 0.432 +- 0.008 |
| natural sampling, no smoothing, board sides once | 0.432 +- 0.002 |

Counting board sides once did not help in any combination. The job's last step, a final run by the
earlier single-split rule, was dropped when the rule moved to cross-validation (below).

### 14. Choosing by cross-validation (HPC job 372464, 2 h 54 min)

Rule, fixed before these results: shortlist every configuration within 0.015 of the best 3-seed
fixed-split mean (0.015 being the ranking error the fixed split was seen to make), cross-validate each
on the 5 board folds, pick the highest 5-fold mean (`scripts/pick_final.py`).

| Configuration (EfficientNet-B0) | Fixed-split mean | 5-fold CV mean |
|---|---|---|
| 224 px, class-weighted loss | 0.442 | **0.406 +- 0.016** |
| 224 px, no label smoothing | 0.450 | 0.402 +- 0.016 |
| 224 px, square-root sampling | 0.441 | 0.400 +- 0.016 |
| 224 px, natural sampling | 0.445 | 0.399 +- 0.013 |
| 128 px + TTA | 0.437 | 0.395 +- 0.023 |
| 224 px, natural sampling, no smoothing | 0.443 | 0.394 +- 0.013 |
| 128 px | 0.435 | 0.389 +- 0.023 |

The fixed split's leader (no smoothing) is second on cross-validation: judged on all 152 boards,
class-weighted loss is best. Cross-validation scores are lower than fixed-split ones because the 28
fixed boards are easier than average and because configurations were chosen on them.

### 15. A bigger backbone: ConvNeXt-Tiny (HPC jobs 372483, 372493, about 50 min)

ConvNeXt-Tiny (27.8M trainable parameters, 82.5% on ImageNet), 224 px, 128 px crops, size input,
no label smoothing, lr 2e-4. Fixed split: 0.448 +- 0.009 (3 seeds), inside the band, so
cross-validated by the same rule:

| Fold | ConvNeXt-Tiny | EfficientNet-B0, class-weighted |
|---|---|---|
| 0 | 0.436 | 0.404 |
| 1 | 0.463 | 0.434 |
| 2 | 0.417 | 0.389 |
| 3 | 0.436 | 0.410 |
| 4 | 0.404 | 0.394 |
| mean | **0.431 +- 0.020** | 0.406 +- 0.016 |

Ahead on every fold. With the efficiency term, E(EfficientNet) - E(ConvNeXt) = 0.05 x log10(27.8/4.04)
= 0.042 whatever the class median, so ConvNeXt needs a CV mean above about 0.423 to be worth its size;
at 0.431 it gains about 1.8% on S x E. Accuracy is about the same (CV 82.5% vs 83.2%): the gain is
in the macro metrics, mainly precision on rare classes (0.489 vs 0.437). ConvNeXt-Small (50M) was not
tried: ImageNet puts it only about a point above Tiny, too little to pay for 1.8x the parameters.

### 16. The two final models (HPC jobs 372464 and 372631)

Each trained on every official training board (152 boards, 27,621 crops), stopping at the median of
its 5 folds' best epochs and using the mean of their thresholds.

| | EfficientNet-B0, class-weighted loss | ConvNeXt-Tiny, no smoothing |
|---|---|---|
| trainable parameters | 4,040,473 | 27,840,253 |
| 5-fold CV S (selection) | 0.406 | 0.431 |
| CV accuracy | 83.2% | 82.5% |
| CV S x E (median 11M) | 0.415 | 0.423 |
| stop epoch, t* | 18, 0.21 | 5, 0.52 |
| test S / P / R / F1 | 0.435 / 0.472 / 0.413 / 0.429 | 0.421 / 0.469 / 0.394 / 0.414 |
| test accuracy | 89.2% | 88.9% |

The two are close. By the grading criterion on cross-validation ConvNeXt-Tiny is slightly ahead
(about +0.13 performance marks); EfficientNet-B0 is 7x smaller. Both checkpoints are kept; the choice is in 17.

### 17. Decision: EfficientNet-B0 is the final Model 1

ConvNeXt-Tiny is ahead on the grading criterion (cross-validated S x E) by 1.8%, within the tie margin
set in docs/PLAN.md before any training ("prefer the smaller one only when performance is within
about 3 percent"), and smaller than either model's fold-to-fold spread (0.016 to 0.020). So the
smaller model is kept: **EfficientNet-B0 with class-weighted loss**, 4,040,473 trainable parameters.
The test scores in 16 were not used: the margin and cross-validation decide. ConvNeXt-Tiny stays in
the log as the scale check. The final model is reproduced by:

    python -m src.classification.train --model efficientnet_b0 --name efficientnet_crop128_size_224_weighted_loss_final --set crop_size=128 --set use_size=true --set input_size=224 --set class_balance=0 --set class_weight=0.5 --set final=true --set stop_epoch=18 --set threshold=0.21

(`scripts/pick_final.py` applied the rule among the EfficientNet configurations, then again after
ConvNeXt was added.) Experiment 19 tried adding the box size
relative to the board; it was not adopted. Experiment 20 doubled the learning rate of this
configuration; that was adopted, and its run is now the final Model 1.

### 18. Board vote for letters that never share a board (rejected)

A board uses one designator letter per kind of part: among the 152 training boards, IC and U
share 3 of 43, CR and D 2 of 24, S and SW 1 of 17, RA and RN none of 10. `scripts/tune_board_vote.py`
pools each pair's probabilities over the board and pulls every box toward the board's letter, with
one strength (0 = off). Strength and t* were tuned on four folds' out-of-fold predictions of the
final configuration and scored on the fifth; the adoption rule (mean gain at least +0.003, at most
one fold worse) was fixed before running.

| fold | 0 | 1 | 2 | 3 | 4 | mean |
|---|---|---|---|---|---|---|
| strength chosen | 0 | 0 | 3.0 | 0 | 0 | |
| gain in S | 0 | 0 | -0.008 | 0 | 0 | -0.002 |

Rejected. The vote only helps when a board's mistakes are scattered, so its majority is right.
Here they are not: on the out-of-fold predictions the board majority favours the true letter on
21 of 43 IC boards, 1 of 24 CR boards and 1 of 10 RA boards. When the model misreads the rare
letter of a pair it misreads the whole board, and the vote would push every box the wrong way.

### 19. Box size relative to the board (HPC jobs 372790 and 372875, not adopted)

Photos differ about 50x in pixels per millimetre (median box per training board 19 to 913 px), so
the size input also gets the box's log sides minus the board's median log sides
(`relative_size: true`, 68 more parameters). Everything else is the final configuration of 17.
Judged by the same rule as every candidate.

| | fixed split, 3 seeds | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | 5-fold mean |
|---|---|---|---|---|---|---|---|
| weighted loss (17) | 0.442 +- 0.004 | 0.404 | 0.435 | 0.389 | 0.410 | 0.394 | 0.406 +- 0.016 |
| + relative size | 0.447 +- 0.002 | 0.425 | 0.441 | 0.390 | 0.413 | 0.395 | **0.413 +- 0.019** |

Ahead on every fold, mostly in precision (CV P 0.455 against 0.437; R 0.417 against 0.412), and the
selection rule picks it among the EfficientNet configurations (`scripts/pick_final.py`).
But the gain is small (+0.007, two thirds of it from fold 0; +0.001 to +0.006 on the other folds),
and the feature makes the model depend on seeing every box of a board: at inference the board's
median box comes from its annotations, so on a board with only a few annotated boxes (a sample or
partial annotation file) the median is poorly estimated and the input shifts. The plain box size
has no such dependency. For a gain this size, the simpler and more robust model is kept: the final
configuration remains the one in 17. `relative_size` stays in the code, off by default.

The rule had already queued its final run, reported here for completeness; the decision above
rests on the inference dependency. It trained on all 152 training boards, stopped at epoch 7 (median of the folds' best epochs 21, 7, 4, 4, 7), t* = 0.26 (their mean). The first
submission (372873) stopped at a bug when the validation split was empty, fixed in
`data.to_tensors`.

| run | trainable parameters | test S | P | R | F1 | accuracy |
|---|---|---|---|---|---|---|
| EfficientNet-B0, weighted loss, relative size, all boards | 4,040,541 | 0.429 | 0.458 | 0.415 | 0.423 | 87.9% |

Reproduced by:

    python -m src.classification.train --model efficientnet_b0 --name efficientnet_crop128_size_224_weighted_loss_relsize_final --set crop_size=128 --set use_size=true --set relative_size=true --set input_size=224 --set class_balance=0 --set class_weight=0.5 --set final=true --set stop_epoch=7 --set threshold=0.26

### 20. Learning rate (HPC jobs 380555, 380975 and 380983, 1 h 38 min)

The learning rate (5e-4, a common value for fine-tuning) had never been varied, and in Model 2's
round 2 doubling its learning rate helped on the fixed split, so the final configuration of 17 was rerun at other
learning rates, by steps fixed before each ran (`scripts/slurm/cls_lr_*.sh`). Scores use the
present-class averages.

1. Half (2.5e-4) and double (1e-3), 3 seeds each on the fixed split.
2. Double, ahead there, on the 5 folds. It replaces the configuration of 17 only if its 5-fold mean
   is higher by 0.005 (Model 2's margin for a real gain); then it is trained on all 152 boards.
3. 4x (2e-3), 3 seeds; on to the folds only if its 3-seed mean is at least double's.

| learning rate | fixed split, 3 seeds | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | 5-fold mean |
|---|---|---|---|---|---|---|---|
| 2.5e-4 | 0.474 +- 0.006 | | | | | | |
| 5e-4 (17) | 0.481 +- 0.004 | 0.481 | 0.572 | 0.423 | 0.466 | 0.492 | 0.487 +- 0.049 |
| **1e-3** | **0.495 +- 0.006** | 0.491 | 0.572 | 0.464 | 0.454 | 0.492 | **0.495 +- 0.042** |
| 2e-3 | 0.489 +- 0.008 | | | | | | not run |

Double is adopted (+0.008). Like relative size in 19 the gain is small and uneven (+0.041 on fold
2, -0.011 on fold 3, about 0 on folds 1 and 4); unlike it, it costs nothing at inference: same
model, same inputs. 4x peaks early (best epochs 9 to 13, against 14 to 24 for double) and lower:
steps that big start to undo the pretrained weights. Fold-to-fold spread is larger than in 14
because each fold's average now runs over the classes that fold contains (19 to 23).

Final run: all 152 training boards, stopped at epoch 24 (median of the folds' best epochs 8, 20,
24, 26, 25), t* = 0.24 (their mean). Test is scored once, as before:

| run | trainable parameters | 5-fold CV S | CV accuracy | test S | P | R | F1 | accuracy |
|---|---|---|---|---|---|---|---|---|
| **lr 1e-3, all boards (final)** | 4,040,473 | 0.495 | 83.4% | 0.489 | 0.523 | 0.471 | 0.483 | 89.2% |
| lr 5e-4, all boards (17) | 4,040,473 | 0.487 | 83.2% | 0.494 | 0.537 | 0.470 | 0.488 | 89.2% |

The final Model 1 is reproduced by:

    python -m src.classification.train --model efficientnet_b0 --name efficientnet_crop128_size_224_weighted_loss_lrdouble_final --set crop_size=128 --set use_size=true --set input_size=224 --set class_balance=0 --set class_weight=0.5 --set lr=0.001 --set final=true --set stop_epoch=24 --set threshold=0.24

## Exercise 2, segmentation

### At a glance: everything tried for Model 2

Validation S_seg with macro mask F1 over the classes present. "Fixed split" is the 28-board
validation split, one run (seed 1337); "CV" is the 5-fold board cross-validation (Model 1's
folds). Gains are against the configuration in front at the time. The numbered sections below
have the details.

| Idea | What it changes | Result | Verdict | Section |
|---|---|---|---|---|
| Baseline | Mask R-CNN v2 (COCO weights), mask loss skipped for Graph-W's box-only parts, 12 epochs | 0.283 | | 1 |
| Score cutoff 0.001 | keep detections down to 0.001 instead of 0.05 | -0.013 (stitching joins the extra pieces into real parts) | 0.05 kept | 2 |
| Graph-W left out | train on Graph-F only | 0.209 (-0.074) | rejected | 3 |
| **Graph-W boxes as masks** | box-only parts' rectangles used as their masks | 0.295 (+0.013) | **kept** | 3 |
| **Rare-class sampling** | repeat-factor sampling, t = 0.1 | 0.293 (+0.011) | **kept** | 3 |
| Class-weighted loss | box-head loss scaled by n^-0.5 (Model 1's winner) | 0.290 (+0.007) | not used: below sampling, same group | 3 |
| **Scale jitter +-25%** | training tiles resized 0.75 to 1.25x | +0.004 alone; +0.006 on CV inside the combination | **kept** (by CV) | 3 |
| 24 epochs | double the schedule | 0.297 (+0.014) | kept, then 36 | 3 |
| Learning rate x0.5 / x2 | 0.0025 / 0.01 | 0.306 (-0.016) / 0.334 (+0.012) | x2 to round 3 | 4 |
| Sampling t = 0.2 | rare-class boost up to about 8.5x instead of 6x | 0.327 (+0.006) | to round 3 | 4 |
| Jitter +-50% | 0.5 to 1.5x | 0.321 (0.000) | rejected | 4 |
| **36 epochs** | triple the baseline schedule | 0.341 (+0.020); CV **0.308** against 0.290 | **kept: final** | 4 |
| Round-2 gains together | 36 epochs + t = 0.2 at lr 0.01, or at 0.02 | 0.336 / 0.334, below 0.341 | rejected | 5 |
| Brightness and contrast jitter | +-20% per tile, as Model 1 uses | 0.325, below 0.341 | rejected | 6 |
| OCR of printed designators | read R12, C4 beside each part to name it | right letters for 14% of IC, 0% of F, 12% of T parts | not built | 8 |

Final model (7): Graph-W boxes as masks + rare-class sampling + scale jitter +-25% + 36 epochs,
45.8M trainable parameters. 5-fold CV S_seg **0.308 +- 0.051** (baseline configuration, fixed
split: 0.283). Test, scored once: S_seg 0.225 (baseline 0.182).

Considered but not run, with the reason:

- **Upscaling tiles 2x**: the small classes (R and C) are already the best; the weak ones are 48
  to 150 px, and 2x resolution costs 4x compute.
- **Higher-resolution masks** (a bigger mask head, PointRend): mAP/AP50 is 0.69, above Mask
  R-CNN's about 0.62 on COCO, so outlines are not the weak point; PointRend gains about 1 AP on
  COCO for a lot of code.
- **Copy-paste augmentation** (pasting parts onto other tiles): sizeable gains on LVIS, but from
  runs hundreds of epochs long, and a lot of code; Graph-W parts have no masks to paste.
- **Seesaw or equalization losses**: more elaborate cousins of the class-weighted loss, with
  smaller measured gains than sampling.
- **Anchor shapes** for long parts (connectors): the default boxes already cover 48 to 500 px.
- **Test-time flips**: likely about +0.005, and the standalone script would have to merge the
  flipped predictions.
- **YOLO26-seg**, a second model family: smaller (23.6M or 10.4M parameters, so 1 to 3% more from
  the efficiency term), but its expected change in S is small and uncertain (the lost score is
  naming look-alikes, which a different detector does not target), for about a day of work, 8 to
  33 GPU hours and a new inference dependency.

### Run by run

Defaults unless a run says otherwise: Mask R-CNN v2 with COCO weights, mask loss skipped for
Graph-W's box-only parts, 1024 px tiles with 256 px overlap, SGD at lr 0.005, 12 epochs, 4 tiles
per step, score cutoff 0.05, validation every 2 epochs, seed 1337.

### 1. Mask R-CNN v2 baseline (HPC job 372193)

Default settings: gated mask loss for Graph-W, 12 epochs, tiles at 1024 px, 45.8M trainable
parameters. 29 minutes (2 min per epoch, 30 s per whole-board validation).

| | S_seg | AP50 | mAP | mask F1 |
|---|---|---|---|---|
| Validation (best epoch 10) | 0.276 | 0.325 | 0.224 | 0.328 |
| Test | 0.171 | 0.211 | 0.128 | 0.217 |
| Test, Graph-W / Graph-F | 0.196 / 0.141 | 0.287 / 0.173 | 0.136 / 0.127 | |

Validation S rose every validated epoch (0.221, 0.256, 0.259, 0.271, 0.276, then 0.272 at 12), so
longer training may help. On validation, strong classes: R, C, RN, LED, BTN, U. Near zero: test
points (tiny), IC, D, FB and the rare classes.

This run was scored under the first scoring (macro over all 25 classes); its numbers are the ones
in the table above. The scoring then changed (docs/notes/evaluation.md): macro averages moved to
the classes present, S_seg briefly used micro mask F1, and then, on the instructor's answer, macro
mask F1, which it uses from then on. The baseline was re-run (row `maskrcnn_v2`, best epoch 12),
and every run trained under micro was re-scored with t* picked again on validation under macro.
The re-run baseline scores validation S_seg 0.283 and test 0.182; it is the baseline the trials
compare against.

### 2. The trials and their selection rule

Six changes, each screened once (seed 1337) on the fixed split: Graph-W left out (`graphf`),
Graph-W rectangles as masks (`naive`), repeat-factor sampling t = 0.1 (`rfs`), class-weighted
class loss n^-0.5 (`cw`), scale jitter 0.75-1.25 (`jitter`), 24 epochs (`24ep`). Those beating
the baseline by 0.005 are combined (one per group); the best two get 5-fold CV; the highest CV
mean among every configuration with all 5 folds wins, fewer changes preferred within 0.005; the winner is retrained on all 152 boards at
its folds' median best epoch and mean t*. Round 2, added before round 1 had results: learning
rate halved and doubled and a stronger version of the winner's changes, each screened once; the
best gets 5-fold CV if it beats the winner by 0.005 and replaces it only if its CV mean does
too. Round 3, the last, added after round 2's screens: the round-2 settings that beat the
winner by 0.005, together, at the best round-2 learning rate and at double it; adopted under the
same two-step rule. After round 3, one more candidate, brightness and contrast jitter on top of
the configuration in front (`scripts/slurm/seg_colour.sh`), under the same rule. Rule:
`scripts/pick_final_seg.py`; reasons:
docs/notes/segmentation_trials.md. One job: `sbatch scripts/slurm/seg_trials.sh`.

Checked first, on the baseline checkpoint and the validation boards only:

- Score cutoff 0.05 vs 0.001: val S 0.2756 vs 0.2625; the extra low-scoring pieces spoil
  stitching. 0.05 kept.
- Finding vs naming (`scripts/diagnose_seg.py`): with classes merged, AP50 0.832 and mAP 0.560;
  with every found part given its true class, S 0.611. Most of the loss is naming look-alike
  pairs (IC as U, FB as C, F as R, D/CR, T as U, L as R); TP, P, JP, J and RA are mostly not
  found. Model 1 names these classes no better, so re-labelling with it was not pursued.

### 3. Round 1: six changes, then cross-validation (`seg_trials.sh`)

Fixed split, one run each:

| run | S_seg | gain | AP50 | mAP | mask F1 |
|---|---|---|---|---|---|
| baseline | 0.283 | | 0.328 | 0.225 | 0.349 |
| Graph-W left out | 0.209 | -0.074 | 0.234 | 0.155 | 0.281 |
| Graph-W boxes as masks | 0.295 | +0.013 | 0.328 | 0.247 | 0.354 |
| rare-class sampling | 0.293 | +0.011 | 0.339 | 0.229 | 0.370 |
| class-weighted loss | 0.290 | +0.007 | 0.335 | 0.229 | 0.362 |
| scale jitter +-25% | 0.287 | +0.004 | 0.331 | 0.229 | 0.353 |
| 24 epochs | 0.297 | +0.014 | 0.335 | 0.236 | 0.372 |

Leaving Graph-W out costs the most: its box-only parts still teach finding and naming. Using its
rectangles as masks beats skipping their mask loss, mostly through mAP (0.247 against 0.225):
Graph-W's validation and test parts are rectangles too, so learning rectangles for that style
matches how they are scored. Sampling and the weighted loss both help the rare classes (mask F1
up); sampling more. The combination of those clearing 0.005 is Graph-W boxes as masks + sampling
+ 24 epochs: 0.312.

While S_seg used micro mask F1, jitter cleared the bar, so the combination then
included it, and its 5 folds and 3 of Graph-W-boxes-as-masks' were trained. Under macro the top
two are the combination without jitter and 24 epochs. Every configuration with all 5 folds
competes, so no trained run goes unused:

| configuration | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | 5-fold mean |
|---|---|---|---|---|---|---|
| 24 epochs | 0.234 | 0.311 | 0.239 | 0.258 | 0.246 | 0.257 +- 0.031 |
| boxes as masks + sampling + 24 epochs | 0.309 | 0.360 | 0.232 | 0.261 | 0.259 | 0.284 +- 0.051 |
| **boxes as masks + sampling + jitter + 24 epochs** | 0.326 | 0.340 | 0.246 | 0.263 | 0.275 | **0.290 +- 0.041** |

With jitter is 0.006 ahead, outside the 0.005 band, so it wins with its extra change (ahead on 4
folds of 5). Graph-W boxes as masks alone has 3 folds (0.312, 0.316, 0.237) and does not compete.

### 4. Round 2: settings around the winner (`seg_trials.sh`)

Fixed split, against the winner's 0.321:

| setting | S_seg | gain |
|---|---|---|
| learning rate 0.0025 (half) | 0.306 | -0.016 |
| learning rate 0.01 (double) | 0.334 | +0.012 |
| sampling t = 0.2 | 0.327 | +0.006 |
| jitter +-50% | 0.321 | 0.000 |
| **36 epochs** | **0.341** | **+0.020** |

36 epochs is the best, 0.005 ahead, so it gets the 5 folds:

| configuration | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | 5-fold mean |
|---|---|---|---|---|---|---|
| winner (24 epochs) | 0.326 | 0.340 | 0.246 | 0.263 | 0.275 | 0.290 +- 0.041 |
| **36 epochs** | 0.359 | 0.366 | 0.256 | 0.284 | 0.274 | **0.308 +- 0.051** |

+0.018, ahead on 4 folds and level on the fifth: adopted. Jitter +-50% took 3x as long per run
(each batch is padded to its largest tile) for no gain.

### 5. Round 3, the last: round 2's gains together (HPC job 379660)

The round-2 settings that beat the winner by 0.005 were learning rate 0.01, sampling t = 0.2 and
36 epochs. Together at 0.01: 0.336; since doubling the learning rate had helped, also at 0.02:
0.334. Both are below 36 epochs alone (0.341), let alone its 0.346 bar, so neither gets folds.
The gains overlap rather than add: measured at 24 epochs, the higher learning rate and stronger
sampling bring nothing once training runs 36.

### 6. Brightness and contrast jitter (`seg_colour.sh`, HPC job 380986, 1 h 26 min)

The configuration in front plus +-20% brightness and contrast per training tile, as Model 1 uses,
since Graph-F's color-processed photos are the weak half. Fixed split 0.325 against 0.341, so no
folds; not adopted.

### 7. The final model (HPC job 379660)

Graph-W boxes as masks + rare-class sampling (t = 0.1) + scale jitter +-25% + 36-epoch schedule,
lr 0.005, trained on all 152 training boards (4,733 tiles), stopped at epoch 28 (median of the
folds' best epochs 22, 28, 28, 32, 24), t* = 0.69 (mean of 0.88, 0.80, 0.56, 0.57, 0.63).
46,009,579 parameters, 45,784,235 trainable. Training took 1 h 0 min.

Validation, the configuration's 5 folds:

| | S_seg | AP50 | mAP | mask F1 |
|---|---|---|---|---|
| 5-fold mean | 0.308 +- 0.051 | 0.342 +- 0.064 | 0.257 +- 0.051 | 0.370 +- 0.046 |

Test, scored once:

| | S_seg | AP50 | mAP | mask F1 (P / R) |
|---|---|---|---|---|
| **final model** | **0.225** | 0.253 | 0.180 | 0.280 (0.278 / 0.338) |
| final, Graph-W / Graph-F boards | 0.325 / 0.197 | 0.367 / 0.239 | 0.254 / 0.172 | 0.417 / 0.211 |
| baseline (1, re-run) | 0.182 | 0.212 | 0.127 | 0.252 (0.285 / 0.256) |

Test mask F1 at stricter IoU cutoffs: 0.280 at 0.50, 0.275 at 0.60, 0.262 at 0.70, 0.021 at 0.95
(baseline 0.252, 0.229, 0.204, 0.006). Pooled over every instance (micro), test mask F1 is 0.582.

Validation S of the 36-epoch runs rises until epoch 20 to 28 and is flat after (fixed split:
0.341 at 20, between 0.321 and 0.337 from 22 to 36), so the schedule is long enough. Reproduced by:

    python -m src.segmentation.train --name maskrcnn_v2_naive_rfs_jitter_24ep_36ep_final --set box_only_supervision=both_naive --set repeat_threshold=0.1 --set scale_jitter=0.25 --set epochs=36 --set final=true --set stop_epoch=28 --set threshold=0.69

The trials were 41 training runs, 40.9 hours of training and evaluation on half a GPU each.

### 8. Reading the printed designators (OCR), checked and not built (HPC job 381270, 13 min)

The instructor allowed an optional, lightweight OCR step. `scripts/check_ocr.py` ran docTR
(db_mobilenet_v3_large to find text, crnn_mobilenet_v3_small to read it; 6,261,713 parameters)
over every validation board in 4 rotations, kept words shaped like designators (letters, then
digits), and matched each true part to the nearest one within 1.5x its larger side. No training;
test not read.

| class (what the model mostly calls it) | designator found near it | its letters give the right class |
|---|---|---|
| IC (U) | 93% | 14% |
| F (R) | 80% | 0% |
| T (U) | 89% | 12% |
| FB (C) | 43% | 60% |
| D / CR (each other) | 73% / 89% | 57% / 38% |
| L (R) | 46% | 51% |
| all 5,815 parts | 39% | 53% |

Not built. For the pairs the model confuses most (IC/U, F/R, T/U), the printed letters rarely
give the dataset's class: they follow each board maker's convention. Only FB, D and CR could
gain, and trusting OCR for just those three, picked on these same 28 boards, would be tuning on
them. A rough upper estimate of the gain, +0.005 to +0.01, is at the edge of the 0.005 noise
band, for 6.3M more parameters and a second model at inference.
