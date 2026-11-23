# Assignment II: what was run, what it showed, and how the final model was chosen

## In short

1. **One model answers both questions**: the Mask2Former of [mask2former.md](mask2former.md),
   18.5M parameters. Validated on 28 held-out boards it scores 13.94 of 28 (the benchmark
   marks' weighting, 12 C1 + 16 C2): C1 0.32 and C2 0.62 to 0.64.
2. **Our loss change makes no measurable difference.** The same model with Mask2Former's stock
   point-sampled loss scores 13.95. Resampling the validation boards puts the gap between
   -0.33 and +0.23, so the two are the same within noise. The rule keeps the planned model.
3. **The first frozen model** was the planned one trained again on every training board, with
   its inference settings: photos enlarged 4x, no NMS, the model's own semantic map, thresholds
   0.8 (instances) and 0.5 (semantic map). The 45-epoch run later replaced it (point 9), frozen
   by the same rules.
4. **Against Assignment I's Mask R-CNN** (46.0M parameters) on the source test boards: about
   equal on sharp boards, far ahead on boards made to look like DSLR photos (C1 0.22 against
   0.10, C2 0.49 against 0.35), with 2.5x fewer parameters and half the time per tile.
5. **Our own copy of the grading teacher** (YOLO26-L + SAM) is about as good as our model on
   sharp boards and much weaker on DSLR-like ones. Our model agrees with it less than either
   agrees with the annotations: C2 0.58 sharp, 0.48 DSLR-like.
6. **What limits the score** is naming a component, not outlining it, and annotations that
   leave real components out. Rare classes score near zero for our model and the teacher copy
   alike, so no run was spent on them.
7. **Training toward the teacher did not help.** Two copies of the teacher agree with each
   other far more than our model agrees with either, so two runs changed what the model learns
   from (SAM's mask for every component; a teacher copy's own instances), judged against a
   third copy that made none of the labels. The first was no different (+0.04 of 28), the
   second clearly worse (-0.90). Neither was adopted.
8. **Two more ablations lost too**: finer masks (stride 2, 13.54 against 14.02) and training on
   the masks as annotated instead of SAM's (13.79).
9. **A longer schedule won**: the planned model trained for 45 epochs instead of 30 scores
   14.23 against 14.02 at the deployed 4x, past the band. The whole gain is on sharp boards
   (14.58 against 14.15); on the lowres ones, the DSLR stand-in, it is level (13.89 against
   13.90). It is the new final model. Its validation loss bottomed near epoch 25 while the
   score kept rising to the end, as a poly schedule that decays to zero at the last epoch makes
   every run's score do.
10. **Keeping the answer on the board** (rules and evidence in [assignment2.md](assignment2.md)):
   a step after stitching that keeps only what lies on the board found in the photo, adopted
   after a failed first gate and an amended one. On boards pasted onto a DSLR-like cloth, the
   model's semantic map paints half the cloth without it.

Every number below is on source data. Test rows are reported, never used for a choice.

## How runs are compared

- Each run trains once on the fixed split (124 boards) with 28 boards held out, and is scored
  on those 28 twice: sharp, and lowres (shrunk 3x and predicted enlarged, the stand-in for a
  DSLR photo). The selection score is the mean of 12 C1 + 16 C2 over the two.
- A run replaces the planned model only if it wins by 0.14 (half a percent of 28).
- `scripts/a2_compare.py` adds a paired bootstrap: the 28 boards are drawn again with
  replacement 2,000 times, the same boards for both runs, and the difference is scored each
  time. Its 95% interval says how much of a gap is the choice of boards.

## The runs

| Run | What | Score at epochs 15, 20, 25, 30 | Hours |
|---|---|---|---|
| `m2f_sam` | the planned model | 12.82, 13.72, 13.82, 13.94 | 2.8 |
| `m2f_sam_points` | stock loss and matching (12,544 sampled points) | 13.34, 13.66, 13.88, 13.95 | 3.5 |
| `m2f_sam_final` | the planned model on all 152 boards, 30 epochs | not validated | 2.4 |
| `m2f_sam_samall` | SAM's mask of every component, no check against the human mask | 12.94, 13.24, 13.57, 13.71 | 3.1 |
| `m2f_sam_teacher` | the teacher copies' own instances as labels | 12.20, 12.54, 12.55, 12.67 | 3.2 |
| `m2f_sam_stride2` | masks at half the tile's resolution (19.1M parameters) | 12.63, 13.25, 13.34, 13.47 | 3.9 |
| `m2f_sam_annotated` | the masks as annotated (Graph-F's human masks, Graph-W's boxes) | 13.11, 13.20, 13.65, 13.73 | 3.0 |
| `m2f_sam_longer` | the planned model for 45 epochs (15 to 45: 13.25, 13.58, 13.83, 13.82, 13.88, 14.07, 14.19) | 13.25, 13.58, 13.83, 13.82 | 3.8 |
| `m2f_sam_longer_final` | the longer model on all 152 boards, 45 epochs | not validated | |

Hours include other jobs sharing the GPU. The runs peak at 20.5 GB while training (stride 2:
28.8 GB) and were still improving slowly at the last epoch. Once the first model was frozen
with photos enlarged 4x, the runs were compared with the lowres boards enlarged 4x too:
planned 14.02, stock loss 13.97, masks as annotated 13.79, stride 2 13.54, and the 45-epoch
run 14.23, which won (`results/plots/final_choice.json`). The two pilot runs are judged
differently (below).

Validation, at each run's own thresholds:

| | sharp C1 | sharp C2 | lowres C1 | lowres C2 | instance F1 (lowres) | AP50 (lowres) |
|---|---|---|---|---|---|---|
| planned | 0.319 | 0.643 | 0.322 | 0.616 | 0.726 | 0.287 |
| stock loss | 0.324 | 0.644 | 0.325 | 0.609 | 0.719 | 0.280 |
| SAM masks for all | 0.313 | 0.634 | 0.325 | 0.597 | 0.704 | 0.278 |
| teacher labels | 0.265 | 0.593 | 0.279 | 0.579 | 0.698 | 0.224 |
| stride 2 | 0.313 | 0.619 | 0.307 | 0.596 | 0.704 | 0.273 |
| masks as annotated | 0.316 | 0.632 | 0.310 | 0.613 | 0.721 | 0.287 |

Scored against the masks as annotated instead (`--annotated`), the run trained on them reaches
14.27 sharp and 13.79 lowres, against the planned model's 14.01 and 13.62: each model agrees
best with the mask style it learned, by about 0.15 to 0.25 of 28.

## The ablation: every pixel against sampled points

The change is described in [mask2former.md](mask2former.md): score the mask loss and the
matching cost on every pixel of the 1/4-resolution mask, with area-averaged targets, instead
of on 12,544 sampled points, because most of our components would get only a handful of
points.

Result: no gain. The stock loss was ahead early (13.34 against 12.82 at epoch 15) and the two
met by epoch 20. Final gap -0.013 of 28; bootstrap interval -0.33 to +0.23; the planned model
is ahead in 38% of the resamples. A likely reason: Mask2Former's loss draws three quarters of
its points where the masks are least certain (importance sampling), which is where small
components are, so it was not starved the way a count of uniform points suggested.

What it does show: one run's noise on these 28 boards is about +-0.3, twice the band. A later
run has to win by clearly more than the band before it is believed.

## Freezing: the inference settings

All on the lowres validation boards of the planned run (`scripts/a2_freeze.py`; the rules are
in mask2former.md).

| Enlargement at inference | C1 | C2 | 12 C1 + 16 C2 | instance recall |
|---|---|---|---|---|
| 1.5x | 0.295 | 0.483 | 11.26 | 0.49 |
| 2x | 0.306 | 0.558 | 12.60 | 0.61 |
| 3x (planned) | 0.322 | 0.616 | 13.73 | 0.69 |
| 4x | 0.321 | 0.628 | 13.90 | 0.73 |

- 4x beats 3x by 0.17, over the band, so the frozen model enlarges a photo 4x. Too small costs
  far more than too large, which also suits a scale known only roughly. The best instance
  threshold hardly moves across the factors (0.72 to 0.80).
- Same-class mask NMS at IoU 0.5 changes nothing (13.90 with and without): the stitched
  output has no duplicates to remove.
- The semantic map painted from the kept instances scores 12.90 (C1 0.238 against 0.321), so
  the model's own map stays: it can label pixels of a component it would not keep as an
  instance.
- Scored against the masks as annotated instead of SAM's, the planned run loses a little
  (lowres C2 0.612 against 0.616): it has learned SAM's shapes, as intended.

Cost of 4x: 442 tiles for a 4928 x 3280 photo instead of 247, 18 to 34 s per photo on the GPU
(33 ms per tile when the GPU is not shared).

After the freeze, later runs are compared with the lowres boards enlarged 4x as well. There
the planned run scores 14.02 and the stock-loss run 13.97.

## The final model against Assignment I's (source test, reported only)

57 official test boards; the baseline is Assignment I's final Mask R-CNN, unchanged.

| | Parameters | sharp C1 | sharp C2 | lowres C1 | lowres C2 |
|---|---|---|---|---|---|
| Assignment I Mask R-CNN | 46.0M | 0.207 | 0.496 | 0.102 | 0.355 |
| final model | 18.5M | 0.251 | 0.503 | 0.219 | 0.493 |

Time per 1024 px tile, with another job on the GPU's other half: 108 ms for the baseline, 56 ms
for our model (33 ms with the GPU to itself). Peak GPU memory at inference: 5.4 and 4.6 GB.

The baseline keeps the higher AP50 on sharp boards (0.249 against 0.211); the final model has
the better instance F1 on both (0.601 and 0.587 against 0.579 and 0.423). These rows use the
thresholds the final run was given (0.8 and 0.6) and 3x for lowres; the frozen 4x and 0.5
came after.

## Our copy of the teacher

What it is and how it is read: [assignment2.md](assignment2.md). 50 epochs took 39 minutes;
on the validation tiles it reaches box mAP50 0.355 (precision 0.63, recall 0.34 over all
classes at the library's operating point).

On the 28 validation boards, teacher instances at confidence 0.25 or more:

| | sharp C1 | sharp C2 | lowres C1 | lowres C2 |
|---|---|---|---|---|
| our model against the annotations | 0.320 | 0.644 | 0.322 | 0.616 |
| the teacher copy against the annotations | 0.272 | 0.630 | 0.197 | 0.449 |
| our model against the teacher copy | 0.343 | 0.578 | 0.280 | 0.478 |

- **Sharp boards**: the copy and our model are about equally good, but they do not make the
  same mistakes, so they agree with each other less than with the annotations (instance F1
  0.69 against 0.75 each).
- **Lowres boards**: the copy finds far fewer components (recall 0.47 against our 0.69). It
  was trained with the library's augmentation, which has no blur or coarse-detail step; ours
  has one. Every component we find and it misses counts as a false positive against it
  (precision 0.53).
- At confidence 0.5 the picture is the same (C2 0.602 sharp, 0.471 lowres).
- **Rare and look-alike classes**: the copy is no better than our model. Neither gets RA, M,
  T, F or CR; the copy scores 0.12 on IC and 0.11 on P. It emits 27 transformers on the sharp
  boards, none of them one. By the rule fixed beforehand, no run aimed at the rare classes.
- **Test points** show what sparse annotation does: the copy predicts 154 and we predict 103,
  almost none where one is annotated (F1 0.01 and 0.02), yet 60 of them are the same objects
  (F1 0.47 between the two). Both see real pads the annotators skipped.

What follows for the benchmark: agreement with a teacher of this kind will be well below what
the same model scores against human labels, most of all where the teacher is weak, and a
student is not rewarded for being right where the teacher is wrong.

## Training toward the teacher (the pilot)

The rules are in [assignment2.md](assignment2.md); they were fixed before any of these runs
existed. In order:

- **The ceiling.** A second copy (another seed) agrees with the first at C2 0.75 on the sharp
  validation boards and 0.68 on lowres ones; their matched masks overlap at IoU 0.95. Our model
  agrees with either at 0.58 and 0.48, its masks at IoU 0.78. So there was room.
- **Gate 1.** The judge, a copy trained at 640 px for 100 epochs that made none of the labels,
  agrees with the first copy at C2 0.723 (bar 0.662): the teacher's consistency survives a
  change of recipe.
- **The coarse-photo variant stays closed.** The first copy's output on the lowres boards,
  enlarged 1x, 2x or 4x, agrees with its own output at 3x at C2 0.475, 0.596 and 0.612 only,
  and it finds 3,151, 3,796 and 4,516 components: what a teacher finds on a coarse photo
  depends on how the photo is sized, which only the instructor knows.
- **Gate 2.** The first of the five labelling copies (four fifths of the physical boards, 30
  epochs) agrees with the first copy at C2 0.732. (The fifths were first dealt by photo name;
  77 of the 124 photos had a repeat photo of their board in another fifth. Found from that
  copy's suspiciously good score on its own boards before any label was made; regrouped by
  physical board, as the validation split is.)
- **Labels.** 28,459 instances on the 152 boards (the annotations have 27,621), each board
  labelled by a copy that saw no photo of it.

Adoption, on the sharp validation boards against the judge (`results/plots/adoption.json`):

| Run | Against the judge (12 C1 + 16 C2) | Gain over the planned model, 95% interval | Recall kept on lowres |
|---|---|---|---|
| planned | 13.99 | | 0.979 |
| SAM masks for all | 14.03 | +0.04 (-0.51 to +0.48) | 0.961 |
| teacher labels | 13.09 | -0.90 (-1.81 to -0.19) | 0.980 |

Without the judge's box fallbacks the gains are +0.03 and -0.95. Neither run passes, so the
model chosen on the annotations stays.

Every kept run against the annotations and the three copies (`results/plots/teacher/
agreement_table.json`, 12 C1 + 16 C2 at each pair's best thresholds, sharp / lowres):

| Run | annotations | copy 1 | copy 2 (seed) | judge (640 px) |
|---|---|---|---|---|
| planned | 14.15 / 13.73 | 13.37 / 11.01 | 13.48 / 10.77 | 13.99 / 10.50 |
| stock loss | 14.26 / 13.64 | 13.30 / 10.99 | 13.39 / 10.65 | 13.85 / 10.46 |
| SAM masks for all | 13.97 / 13.45 | 13.68 / 11.26 | 13.57 / 10.90 | 14.03 / 10.67 |
| teacher labels | 12.73 / 12.62 | 12.54 / 10.55 | 12.59 / 10.14 | 13.09 / 10.05 |
| stride 2 | 13.70 / 13.23 | 13.14 / 10.82 | 12.99 / 10.66 | 13.48 / 10.39 |

The SAM-mask run is a little ahead of the planned model against all three copies (+0.04 to
+0.31) and behind against the annotations, every gap inside the noise of one run (about
+-0.5). By the rule fixed beforehand the planned model stays; choosing now would be choosing
on noise.

Why imitation failed, as far as the numbers say: the copies agree with each other because they
share YOLO's way of placing boxes, SAM's way of drawing a mask in a box, and their training
data. Their mistakes on boards they have not seen are mostly particular to the board. A
student trained on five copies' labels learns about a quarter of label noise (its training
loss stays near 14.5, the planned model's near 10) without gaining the shared part it lacks.

**Mask size.** On sharp boards our masks are larger than the copies' (median area ratio 1.09
against the first copy, 1.00 against the annotations), but the excess sits almost all in the
Graph-F components trained on their human mask (ratio 1.63; 1.03 and 1.06 where the label was
SAM's). On lowres boards the ratio is 0.97, 0.96, 1.03 and 1.05 for the copy at 1x, 2x, 3x
and 4x: no stable bias to correct, so nothing was changed.

## What the kept validation predictions show

`scripts/a2_valdump.py` keeps every validated run's predictions, so these were answered on a
CPU (planned run, sharp boards).

- **Outlines are fine, names are not.** A candidate mask of some class fits (IoU 0.5 or more)
  81% of the small references, 93% of the medium, 84% of the large. What goes wrong is the
  class: IC is taken for U half the time, RA for RN (66%), CR for Q (52%), M for J (80%), F
  for R (47%), and P, JP and TP mostly get no mask at all.
- **One threshold is enough.** Thresholds chosen per class on half the boards and scored on
  the other half are worse than one shared threshold (pooled instance F1 0.728 against 0.746).
- **A third of the predicted pixels lie where nothing is annotated** (35% sharp, 38% lowres;
  for connectors about half). Earlier drawings of such predictions showed mostly real
  components the annotations leave out, so the semantic score against annotations has a
  ceiling the model cannot lift.
- Two runs of ours (planned and stock loss), one scored against the other's instances above
  score 0.5, agree at C1 0.50 to 0.62 and C2 0.75 to 0.78: even near-identical models are far
  from perfect agreement.
