# Assignment II: what was run, what it showed, and how the final model was chosen

## In short

1. **One model answers both questions**: the Mask2Former of [mask2former.md](mask2former.md),
   18.5M parameters. Validated on 28 held-out boards it scores 13.94 of 28 (the benchmark
   marks' weighting, 12 C1 + 16 C2): C1 0.32 and C2 0.62 to 0.64.
2. **Our loss change makes no measurable difference.** The same model with Mask2Former's stock
   point-sampled loss scores 13.95. Resampling the validation boards puts the gap between
   -0.33 and +0.23, so the two are the same within noise. The rule keeps the planned model.
3. **The final model** is the planned one trained again on every training board, then frozen
   with its inference settings: photos enlarged 4x, no NMS, the model's own semantic map,
   thresholds 0.8 (instances) and 0.5 (semantic map).
4. **Against Assignment I's Mask R-CNN** (46.0M parameters) on the source test boards: about
   equal on sharp boards, far ahead on boards made to look like DSLR photos (C1 0.22 against
   0.10, C2 0.49 against 0.35), with 2.5x fewer parameters and half the time per tile.
5. **Our own copy of the grading teacher** (YOLO26-L + SAM) is about as good as our model on
   sharp boards and much weaker on DSLR-like ones. Our model agrees with it less than either
   agrees with the annotations: C2 0.58 sharp, 0.48 DSLR-like.
6. **What limits the score** is naming a component, not outlining it, and annotations that
   leave real components out. Rare classes score near zero for our model and the teacher copy
   alike, so no run was spent on them.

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

Hours include other jobs sharing the GPU. Both validated runs peak at 20.5 GB while training
and were still improving slowly at the last epoch.

Validation, at each run's own thresholds:

| | sharp C1 | sharp C2 | lowres C1 | lowres C2 | instance F1 (lowres) | AP50 (lowres) |
|---|---|---|---|---|---|---|
| planned | 0.319 | 0.643 | 0.322 | 0.616 | 0.726 | 0.287 |
| stock loss | 0.324 | 0.644 | 0.325 | 0.609 | 0.719 | 0.280 |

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
