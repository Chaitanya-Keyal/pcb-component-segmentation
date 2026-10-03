# Evaluation: how the scores are computed

## In short

One scoring module serves training, test and the inference scripts, so a number cannot differ
between them. Classification: per-class precision, recall and F1, averaged over the 25 classes,
with t* the confidence threshold chosen on validation. Segmentation: COCO's AP50 and mAP
(pycocotools) plus mask F1 at t*. The code was checked against hand-worked cases, scikit-learn,
and the real ground truth, which scores exactly 1.0.

All scoring lives in `src/common/metrics.py`, and training, test evaluation and the standalone
inference scripts all call it, so a number cannot differ between them. `src/common/plots.py`
draws the required plots. `tests/test_metrics.py` checks both against answers worked out by
hand.

## Classification

- The model outputs 25 **probabilities** per crop (they sum to 1). The prediction is the class
  with the highest one.
- **Threshold t**: if the top probability is below t, the model **abstains** (makes no
  prediction). Abstaining costs recall, since a real component went unnamed, but not
  precision, since no wrong claim was made.
- Precision, recall and F1 are computed per class and averaged over all 25 classes. A class
  with no predictions, or no instances, counts as 0. That is why precision drops to 0 as t
  approaches 1 on the P(t) curve: the model predicts nothing at all, and every class scores 0.
- **Sweep**: scores at t = 0.00, 0.01, ..., 1.00. **t\*** is the t with the best task score on
  validation (S_cls, or for segmentation mask F1, the only part of S_seg that depends on t),
  and it is frozen before test is read.
- **Confusion matrix**: 25x25 grid, rows are the true class, columns the predicted class, each
  row scaled to sum to 1. The diagonal is correct answers; a dark cell off the diagonal means
  "class A is often mistaken for class B".

## Segmentation

- **COCO evaluation** (the pycocotools library) does the matching and AP. For each board and
  class it walks through predictions from most to least confident and pairs each with the
  best unmatched true component it overlaps enough (IoU above the cutoff). Unpaired
  predictions are false positives; unpaired true components are misses.
- **AP** summarises precision across all recall levels, read at 101 evenly spaced recall points.
  Computed at 10 IoU cutoffs (0.50 to 0.95), then averaged, to get mAP.
- **AP50 and mAP in plain words.** A predicted mask counts as a hit when it has the right class
  and overlaps a true component by at least the IoU cutoff. Walking down the predictions from
  most to least confident, **precision** is the share of predictions so far that were hits, and
  **recall** the share of true components found so far. **AP** is the average precision over all
  recall levels, the area under that precision-recall curve: 1.0 means everything was found and
  no mistake was ranked above a hit. **AP50** uses the lenient cutoff IoU 0.5 (roughly the right
  place and shape). **mAP** repeats it at cutoffs 0.50, 0.55, ..., 0.95 and averages, so near
  pixel-perfect outlines are needed for full marks; it is always lower than AP50. Example: a
  predicted resistor mask with IoU 0.7 is a hit at cutoffs 0.50 to 0.70 and a miss at 0.75 to
  0.95, so a full hit for AP50 but half for mAP. S_seg = 0.2 AP50 + 0.5 mAP + 0.3 mask F1, so the
  strict one carries half the score, which is why tight outlines matter.
- Classes with no ground truth in the evaluated split are left out of AP. That is COCO's own
  convention, and the assignment says to use AP "as defined by the selected framework".
- **Detection cap**: COCO only looks at 100 predictions per board and class by default. Our
  busiest board has 1,064 components, and at the default even perfect predictions scored 0.98
  instead of 1.0. The cap is raised to 10,000.
- **Mask F1** reuses COCO's pairings at IoU 0.5 and counts only predictions scoring at least t.
- AP and F1 react differently to a low-confidence false positive: AP barely changes, because
  the ranked list already found everything before reaching it; F1 at a low threshold counts it
  as a full error. That is why both are graded.

## How the scoring code was checked

1. **Hand-worked examples**: tiny cases where the right answer is computed by hand, e.g. a 10 px
   square predicted 2 px off has IoU 80/120 = 0.667, so it counts at cutoffs 0.50 to 0.65
   (4 of 10) and its mAP must be exactly 0.4.
2. **Cross-check**: classification scores match scikit-learn's on random data.
3. **Real scale**: the real training ground truth, fed back in as if it were predictions, must
   score exactly 1.0 on every metric. It does, for 152 boards and 27,621 components, in 4 s.
