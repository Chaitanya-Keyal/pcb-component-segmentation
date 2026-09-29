# Evaluation: how the scores are computed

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
