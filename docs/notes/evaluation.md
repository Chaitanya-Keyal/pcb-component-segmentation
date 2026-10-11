# Evaluation: how the scores are computed

## In short

One scoring module serves training and test, and the inference scripts carry a copy that is
tested against it, so a number cannot differ between them. Classification: per-class precision,
recall and F1, averaged over the classes present, with t* the confidence threshold chosen on
validation. Segmentation: COCO's AP50 and mAP (pycocotools) plus mask F1 at t*. The code was
checked against hand-worked cases, scikit-learn, and the real ground truth, which scores exactly
1.0.

All scoring lives in `src/common/metrics.py`, which training and test evaluation call. The
standalone inference scripts may import only external packages, so they carry a copy, and
`tests/test_inference.py` checks it gives the same numbers. `src/common/plots.py`
draws the required plots. `tests/test_metrics.py` checks both against answers worked out by
hand.

## Classification

- The model outputs 25 **probabilities** per crop (they sum to 1). The prediction is the class
  with the highest one.
- **Threshold t**: if the top probability is below t, the model **abstains** (makes no
  prediction). Abstaining costs recall, since a real component went unnamed, but not
  precision, since no wrong claim was made.
- Precision, recall and F1 are computed per class and averaged over the classes present in the
  evaluated ground truth (or over a chosen list of classes): classes absent from the split are
  left out, as the instructor confirmed. A present class with no predictions scores 0. That
  is why precision drops to 0 as t approaches 1 on the P(t) curve: the model predicts
  nothing at all, and every class scores 0.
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
- **Mask F1** reuses COCO's pairings at IoU 0.5 (same class) and counts only predictions scoring
  at least t. S_seg uses its macro average over the classes present (per class, then averaged,
  as in Exercise 1); the micro version, every instance pooled, is logged beside it.
- AP and F1 react differently to a low-confidence false positive: AP barely changes, because
  the ranked list already found everything before reaching it; F1 at a low threshold counts it
  as a full error. That is why both are graded.

## Choices the assignment leaves open, and the instructor's answers

The PDF defines S_cls (macro P, R, F1) but leaves the details below open. We asked the
instructor; their answers and what we do:

| Question | Answer | What we do |
|---|---|---|
| Classes with no instances in the evaluated split (CRA, V, QA in test) | left out of the averaging; the instructor's own sample may contain them, so the code must support choosing the classes | macro averages run over the classes present in the evaluated ground truth, or over a chosen list (`classes` in `src/common/metrics.py`); Model 1's rows were re-averaged (`scripts/rescore_cls.py`) |
| Mask F1: which IoU | IoU 0.5 is the starting point; also report 0.6, 0.7 and 0.95; they set their own confidence threshold to check | S_seg uses mask F1 at IoU 0.5; P, R and F1 are also logged at every cutoff 0.50 to 0.95 (`mask_by_iou`), with F1(t) at 0.5, 0.6, 0.7 and 0.95 plotted |
| Mask F1: micro or macro | pointed us to an article whose advice is macro for an imbalanced dataset whose classes all count equally, which is ours | macro over the classes present, as in Exercise 1; micro logged beside it (`f1_micro`, `score_f1_micro`) |
| Who computes S | we submit our S; their implementation is released after grading | report our S with these definitions written out |
| OCR of printed designators (Exercise 2) | allowed as an optional, lightweight post-processor; mind its parameters, and boards without printed text | checked on the validation boards (docs/experiments.md, Exercise 2, 8): the printed letters rarely give the class where the model errs, so not built |

Our own documented choices, since the PDF names no framework ("AP/mAP as defined by the selected
framework"): pycocotools' detection cap raised from 100 to 10,000 per board (boards hold up to
1,064 components); Graph-W's ground-truth masks are its box rectangles (no true masks exist);
in Exercise 1, below t* a crop gets no prediction, a miss rather than a wrong class.

Micro vs macro mask F1 changes t* and, at the margin, which trial changes qualify (AP50 and
mAP, 70% of S_seg, are per class either way). We first assumed micro and switched to
macro once the instructor answered. Model 2's runs up to then were trained under micro
(it picked their best epoch); each is re-scored with t* picked again on validation under macro
(`scripts/rescore_seg.py`), and the trials continue under macro. The very first baseline run,
scored with macro over all 25 classes, is recorded in docs/experiments.md (Exercise 2, 1).

## How the scoring code was checked

1. **Hand-worked examples**: tiny cases where the right answer is computed by hand, e.g. a 10 px
   square predicted 2 px off has IoU 80/120 = 0.667, so it counts at cutoffs 0.50 to 0.65
   (4 of 10) and its mAP must be exactly 0.4.
2. **Cross-check**: classification scores match scikit-learn's on random data.
3. **Real scale**: the real training ground truth, fed back in as if it were predictions, must
   score exactly 1.0 on every metric. It does, for 152 boards and 27,621 components, in 4 s.
