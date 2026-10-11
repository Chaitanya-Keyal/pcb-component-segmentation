# The assignment: tasks, grading, submission

## In short

Two models on the same PCB photos: Exercise 1 names the component inside a given box (25
classes), Exercise 2 finds every component on a whole board and outlines it with a pixel mask.
Each is scored by a weighted mix of macro metrics, where every class counts equally, so rare
classes matter as much as common ones. Marks are relative to the best group, times a small
bonus or penalty for model size. Every choice is made on validation; test is read once, at the
end. Everything is submitted as one zip by email, with standalone inference scripts.

## The two tasks

- **Classification (Exercise 1).** Input: a small image of one component, cut out of the board
  using a known box. Output: which of 25 classes it is. The model never has to find anything.
- **Instance segmentation (Exercise 2).** Input: a whole board. Output: every component on it,
  each with its own pixel mask and class label. The model has to find, outline and label.

The difference between the three vision tasks you will hear about:

| Task | Output per object | Example |
|---|---|---|
| Classification | one label for the whole image | "this crop is a resistor" |
| Object detection | a box plus a label | "resistor at x=10, y=20, 30x15" |
| Semantic segmentation | a label for every pixel, no notion of separate objects | "these pixels are resistor" |
| Instance segmentation | a separate pixel mask plus label for each object | "resistor #1 is these pixels, resistor #2 is those" |

The assignment says box-only detection is not a substitute for Exercise 2. It must be masks.

## How marks work

- Performance marks are **relative**: your score divided by the best group's score. You cannot
  see other groups' numbers, so the goal is "as good as time allows", not a fixed target.
- **Efficiency term** E_i rewards fewer trainable parameters, but only by up to 10% either way.
  10x fewer parameters than the median gives +5%. So performance matters more than size.
- **Data ratio term** A_i penalises adding more than 1.5x the official training data from
  outside. We add none, so A_i = 1.
- About 9 of 30 marks (methodology, outputs, submission) come from being thorough, not from
  beating anyone.

## Metrics: the basics

- **Precision** = of the things the model called X, how many really were X.
  High precision = few false alarms.
- **Recall** = of the real X's, how many the model found. High recall = few misses.
- **F1** = harmonic mean of the two: 2PR / (P + R). Punishes being bad at either one.
- **Macro average** = compute the metric per class, then average over the classes present
  equally. A class with 37 examples counts as much as one with 12,000. This is why rare classes
  matter.
- **Accuracy** is not enough here: a model that always says "capacitor" would get decent accuracy
  and be useless.
- **Threshold t.** Models output a confidence. Only predictions above t count. Raising t means
  fewer but more confident predictions: precision goes up, recall goes down. P(t), R(t) and F1(t)
  are these metrics plotted as t moves from 0 to 1.
- **IoU (intersection over union)** = overlap area / combined area of a predicted mask and a true
  mask. 1.0 is a perfect match.
- **AP50** = average precision where a prediction counts as correct if IoU >= 0.5.
- **mAP@[0.50:0.95]** = the same thing averaged over IoU cutoffs 0.50, 0.55, ..., 0.95. Much
  stricter, since it rewards precise outlines.

## Train, validation, test

- **Train**: what the model learns from.
- **Validation**: held out from train, used to make decisions (which model, which threshold,
  when to stop).
- **Test**: used exactly once at the end to report the final number.
- **Leakage** = letting test information influence any decision. It makes the test number
  meaningless, and here it voids the relative score. Rule: every choice is made on validation.

## The exact grading metrics

### Exercise 1

S_cls = 0.20 * P_macro + 0.20 * R_macro + 0.60 * F1_macro

- Per class: precision (of what was called X, how much was X), recall (of the real X, how
  much was found), F1 = 2PR / (P + R).
- Macro: average over the classes present equally, so a 37-example class counts as much as a
  12,000-example one.
- Example: model calls 10 crops QA, 7 are right (P = 0.70); 14 real QA exist, 7 found
  (R = 0.50); F1 = 0.58.
- F1 is 60% of the score and every class counts equally: rare and look-alike classes decide it.

### Exercise 2

S_seg = 0.20 * AP50 + 0.50 * mAP@[0.50:0.95] + 0.30 * F1_mask

- IoU = overlap area / combined area of predicted and true outline. A prediction counts as
  correct only above an IoU cutoff.
- AP: rank predictions by confidence, trace precision against recall as more are included, and
  summarise the whole curve into one number. It measures quality over every confidence cutoff.
- AP50: correct if IoU >= 0.5. mAP@[0.50:0.95]: averaged over cutoffs 0.50, 0.55, ..., 0.95, so
  near pixel-perfect outlines are rewarded. This is half the score.
- Mask F1: F1 at the threshold chosen on validation, IoU >= 0.5, macro over the classes present
  (the instructor's answer; the PDF leaves it open). Details in evaluation.md.
- Implications: outline precision carries half the score, and stitching mistakes are expensive.
  (Checked on the baseline: our masks are relatively tight, and finding rare parts is the weak
  point; see segmentation_trials.md.)

### From score to marks

U = S * E * A (E efficiency +-10%, A = 1 for no extra data).
Marks = 8 * U / best group's U (Ex. 1), 10 * U / best group's U (Ex. 2).
Example: best group U = 0.80, ours 0.72: 8 * 0.72 / 0.80 = 7.2 of 8.

### What "maximise" is allowed to mean

Anything decided on validation: pretrained models, bigger models if they score better,
augmentation, rare-class handling, test-time augmentation, retraining on train + val at the
end, tuning. Never: using test labels for any decision, editing test annotations, or reporting
only the favourable part of the test split. Leakage voids the whole relative score.

## How the work flows, and how it is submitted

### Flow

- Crops are cut from **all** boards, train and test. Each crop stays in its board's pile.
- Model 1 is tested by giving it the true rectangles on test boards; it only has to name the
  class of each.
- Model 2 looks at tiles one at a time; its answers are stitched back into full boards, and it
  is scored on the full boards against the full-board labels, so every test component counts.
- Each model runs on the test pile once, at the very end.

### What a submitted model is

- **Checkpoint** = the file of learned weights (numbers). Ours: `best_classification.ckpt`,
  `best_segment.ckpt`.
- **Standalone inference script** = builds the model, loads the checkpoint, runs on images,
  writes predictions, pictures and scores. Only standard libraries may be imported, so the
  grader can run it anywhere. Must also work on unlabelled images (the instructor may test on
  hidden boards).
- **Shell script** = runs the Python file with one command.
- All of it goes in one zip, `CSF425_2026_04_Assignment-I.zip`, emailed once by one member,
  subject exactly `[CSF425_2026_04_Assignment-I]`.

### Size

Gmail attachments cap at 25 MB and the checkpoints go inside the zip (Mask R-CNN is 184 MB).
Decision: if the zip is too big, submit it as a Google Drive link. Model choice stays based on
performance, not file size.
