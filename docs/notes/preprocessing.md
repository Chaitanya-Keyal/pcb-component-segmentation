# Preprocessing and data checks

## In short

Validation is held out of the official training boards by physical board, so near-copies (front
and back, repeated photos) never sit on both sides. Exercise 1 gets one crop per component (the
box plus 15% context, letterboxed); Exercise 2 gets 1024 px tiles with 256 px overlap, whose
predictions are stitched back into boards. A data check script asserts counts, splits, crops and
tiles before any training, because a data bug would not show in the scores.

## Validation split: why grouping matters

- Validation exists to make decisions (which model, which threshold). It is only useful if it
  predicts how the model will do on data it has never seen.
- If near-copies of the same thing sit in both train and val, the model looks better on val
  than it really is, and you pick the wrong model. This is leakage inside the training data.
- Our near-copies: the front and back of one board, and two photos of the same board side
  (ML450_Top1 and ML450_Top2). So val is chosen by **physical board**: all images of a board go
  to the same side.
- The official test split does not do this: 17 physical boards have one side in train and the
  other in test. That is the official data and we cannot change it; it means test may be a bit
  easier than our val, so our val numbers are slightly pessimistic, which is the safe direction.

## Stratification and its trade-off

- **Stratified** = making sure each class appears in val in roughly the right proportion.
- With few boards, a random 20% can easily miss rare classes entirely, so val cannot measure
  them. Our first attempt went the other way: it moved every CRA instance into val, leaving none
  to train on. Losing training data for a class is worse than not being able to measure it.
- Final rule: never take a class's last training examples, then cover as many classes as
  possible, then keep each class near 20%. Classes that live on a single board (CRA, V, BTN in
  Graph-F, S in Graph-W) stay train-only.

## Crops (Exercise 1 input)

The dataset does not contain separate component pictures. It has full board photos plus a list
of rectangles (class, x, y, width, height) saying where each component is. A crop is just those
pixels copied out. Graph-W gives the rectangles directly; for Graph-F we derived them from the
mask blobs (smallest box around each blob).

We cut crops ourselves instead of downloading FPIC's ready-made ones so that every crop stays in
the same split (train or test) as its board.

- **Context padding**: cut the box plus 15% extra around it. The surroundings (pads, silkscreen
  label) help the model decide.
- **Letterboxing**: resize to fit a 64 or 128 px square (the final model uses 128) without
  stretching, fill the rest with black. Stretching
  would destroy the aspect ratio, which is informative (resistors are long, ICs are square).
- Q, RA, CR and CRA look nearly identical as crops (same small package). In the event the
  classifier's weakest classes are such look-alikes and the rarest ones (IC, D, CR, and RA, M,
  T, F near zero on test; docs/assignment1.md, section 5).

## Tiles (Exercise 2 input)

- A board up to 8291x4968 cannot go through a model whole (memory, and small parts would shrink
  to nothing if resized). So it is cut into 1024x1024 **tiles**.
- **Overlap** (256 px): a component up to 256 px across that is cut by a tile border appears
  whole in the neighbouring tile. Bigger ones (about 10% of test components, and 70 are wider
  than a whole tile) are only ever seen in pieces; stitching joins them (see stitching.md).
- **Truncated instances**: the part of a component inside a tile is kept if big enough.
  `visible_fraction` records how much of it is visible. Later, **stitching** merges predictions
  from neighbouring tiles back into one per component, otherwise a component on a border counts
  twice.
- **Empty tiles** (no components) are mostly dropped from training, but 10% are kept as
  **negatives**, so the model also learns what "nothing here" looks like.
- **RLE (run-length encoding)**: a compact way to store a mask, e.g. "40 background pixels, 12
  mask pixels, 60 background...". COCO uses it for masks.

## Things the data does that the model will feel

- **Domain gap**: Graph-F images are color-processed (HSI color transform plus CLAHE contrast
  equalisation), so boards look green/purple/blue. Graph-W are normal photos. The model sees two
  "styles" of image. Brightness and contrast jitter keeps the classifier from leaning on overall
  color (hue is not changed); for Model 2 it did not help (segmentation_trials.md).
- **Missing labels**: Graph-F leaves many large components unlabelled. During training these act
  as "background", so the model learns to ignore some real components. During evaluation, a
  correct detection of one counts as a false positive. Every group has this; it lowers
  precision a bit for all.
- **Class V** exists only on one Graph-F board, and there it marks a connector, not a vacuum
  tube. It will not generalise, and it has no test instances anyway.

## Verifying the data before training

A bug in the data poisons every model trained on it, and the model's numbers will not tell you:
it will happily learn from wrong labels and report a plausible score. So before training,
`scripts/check_data.py` asserts the rules everything depends on:

- counts match the validated totals (33,445 components)
- no image is in both train and test; validation is inside train and shares no physical board
- one crop per component, with the right label, none blank
- every tile mask is valid, keeps its class, and every component is fully covered by tiles

Plus looking at ground-truth overlays of boards from both datasets. They also confirmed the
missing-label issue: on Graph-F boards, transistors and some other parts are visible but
unlabelled.
