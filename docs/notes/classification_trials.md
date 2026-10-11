# Exercise 1: what was tried, and how the final model was chosen

## In short

About 130 runs, in the order they were run. Four architectures were compared first; EfficientNet-B0
won on steadiness. Then 128 px crops with the box size as an extra input, shown at 224 px, each
helped. Rare classes were the main lever: weighting the loss by class beat resampling classes, and
tricks tuned after training (per-class biases, a board vote) did not survive cross-validation.
Close calls were settled by 5-fold cross-validation by board, because the fixed 28-board split
once ranked the runner-up first. The winner, **EfficientNet-B0 with class-weighted loss** (CV
S_cls 0.406), was retrained on all 152 training boards. A 7x bigger ConvNeXt-Tiny scored higher
but not by enough once its size is counted. A last check doubled the learning rate (CV 0.487 ->
0.495 in the present-class averages below), and that run is the final Model 1.

The one-table summary of every idea, with its result and verdict, and the ideas considered but not
run, are at the top of Exercise 1 in docs/experiments.md. This file explains each one.

Numbers here were computed at the time with P, R and F1 averaged over all 25 classes, absent
classes counting as 0. Later the instructor confirmed that classes absent from the evaluated
split are left out. On one split the old average is the new one times (classes present / 25),
so every choice below stands (best epochs, t*, and the cross-validation ranking were checked);
only the values rise: the final model's CV S_cls 0.406 becomes 0.487, its test S_cls 0.435
becomes 0.494. `classification_stats.json` holds the new values.

## The four candidates

| Model | Trainable params (25 classes) | Input | Starts from |
|---|---|---|---|
| small_cnn | 297,225 | 64 | random weights |
| mobilenet_v3_small | 1,543,481 | 128 | ImageNet |
| regnet_y_400mf | 3,914,169 | 128 | ImageNet |
| efficientnet_b0 | 4,039,573 | 128 | ImageNet |

The torchvision models end in a layer mapping their features to ImageNet's 1000 classes. It is
replaced by a new layer mapping to our 25, which starts random. That is why these counts are lower
than the published ones: EfficientNet-B0's old last layer alone had 1280 x 1000 = 1.28M weights.

**Why 128 px for the pretrained models.** They shrink the image by 32x before the last layer. A
64 px crop becomes a 2x2 grid of features; at 128 px it is 4x4, which keeps more detail about
where things are. Input size is an ablation.

### Anatomy of the small CNN

```
64x64x3 -> [conv 3x3, BN, ReLU] x2 -> maxpool -> 32x32x16
        -> [conv 3x3, BN, ReLU] x2 -> maxpool -> 16x16x32
        -> [conv 3x3, BN, ReLU] x2 -> maxpool ->  8x8x64
        -> [conv 3x3, BN, ReLU] x2 -> maxpool ->  4x4x128
        -> global average pool -> 128 -> dropout -> linear -> 25 logits
```

- **Convolution (conv 3x3)**: a set of learned 3x3 filters slid over the image; each outputs one
  channel saying where its pattern appears.
- **BatchNorm (BN)**: rescales each channel to a steady range over the batch, which makes
  training faster and less sensitive to the learning rate.
- **ReLU**: sets negative values to 0. Without a non-linear step like this, stacked layers would
  collapse into one linear map and could only learn simple patterns.
- **Max pool**: halves the width and height by keeping the largest value in each 2x2 block, so
  later filters see larger areas.
- **Global average pool**: averages each of the 128 channels over the 4x4 grid, giving 128
  numbers that describe the whole crop.
- **Dropout (0.2)**: during training, zeroes a random 20% of those 128 numbers each step, so the
  classifier cannot depend on any single one.

## First comparison and what it showed

| Model | Trainable params | Val S | Val accuracy |
|---|---|---|---|
| small_cnn | 0.30M | 0.385 | 84.8% |
| mobilenet_v3_small | 1.54M | 0.394 | 86.6% |
| regnet_y_400mf | 3.91M | 0.428 | 87.3% |
| efficientnet_b0 | 4.04M | 0.418 | 86.7% |

Accuracy is high because R and C, 80% of all crops, score F1 0.95+. S is low because it is a
**macro** average: each of the 25 classes counts 4%, the two classes absent from validation
count 0, and several classes have almost no training crops (M: 9).

Where the rare classes go on validation (RegNet): RA -> RN 26 of 29, IC -> U 39 of 54,
P -> TP 51 of 96, FB -> C 23 of 35, L -> R 68 of 157. Each is mistaken for a common
look-alike. Correcting the probabilities for class frequency did not help (0.428 before and
after), so the model is not just biased toward common classes: it cannot tell these pairs
apart from what it is shown. Two things it is missing:

- **Size.** Every crop is resized to one square, so a 20 px inductor and a 300 px one look the
  same, and so do a ferrite bead and a capacitor. `use_size` feeds the box's longer and shorter
  side (log scale, so it survives rotation) into the last layer beside the image features.
  BatchNorm scales them first, so no statistics need saving.
- **Resolution.** Big parts (ICs, connectors) were shrunk to 64 px. Crops are now also stored at
  128 px (`crop_size`), and `input_size` still sets what the model sees: the small CNN downsizes
  128 px crops to 64 (with antialiasing, which averages pixels so fine patterns do not alias).

The diagnosis used validation predictions only; test numbers are never used to choose.

## Test-time augmentation (TTA)

With `tta: true`, each crop is predicted 8 times (the 4 right-angle turns, each also flipped)
and the 8 probability vectors are averaged. Training already showed the model all 8
orientations, so each view is a fair second opinion, and averaging smooths out answers that
depend on one particular orientation. It is allowed: it adds no parameters, no training data,
and never looks at test labels. It would be part of prediction, so the standalone inference
script would do it too, at 8x the prediction time. It gained +0.002 on the fixed split (+0.006 on
cross-validation at 128 px, still below the 224 px configurations), so it is not used.

## Decoupled head retraining (cRT)

A long-tail trick (Kang et al., 2020): the feature extractor learns best from the natural mix of
classes, but the last layer, which turns features into class scores, ends up biased toward common
classes. So training runs in two stages: first the whole model as usual, then only the last layer
again for a few epochs, with every class sampled equally (`init_from` a finished run's best.pt,
`head_only: true`, `class_balance: 1`). The frozen features also keep their BatchNorm statistics.
Every weight was trained at some stage, so the trainable parameter count reported (P_i in the
efficiency term) is still the full model's.

## Cross-validation by board

One validation split of 28 boards has only 1 to 30 crops for many rare classes, so a
difference of 0.01 between two configurations can be luck. **K-fold cross-validation**:
`scripts/make_cv_folds.py` splits the official train boards into 5 folds of about 5,500
components, keeping front and back of a physical board together. A configuration is trained 5
times (`fold: k`), each time validating on a different fold and training on the other four, and
the 5 validation scores are averaged. Every training board is validated on exactly once. Test
boards are never involved. `summarize_trials` shows the folds as one `<name>_cv` row.

## Per-class bias, tuned on cross-validation predictions

The score is a macro average, so an inductor mistaken for a resistor costs L's F1 a lot and R's
(2,193 crops) almost nothing. Adding a small number to a rare class's logit (its raw score before
softmax) makes the model pick it a little more readily, trading a few R and C crops for many more
correct L, P, IC or D. `scripts/tune_class_bias.py` finds one such bias per class by coordinate
ascent (nudge one class at a time, keep the change if the score rises), on **out-of-fold**
predictions: every training board predicted by the cross-validation model that never trained on
it. Its benefit is estimated by **nested** cross-validation (tune on four folds, measure on the
fifth), so the estimate is not flattered by tuning and measuring on the same boards.

## A second size input, relative to the board (not adopted)

The final model already gets each box's size: its longer and shorter side in pixels (`use_size`,
see "The model in code" in classification.md). This experiment added a second version of the same
information.
Photos in GraphPCB differ about 50x in pixels per millimetre (the median box per board runs from 19
to 913 px), so "40 px wide" can be a tiny resistor on a sharp photo or a connector on a coarse one.
Dividing by the board's median box size removes the photo's scale: "3x a typical part on this
board" means the same thing everywhere. On the training labels this separates plugs from test
points far better than pixel size does, and P mistaken for TP is the largest single confusion.

`relative_size: true` adds the two log sides minus the board's median log sides next to the
absolute ones (`data.to_tensors`), 68 more parameters. It was ahead on all 5 cross-validation folds,
but only slightly (mean 0.413 against 0.406, most of it from one fold). It was not adopted: it makes
the model depend on seeing every box of a board, since the median comes from the board's
annotations, and on a board with only a few annotated boxes that median is unreliable. For a gain
this small, the simpler model that needs nothing but the box itself was kept.

## A board vote for look-alike letters

The labels are the letters printed beside each part, and a board uses one letter per kind of part:
a board with IC chips almost never has U chips. So the rest of the board could settle an
IC-or-U question. The vote pools the model's IC and U probabilities over the board and pulls
every box toward the letter the board favours. It adds no parameters, and inference has every
box of the board anyway.

Checked the same way as the per-class bias (nested cross-validation), it gave nothing: four folds
chose "no vote" and the fifth got worse. The reason is worth remembering. Pooling helps when
errors are independent, like averaging noisy measurements. These errors are not: when the model
reads IC boards as U, it does so for most of the board, so the majority is wrong too (only 21 of
43 IC boards have an IC majority, 1 of 24 CR boards a CR one). A vote then only makes the
mistake unanimous.

## More context and a bigger model

Crops normally include 15% of the box size as margin on each side (`context_pad`). Some
look-alikes differ by their surroundings more than by themselves (a resistor array sits in a row,
a plug at the board edge), so 50% margin was tried (crops files are named by size and margin,
e.g. `crops_train_128_pad50.npz`): -0.014, so 15% stays. EfficientNet-B2 (about 7.7M trainable
parameters with our head, 80.6% on ImageNet vs B0's 77.7%) tested whether more capacity helps
enough to pay for the efficiency term (about -1.4% for 1.9x the parameters): -0.005, so no.

## Weighting the loss instead of the sampling

Another way to handle rare classes: keep the natural mix of crops, but make mistakes on rare classes
cost more. **Class-weighted cross-entropy** multiplies each crop's loss by a weight for its class,
here n_class ^ -0.5 (scaled to average 1), so a mistake on a class with 9 crops counts about 30x
more than one on a class with 8,400. It is the loss-side twin of square-root sampling
(`class_weight`, with `class_balance: 0`). It was the best configuration on cross-validation
(docs/experiments.md, 14) and is the final model's loss.

## Why a random crop split overstates accuracy

Splitting crops at random, rather than by board, puts crops of the same board, and in Graph-F other
captures of the very same component, on both sides. The held-out crops are then nearly copies of
training crops, so the score measures recognising parts already seen rather than identifying parts
on new boards. That is **leakage**. It is why validation here is always split by physical board,
and why a paper's accuracy on a random split is not comparable with ours: the same model scores
98.2% on a random split of Graph-F crops and 87-88% on boards it has never seen.

## Repeated captures of a board

Graph-F's 115 training graphs show only 49 board sides: 9 sides were captured 7 to 9 times, so they
supply about two thirds of Graph-F's training crops. Every capture of a side stays on the same side
of every split, so this is not leakage, but it tilts training toward those 9 boards.
`board_once: true` weights each crop by 1 / (captures of its side) so every side counts once in
total; `board_side()` in data.py decides which images are captures of the same side (`pcb_8f_cc_3`
and `pcb_8f_cc_5` are both `pcb_8f`; `ML450_Top1` and `ML450_Top2` are both `ML450_Top`).

## Choosing the final configuration

The rule was fixed before the last results came in, and `scripts/pick_final.py` applies it:

1. **Shortlist** every configuration whose 3-seed mean on the fixed 28-board split is within 0.015
   of the best. 0.015 is the size of the ranking error the fixed split was seen to make (it put
   EfficientNet 0.012 ahead of RegNet; cross-validation showed them tied), so anything inside it
   could be the best and anything outside has lost clearly.
2. **Cross-validate** each shortlisted configuration on the 5 board folds, so it is judged on all
   152 training boards.
3. **Pick** the highest 5-fold mean. The final run trains it on every training board, stops at the
   median of the folds' best epochs and uses the mean of their thresholds.

Everything runs as one HPC job, so the GPU is never released between steps (see hpc.md). The
candidates, both kinds of means and the choice go to `results/classification/final_choice.json`
(not kept in the repository, which keeps only what the assignment asks for); the numbers are in
docs/experiments.md, 14.

## A bigger backbone: ConvNeXt-Tiny

EfficientNet-B2 (1.9x B0's size) did no better, which suggested capacity was not the limit. But B2 is
the same design scaled up. **ConvNeXt** is a newer architecture: a plain convolutional network
redesigned with ideas from vision transformers (large 7x7 depthwise filters, LayerNorm instead of
BatchNorm, fewer activations), 82.5% on ImageNet for Tiny against 77.7% for B0. Its last layer sits in
`classifier[-1]` like EfficientNet's, so the same head swap works; it gets a smaller learning rate
(2e-4) because its pretrained weights are more finely tuned. It scored +0.025 on 5-fold
cross-validation, ahead on every fold, mostly through precision on rare classes.

Is it worth 6.9x the parameters? The efficiency term drops by 0.05 x log10(6.9) = 0.042 whatever the
class median, so ConvNeXt needs a cross-validation score above about 0.423 (EfficientNet's 0.406
scaled by 1.022/0.980). At 0.431 it clears that, but only by about 1.8% of S x E.
That is inside the 3% margin the plan set for preferring the smaller model, and smaller than either
model's spread across folds, so EfficientNet-B0 stays the final model.

## How many epochs, checked

Validation score rises for 10 to 16 epochs and then stays flat to epoch 30; training loss reaches
its floor (about 0.63; label smoothing keeps it from going lower) by epoch 15; validation loss stays
flat instead of climbing. So 30 epochs is not underfitting, and the mild overfitting after the peak
does not matter because the best validation epoch is kept.

## Learning rate, checked last

The learning rate sets the size of each weight update (classification.md, "Optimizer and
learning rate"). 5e-4 had been used throughout without being varied; Model 2's trials found
doubling its own helped, so the final configuration was rerun at half, double and 4x, by the
same kind of rule (steps in docs/experiments.md, 20; present-class averages):

| learning rate | fixed split, 3 seeds | 5-fold CV |
|---|---|---|
| 2.5e-4 | 0.474 | |
| 5e-4 (before) | 0.481 | 0.487 |
| **1e-3** | **0.495** | **0.495** |
| 2e-3 | 0.489 | not run |

The score rises up to 1e-3 and falls after: too small and 30 epochs move the weights too little,
too big and the early steps start to undo what ImageNet taught (4x peaks by epoch 9 to 13).
Double cleared the 0.005 margin on cross-validation, so it was adopted. The gain is small and
mostly from one fold, like relative size's, but unlike relative size it changes nothing at
inference, so there was no robustness cost to weigh against it. Its final run stops at epoch 24
with t* 0.24.

## The final model: every training board

Once the settings are fixed, the final model is trained once more on all 152 official training
boards, validation boards included, since more examples help the rare classes most (M 9 -> 14
crops). With no validation boards left, it cannot choose its own epoch or t*: `final: true`
stops at `stop_epoch` (the median best epoch of the validated runs, with the learning-rate
schedule still spanning the full length so it matches them step for step) and uses their
`threshold`. Its reported validation estimate is those validated runs. Test is still read once.

