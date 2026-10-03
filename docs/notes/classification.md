# Exercise 1: classification

## In short

We take a network someone else already trained, swap its last layer for our 25 classes, and keep
training the whole network on our component crops with a small learning rate, keeping the epoch
that scores best on validation.

1. **Start**: torchvision's EfficientNet-B0 with ImageNet weights (trained on 1.2M everyday photos,
   1,000 classes), so it already recognises edges, textures and shapes.
2. **Swap the head**: its last layer (1,280 features to 1,000 classes) is replaced by a new one
   (1,280 image features plus 32 box-size features to 25 classes). Only the new parts start random.
3. **Train everything, gently**: all 4.04M parameters, AdamW at lr 5e-4 (small, the pretrained
   weights only need adjusting), 1 warmup epoch then cosine decay over 30 epochs, weight decay
   0.05, batch 256, bfloat16.
4. **Inputs**: 128 px component crops enlarged to 224 px, with random right-angle turns, flips,
   brightness and contrast.
5. **Loss**: cross-entropy; class sampling and label smoothing are settled by ablation.
6. **Keep the best**: validation is scored after every epoch, the best epoch is kept and t* is
   chosen there. The final model repeats the recipe on all 152 training boards and stops at the
   epoch validation picked.

**Final model: EfficientNet-B0 with class-weighted loss** (4.0M parameters), 128 px crops shown at
224 px with the box size as an extra input, trained on all 152 training boards. A 7x bigger
ConvNeXt-Tiny was tried and was only 1.8% better on the grading criterion once its size is counted,
inside the plan's 3% tie margin, so the smaller model was kept (see "A bigger backbone" below).

The rest of this file explains each step and what the experiments showed.

Code: `src/classification/` (`data.py`, `models.py`, `train.py`). Settings: `classification.train`
and `classification.models` in `config.yml`.

## One training step, with shapes

1. **Data on the GPU.** All train crops are loaded once as a uint8 tensor of shape
   N x 3 x 64 x 64 (channels first, which is what PyTorch convolutions expect). 27,621 crops take
   about 340 MB, so there is no per-batch disk reading at all.
2. **Pick a batch** of 256 indices (see class balancing below). Result: 256 x 3 x 64 x 64.
3. **Scale to 0..1** by dividing by 255, then **augment** (below).
4. **Resize** to the model's input size: 64 for the small CNN, 128 for the pretrained ones.
5. **Normalise** each colour channel with ImageNet's mean and standard deviation, the input
   format the pretrained weights were trained on.
6. **Forward pass**: the model maps 256 x 3 x 128 x 128 to **logits**, 256 x 25. A logit is a raw
   score per class; higher means more likely. They are not probabilities yet.
7. **Loss**: cross-entropy between the logits and the true labels (a single number, below).
8. **Backward pass**: PyTorch computes the **gradient** of the loss with respect to every weight,
   i.e. which direction to nudge each weight to make the loss smaller.
9. **Optimizer step**: AdamW moves every weight a small step in that direction.

One **epoch** is enough batches to cover as many crops as the train split has (about 86 steps of
256 for 21,800 crops). After each epoch the model is scored on validation.

**How many epochs.** 30 for the pretrained models, which only adapt features they already have and
usually level off within 10 to 20. 60 for the small CNN, which starts from random weights and
keeps improving for longer. Training too long is safe, because the best validation epoch is kept.
Training too short shows up as a validation score still rising at the last epoch
(`score_per_epoch` in the stats row), and then the run is repeated with more epochs.

## Softmax and cross-entropy

**Softmax** turns 25 logits into 25 probabilities that sum to 1: exponentiate each, divide by the
total. Logits (2.0, 1.0, 0.1) become probabilities (0.66, 0.24, 0.10).

**Cross-entropy** is -log(probability given to the true class). If the true class got 0.66 the
loss is 0.42; if it got 0.10 the loss is 2.3; a confident right answer approaches 0. The batch
loss is the mean over the 256 crops. At the start, with 25 classes and random weights, every
class gets about 1/25, so the loss starts near -log(1/25) = 3.2.

**Label smoothing** (0.1): the target is 0.9 on the true class plus 0.1 spread over all 25,
instead of 1.0 on the true class. The model is never pushed to be infinitely sure, which
generalises better and keeps the probabilities meaningful for the threshold t.

## Optimizer and learning rate

- **Learning rate** (lr): how big each weight update is. Too big and training jumps around or
  blows up; too small and it barely moves. 5e-4 for fine-tuning pretrained models (their weights
  are already good, so small steps), 3e-3 for the small CNN trained from scratch.
- **AdamW**: the optimizer. Adam gives each weight its own step size, based on how large and
  how consistent its recent gradients were. The W is **weight decay** (0.05): every step also
  shrinks each weight slightly toward 0, which discourages relying on a few huge weights, a
  common sign of memorising the train set.
- **Schedule**: the lr rises linearly from 0 over the first epoch (**warmup**, so the randomly
  initialised new head does not wreck the pretrained weights with large early gradients), then
  follows a half cosine down to 0 by the last epoch (big steps early to make progress, small
  steps late to settle).

## Class imbalance and balanced sampling

The train split has 8,400 R crops and 9 M crops. Drawn uniformly, a batch of 256 has about 100 R
and a M crop once every 10 batches, so the model learns "guess R or C" and rare classes barely
move the loss. Macro F1 weights every class equally, so that behaviour scores badly.

Each crop is drawn with weight n_class ^ -b, where n_class is how many train crops its class has:

| b | Meaning | R share of draws | M share of draws |
|---|---|---|---|
| 0 | natural mix | 38% | 0.04% |
| 0.5 (default) | square-root balancing | 18% | 0.6% |
| 1 | every class equally | 4% | 4% |

b = 1 shows the 9 M crops as often as the 8,400 R crops, so the model sees the same few M crops
over and over and memorises them (**overfitting**: fitting the train set in a way that does not
carry over to new data). 0.5 is a common middle ground. b is an ablation.

## Augmentation

Random changes to each crop every time it is drawn, so the model never sees exactly the same
pixels twice and has to learn what actually identifies the class. Done on the GPU, per crop:

- **Rotation by 0, 90, 180 or 270 degrees** and a **horizontal flip**. Components sit on boards at
  any right angle and either way round, so the class does not change. Together these give all 8
  orientations of a square.
- **Brightness and contrast** each scaled by a random factor in 0.8..1.2, since photos and scans
  differ in lighting. No colour (hue) changes: Graph-F images are false-colour, so colour carries
  information.

Only training batches are augmented. Validation and test crops are scored as they are.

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
and never looks at test labels. It is part of prediction, so the standalone inference script does
it too, and it costs 8x the prediction time. It is kept only if it helps on validation.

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
see "The model in code" below). This experiment added a second version of the same information.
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
a plug at the board edge), so 50% margin is tried (crops files are named by size and margin,
e.g. `crops_train_128_pad50.npz`). EfficientNet-B2 (about 7.7M trainable parameters with our
head, 80.6% on ImageNet vs B0's 77.7%) tests whether more capacity helps enough to pay for the
efficiency term (about -1.4% for 1.9x the parameters).

## Weighting the loss instead of the sampling

Another way to handle rare classes: keep the natural mix of crops, but make mistakes on rare classes
cost more. **Class-weighted cross-entropy** multiplies each crop's loss by a weight for its class,
here n_class ^ -0.5 (scaled to average 1), so a mistake on a class with 9 crops counts about 30x
more than one on a class with 8,400. It is the loss-side twin of square-root sampling
(`class_weight`, with `class_balance: 0`). Tried as an ablation; see docs/experiments.md.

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
candidates, both kinds of means and the choice are written to
`results/classification/final_choice.json`.

## The model in code, and where the parameter count comes from

`src/classification/models.py`, for EfficientNet-B0 (MobileNet and RegNet work the same way).

**1. Load the pretrained network.**

```python
model = torchvision.models.efficientnet_b0(weights="DEFAULT")  # ImageNet weights
```

Its last layer is `model.classifier[-1] = Linear(1280, 1000)`: 1,280 features in, one score per
ImageNet class out, 1,280 x 1,000 weights + 1,000 biases = **1,281,000 parameters**.

**2. Remove that layer.**

```python
dim, model.classifier[-1] = model.classifier[-1].in_features, nn.Identity()
```

`nn.Identity()` passes its input straight through and has no parameters, so the network now ends in
the 1,280-number feature vector instead of 1,000 ImageNet scores (`dim` = 1,280). RegNet keeps its
last layer in `model.fc` instead, hence the `hasattr(model, "fc")` branch.

**3. Add our own parts on top** (the `Classifier` module):

```python
self.features = features  # the network from step 2
self.size = nn.Sequential(
    nn.BatchNorm1d(2), nn.Linear(2, 32), nn.ReLU()
)  # use_size only
self.head = nn.Linear(1280 + 32, 25)  # our 25 classes


def forward(self, x, size):
    f = self.features(x)  # (batch, 1280) image features
    f = torch.cat([f, self.size(size)], dim=1)  # (batch, 1312) with 32 size features
    return self.head(f)  # (batch, 25) class scores
```

The size branch turns the box's 2 log side lengths into 32 numbers: BatchNorm1d has 2 x 2 = 4
parameters, the Linear 2 x 32 + 32 = 96, so **100**. (With `relative_size`, 4 inputs: 168.) The new head: 1,312 x 25 + 25 = **32,825**.
Both start random; everything in `features` keeps its ImageNet weights.

**4. Count.**

```python
def count_params(model):
    params = list(model.parameters())
    return sum(p.numel() for p in params), sum(
        p.numel() for p in params if p.requires_grad
    )
```

`numel()` is the number of values in a weight tensor; `requires_grad` says whether training updates
it. Nothing is frozen, so total = trainable:

| Part | Parameters |
|---|---|
| EfficientNet-B0 features (ImageNet) | 4,007,548 |
| size branch | 100 |
| new head | 32,825 |
| **total, all trainable** | **4,040,473** |

EfficientNet-B0's published 5.3M includes the 1,281,000-parameter ImageNet layer removed in step 2.
The trainable count is P_i in the efficiency term. (With `head_only: true`, cRT, the features get
`requires_grad_(False)` so only the head trains; the count is taken before that, since every weight
was trained at some stage.)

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

## The final model: every training board

Once the settings are fixed, the final model is trained once more on all 152 official training
boards, validation boards included, since more examples help the rare classes most (M 9 -> 14
crops). With no validation boards left, it cannot choose its own epoch or t*: `final: true`
stops at `stop_epoch` (the median best epoch of the validated runs, with the learning-rate
schedule still spanning the full length so it matches them step for step) and uses their
`threshold`. Its reported validation estimate is those validated runs. Test is still read once.

## Kaggle as a second GPU

`scripts/kaggle/push.sh <username>` uploads the committed code as a private Kaggle dataset and
starts a kernel that builds the crops and runs `scripts/kaggle/jobs.txt` on a T4 GPU; `kaggle
kernels output` downloads the results, and `summarize_trials --merge` adds their rows to the log.
The T4 has no bfloat16, so there the trainer uses float16 with **loss scaling**: float16 cannot
hold very small numbers, so small gradients would round to 0; the loss is multiplied by a large
factor before the backward pass and the gradients divided back before the update.

## Mixed precision (bfloat16)

On the GPU the forward pass runs in bfloat16, a 16-bit number format, instead of 32-bit floats.
It is roughly twice as fast and uses half the memory, and bfloat16 keeps the same numeric range as
32-bit floats, so unlike older 16-bit training it needs no extra tricks. Weights and the optimizer
stay in 32-bit.

## Choosing the checkpoint and t*

After every epoch:

1. Predict probabilities for all validation crops (no augmentation).
2. Sweep t from 0 to 1 and take the best validation S_cls over t.
3. If that beats every earlier epoch, save the model as `best.pt`. Also save `last.pt` with the
   optimizer and schedule state, so a stopped job resumes from the next epoch.

After the last epoch, the best epoch is reloaded, t* is picked on validation and written into
`best.pt`, and only then is the test split read, once, and scored at that t*. Test scores never
feed back into any choice.

## Running a trial

```bash
mkdir -p logs
sbatch scripts/slurm/train_cls.sh --model efficientnet_b0
sbatch scripts/slurm/train_cls.sh --model small_cnn --name small_cnn_b1 --set class_balance=1
```

Each run writes `checkpoints/cls/<name>_s<seed>/` (best.pt, last.pt, and the val and test
probabilities), `results/classification/<name>_s<seed>/` (plots and the resolved settings), and one
row in `classification_stats.json`.

## For the inference script (to do)

`inference_classification.py` must rebuild every step below with no `src/` imports, or the model
sees different inputs than in training. Everything it needs is in `best_classification.ckpt`
and the code paths named here.

1. **Model** (`models.py`): torchvision `efficientnet_b0(weights=None)`, `classifier[-1]` replaced by
   `nn.Identity()`; a size branch `BatchNorm1d(2) -> Linear(2, 32) -> ReLU`; head
   `Linear(1280 + 32, 25)`. Load `state_dict` (keys `features.*`, `size.*`, `head.*`). No
   download: the ImageNet weights are inside the checkpoint.
2. **Crop** (`src/data/crops.py`, `crop_instance`): the box plus 15% of its width and height on
   each side, clipped at the image edge, scaled to fit 128 x 128 keeping the aspect ratio
   (`cv2.INTER_AREA` when shrinking, `INTER_LINEAR` when enlarging), centred on black. Images RGB.
3. **Input** (`data.prepare`): uint8 to float in [0, 1], bilinear resize to 224 x 224 with
   antialias, then ImageNet mean and std.
4. **Size** (`data.to_tensors`): `log(max(w, h))` and `log(min(w, h))` of the annotated box, sides
   clamped to at least 1 px.
5. **Predict**: softmax over the 25 logits; class id = argmax + 1. If the top probability is below
   t* (`threshold` in the checkpoint), the box gets no prediction, which counts as a miss in recall
   and is left out of precision (`metrics.classification_scores`).
6. **Outputs** (assignment Sec. 7): each test board with every box drawn in its predicted class's
   colour (`viz.draw_boxes`, palette from the taxonomy) to `results/classification/*.png`;
   `predictions.json`; `metrics.json` with macro and per-class P, R, F1 and S_cls; `--device`
   falling back to CPU.
7. **Check**: on the official test split it must reproduce this model's logged test numbers
   (S 0.435) up to float noise (training ran the model in bfloat16).

