# Exercise 1: classification

## In short

We take a network someone else already trained, swap its last layer for our 25 classes, and keep
training the whole network on our component crops with a small learning rate, keeping the epoch
that scores best on validation.

1. **Start**: torchvision's EfficientNet-B0 with ImageNet weights (trained on 1.2M everyday photos,
   1,000 classes), so it already recognises edges, textures and shapes.
2. **Swap the head**: its last layer (1,280 features to 1,000 classes) is replaced by a new one
   (1,280 image features plus 32 box-size features to 25 classes). Only the new parts start random.
3. **Train everything, gently**: all 4.04M parameters, AdamW at lr 1e-3 for the final model
   (small, the pretrained weights only need adjusting; double the 5e-4 used in the trials, which a
   last check found better), 1 warmup epoch then cosine decay over 30 epochs, weight decay 0.05,
   batch 256, bfloat16.
4. **Inputs**: 128 px component crops enlarged to 224 px, with random right-angle turns, flips,
   brightness and contrast.
5. **Loss**: cross-entropy with each class weighted by n^-0.5 and label smoothing 0.1, crops
   drawn in their natural mix; the alternatives were settled by ablation.
6. **Keep the best**: validation is scored after every epoch, the best epoch is kept and t* is
   chosen there. The final model repeats the recipe on all 152 training boards and stops at the
   epoch validation picked.

**Final model**: EfficientNet-B0 with class-weighted loss, 128 px crops shown at 224 px with the
box size as an extra input, learning rate 1e-3, retrained on all 152 training boards and stopped
at epoch 24, t* 0.24; 4.04M trainable parameters. 5-fold CV S_cls 0.495. A 7x bigger
ConvNeXt-Tiny was tried and was only 1.8% better on the grading criterion once its size is
counted, inside the plan's 3% tie margin, so the smaller model was kept (classification_trials.md,
"A bigger backbone").

The rest of this file explains each training step, and what the inference script rebuilds.
What was tried on the way, and how the final model was chosen: classification_trials.md.

Code: `src/classification/` (`data.py`, `models.py`, `train.py`). Settings: `classification.train`
and `classification.models` in `config.yml`.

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

## One training step, with shapes

1. **Data on the GPU.** All train crops are loaded once as a uint8 tensor of shape
   N x 3 x 128 x 128 (channels first, which is what PyTorch convolutions expect; the trials also
   used 64 px crops). 27,621 crops take about 1.4 GB at 128 px, so there is no per-batch disk
   reading at all.
2. **Pick a batch** of 256 indices (see class balancing below). Result: 256 x 3 x 128 x 128.
3. **Scale to 0..1** by dividing by 255, then **augment** (below).
4. **Resize** to the model's input size: 224 px for the final model (64 for the small CNN).
5. **Normalise** each color channel with ImageNet's mean and standard deviation, the input
   format the pretrained weights were trained on.
6. **Forward pass**: the model maps 256 x 3 x 224 x 224 to **logits**, 256 x 25. A logit is a raw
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
  blows up; too small and it barely moves. 5e-4 for fine-tuning pretrained models in the trials
  (their weights are already good, so small steps), 3e-3 for the small CNN trained from scratch.
  The final model uses 1e-3: a last check of half, double and 4x found double best
  (classification_trials.md, "Learning rate, checked last").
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
| 0.5 (config default) | square-root balancing | 18% | 0.6% |
| 1 | every class equally | 4% | 4% |

b = 1 shows the 9 M crops as often as the 8,400 R crops, so the model sees the same few M crops
over and over and memorises them (**overfitting**: fitting the train set in a way that does not
carry over to new data). 0.5 is a common middle ground. b is an ablation; the final model keeps
the natural mix (b = 0) and weights the loss instead: each class's cross-entropy is scaled by
n_class^-0.5, so rare classes count more without their few crops being repeated
(classification_trials.md, "Weighting the loss instead of the sampling").

## Augmentation

Random changes to each crop every time it is drawn, so the model never sees exactly the same
pixels twice and has to learn what actually identifies the class. Done on the GPU, per crop:

- **Rotation by 0, 90, 180 or 270 degrees** and a **horizontal flip**. Components sit on boards at
  any right angle and either way round, so the class does not change. Together these give all 8
  orientations of a square.
- **Brightness and contrast** each scaled by a random factor in 0.8..1.2, since photos and scans
  differ in lighting. No color (hue) changes: Graph-F images are false-color, so color carries
  information.

Only training batches are augmented. Validation and test crops are scored as they are.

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

## The inference script

`inference_classification.py` rebuilds every step below with no `src/` imports (the assignment
allows only external packages), so the model sees the same inputs as in training;
`tests/test_inference.py` checks its copies against the code named here. Everything it needs is
in `best_classification.ckpt` (weights, `threshold` t* = 0.24, `model`, `input_size`, the
training `settings`).

**Input**: an image folder and a COCO annotation file with the boxes, since this task is given
the boxes and never finds parts. Category ids are optional: without them, or with `--no-eval`,
it predicts and draws only, so it works on the instructor's hidden boards.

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
   t* (`threshold` in the checkpoint, or `--threshold`, since the instructor checks at their own),
   the box gets no prediction, which counts as a miss in recall and is left out of precision
   (`metrics.classification_scores`).
6. **Outputs** (assignment Sec. 7): each test board with every box drawn in its predicted class's
   color (`viz.draw_boxes`, palette from the taxonomy) to `results/classification/*.png`, at the
   top of that folder as the assignment names it; `predictions.json`; `metrics.json` with macro
   and per-class P, R, F1 and S_cls; `--device` falling back to CPU when CUDA is missing.
7. **Check** (`scripts/slurm/inference_check.sh`, on the GPU): on the official test split it
   gives S 0.4895 (P 0.5239, R 0.4714, F1 0.4841, accuracy 89.25%) against the logged 0.4887
   (0.5230, 0.4709, 0.4832, 89.18%), averaged over the 22 classes present. 4 of 5,824 boxes
   change their top class: the forward pass runs in bfloat16, whose rounding depends on how
   crops are batched (per board here, 1,024 at a time in training). The averages run over the
   classes present in the given ground truth, or over `--classes`, as the instructor asked.
   3.4 minutes for the 57 test boards, most of it reading the board images.
8. **Run script**: `run_classification.sh` calls only this file, with the test split by default
   (images `data/raw/graphpcb/GraphPCB`, boxes `data/interim/combined_test.json`); paths can be
   given as arguments, with options after them.

