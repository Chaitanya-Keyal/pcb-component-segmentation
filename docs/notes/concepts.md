# DL Assignment 1: concepts, step by step

Study notes: the concepts behind each step of the project, in the order we met them.
Not part of the submission (the final zip leaves docs/notes/ out).

---

## Step 0: the assignment itself

### The two tasks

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

### How marks work

- Performance marks are **relative**: your score divided by the best group's score. You cannot
  see other groups' numbers, so the goal is "as good as time allows", not a fixed target.
- **Efficiency term** E_i rewards fewer trainable parameters, but only by up to 10% either way.
  10x fewer parameters than the median gives +5%. So performance matters more than size.
- **Data ratio term** A_i penalises adding more than 1.5x the official training data from
  outside. We add none, so A_i = 1.
- About 9 of 30 marks (methodology, outputs, submission) come from being thorough, not from
  beating anyone.

### Metrics

- **Precision** = of the things the model called X, how many really were X.
  High precision = few false alarms.
- **Recall** = of the real X's, how many the model found. High recall = few misses.
- **F1** = harmonic mean of the two: 2PR / (P + R). Punishes being bad at either one.
- **Macro average** = compute the metric per class, then average the 25 numbers equally.
  A class with 37 examples counts as much as one with 12,000. This is why rare classes matter.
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

### Train, validation, test

- **Train**: what the model learns from.
- **Validation**: held out from train, used to make decisions (which model, which threshold,
  when to stop).
- **Test**: used exactly once at the end to report the final number.
- **Leakage** = letting test information influence any decision. It makes the test number
  meaningless, and here it voids the relative score. Rule: every choice is made on validation.

---

## Step 1: understanding the data

### Where the data came from

- GraphPCB's GitHub repo only has graph files (.pt). The actual images and annotations are in
  the Kaggle release, about 6 GB.
- Two datasets: **Graph-W** (47 boards, from WACV 2019) and **Graph-F** (162 boards, from FPIC).

### They are annotated completely differently

- **Graph-W**: XML files (PASCAL VOC format) with **boxes only**. No masks at all.
- **Graph-F**: colour-coded PNG masks where each class is one flat colour.

### Semantic mask vs instance mask

A Graph-F mask paints every resistor the same red. Two resistors that touch become one red blob.
That is a **semantic** mask. We need **instance** masks (each resistor separate), so we recover
them with **connected components**: every separate blob of one colour becomes one instance.
Weakness: two touching components of the same class merge into one.

### Label mapping

Both datasets use their own label names. Everything had to be mapped to the assignment's 25
classes.

- Graph-F: its 25 mask colours matched the FPIC palette exactly, a clean one-to-one mapping.
- Graph-W: 33 label types. 61.7% were not components at all (silkscreen text, bare pads), so they
  were marked **ignore/void** rather than invented into a 26th class. Some types were ambiguous
  ("connector" could be J, P or JP), so the designator (J5, P3, JP1) was used to decide.

### Validation of the mapping

Our counts matched the dataset authors' published counts exactly (e.g. 22,647 Graph-F train
instances). That is strong evidence the mapping and instance recovery are correct.

### Findings that shape everything

- Graph-W has no masks, so it cannot teach mask outlines.
- Six classes exist only in Graph-F.
- **Class imbalance**: resistors 12,626 instances, QA only 37.
- CRA, V and QA have **zero** test instances, which caps macro-F1 at 22/25 = 0.88 for everyone.

---

## Step 2 (partly done): preprocessing

### COCO format

The standard JSON format for "where are the objects in this image". Three lists that link by id:

- `categories`: the 25 classes
- `images`: one entry per board (filename, width, height)
- `annotations`: one entry per object, with `image_id`, `category_id`, `bbox` [x, y, w, h],
  `segmentation` (polygon outline) and `area`

We converted both datasets into it so every later step reads one format, and because
`pycocotools` computes AP and mAP directly from it.

### has_true_mask

Our own extra field. False for Graph-W (its "mask" is just the box rectangle), True for Graph-F.
Lets training use Graph-W boxes without teaching the model that components are rectangles.

### Mask loss gating

A segmentation model has several losses: one for the class, one for the box, one for the mask.
For Graph-W objects we keep the class and box losses but switch off the mask loss, because the
"mask" is fake. Graph-F objects train all three.

---

## Tools and infrastructure

### uv

Python package manager. `pyproject.toml` lists dependencies, `uv.lock` pins exact versions so
anyone gets the same environment. PyTorch is pinned to CPU builds locally because the GPU build
is about 6 GB.

### The HPC (Slurm)

- You log in to a **login node**. It has no GPU. Never train there.
- You submit a **job** with `sbatch`, describing what resources you need. **Slurm** queues it and
  runs it on a GPU node when resources free up.
- Our limits: half of one RTX Pro 6000 (shared via **MPS**, which splits one GPU between users),
  4 CPU cores, 80 GB RAM, one job at a time, max 2 days per job, default 30 minutes if you
  forget `--time`.
- `/scratch/csisdl_04` is large fast storage for data and checkpoints.
- The account is shared by all six of us: same Linux user, same key. File permissions protect us
  from other groups (our dirs are 700/750) but not from each other. So no personal credentials
  live on the HPC, the GitHub deploy key is read-only, and important checkpoints get copied off.

### CUDA, and why the PyTorch build matters

- **CUDA** is NVIDIA's layer that lets programs run maths on the GPU. PyTorch has to be compiled
  against a CUDA version, and that version has to support your GPU.
- Our GPU is a **Blackwell** (RTX PRO 6000), a new architecture. Only PyTorch builds for CUDA
  12.8 or newer know how to use it. An older build installs fine and then fails or silently runs
  on CPU.
- The **driver** on the machine sets the ceiling: driver 580 supports up to CUDA 13.0. We use
  the cu130 build, which also has the same PyTorch version (2.14) as the laptop CPU build, so a
  model behaves the same on both.

### What "half a GPU" means in practice (MPS)

MPS lets several jobs share one GPU. Ours is capped at:

- **50% of the compute units**: training runs roughly half as fast as on a whole GPU.
- **47 GB of GPU memory**: this limits **batch size**, the number of images processed together
  in one step. Bigger batches train faster and more stably but need more memory. 47 GB is
  generous for our models, so memory is not the constraint; compute and CPUs are.

### Checkpoints

A saved copy of the model's weights. Save regularly so a killed job can **resume**, and keep the
**best** one by validation score so a run that later gets worse does not lose the good version.

---

## Step 3: preprocessing (validation split, crops, tiles)

### Validation split: why grouping matters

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

### Stratification and its trade-off

- **Stratified** = making sure each class appears in val in roughly the right proportion.
- With few boards, a random 20% can easily miss rare classes entirely, so val cannot measure
  them. Our first attempt went the other way: it moved every CRA instance into val, leaving none
  to train on. Losing training data for a class is worse than not being able to measure it.
- Final rule: never take a class's last training examples, then cover as many classes as
  possible, then keep each class near 20%. Classes that live on a single board (CRA, V, BTN in
  Graph-F, S in Graph-W) stay train-only.

### Crops (Exercise 1 input)

The dataset does not contain separate component pictures. It has full board photos plus a list
of rectangles (class, x, y, width, height) saying where each component is. A crop is just those
pixels copied out. Graph-W gives the rectangles directly; for Graph-F we derived them from the
mask blobs (smallest box around each blob). See img/crop_example.jpg: left is the board with
three rectangles, right is what comes out.

We cut crops ourselves instead of downloading FPIC's ready-made ones so that every crop stays in
the same split (train or test) as its board.

- **Context padding**: cut the box plus 15% extra around it. The surroundings (pads, silkscreen
  label) help the model decide.
- **Letterboxing**: resize to fit 64x64 without stretching, fill the rest with black. Stretching
  would destroy the aspect ratio, which is informative (resistors are long, ICs are square).
- Q, RA, CR and CRA look nearly identical as crops (same small package). Expect the classifier
  to confuse them; the confusion matrix will show it.

### Tiles (Exercise 2 input)

- A board up to 8291x4968 cannot go through a model whole (memory, and small parts would shrink
  to nothing if resized). So it is cut into 1024x1024 **tiles**.
- **Overlap** (256 px): a component cut by a tile border appears whole in the neighbouring
  tile, so the model always sees some tile where it is complete.
- **Truncated instances**: the part of a component inside a tile is kept if big enough.
  `visible_fraction` records how much of it is visible. Later, **stitching** merges predictions
  from neighbouring tiles back into one per component, otherwise a component on a border counts
  twice.
- **Empty tiles** (no components) are mostly dropped from training, but 10% are kept as
  **negatives**, so the model also learns what "nothing here" looks like.
- **RLE (run-length encoding)**: a compact way to store a mask, e.g. "40 background pixels, 12
  mask pixels, 60 background...". COCO uses it for masks.

### Things the data does that the model will feel

- **Domain gap**: Graph-F images are colour-processed (HSI colour transform plus CLAHE contrast
  equalisation), so boards look green/purple/blue. Graph-W are normal photos. The model sees two
  "styles" of image. Colour augmentation helps it not rely on colour.
- **Missing labels**: Graph-F leaves many large components unlabelled. During training these act
  as "background", so the model learns to ignore some real components. During evaluation, a
  correct detection of one counts as a false positive. Every group has this; it lowers
  precision a bit for all.
- **Class V** exists only on one Graph-F board, and there it marks a connector, not a vacuum
  tube. It will not generalise, and it has no test instances anyway.

---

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

Gmail attachments cap at 25 MB and the checkpoints go inside the zip (Mask R-CNN is about 170 MB).
Decision: if the zip is too big, submit it as a Google Drive link. Model choice stays based on
performance, not file size.

---

## Foundations: deep learning, CNNs, R-CNN

### Deep learning vs computer vision

- **Computer vision** is the problem: making computers understand images.
- **Deep learning** is the technique: neural networks with many layers that learn from labelled
  examples instead of hand-written rules.
- This assignment is deep learning applied to computer vision.
- Before about 2012, vision was hand-engineered ("find two silver rectangles at the ends, it's a
  resistor"). Deep learning replaced writing those rules with learning them: show thousands of
  labelled examples, and the network adjusts millions of weights until its predictions match.

### How a network learns (the training loop)

1. Feed a batch of images, get predictions.
2. **Loss** = a number measuring how wrong the predictions are.
3. **Backpropagation** works out how much each weight contributed to the loss.
4. The **optimizer** nudges every weight a little in the direction that lowers the loss.
5. Repeat over all the data many times (**epochs**). Check validation after each epoch; keep the
   best checkpoint.

### CNN (convolutional neural network): Model 1

- Built from **filters**: tiny learned grids (e.g. 3x3) that slide over the image and respond
  where they match a pattern.
- Early layers learn edges and colours, middle layers shapes (pads, legs), deep layers whole
  parts. Between layers the image is shrunk, so later filters see larger areas.
- For a 64x64 crop: 64x64x3 -> 32x32x32 -> 16x16x64 -> 8x8x128 -> averaged to 128 numbers ->
  25 class scores. Highest score is the prediction.
- Sliding filters reuse the same weights everywhere, since a resistor looks the same wherever it
  is. Far fewer weights than looking at every pixel separately.

### Pretrained and fine-tuning

A **pretrained** network has already learned general image features from millions of photos.
**Fine-tuning** means continuing to train it on our data, so it adapts those features to PCB
components. Usually beats training from scratch when data is limited. Allowed by the
assignment if disclosed.

### R-CNN family: Model 2

- A plain CNN says what one image is. Detection needs where all the objects are.
- **R-CNN**: propose candidate rectangles, run a CNN on each. Slow.
- **Faster R-CNN**: run the CNN once over the whole image (the **backbone**), a small network
  proposes rectangles on its output, then per rectangle two **heads** predict the class and
  refine the rectangle.
- **Mask R-CNN**: adds a third head that predicts which pixels inside each rectangle belong to
  the object. That gives instance masks.
- For Graph-W components we train the class and rectangle heads but skip the mask head, since
  there is no true outline.
- **YOLO** does it all in one pass: faster and smaller, usually slightly worse on tiny objects.

---

## Step 4: verifying the data before training

A bug in the data poisons every model trained on it, and the model's numbers will not tell you:
it will happily learn from wrong labels and report a plausible score. So before training,
`scripts/check_data.py` asserts the rules everything depends on:

- counts match the validated totals (33,445 components)
- no image is in both train and test; validation is inside train and shares no physical board
- one crop per component, with the right label, none blank
- every tile mask is valid, keeps its class, and every component is fully covered by tiles

Plus looking at overlays on test boards from both datasets. The test-board overlays also
confirmed the missing-label issue: on Graph-F boards, transistors and some other parts are
visible but unlabelled.

A **Slurm job** is a request to the HPC scheduler to run a script with given resources (CPUs,
GPU share, memory, time limit) on a compute node. `srun` waits for the result; `sbatch` submits
it to run on its own, even after you log out.

---

## HPC rules (from the Sharanga usage policy and FAQs)

- **No code on the login node**: "Codes running on login nodes will be terminated automatically."
  Installing packages and transferring files are fine there; anything that computes goes
  through Slurm. This is why the first dataset download died.
- **GPU jobs: 12 hours max** by policy (Slurm itself would allow 2 days). Training must save
  checkpoints and resume.
- **/home**: 40 GiB, backed up daily, kept 30 days. Check with `usertools quota info`.
- **/scratch**: unlimited but deleted 15 days after last modification, no backups.
- CPU jobs use at least 4 cores, in multiples of 4.
- No Docker (Apptainer instead), no GUI or X forwarding to compute nodes.
- Acknowledgement text if HPC use is cited: "The authors gratefully acknowledge the computing
  time provided on the high performance computing facility, Sharanga, at the Birla Institute of
  Technology and Science - Pilani, Hyderabad Campus."

---

## The exact grading metrics

### Exercise 1

S_cls = 0.20 * P_macro + 0.20 * R_macro + 0.60 * F1_macro

- Per class: precision (of what was called X, how much was X), recall (of the real X, how
  much was found), F1 = 2PR / (P + R).
- Macro: average over the 25 classes equally, so a 37-example class counts as much as a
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
- Mask F1: F1 at the threshold chosen on validation, IoU >= 0.5.
- Implications: outline precision matters most (Mask R-CNN's 28x28 mask grid is coarse for big
  parts, worth an ablation), and stitching mistakes are expensive.

### From score to marks

U = S * E * A (E efficiency +/-10%, A = 1 for no extra data).
Marks = 8 * U / best group's U (Ex. 1), 10 * U / best group's U (Ex. 2).
Example: best group U = 0.80, ours 0.72: 8 * 0.72 / 0.80 = 7.2 of 8.

### What "maximise" is allowed to mean

Anything decided on validation: pretrained models, bigger models if they score better,
augmentation, rare-class handling, test-time augmentation, retraining on train + val at the
end, tuning. Never: using test labels for any decision, editing test annotations, or reporting
only the favourable part of the test split. Leakage voids the whole relative score.

---

## Choosing starting models (evidence, then validation decides)

Benchmark scores are on everyday photos, not PCBs, so they shortlist candidates; validation
picks the winner.

### Why a from-scratch Model 1 is a real contender

- Pretrained classifiers were trained on 224x224 photos and shrink images 32x internally; a
  64x64 crop becomes a 2x2 grid. Using them well means enlarging crops to 128-224 px.
- A small CNN (~0.2M params) vs MobileNetV3-Small (2.5M): 10x fewer params is worth +5% on the
  final score. If it gets close in accuracy, it wins.

### Model 1 shortlist (torchvision, ImageNet top-1)

| Model | Params | Top-1 |
|---|---|---|
| small CNN from scratch | ~0.2M | - |
| MobileNetV3-Small | 2.5M | 67.7% |
| RegNetY-400MF | 4.3M | 75.8% |
| EfficientNet-B0 | 5.3M | 77.7% |
ResNet18 dropped: 11.7M params and only 69.8%.

### Model 2 shortlist (COCO mask AP)

| Model | Params | Mask AP |
|---|---|---|
| Mask R-CNN (original) | 44.4M | 34.6 |
| Mask R-CNN v2 | 46.4M | 41.8 |
| YOLO26s-seg | 10.4M | 40.0 |
| YOLO26m-seg | 23.6M | 44.1 |

- Use Mask R-CNN v2, not the original: +7 mask AP.
- Torchvision has no pretrained small-backbone Mask R-CNN, so that trial is dropped.
- YOLO26m beats Mask R-CNN v2 at half the params. Caveat: its built-in training loop makes the
  Graph-W mask-loss switch hard, so for YOLO Graph-W is either left out or its rectangles are
  used as outlines. Ultralytics is AGPL-3.0; cite it.

**Freezing**: keeping a pretrained model's early layers fixed and training only later ones.
Fewer trainable parameters improves the efficiency term, maybe at some accuracy cost.

---

## The PcbSegClassNet paper (the assignment's reference)

Makwana et al., 2023, Expert Systems with Applications. Full text was not accessible (paywall,
403); this is from the abstract and their public code (github.com/CandleLabAI/PCBSegClassNet).

- Segmentation: **semantic** (which class is each pixel) on whole FPIC boards, 96.3% Dice.
  Not instance segmentation, so it does not fit our Exercise 2.
- Classification: same 25 classes, component crops, 95.2% accuracy. Small custom CNN
  (lightweight separable convolutions, 16-96 filters, a texture-attention block, then
  pool -> 128 -> 25). Crops enlarged to 512x512, plain cross-entropy, no class-imbalance
  handling, best model chosen by accuracy.
- Their number is not comparable to ours: random crop split (same board in train and test),
  accuracy instead of macro-F1, and no Graph-W photos.
- Takeaways: small custom CNNs work on these crops; enlarging crops helps; imbalance handling
  is where we can do better.
- We are not implementing it. It is cited because FPIC-component and the 25-class taxonomy come
  from it. Their code is TensorFlow; we do not copy it.

## Rule for picking the winning model

Marks depend on score x efficiency, E = 1 + 0.05 * log10(P_med / P). So a model with 10x more
trainable parameters loses about 5% on E. A bigger model wins only if its validation score is
higher by more than about 5% (relative) per 10x parameters. Every candidate is trained; the rule
picks the winner.
