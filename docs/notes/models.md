# Deep learning and model choice

## In short

A network learns by repeatedly predicting, measuring its error (the loss) and nudging its
weights to reduce it. Model 1 is a CNN classifier; Model 2 is Mask R-CNN, which proposes regions,
then classifies, boxes and outlines each one. Both start from pretrained weights and are
fine-tuned. Published benchmarks only shortlist candidates; validation picks the winner, and a
bigger model has to earn its size because the grade counts parameters.

## Deep learning vs computer vision

- **Computer vision** is the problem: making computers understand images.
- **Deep learning** is the technique: neural networks with many layers that learn from labelled
  examples instead of hand-written rules.
- This assignment is deep learning applied to computer vision.
- Before about 2012, vision was hand-engineered ("find two silver rectangles at the ends, it's a
  resistor"). Deep learning replaced writing those rules with learning them: show thousands of
  labelled examples, and the network adjusts millions of weights until its predictions match.

## How a network learns (the training loop)

1. Feed a batch of images, get predictions.
2. **Loss** = a number measuring how wrong the predictions are.
3. **Backpropagation** works out how much each weight contributed to the loss.
4. The **optimizer** nudges every weight a little in the direction that lowers the loss.
5. Repeat over all the data many times (**epochs**). Check validation after each epoch; keep the
   best checkpoint.

## CNN (convolutional neural network): Model 1

- Built from **filters**: tiny learned grids (e.g. 3x3) that slide over the image and respond
  where they match a pattern.
- Early layers learn edges and colors, middle layers shapes (pads, legs), deep layers whole
  parts. Between layers the image is shrunk, so later filters see larger areas.
- For a 64x64 crop: 64x64x3 -> 32x32x32 -> 16x16x64 -> 8x8x128 -> averaged to 128 numbers ->
  25 class scores. Highest score is the prediction.
- Sliding filters reuse the same weights everywhere, since a resistor looks the same wherever it
  is. Far fewer weights than looking at every pixel separately.

## Pretrained and fine-tuning

A **pretrained** network has already learned general image features from millions of photos.
**Fine-tuning** means continuing to train it on our data, so it adapts those features to PCB
components. Usually beats training from scratch when data is limited. Allowed by the
assignment if disclosed.

## R-CNN family: Model 2

- A plain CNN says what one image is. Detection needs where all the objects are.
- **R-CNN**: propose candidate rectangles, run a CNN on each. Slow.
- **Faster R-CNN**: run the CNN once over the whole image (the **backbone**), a small network
  proposes rectangles on its output, then per rectangle two **heads** predict the class and
  refine the rectangle.
- **Mask R-CNN**: adds a third head that predicts which pixels inside each rectangle belong to
  the object. That gives instance masks.
- For Graph-W components the default trains the class and rectangle heads but skips the mask
  head, since there is no true outline; the final model instead uses their rectangles as masks,
  which scored better because Graph-W's test parts are scored as rectangles too.
- **YOLO** does it all in one pass: faster and smaller, usually slightly worse on tiny objects.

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
- In the end YOLO was not trained: once the trials showed most of the lost score is naming
  look-alike parts, which a different detector does not target, its expected gain was small and
  uncertain for the work and a new inference dependency (docs/experiments.md, Exercise 2).

**Freezing**: keeping a pretrained model's early layers fixed and training only later ones.
Fewer trainable parameters improves the efficiency term, maybe at some accuracy cost.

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
picks the winner, preferring the smaller model when S x E is within about 3% (the plan's tie
margin; this kept EfficientNet-B0 over ConvNeXt-Tiny, docs/experiments.md 17).
