# The Mask2Former

## In short

1. **What it predicts.** 100 learned "queries" each propose one component: a mask and a class
   (25 classes or "no object"). The same output gives instances (each kept query) and a
   semantic map (each pixel's score for a class is the sum over queries of class probability x
   mask probability; the best class is kept where its score passes a threshold).
2. **Three parts.** A backbone (EfficientNet-B0, 3.6M parameters, ImageNet weights) turns the
   tile into features at 1/4 to 1/32 resolution; the pixel decoder (6 layers of multi-scale
   deformable attention) mixes those scales; the transformer decoder (6 masked-attention
   layers) lets each query look only at the region its current mask covers, and refines it.
3. **Size.** 18.5M parameters, under the 19.5M that earns the full efficiency factor. A
   standard Mask2Former decoder alone is about 20M, so the backbone is small and the decoder
   keeps 6 of COCO's 9 layers.
4. **Pretrained start.** Everything but 134k parameters loads from the COCO Mask2Former
   (decoder) and ImageNet (backbone); only the input projections and the 25-class head start
   fresh.
5. **Training signal.** Each ground-truth component is matched to one query (Hungarian
   matching on a class + mask cost); matched queries learn its class and mask, the rest learn
   "no object". Every decoder layer is trained this way (deep supervision).
6. **Our change (the re-engineered mechanism).** Mask2Former scores masks on about 12,500
   sampled points per tile. A median component of ours would get about 22 of the uniform
   points, and 29% get fewer than 10, so their matching is mostly noise. We score every pixel of
   the 1/4-resolution mask instead ("dense"), with targets area-averaged so a part covering half
   a pixel counts 0.5. The ablation trains the same model with the original sampling.

Code: `src/instance/` (`model.py`, `loss.py`, `data.py`, `infer.py`, `train.py`) and
`src/semantic/infer.py`. Settings: `instance` in `config.yml`.

## The model in code

Hugging Face's `Mask2FormerForUniversalSegmentation`, built from a config:
- backbone: timm's EfficientNet-B0, its stages at strides 4, 8, 16 and 32 (24, 40, 112 and 320
  channels). With `mask_stride: 2` its stride-2 stage feeds an extra pixel-decoder level and the
  masks come out at 1/2 resolution (19.1M parameters).
- pixel decoder: 1x1 projections bring the three coarsest levels to 256 channels; 6 layers of
  multi-scale deformable attention (each position looks at a few learned offsets on every scale,
  Zhu et al., Deformable DETR) mix them; a lateral connection adds the stride-4 level, which
  becomes the "mask features" every mask is read from.
- transformer decoder: 100 queries, 256 channels; each layer does masked cross-attention (a
  query attends only where its previous mask is on), self-attention between queries, then a
  feed-forward block. After each layer, a query's mask = its embedding dotted with the mask
  features at every pixel, and its class = a linear layer over its embedding.

Where the parameters are (stride 4): backbone 3.6M, pixel decoder 5.2M, transformer decoder and
heads 9.7M.

## Matching and the loss

- Cost of assigning query q to component k: 2 x (minus q's probability of k's class) + 5 x
  (mask cross-entropy) + 5 x (dice loss), then the Hungarian algorithm picks the cheapest
  one-to-one assignment (`scipy.optimize.linear_sum_assignment`).
- Loss: cross-entropy of every query's class (unmatched ones should say "no object", weighted
  0.1 since they are most queries), plus, for matched queries, mask cross-entropy and dice (dice
  = 1 - 2|A n B| / (|A| + |B|): it rewards overlap whatever the size, so small parts are not
  drowned by background). Same weights: 2, 5, 5. Summed over all 7 predictions (the initial
  queries and each of the 6 layers).
- "points" vs "dense": where the two mask terms are evaluated (see In short). With both set to
  points our code gives exactly Hugging Face's loss (a test checks every term), so the baseline
  is the stock model.

## Data and augmentation

- Assignment I's 1024 px tiles (256 px overlap). Training shows a 768 px frame of each: a step
  on whole tiles took 1.08 s on our half of the GPU (6 hours for 40 epochs), a 768 px frame
  costs about half, and a component is only 40 to 60 px. Masks come at half the frame's
  resolution, area-averaged. Prediction still runs on whole 1024 px tiles.
- Masks: SAM's mask of every component's box (`masks: sam`), since the grading reference is
  made that way; or the annotations as they are (`masks: source`: Graph-F's human masks,
  Graph-W's boxes), the ablation. SAM's mask is only kept where it can be trusted: on Graph-W
  if it fits its box, on Graph-F if it overlaps the human mask with IoU >= 0.5 (assignment2.md).
  Two more label sources belong to the pilot of assignment2.md: `masks: samall` (SAM's mask
  of every box with no check against the human mask, as a teacher's pipeline has none) and
  `masks: teacher` (the instances a teacher copy predicts on the training boards).
- Zoom and angle: each tile is scaled by a factor drawn log-uniformly in [0.5, 2] (large-scale
  jitter, part of Mask2Former's recipe; the DSLR photos' scale is only known roughly), half of
  them are also turned by a random angle, and the result is placed at random in the 1024 px
  frame. Empty parts of the frame show a random backdrop 4 times in 5 (assignment2.md).
- Coarse detail: half the tiles are shrunk by 1 to 4x and enlarged back (the DSLR photos are
  about 3x coarser than the sources; assignment2.md).
- Flips and right-angle turns; colour (brightness, contrast, saturation, hue, slight blur) on the
  GPU.
- Repeat-factor sampling: tiles with rare classes are drawn more often (as in Assignment I).

## Optimiser and schedule

Mask2Former's own recipe: AdamW at lr 1e-4, weight decay 0.05 (none on norms, biases and
embeddings), the backbone at 0.1 x lr, a 250-step warmup then poly decay ((1 - step/total)^0.9),
gradient norm clipped to 0.01 over the whole model, bfloat16. Batch 8 tiles, 30 epochs.

The backbone's BatchNorm layers stay frozen (statistics and scale/shift), as in Mask2Former's
recipe for its ResNet backbones: 8 tiles per step, some mostly black padding, give noisy batch
statistics, and frozen layers behave the same in training and inference.

EMA: an exponential moving average of the weights (decay 0.999, ramped up over the first few
thousand steps) is what gets validated and kept; it smooths out the noise of the last steps.

## Choosing the checkpoint and the thresholds

Every 5 epochs from epoch 15 (so four times), the validation boards are predicted whole
(tiled, predicted, stitched) and scored with the Sec. 6 metrics, twice: sharp, and lowres
(turned, shrunk 3x and predicted enlarged, the DSLR condition; assignment2.md). The checkpoint
kept has the highest mean of 12 x C1 + 16 x C2 over the two, the weights the benchmark marks
give the two questions. The thresholds come from lowres: the instance one with the best
instance F1 (searched in 0.10 to 1.00, as Sec. 6 says), the semantic one with the best C1.

The final model is chosen by a rule fixed beforehand (`scripts/a2_runs.py`): the highest
validation score wins, but a run must beat the planned model by half a percent of the scale
(0.14 of 28) to replace it. The winner is trained again on every training board (validation
boards included), stopped at its best epoch, keeping every setting it differs in. This is done
once the planned model and its stock-loss ablation are validated, so a frozen model exists
early, and again after the last run.

The runs after that first choice each change one thing in the best run so far (dense matching
with the stock mask loss if the stock loss won, stride-2 masks, masks as annotated), so a
change is always tried on the model it would be added to. Each validated run's predictions on
the validation boards are also kept (`scripts/a2_valdump.py`): two runs can then be compared
board by board, and questions about a run answered on a CPU.

Freezing (`scripts/a2_freeze.py`) turns a final run into the two checkpoint files, with its
inference settings chosen by the same kind of rule on the lowres validation boards of the run
it repeats:
- the enlargement of a photo stays at the planned 3x unless another factor (1.5, 2, 4) scores
  better by the same margin;
- same-class mask NMS (IoU 0.5) stays off unless it scores better by that margin;
- the semantic map stays the model's own unless the map painted from the instances scores
  better by that margin;
- the two thresholds are the best ones under those settings.

A run with a longer schedule (45 epochs) was added at the end, once every run above had a
score: the planned model was still improving at epoch 30. It grows from the chosen run and
must beat it by the same band.

Once a model is frozen, later runs are compared the way it is used: a run's score is then the
mean of its sharp score and its lowres score with the boards enlarged by the frozen factor,
not by the planned 3x its own validation used (`scripts/a2_eval.py` scores it so right after it
is trained). The band applies to those scores, a run not scored that way is not a candidate,
and a second freeze starts from the frozen factor. This rule was fixed when the first freeze
chose 4x, before any later run had a score.

`best_instance.ckpt` and `best_semantic.ckpt` are one file written twice (one model answers
both questions): the weights, the model's settings, the inference settings, the thresholds and
the class names, so inference reads everything from the checkpoint.

## Inference

DSLR photos are enlarged first (`enlarge`). Then, per tile:
- instances: each query's top class, its mask (logits upsampled, probability > 0.5) and its score
  (class probability x mean mask probability inside the mask). Queries scoring under 0.05 are
  dropped, the rest are stitched across tiles as in Assignment I.
- semantic: per pixel and class, the sum over queries of class probability x mask probability
  (Mask2Former's own semantic inference); the best class and its score are kept. Where tiles
  overlap, a pixel comes from the tile it lies deepest in. The map keeps the class where the
  score passes the semantic threshold, and background (0) elsewhere, which also stands for
  "unknown": the model never invents a 26th class.
Both are mapped back to the photo's own pixels.
