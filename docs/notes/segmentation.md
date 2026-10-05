# Exercise 2: instance segmentation

## In short

We take a detector someone else already trained, swap its last layers for our 25 classes, and keep
training almost all of it on our board tiles, keeping the epoch that scores best on whole
validation boards.

1. **Start**: torchvision's Mask R-CNN v2 with COCO weights (trained on 118k photos to find,
   outline and name 80 kinds of objects).
2. **Swap the heads**: the box classifier and the mask predictor get 26 outputs (25 classes plus
   background). Backbone, feature pyramid and proposal network keep their COCO weights.
3. **Train almost everything**: 45.8M of 46.0M parameters (torchvision keeps the first, very
   generic backbone layers frozen). SGD with momentum 0.9 at lr 0.005, weight decay 1e-4, 300
   warmup steps then cosine decay over 12 epochs (36 for the final model), 4 tiles per step,
   bfloat16.
4. **Inputs**: 1024 px tiles at full resolution, with random flips and right-angle turns (the
   final model adds scale jitter +-25%, and draws tiles with rare classes more often).
5. **Loss**: the sum of Mask R-CNN's five losses; the mask loss skips Graph-W's box-only parts,
   so they teach where and what, but not shape (the final model uses their rectangles as masks
   instead, which scored better).
6. **Keep the best**: every 2 epochs the validation boards are predicted whole (tiled, predicted,
   stitched) and scored; the best epoch is kept and t* is chosen there.
7. **Choose the final model**: six changes are tried one at a time, the useful ones together,
   the best two get 5-fold cross-validation, two more rounds tune the winner, and it is
   retrained on every training board (segmentation_trials.md).

**Final model**: Graph-W's boxes used as masks + rare-class sampling + scale jitter +-25% + a
36-epoch schedule, retrained on all 152 training boards and stopped at epoch 28, t* 0.69; 45.8M
trainable parameters. 5-fold CV S_seg 0.308; on the fixed split 0.341 against the baseline's
0.283 (segmentation_trials.md, "What the trials found").

The rest of this file explains each training step, and what the inference script must rebuild.
What is tried on the way, and how the final model is chosen: segmentation_trials.md. How tile
predictions are joined back into whole boards: stitching.md.

Code: `src/segmentation/` (`model.py`, `data.py`, `infer.py`, `stitch.py`, `train.py`). Settings:
`segmentation.train` in `config.yml`.

## The model in code, and where the parameter count comes from

`src/segmentation/model.py`:

```python
model = maskrcnn_resnet50_fpn_v2(
    weights="DEFAULT",                    # COCO weights
    min_size=1024, max_size=1024,         # keep tiles at 1024 px (the default would shrink to 800)
    box_detections_per_img=300,           # up to 300 components per tile (default 100)
    box_score_thresh=0.05,                # drop detections under 0.05
)
heads = model.roi_heads
heads.box_predictor = FastRCNNPredictor(1024, 25 + 1)     # class scores and box adjustments
heads.mask_predictor = MaskRCNNPredictor(256, 256, 25 + 1) # one mask channel per class
```

COCO has 91 class slots, so the two predictors are replaced with ones for our 25 classes plus
background (class 0 in torchvision means "no component"):

| Predictor | COCO (91 classes) | Ours (26) |
|---|---|---|
| box: `cls_score` Linear(1024, n) + `bbox_pred` Linear(1024, 4n) | 466,375 | 133,250 |
| mask: ConvTranspose(256, 256) + Conv 1x1(256, n) | 285,787 | 269,082 |

The new predictors start random; the backbone, feature pyramid, proposal network and the rest of
the heads keep their COCO weights.

**Trainable vs total.** With pretrained weights, torchvision freezes the first backbone layers by
default (`trainable_backbone_layers=3` of 5): the stem convolution `conv1` and the first stage
`layer1` of the ResNet, 225,344 parameters of very generic edge and texture filters.

| | Parameters |
|---|---|
| total | 46,009,579 |
| frozen (ResNet `conv1` + `layer1`) | 225,344 |
| **trainable (P_i in the efficiency term)** | **45,784,235** |

The trainer counts them the same way as Model 1: `numel()` of every parameter, and of those with
`requires_grad` for the trainable count.

## What Mask R-CNN does with one tile

1. **Backbone** (ResNet-50): a CNN that turns the 1024 x 1024 tile into feature maps, grids of
   numbers describing what is where. Each step down halves the grid: 256, 128, 64, 32 cells.
2. **FPN** (feature pyramid network): mixes those maps so every scale gets both fine detail and
   big-picture meaning. Small components are found on the fine maps, big ones on the coarse maps.
3. **RPN** (region proposal network): at every grid cell it checks a few preset boxes
   (**anchors**, sizes 32 to 512 px) and scores "is there a component here?" (**objectness**),
   and how to nudge the box to fit. The best 2,000 or so become **proposals**.
4. **RoI heads** (RoI: region of interest). For each proposal, the features inside it are cut out
   at a fixed size (**RoI Align**), then:
   - the **box head** says which of the 25 classes (or background) it is, and refines the box;
   - the **mask head** predicts a 28 x 28 grid of "is this pixel part of the component?",
     which is stretched back over the box.
5. **Post-processing**: drop detections scoring under 0.05, remove near-duplicates of the same
   class (**NMS**, non-maximum suppression: of two boxes overlapping a lot, keep the higher
   score), keep at most 300 per tile.

We start from **COCO-pretrained** weights (trained on 118k everyday photos with 80 object types)
and replace the two last layers, class scores and masks, with new ones for our 25 classes.

## The five loss terms

Training adds up five losses, each teaching one part (all are reported per epoch):

| Term | Teaches |
|---|---|
| `loss_objectness` | RPN: is there a component at this anchor |
| `loss_rpn_box_reg` | RPN: how to move the anchor onto it |
| `loss_classifier` | box head: which class (cross-entropy, as in Exercise 1) |
| `loss_box_reg` | box head: final box adjustment |
| `loss_mask` | mask head: each pixel in or out (binary cross-entropy) |

## Graph-W: boxes but no masks (the gating)

Graph-W instances only have boxes. Pretending the box is the mask (`both_naive`) would teach the
mask head that components are rectangles. Instead (`both_mask_loss_gated`, the default) their mask
is filled with 255, meaning "unknown". Our `gated_maskrcnn_loss` replaces torchvision's mask loss
and skips every proposal matched to an unknown mask, so Graph-W still trains the first four terms
but never the mask. A test checks that on real masks it gives exactly torchvision's loss.
`graph_f_only` leaves Graph-W out entirely. The three are ablations.

## Data and augmentation

Training reads the saved tiles of the training boards (validation boards excluded), decodes each
instance's RLE mask, and applies one of the 8 flips and right-angle turns to the tile, its masks
and its boxes together (a test checks the boxes still match the masks). Tiles are loaded by 3
worker processes while the GPU trains, since decoding ~200 masks per tile takes CPU time.

## Optimizer and schedule

**SGD with momentum** (0.9): each step moves the weights against the gradient, and momentum keeps
part of the previous step's direction, which smooths the path. lr 0.005 is torchvision's
reference (0.02 for 16 images per step) scaled to our 4. Warmup over 300 steps, then cosine decay,
12 epochs. bfloat16 on the GPU, as in Exercise 1.

## Validation on whole boards, the checkpoint and t*

Every 2 epochs the validation boards are predicted exactly as test will be: the board image is
tiled on the fly (including empty tiles, which training mostly skips), every tile predicted, and
the pieces stitched (`infer.predict_board`). COCO evaluation against the board ground truth gives
S_seg at every threshold; the best validation S_seg picks the checkpoint, and t* is chosen on
validation. The test boards are then predicted and scored once, overall and per source.

**Validation loss**: Mask R-CNN only computes losses in training mode, which would also update
its BatchNorm statistics. So validation loss runs in training mode with every BatchNorm layer
switched to evaluation mode and no gradients.

## Mixed precision (bfloat16)

As in Model 1 (classification.md): the forward pass runs in bfloat16 on the GPU, the weights and
optimizer stay in 32-bit.

## Running a trial

```bash
mkdir -p logs
sbatch scripts/slurm/train_seg.sh --name maskrcnn_v2
sbatch scripts/slurm/train_seg.sh --name maskrcnn_v2_naive --set box_only_supervision=both_naive
sbatch scripts/slurm/seg_trials.sh     # every trial and the final model (segmentation_trials.md)
```

Both scripts first unpack the training tiles to the node's own disk (`stage_tiles.sh`; why: in
segmentation_trials.md). Each run writes `checkpoints/seg/<name>_s<seed>/best.pt` (`last.pt`
while it runs, for resuming), `results/segmentation/<name>_s<seed>/` (plots, overlays and the
resolved settings), and one row in `segmentation_stats.json`.

## For the inference script (to do)

`inference_segmentation.py` must rebuild every step below with no `src/` imports, as for Model 1.
Everything it needs is in `best_segment.ckpt` (weights, `threshold` t* = 0.69, `model`, and the
training `settings`: `min_score` 0.05, `detections_per_tile` 300, `tile` 1024, `overlap` 256,
`merge_iou` 0.5) and the code paths named here. The stub's CLI needs three changes: `--annotations`
optional (hidden boards may come without), `--nms-iou` replaced by the checkpoint's `merge_iou`
(the stitcher joins by mask IoU, not NMS), and `--classes` added.

1. **Model** (`model.py`, `build`): torchvision `maskrcnn_resnet50_fpn_v2(weights=None,
   weights_backbone=None, min_size=1024, max_size=1024, box_detections_per_img=300,
   box_score_thresh=<min_score>)`, box predictor `FastRCNNPredictor(1024, 26)` and mask predictor
   `MaskRCNNPredictor(256, 256, 26)`. Load `state_dict`; settings and t* are in the checkpoint.
   The final model trained with scale jitter (`max_size` 1280 in `build`), but a 1024 px tile is
   predicted at 1024 either way, so `max_size=1024` gives the same output.
2. **Tiles** (`src/data/tiles.py`, `tile_grid` and `cut_tile`): 1024 px tiles, 256 px overlap; per
   axis the starts go 0, 768, 1536, ... and the last tile is pulled back to end at the edge; a board
   smaller than a tile is padded with black. Images RGB, uint8 to float in [0, 1].
3. **Predict** (`infer.predict_board`): each tile's masks thresholded at 0.5; each becomes a piece
   cropped to its extent and placed on the board, with padding past the edge cut off
   (`stitch.piece`).
4. **Stitch** (`stitch.stitch`): two pieces from different tiles are one component when their masks
   have IoU >= 0.5 inside the strip their tiles share; joining is transitive (union-find); the
   joined mask is the union, class and score those of the most confident piece (stitching.md).
5. **Threshold**: keep components scoring at least t* (`threshold` in the checkpoint) for mask F1;
   AP and mAP are computed over all of them, as in training (`metrics.coco_eval`).
6. **Scores** (as the instructor confirmed, `metrics.segmentation_scores`): macro averages over
   the classes present in the given ground truth, or over a chosen list (`--classes`); S_seg
   with macro mask F1 at IoU 0.5 (micro reported beside it), with P, R and F1 also at IoU
   0.6, 0.7 and 0.95 (all ten COCO cutoffs in `metrics.json`); a `--threshold` option to
   score at another confidence than t*, since the instructor sets their own to check.
7. **Outputs** (assignment Sec. 7): each test board with translucent predicted masks (alpha 0.45,
   palette from the taxonomy, `viz.draw_masks`) to `results/segmentation/*.png`, at the top of
   that folder as the assignment names it; predictions as
   COCO RLE JSON (`stitch.to_rle`); `metrics.json` with AP50, mAP, mask F1, S_seg, overall, by
   IoU and per class; `--device` falling back to CPU. With no annotation file it still writes
   predictions and images, and skips the scores.
8. **Check**: on the official test split it must reproduce the final model's logged test numbers
   (S_seg 0.225, averaged over the 22 classes present in test) up to float noise (training ran
   the model in bfloat16).
9. **Run script**: `run_segmentation.sh` calls only this file, with the test split by default;
   paths can be given as arguments. `best_segment.ckpt` (184 MB) is not in the repository, so a
   missing checkpoint must stop with a message saying where it goes. Tested from a fresh clone in
   a clean environment before submission, with the runtime on CPU and GPU written in the README
   (the GPU scored the 57 test boards in 73 s during training).
