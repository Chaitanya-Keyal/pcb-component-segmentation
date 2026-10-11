"""Mask R-CNN v2 (torchvision, COCO weights) with new heads for the 25 classes.

Graph-W instances have a box but no pixel mask. Their mask is filled with UNKNOWN, and
the mask loss below skips every proposal whose target comes from such a mask, so those
instances still teach the box and class heads but never teach the mask head that
components are rectangles. Real masks only hold 0 and 1, so without UNKNOWN masks the
loss is exactly torchvision's own.

weight_classes() optionally weights the box head's class loss per class, as Model 1's
class-weighted loss does.
"""

import functools

import torch
import torch.nn.functional as F
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, roi_heads
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

from src.common.taxonomy import NUM_CLASSES

UNKNOWN = 255


def gated_maskrcnn_loss(mask_logits, proposals, gt_masks, gt_labels, mask_matched_idxs):
    """torchvision's mask loss, leaving out proposals matched to an UNKNOWN mask."""
    size = mask_logits.shape[-1]
    labels = torch.cat([lab[i] for lab, i in zip(gt_labels, mask_matched_idxs, strict=True)])
    targets = torch.cat(
        [
            roi_heads.project_masks_on_boxes(m, p, i, size)
            for m, p, i in zip(gt_masks, proposals, mask_matched_idxs, strict=True)
        ]
    )
    known = targets.flatten(1).amax(dim=1) <= 1
    if not known.any():
        return mask_logits.sum() * 0
    logits = mask_logits[torch.arange(len(labels), device=labels.device), labels]
    return F.binary_cross_entropy_with_logits(logits[known], targets[known])


def weighted_fastrcnn_loss(weight, class_logits, box_regression, labels, targets):
    """torchvision's box-head loss with each class's cross-entropy scaled by weight."""
    _, box_loss = torchvision_fastrcnn_loss(class_logits, box_regression, labels, targets)
    labels = torch.cat(labels)
    return F.cross_entropy(class_logits, labels, weight.to(class_logits.device)), box_loss


def weight_classes(weight):
    """From now on, weight the class loss by weight (26 values, background first)."""
    roi_heads.fastrcnn_loss = functools.partial(weighted_fastrcnn_loss, weight)


# RoIHeads.forward looks these names up in its module on every call.
torchvision_maskrcnn_loss = roi_heads.maskrcnn_loss
torchvision_fastrcnn_loss = roi_heads.fastrcnn_loss
roi_heads.maskrcnn_loss = gated_maskrcnn_loss


def train_sizes(jitter, tile=1024):
    """Tile sizes for scale jitter: tile * (1 - jitter) to tile * (1 + jitter) in five steps,
    multiples of 32, with tile last. Training draws one per batch (train.train_epoch);
    validation, test and inference always see tiles at tile px."""
    sizes = {round(tile * (1 + jitter * k / 2) / 32) * 32 for k in (-2, -1, 1, 2)}
    return [*sorted(sizes - {tile}), tile] if jitter else [tile]


def build(pretrained=True, detections_per_tile=300, min_score=0.05, scale_jitter=0.0, tile=1024):
    """Tiles go in at their own size, so small components are not shrunk further. With
    scale_jitter, training resizes each batch (masks and boxes with it) on the GPU, so the
    largest size is allowed here."""
    model = maskrcnn_resnet50_fpn_v2(
        weights="DEFAULT" if pretrained else None,
        weights_backbone=None,
        min_size=tile,
        max_size=max(train_sizes(scale_jitter, tile)),
        box_detections_per_img=detections_per_tile,
        box_score_thresh=min_score,
    )
    heads = model.roi_heads
    heads.box_predictor = FastRCNNPredictor(
        heads.box_predictor.cls_score.in_features,
        NUM_CLASSES + 1,  # + background
    )
    heads.mask_predictor = MaskRCNNPredictor(256, 256, NUM_CLASSES + 1)
    return model


def load(path, device="cuda", min_score=None):
    """A trained model from its best.pt, on device, with its saved settings and t*.
    min_score replaces the saved detection cutoff (scripts/check_min_score.py)."""
    saved = torch.load(path, map_location=device, weights_only=True)
    s = saved["settings"]
    cutoff = s["min_score"] if min_score is None else min_score
    model = build(False, s["detections_per_tile"], cutoff, tile=s["tile"])
    model.load_state_dict(saved["state_dict"])
    return model.to(device), saved
