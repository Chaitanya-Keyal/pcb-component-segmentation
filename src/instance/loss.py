"""Mask2Former's set loss, with the mask terms on sampled points or on every pixel.

Training first matches each ground-truth component to one query (the Hungarian algorithm on a
cost made of the class probability and two mask terms), then trains the matched queries to
predict that component's class and mask, and every unmatched query to predict "no object". This
repeats for the prediction of every decoder layer (deep supervision). Loss weights are the
paper's: class 2, mask cross-entropy 5, dice 5, and 0.1 for "no object" in the class loss.

Mask2Former computes both the matching cost and the mask losses on sampled points, 12,544 per
mask: the cost on points drawn uniformly over the image, the loss mostly on the points where the
prediction is least certain (PointRend's importance sampling). That keeps COCO training cheap,
but a PCB tile is mostly background around many small parts: uniform sampling puts a median of
about 22 points on a component of our training set, and fewer than 10 on 29% of them, so their
matching cost is largely noise.

match and loss select each part separately:
    "points"  the original sampling (match: uniform; loss: 3/4 most uncertain, 1/4 uniform)
    "dense"   every pixel of the predicted mask; targets are area-averaged to its resolution,
              so a part covering half a mask pixel counts as 0.5 there instead of vanishing
With both set to "points" this is exactly Hugging Face's Mask2FormerLoss (tests check it).
"""

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn
from transformers.models.mask2former.modeling_mask2former import sample_point

MODES = ("points", "dense")


def pair_bce(logits, targets):
    """Mean binary cross-entropy of every prediction (rows of logits) against every target
    (rows of targets), as a (predictions x targets) matrix. Soft targets are fine."""
    pos = F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits), reduction="none")
    neg = F.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits), reduction="none")
    n = logits.shape[1]
    return (pos / n) @ targets.T + (neg / n) @ (1 - targets).T


def pair_dice(logits, targets):
    probs = logits.sigmoid()
    numerator = 2 * probs @ targets.T
    denominator = probs.sum(-1)[:, None] + targets.sum(-1)[None, :]
    return 1 - (numerator + 1) / (denominator + 1)


def bce(logits, targets, n_masks):
    return (
        F.binary_cross_entropy_with_logits(logits, targets, reduction="none").mean(1).sum()
        / n_masks
    )


def dice(logits, targets, n_masks):
    probs = logits.sigmoid()
    numerator = 2 * (probs * targets).sum(-1)
    denominator = probs.sum(-1) + targets.sum(-1)
    return (1 - (numerator + 1) / (denominator + 1)).sum() / n_masks


def to_size(masks, size):
    """Masks (N x H x W) area-averaged down to size; unchanged if already that size."""
    if masks.shape[-2:] == size:
        return masks
    return F.interpolate(masks[:, None], size=size, mode="area")[:, 0]


class Criterion(nn.Module):
    def __init__(self, num_classes, match="dense", loss="dense", no_object=0.1, points=12544):
        super().__init__()
        if match not in MODES or loss not in MODES:
            raise ValueError(f"match and loss must each be one of {MODES}")
        self.num_classes, self.match_mode, self.loss_mode = num_classes, match, loss
        self.points = points
        self.weights = {"loss_cross_entropy": 2.0, "loss_mask": 5.0, "loss_dice": 5.0}
        empty = torch.ones(num_classes + 1)
        empty[-1] = no_object
        self.register_buffer("empty_weight", empty)

    @torch.no_grad()
    def match(self, class_logits, mask_logits, targets):
        """Per image, (query indices, target indices) of the cheapest one-to-one assignment."""
        out = []
        for cls, masks, t in zip(class_logits, mask_logits, targets, strict=True):
            labels, target = t["labels"], t["masks"].float()
            if self.match_mode == "points":  # drawn even for an empty tile, as the original does
                coords = torch.rand(1, self.points, 2, device=masks.device)
            if not len(labels):
                out.append((torch.zeros(0, dtype=torch.int64), torch.zeros(0, dtype=torch.int64)))
                continue
            masks = masks.float()
            if self.match_mode == "dense":
                pred = masks.flatten(1)
                target = to_size(target, masks.shape[-2:]).flatten(1)
            else:
                pred = sample_point(
                    masks[:, None], coords.repeat(len(masks), 1, 1), align_corners=False
                )
                target = sample_point(
                    target[:, None], coords.repeat(len(target), 1, 1), align_corners=False
                )
                pred, target = pred[:, 0], target[:, 0]
            cost = (
                self.weights["loss_mask"] * pair_bce(pred, target)
                + self.weights["loss_cross_entropy"] * -cls.float().softmax(-1)[:, labels]
                + self.weights["loss_dice"] * pair_dice(pred, target)
            )
            cost = torch.nan_to_num(cost, nan=1e8, posinf=1e8, neginf=1e8)
            q, k = linear_sum_assignment(cost.cpu())
            out.append(
                (torch.as_tensor(q, dtype=torch.int64), torch.as_tensor(k, dtype=torch.int64))
            )
        return out

    def loss_labels(self, class_logits, targets, indices):
        target = torch.full(class_logits.shape[:2], self.num_classes, device=class_logits.device)
        for b, ((q, k), t) in enumerate(zip(indices, targets, strict=True)):
            target[b, q] = t["labels"][k]
        return F.cross_entropy(class_logits.float().transpose(1, 2), target, self.empty_weight)

    def loss_masks(self, mask_logits, targets, indices, n_masks):
        batch = torch.cat([torch.full_like(q, b) for b, (q, _) in enumerate(indices)])
        pred = mask_logits[batch, torch.cat([q for q, _ in indices])].float()
        if not len(pred):  # no components in the whole batch: keep the graph, add nothing
            zero = mask_logits.sum() * 0
            return zero, zero
        target = torch.cat([t["masks"][k] for t, (_, k) in zip(targets, indices, strict=True)])
        target = target.float()
        if self.loss_mode == "dense":
            pred, target = pred.flatten(1), to_size(target, pred.shape[-2:]).flatten(1)
        else:
            with torch.no_grad():
                coords = uncertain_points(pred[:, None], self.points)
                target = sample_point(target[:, None], coords, align_corners=False)[:, 0]
            pred = sample_point(pred[:, None], coords, align_corners=False)[:, 0]
        return bce(pred, target, n_masks), dice(pred, target, n_masks)

    def forward(self, layers, targets):
        """layers: (class logits, mask logits) per decoder layer, the last one first (the order
        Hugging Face's loss draws its random points in). targets: per image, labels (N,) in
        0..num_classes-1 and masks (N x H x W) in [0, 1]. Returns the weighted total and its
        terms per layer."""
        n_masks = max(sum(len(t["labels"]) for t in targets), 1)
        terms = {}
        for i, (class_logits, mask_logits) in enumerate(layers):
            indices = self.match(class_logits, mask_logits, targets)
            mask, dice_ = self.loss_masks(mask_logits, targets, indices, n_masks)
            suffix = "" if i == 0 else f"_{i - 1}"
            terms[f"loss_mask{suffix}"] = mask
            terms[f"loss_dice{suffix}"] = dice_
            terms[f"loss_cross_entropy{suffix}"] = self.loss_labels(class_logits, targets, indices)
        total = sum(self.weights[k.rstrip("_0123456789")] * v for k, v in terms.items())
        return total, terms


def uncertain_points(logits, n, oversample=3.0, importance=0.75):
    """Mask2Former's training points per mask: of 3n uniform candidates the 0.75n with logits
    nearest 0 (the least certain), plus 0.25n fresh uniform points."""
    candidates = torch.rand(len(logits), int(n * oversample), 2, device=logits.device)
    uncertainty = -sample_point(logits, candidates, align_corners=False)[:, 0].abs()
    k = int(importance * n)
    top = uncertainty.topk(k, dim=1).indices
    chosen = candidates.gather(1, top[..., None].expand(-1, -1, 2))
    return torch.cat([chosen, torch.rand(len(logits), n - k, 2, device=logits.device)], dim=1)


def decoder_layers(outputs):
    """(class logits, mask logits) of every decoder layer from a Hugging Face output computed
    with output_auxiliary_logits=True, the last layer first."""
    aux = [(a["class_queries_logits"], a["masks_queries_logits"]) for a in outputs.auxiliary_logits]
    return [(outputs.class_queries_logits, outputs.masks_queries_logits), *aux]
