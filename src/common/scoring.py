"""Assignment II's scores (Sec. 6), against a reference: the ground truth on source boards, where
the instructor scores against the teacher's masks.

Instance: within each class, predictions and reference instances are matched one-to-one by
highest mask IoU, and a match with IoU >= 0.5 is a true positive; unmatched predictions are false
positives and unmatched reference instances false negatives. F1 = 2TP / (2TP + FP + FN), pooled
over every class and board, at each confidence threshold. AP50 and mAP (IoU 0.50 to 0.95) come
from pycocotools, as the ranked-prediction measures, averaged over the classes the reference
holds (src/common/metrics.py). Also kept: the mean IoU and Dice of the matched pairs, per
class counts, precision, recall and F1, and recall by component size (COCO's area bins: small
under 32 x 32 px, large over 96 x 96 px, at the source boards' resolution).

Semantic: one class per pixel, where its score passes a threshold: the model's semantic pair
(per pixel, the best class and its score), or else the map painted from the instances (where two
overlap, the higher-scored one wins). The reference map is painted from the reference instances.
Per class, pixel precision, recall, F1 and IoU over all boards; macro F1 and mIoU over the
classes the reference holds. Components predicted on reference background count as false
positives.

C1 = 0.75 F1_sem + 0.25 mIoU and C2 = 0.75 F1_inst + 0.25 AP50, each at its own threshold.
"""

import numpy as np

from src.common import metrics
from src.common.masks import crop_to_rle
from src.common.taxonomy import NUM_CLASSES

INSTANCE_THRESHOLDS = np.round(np.arange(0.10, 1.0001, 0.01), 2)  # tau in [0.1, 1.0] (Sec. 6)
SEMANTIC_THRESHOLDS = np.round(np.arange(0.05, 1.0001, 0.05), 2)
MATCH_IOU = 0.5
SIZES = ("small", "medium", "large")
SIZE_EDGES = (32**2, 96**2)  # areas, in source-board pixels


def _div(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def intersection(a, b):
    """Shared pixels of two cropped masks placed on the board (objects with x, y and a bool
    mask)."""
    ax1, ay1 = a.x + a.mask.shape[1], a.y + a.mask.shape[0]
    bx1, by1 = b.x + b.mask.shape[1], b.y + b.mask.shape[0]
    x0, y0, x1, y1 = max(a.x, b.x), max(a.y, b.y), min(ax1, bx1), min(ay1, by1)
    if x0 >= x1 or y0 >= y1:
        return 0
    return np.count_nonzero(
        a.mask[y0 - a.y : y1 - a.y, x0 - a.x : x1 - a.x]
        & b.mask[y0 - b.y : y1 - b.y, x0 - b.x : x1 - b.x]
    )


def mask_iou(a, b):
    inter = intersection(a, b)
    union = np.count_nonzero(a.mask) + np.count_nonzero(b.mask) - inter
    return inter / union if union else 0.0


def _boxes(items):
    return np.array(
        [[o.x, o.y, o.x + o.mask.shape[1], o.y + o.mask.shape[0], o.label] for o in items]
    ).reshape(-1, 5)


def candidate_pairs(preds, refs):
    """(IoU, prediction index, reference index) for every same-class pair with IoU >= 0.5,
    highest IoU first. Only pairs whose boxes overlap are compared pixel by pixel."""
    pb, rb = _boxes(preds), _boxes(refs)
    pairs = []
    for i, b in enumerate(pb):
        near = np.flatnonzero(
            (rb[:, 4] == b[4])
            & (rb[:, 0] < b[2])
            & (b[0] < rb[:, 2])
            & (rb[:, 1] < b[3])
            & (b[1] < rb[:, 3])
        )
        for j in near:
            iou = mask_iou(preds[i], refs[j])
            if iou >= MATCH_IOU:
                pairs.append((iou, i, int(j)))
    return sorted(pairs, reverse=True)


def greedy_match(pairs, kept):
    """One-to-one matches, highest IoU first, among predictions with kept[i]."""
    used_p, used_r, matches = set(), set(), []
    for iou, i, j in pairs:
        if kept[i] and i not in used_p and j not in used_r:
            used_p.add(i)
            used_r.add(j)
            matches.append((iou, i, j))
    return matches


def paint(pieces, height, width):
    """Per pixel, the class of the highest-scoring instance covering it (0 if none) and its
    score."""
    classes = np.zeros((height, width), np.uint8)
    scores = np.zeros((height, width), np.float32)
    for p in sorted(pieces, key=lambda p: p.score):  # higher scores painted last, so they win
        h, w = p.mask.shape
        region = (slice(p.y, p.y + h), slice(p.x, p.x + w))
        classes[region][p.mask] = p.label
        scores[region][p.mask] = p.score
    return classes, scores


class Scores:
    """Accumulates boards, then reports every Sec. 6 score at every threshold."""

    def __init__(self, area_unit=1):
        """area_unit: the source-board pixels one pixel of the scored boards stands for (9 on
        boards shrunk 3 times), so the size bins mean the same components everywhere."""
        t, c = len(INSTANCE_THRESHOLDS), NUM_CLASSES
        self.area_unit = area_unit
        self.tp, self.n_pred = np.zeros((t, c)), np.zeros((t, c))
        self.n_ref = np.zeros(c)
        self.tp_by_size, self.ref_by_size = np.zeros((t, len(SIZES))), np.zeros(len(SIZES))
        self.iou_sum, self.dice_sum = np.zeros(t), np.zeros(t)
        self.confusion = np.zeros((len(SEMANTIC_THRESHOLDS), c + 1, c + 1), np.int64)
        self.coco = {"images": [], "annotations": [], "categories": []}
        self.coco["categories"] = [{"id": k} for k in range(1, c + 1)]
        self.coco_preds = []

    def add_board(self, preds, refs, height, width, semantic=None):
        """preds: predicted instances (label 1-25, score, x, y, mask); refs: reference instances
        (label, x, y, mask); semantic: the model's semantic pair (class and score x 255 per
        pixel), without which the map is painted from preds."""
        scores = np.array([p.score for p in preds])
        pairs = candidate_pairs(preds, refs)
        areas = np.array([np.count_nonzero(r.mask) for r in refs]) * self.area_unit
        sizes = np.digitize(areas, SIZE_EDGES)
        np.add.at(self.ref_by_size, sizes, 1)
        for t, tau in enumerate(INSTANCE_THRESHOLDS):
            kept = scores >= tau
            for iou, i, j in greedy_match(pairs, kept):
                self.tp[t, preds[i].label - 1] += 1
                self.tp_by_size[t, sizes[j]] += 1
                self.iou_sum[t] += iou
                self.dice_sum[t] += 2 * iou / (1 + iou)
            np.add.at(
                self.n_pred[t], [p.label - 1 for p, k in zip(preds, kept, strict=True) if k], 1
            )
        np.add.at(self.n_ref, [r.label - 1 for r in refs], 1)

        image_id = len(self.coco["images"]) + 1
        self.coco["images"].append({"id": image_id, "height": height, "width": width})
        for r in refs:
            self.coco["annotations"].append(
                {
                    "id": len(self.coco["annotations"]) + 1,
                    "image_id": image_id,
                    "category_id": r.label,
                    "segmentation": crop_to_rle(r.mask, r.x, r.y, height, width),
                    "area": int(np.count_nonzero(r.mask)),
                    "iscrowd": 0,
                }
            )
        self.coco_preds += [
            {
                "image_id": image_id,
                "category_id": p.label,
                "segmentation": crop_to_rle(p.mask, p.x, p.y, height, width),
                "score": p.score,
            }
            for p in preds
        ]

        if semantic is None:
            (classes, pred_scores), unit = paint(preds, height, width), 1
        else:
            (classes, pred_scores), unit = semantic, 255  # as src/semantic/infer.py compares
        reference, _ = paint(refs, height, width)
        thresholds = SEMANTIC_THRESHOLDS * unit
        used = (reference > 0) | ((classes > 0) & (pred_scores >= thresholds[0]))
        classes, pred_scores, reference = classes[used], pred_scores[used], reference[used]
        # One pass for every threshold: count pixels by (reference class, predicted class, how
        # many thresholds the score passes); a pixel keeps its class at threshold t if it
        # passes more than t of them, and is background otherwise.
        n, t = NUM_CLASSES + 1, len(thresholds)
        passes = np.searchsorted(thresholds, pred_scores, side="right")
        code = (reference.astype(np.int64) * n + classes) * (t + 1) + passes
        counts = np.bincount(code, minlength=n * n * (t + 1)).reshape(n, n, t + 1)
        kept = counts[:, :, ::-1].cumsum(2)[:, :, ::-1][:, :, 1:]  # [reference, class, threshold]
        kept = kept.transpose(2, 0, 1).copy()
        kept[:, :, 0] = counts.sum((1, 2))[None] - kept[:, :, 1:].sum(2)
        self.confusion += kept

    def instance(self):
        """F1, precision and recall over the thresholds, pooled and per class; AP50 and mAP."""
        tp, n_pred, n_ref = self.tp.sum(1), self.n_pred.sum(1), self.n_ref.sum()
        out = {
            "thresholds": INSTANCE_THRESHOLDS,
            "f1": _div(2 * tp, n_pred + n_ref),
            "precision": _div(tp, n_pred),
            "recall": _div(tp, n_ref),
            "mean_iou_matched": _div(self.iou_sum, tp),
            "mean_dice_matched": _div(self.dice_sum, tp),
            "per_class_precision": _div(self.tp, self.n_pred),
            "per_class_recall": _div(self.tp, self.n_ref[None]),
            "per_class_f1": _div(2 * self.tp, self.n_pred + self.n_ref[None]),
            "per_class_tp": self.tp,
            "per_class_pred": self.n_pred,
            "per_class_ref": self.n_ref,
            "recall_by_size": _div(self.tp_by_size, self.ref_by_size[None]),
            "ref_by_size": self.ref_by_size,
            "ap50": 0.0,
            "map": 0.0,
            "ap50_per_class": np.zeros(NUM_CLASSES),
        }
        if self.coco_preds and self.coco["annotations"]:
            s = metrics.segmentation_scores(metrics.coco_eval(self.coco, self.coco_preds))
            out.update(
                ap50=float(s["ap50"]), map=float(s["map"]), ap50_per_class=s["ap50_per_class"]
            )
        return out

    def semantic(self):
        """Per class pixel precision, recall, F1 and IoU over the thresholds; macro F1 and mIoU
        over the classes the reference holds."""
        cm = self.confusion[:, 1:, 1:]  # components only: background is not a scored class
        tp = np.diagonal(cm, axis1=1, axis2=2).astype(float)
        pred = self.confusion[:, :, 1:].sum(1)  # every pixel predicted as the class
        ref = self.confusion[:, 1:, :].sum(2)  # every reference pixel of the class
        present = ref[0] > 0
        f1, iou = _div(2 * tp, pred + ref), _div(tp, pred + ref - tp)

        def macro(v):
            return v[:, present].mean(1) if present.any() else np.zeros(len(tp))

        return {
            "thresholds": SEMANTIC_THRESHOLDS,
            "precision": _div(tp, pred),
            "recall": _div(tp, ref),
            "f1": f1,
            "iou": iou,
            "p_macro": macro(_div(tp, pred)),
            "r_macro": macro(_div(tp, ref)),
            "f1_macro": macro(f1),
            "miou": macro(iou),
            "classes": np.flatnonzero(present) + 1,
            "support": ref[0],
        }

    def summary(self):
        """C1 and C2 at their best thresholds (ties go to the lower one), and their parts."""
        ins, sem = self.instance(), self.semantic()
        i = int(np.argmax(ins["f1"]))
        c1_curve = 0.75 * sem["f1_macro"] + 0.25 * sem["miou"]
        j = int(np.argmax(c1_curve))
        return {
            "c1": float(c1_curve[j]),
            "semantic_threshold": float(SEMANTIC_THRESHOLDS[j]),
            "f1_sem": float(sem["f1_macro"][j]),
            "miou": float(sem["miou"][j]),
            "c2": 0.75 * float(ins["f1"][i]) + 0.25 * ins["ap50"],
            "instance_threshold": float(INSTANCE_THRESHOLDS[i]),
            "f1_inst": float(ins["f1"][i]),
            "precision_inst": float(ins["precision"][i]),
            "recall_inst": float(ins["recall"][i]),
            "ap50": ins["ap50"],
            "map": ins["map"],
            "mean_iou_matched": float(ins["mean_iou_matched"][i]),
            "mean_dice_matched": float(ins["mean_dice_matched"][i]),
        }
