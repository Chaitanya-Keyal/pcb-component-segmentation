"""Scoring for both exercises, following the assignment's definitions.

Macro averages are taken over the classes present in the evaluated ground truth, or over
a chosen list of classes (`classes`): the instructor confirmed on 3 Oct that classes absent
from the evaluated split are left out, and that the scoring must support choosing them.
Micro averages pool every prediction, so a prediction of an absent class still counts as
wrong.

Exercise 1 (classification)
    A crop is predicted as its top class when that class's probability reaches the
    threshold t; below t the model abstains, which costs recall but not precision.
    S_cls uses macro P, R and F1.

Exercise 2 (instance segmentation)
    AP50 and mAP@[.50:.95] come from pycocotools' mask evaluation, following COCO's
    conventions. Mask F1 reuses COCO's matches (same class) and counts predictions
    scoring at least t. S_seg uses its macro average over the classes present, at IoU
    0.5: the instructor pointed to macro for an imbalanced dataset whose classes all
    count equally. Mask P, R and F1 are also reported at every IoU cutoff from 0.50 to
    0.95, as the instructor asked (0.5, 0.6, 0.7 and 0.95 at least). The micro version
    (every instance pooled) is kept as f1_micro and score_f1_micro.
"""

import contextlib
import io

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from src.common.taxonomy import NUM_CLASSES

THRESHOLDS = np.linspace(0, 1, 101)
# A board holds up to about 1000 components; COCO's default cap of 100 would cut them off.
MAX_DETS = 10_000


def _div(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def selected(n_true, classes=None):
    """Mask over the 25 classes: the given class ids (1..25), or else those present."""
    if classes is None:
        return np.asarray(n_true) > 0
    return np.isin(np.arange(1, NUM_CLASSES + 1), list(classes))


def _micro(tp, n_pred, n_true):
    p, r = _div(np.sum(tp), np.sum(n_pred)), _div(np.sum(tp), np.sum(n_true))
    return float(p), float(r), float(_div(2 * p * r, p + r))


def _prf(tp, n_pred, n_true, classes=None):
    """Per-class precision, recall and F1 from counts; their macro average over the
    selected classes, and their micro average (every prediction pooled, or only those
    of the chosen classes when classes are given)."""
    p, r = _div(tp, n_pred), _div(tp, n_true)
    f1 = _div(2 * p * r, p + r)
    keep = selected(n_true, classes)
    pool = np.ones(NUM_CLASSES, bool) if classes is None else keep
    p_micro, r_micro, f1_micro = _micro(
        tp[pool], n_pred[pool], np.asarray(n_true)[pool]
    )
    mean = (lambda x: float(x[keep].mean())) if keep.any() else (lambda x: 0.0)
    return {
        "precision": p,
        "recall": r,
        "f1": f1,
        "support": np.asarray(n_true),
        "n_classes": int(keep.sum()),
        "p_macro": mean(p),
        "r_macro": mean(r),
        "f1_macro": mean(f1),
        "p_micro": p_micro,
        "r_micro": r_micro,
        "f1_micro": f1_micro,
    }


def _count(class_ids):
    return np.bincount(np.asarray(class_ids, int), minlength=NUM_CLASSES + 1)[1:]


def classification_scores(labels, probs, threshold=0.0, classes=None):
    """labels: (N,) class ids 1..25. probs: (N, 25) class probabilities. classes: the
    class ids to average over (default: those present in labels)."""
    labels = np.asarray(labels)
    pred = probs.argmax(axis=1) + 1
    kept = probs.max(axis=1) >= threshold
    s = _prf(
        _count(labels[kept & (pred == labels)]),
        _count(pred[kept]),
        _count(labels),
        classes,
    )
    s["score"] = 0.2 * s["p_macro"] + 0.2 * s["r_macro"] + 0.6 * s["f1_macro"]
    return s


def confusion_matrix(labels, preds):
    """Counts with true classes as rows and predicted classes as columns, in id order."""
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    np.add.at(cm, (np.asarray(labels) - 1, np.asarray(preds) - 1), 1)
    return cm


def coco_eval(gt, predictions):
    """Run COCO mask evaluation once; score it at any threshold with segmentation_scores.

    gt: board-level ground truth as a COCO dict. predictions: list of dicts with
    image_id, category_id, segmentation (RLE) and score.
    """
    with contextlib.redirect_stdout(io.StringIO()):  # pycocotools prints progress
        coco = COCO()
        coco.dataset = gt
        coco.createIndex()
        # loadRes writes fields into the dicts it gets, so give it copies.
        ev = COCOeval(coco, coco.loadRes([dict(p) for p in predictions]), "segm")
        ev.params.maxDets = [MAX_DETS]
        ev.params.areaRng, ev.params.areaRngLbl = [[0, 1e10]], ["all"]
        ev.evaluate()
        ev.accumulate()
    return ev


def segmentation_scores(ev, threshold=0.0, classes=None):
    """AP50, mAP@[.50:.95] and mask F1 at a threshold, overall and per class; mask P, R
    and F1 also at each of COCO's IoU cutoffs 0.50 to 0.95. classes: the class ids to
    average over (default: those with ground truth)."""
    prec = ev.eval["precision"][:, :, :, 0, -1]  # [IoU cutoff, recall level, class]
    ap = np.where(prec[0, 0] > -1, prec.clip(min=0).mean(axis=1), 0)  # [IoU, class]

    ious = ev.params.iouThrs
    tp = np.zeros((len(ious), NUM_CLASSES))  # matches at each IoU cutoff
    n_pred, n_gt = np.zeros((2, NUM_CLASSES))
    for e in ev.evalImgs:
        if e is None:
            continue
        k = e["category_id"] - 1
        kept = np.asarray(e["dtScores"]) >= threshold
        tp[:, k] += (np.asarray(e["dtMatches"])[:, kept] > 0).sum(axis=1)
        n_pred[k] += kept.sum()
        n_gt[k] += (np.asarray(e["gtIgnore"]) == 0).sum()

    s = _prf(tp[0], n_pred, n_gt, classes)  # IoU 0.5
    keep = selected(n_gt, classes) & (prec[0, 0] > -1)
    s.update(
        ap50=ap[0][keep].mean() if keep.any() else 0.0,
        map=ap[:, keep].mean() if keep.any() else 0.0,
        ap50_per_class=ap[0],
        map_per_class=ap.mean(axis=0),
        pr_recall=ev.params.recThrs,
        pr_precision=prec[0][:, keep].clip(min=0).mean(axis=1),
        by_iou={},
    )
    for iou, tp_iou in zip(ious, tp, strict=True):
        at = _prf(tp_iou, n_pred, n_gt, classes)
        s["by_iou"][f"{iou:.2f}"] = {
            k: at[k]
            for k in (
                "p_macro",
                "r_macro",
                "f1_macro",
                "p_micro",
                "r_micro",
                "f1_micro",
            )
        }
        s[f"f1_macro_iou{round(iou * 100)}"] = at["f1_macro"]
    s["score"] = 0.2 * s["ap50"] + 0.5 * s["map"] + 0.3 * s["f1_macro"]
    s["score_f1_micro"] = 0.2 * s["ap50"] + 0.5 * s["map"] + 0.3 * s["f1_micro"]
    return s


def sweep(score_at, thresholds=THRESHOLDS):
    """Macro and micro P, R, F1, the task score, and for segmentation macro F1 at each IoU
    cutoff, at every threshold. score_at(t) returns a scores dict."""
    rows = [score_at(t) for t in thresholds]
    swept = (
        "p_macro",
        "r_macro",
        "f1_macro",
        "p_micro",
        "r_micro",
        "f1_micro",
        "score",
    )
    return {
        k: np.array([r[k] for r in rows])
        for k in rows[0]
        if k in swept or k.startswith("f1_macro_iou")
    }


def best_threshold(curves, thresholds=THRESHOLDS):
    """The threshold with the highest task score; ties go to the lowest threshold.

    For segmentation only mask F1 depends on t, so this is also the best-F1 threshold.
    """
    return float(thresholds[np.argmax(curves["score"])])
