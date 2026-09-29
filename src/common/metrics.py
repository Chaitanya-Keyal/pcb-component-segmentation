"""Scoring for both exercises, following the assignment's definitions.

Exercise 1 (classification)
    A crop is predicted as its top class when that class's probability reaches the
    threshold t; below t the model abstains, which costs recall but not precision.
    Precision, recall and F1 are computed per class and macro-averaged over all 25
    classes, with 0 for a class that has no predictions or no instances. So the
    three classes absent from test count as 0 (see docs/DATA_AUDIT.md).

Exercise 2 (instance segmentation)
    AP50 and mAP@[.50:.95] come from pycocotools' mask evaluation unchanged, so they
    follow COCO's conventions, including leaving out classes with no ground truth.
    Mask F1 reuses COCO's matches at IoU 0.5, counts predictions scoring at least t,
    and is macro-averaged over all 25 classes like Exercise 1.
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


def _prf(tp, n_pred, n_true):
    """Per-class precision, recall and F1 from counts, with their macro averages."""
    p, r = _div(tp, n_pred), _div(tp, n_true)
    f1 = _div(2 * p * r, p + r)
    return {
        "precision": p,
        "recall": r,
        "f1": f1,
        "support": np.asarray(n_true),
        "p_macro": p.mean(),
        "r_macro": r.mean(),
        "f1_macro": f1.mean(),
        # Diagnostic only: ignores classes with no instances in the evaluated split.
        "f1_macro_present": f1[np.asarray(n_true) > 0].mean(),
    }


def _count(class_ids):
    return np.bincount(np.asarray(class_ids, int), minlength=NUM_CLASSES + 1)[1:]


def classification_scores(labels, probs, threshold=0.0):
    """labels: (N,) class ids 1..25. probs: (N, 25) class probabilities."""
    labels = np.asarray(labels)
    pred = probs.argmax(axis=1) + 1
    kept = probs.max(axis=1) >= threshold
    s = _prf(
        _count(labels[kept & (pred == labels)]), _count(pred[kept]), _count(labels)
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
        ev = COCOeval(coco, coco.loadRes(predictions), "segm")
        ev.params.maxDets = [MAX_DETS]
        ev.params.areaRng, ev.params.areaRngLbl = [[0, 1e10]], ["all"]
        ev.evaluate()
        ev.accumulate()
    return ev


def segmentation_scores(ev, threshold=0.0):
    """AP50, mAP@[.50:.95] and mask F1 at a threshold, overall and per class."""
    prec = ev.eval["precision"][:, :, :, 0, -1]  # [IoU cutoff, recall level, class]
    has_gt = prec[0, 0] > -1
    ap = np.where(has_gt, prec.clip(min=0).mean(axis=1), 0)  # [IoU cutoff, class]

    tp, n_pred, n_gt = np.zeros((3, NUM_CLASSES))
    for e in ev.evalImgs:
        if e is None:
            continue
        k = e["category_id"] - 1
        kept = np.asarray(e["dtScores"]) >= threshold
        tp[k] += (np.asarray(e["dtMatches"][0])[kept] > 0).sum()  # matched at IoU 0.5
        n_pred[k] += kept.sum()
        n_gt[k] += (np.asarray(e["gtIgnore"]) == 0).sum()

    s = _prf(tp, n_pred, n_gt)
    s.update(
        ap50=ap[0][has_gt].mean(),
        map=ap[:, has_gt].mean(),
        ap50_per_class=ap[0],
        map_per_class=ap.mean(axis=0),
        pr_recall=ev.params.recThrs,
        pr_precision=prec[0][:, has_gt].clip(min=0).mean(axis=1),
    )
    s["score"] = 0.2 * s["ap50"] + 0.5 * s["map"] + 0.3 * s["f1_macro"]
    return s


def sweep(score_at, thresholds=THRESHOLDS):
    """Macro P, R, F1 and the task score at every threshold. score_at(t) returns a scores dict."""
    rows = [score_at(t) for t in thresholds]
    return {
        k: np.array([r[k] for r in rows])
        for k in ("p_macro", "r_macro", "f1_macro", "score")
    }


def best_threshold(curves, thresholds=THRESHOLDS):
    """The threshold with the highest task score; ties go to the lowest threshold.

    For segmentation only mask F1 depends on t, so this is also the best-F1 threshold.
    """
    return float(thresholds[np.argmax(curves["score"])])
