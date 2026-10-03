"""Scoring checks against answers worked out by hand.

python -m pytest tests
"""

import numpy as np
import pytest
from pycocotools import mask as mask_utils
from sklearn.metrics import precision_recall_fscore_support

from src.common import metrics
from src.common.taxonomy import NUM_CLASSES, TAXONOMY


def probs_for(top_classes, top_probs):
    """One row per crop: the given probability on the given class, the rest spread evenly."""
    rows = np.full((len(top_classes), NUM_CLASSES), 0.0)
    for row, cid, p in zip(rows, top_classes, top_probs, strict=True):
        row[:] = (1 - p) / (NUM_CLASSES - 1)
        row[cid - 1] = p
    return rows


# Two crops of class 1 and two of class 2; the second class-1 crop is mistaken for class 2.
LABELS = np.array([1, 1, 2, 2])
PROBS = probs_for([1, 2, 2, 2], [0.9, 0.6, 0.8, 0.7])


def test_classification_by_hand():
    s = metrics.classification_scores(LABELS, PROBS)
    # class 1: 1 of 1 prediction right, 1 of 2 found; class 2: 2 of 3 right, 2 of 2 found
    np.testing.assert_allclose(s["precision"][:2], [1, 2 / 3])
    np.testing.assert_allclose(s["recall"][:2], [0.5, 1])
    np.testing.assert_allclose(s["f1"][:2], [2 / 3, 0.8])
    # averaged over the 2 classes present (the instructor's rule), not all 25
    assert s["n_classes"] == 2
    assert s["f1_macro"] == pytest.approx((2 / 3 + 0.8) / 2)
    assert s["score"] == pytest.approx(
        0.2 * s["p_macro"] + 0.2 * s["r_macro"] + 0.6 * s["f1_macro"]
    )
    # micro pools the 4 crops: 3 of 4 predictions right, 3 of 4 crops found
    assert s["f1_micro"] == pytest.approx(0.75)


def test_class_selection():
    # Only class 2 chosen: macro and micro both look at class 2 alone.
    s = metrics.classification_scores(LABELS, PROBS, classes=[2])
    assert s["n_classes"] == 1 and s["f1_macro"] == pytest.approx(0.8)
    assert s["p_micro"] == pytest.approx(2 / 3) and s["r_micro"] == pytest.approx(1)
    # A chosen class with no instances counts as 0, so it lowers the average.
    assert metrics.classification_scores(LABELS, PROBS, classes=[1, 2, 3])[
        "f1_macro"
    ] == pytest.approx((2 / 3 + 0.8) / 3)


def test_threshold_abstains():
    # At 0.65 the 0.6-confidence mistake is withheld: class 2 becomes perfect, class 1 unchanged.
    s = metrics.classification_scores(LABELS, PROBS, threshold=0.65)
    np.testing.assert_allclose(s["f1"][:2], [2 / 3, 1])
    # Above every confidence the model predicts nothing, which scores zero, not an error.
    assert metrics.classification_scores(LABELS, PROBS, threshold=0.95)["f1_macro"] == 0


def test_best_threshold():
    curves = metrics.sweep(lambda t: metrics.classification_scores(LABELS, PROBS, t))
    # F1 peaks once the 0.6 mistake is withheld and before the 0.7 hit is lost.
    assert metrics.best_threshold(curves) == pytest.approx(0.61)


def test_matches_sklearn():
    rng = np.random.default_rng(0)
    labels = rng.integers(1, NUM_CLASSES + 1, 500)
    probs = rng.dirichlet(np.ones(NUM_CLASSES), 500)
    s = metrics.classification_scores(labels, probs)
    p, r, f1, _ = precision_recall_fscore_support(
        labels, probs.argmax(1) + 1, labels=range(1, NUM_CLASSES + 1), zero_division=0
    )
    np.testing.assert_allclose([s["precision"], s["recall"], s["f1"]], [p, r, f1])
    present = np.unique(labels)
    _, _, f1_macro, _ = precision_recall_fscore_support(
        labels, probs.argmax(1) + 1, labels=present, average="macro", zero_division=0
    )
    assert s["f1_macro"] == pytest.approx(f1_macro)


def test_confusion_matrix():
    cm = metrics.confusion_matrix(LABELS, PROBS.argmax(1) + 1)
    assert cm[0, 0] == 1 and cm[0, 1] == 1 and cm[1, 1] == 2 and cm.sum() == 4


def square(x, y, size=10):
    m = np.zeros((100, 100), dtype=np.uint8, order="F")
    m[y : y + size, x : x + size] = 1
    rle = mask_utils.encode(m)
    return dict(rle, counts=rle["counts"].decode())


GT = {
    "images": [{"id": 1, "width": 100, "height": 100}],
    "categories": [{"id": cid, "name": ab} for cid, ab, _, _ in TAXONOMY],
    "annotations": [
        {
            "id": 1,
            "image_id": 1,
            "category_id": 1,
            "segmentation": square(10, 10),
            "area": 100,
            "bbox": [10, 10, 10, 10],
            "iscrowd": 0,
        },
        {
            "id": 2,
            "image_id": 1,
            "category_id": 2,
            "segmentation": square(50, 50),
            "area": 100,
            "bbox": [50, 50, 10, 10],
            "iscrowd": 0,
        },
    ],
}


def pred(cid, seg, score):
    return {"image_id": 1, "category_id": cid, "segmentation": seg, "score": score}


def test_perfect_segmentation():
    s = metrics.segmentation_scores(
        metrics.coco_eval(
            GT, [pred(1, square(10, 10), 0.9), pred(2, square(50, 50), 0.9)]
        )
    )
    assert s["ap50"] == pytest.approx(1) and s["map"] == pytest.approx(1)
    assert s["f1_macro"] == pytest.approx(1) and s["f1_micro"] == pytest.approx(1)
    assert s["by_iou"]["0.95"]["f1_macro"] == pytest.approx(1)


def test_shifted_mask():
    # Shifted 2 px: overlap 80, union 120, IoU 0.667. It counts at IoU cutoffs 0.50 to 0.65
    # (4 of the 10), so class 1 gets AP50 1 and mAP 0.4.
    s = metrics.segmentation_scores(
        metrics.coco_eval(
            GT, [pred(1, square(12, 10), 0.9), pred(2, square(50, 50), 0.9)]
        )
    )
    assert s["ap50_per_class"][0] == pytest.approx(1)
    assert s["map_per_class"][0] == pytest.approx(0.4)
    assert s["map"] == pytest.approx(
        (0.4 + 1) / 2
    )  # only classes with ground truth count
    # Mask F1 by IoU cutoff: class 1's mask (IoU 0.667) matches up to 0.65, class 2's always.
    assert s["by_iou"]["0.65"]["f1_micro"] == pytest.approx(1)
    assert s["by_iou"]["0.70"]["f1_micro"] == pytest.approx(
        0.5
    )  # 1 of 2 right, 1 of 2 found
    assert s["by_iou"]["0.70"]["f1_macro"] == pytest.approx(0.5)  # class 1 0, class 2 1
    assert s["f1_macro_iou95"] == pytest.approx(0.5)  # class 1 F1 0, class 2 F1 1


def test_false_positive_and_threshold():
    ev = metrics.coco_eval(
        GT,
        [
            pred(1, square(10, 10), 0.9),
            pred(1, square(80, 80), 0.5),
            pred(2, square(50, 50), 0.9),
        ],
    )
    # The ranked list reaches full recall before the low-score miss, so AP is untouched.
    assert metrics.segmentation_scores(ev)["ap50"] == pytest.approx(1)
    # Mask F1 is not: at t = 0, class 1 has P 0.5, R 1, F1 0.667; above 0.5 the miss is dropped.
    assert metrics.segmentation_scores(ev, 0.0)["f1"][0] == pytest.approx(2 / 3)
    assert metrics.segmentation_scores(ev, 0.6)["f1"][0] == pytest.approx(1)
    # S_seg uses macro F1 over the 2 classes present: (2/3 + 1) / 2 at t = 0. Micro pools
    # both classes, 2 hits of 3 predictions and 2 parts: P 2/3, R 1, F1 0.8, kept beside it.
    s0 = metrics.segmentation_scores(ev, 0.0)
    assert s0["f1_macro"] == pytest.approx((2 / 3 + 1) / 2)
    assert s0["score"] == pytest.approx(0.2 * 1 + 0.5 * 1 + 0.3 * (2 / 3 + 1) / 2)
    assert s0["f1_micro"] == pytest.approx(0.8)
    assert s0["score_f1_micro"] == pytest.approx(0.2 + 0.5 + 0.3 * 0.8)
    assert metrics.segmentation_scores(ev, 0.6)["f1_micro"] == pytest.approx(1)
