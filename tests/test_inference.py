"""The standalone inference scripts rebuild src/ code by hand; these check the copies agree.

python -m pytest tests
"""

import numpy as np
import torch

import inference_classification as ic
import inference_segmentation as iseg
from src.classification.data import prepare
from src.classification.models import build as build_classifier
from src.common import metrics
from src.common.masks import crop_to_rle
from src.data.crops import crop_instance
from src.segmentation.model import build as build_segmenter
from src.segmentation.stitch import piece, stitch


def test_crop_and_inputs_match_training():
    rng = np.random.default_rng(0)
    board = rng.integers(0, 256, (300, 400, 3), dtype=np.uint8)
    for box in ([10.5, 20.2, 50, 30], [380, 290, 15, 9], [0, 0, 400, 300]):
        a = ic.crop_instance(board, box, 128, 0.15)
        assert np.array_equal(a, crop_instance(board, box, 128, 0.15))
    crops = rng.integers(0, 256, (3, 128, 128, 3), dtype=np.uint8)
    x = torch.from_numpy(crops).permute(0, 3, 1, 2)
    assert torch.allclose(ic.prepare(crops, 224), prepare(x, 224))


def test_models_take_the_training_state_dicts():
    cls = build_classifier("efficientnet_b0", pretrained=False, use_size=True)
    ic.Classifier("efficientnet_b0", use_size=True).load_state_dict(cls.state_dict())
    seg = build_segmenter(pretrained=False, scale_jitter=0.25)
    keys = set(seg.state_dict())
    torchvision_model = iseg.maskrcnn_resnet50_fpn_v2(
        weights=None, weights_backbone=None, num_classes=iseg.NUM_CLASSES + 1
    )
    assert keys == set(torchvision_model.state_dict())


def test_classification_scores_match():
    rng = np.random.default_rng(1)
    labels = rng.integers(1, 8, 200)
    probs = rng.dirichlet(np.ones(25), 200)
    for classes in (None, [1, 2, 3]):
        a = ic.classification_scores(labels, probs, 0.1, classes)
        b = metrics.classification_scores(labels, probs, 0.1, classes)
        for k in ("score", "p_macro", "r_macro", "f1_macro", "f1_micro"):
            assert np.isclose(a[k], b[k]), k


def test_stitching_and_rle_match():
    rng = np.random.default_rng(2)
    pieces, ours = [], []
    for x0, y0 in ((0, 0), (40, 0), (0, 40), (40, 40)):
        for _ in range(3):
            m = np.zeros((64, 64), bool)
            r, c = rng.integers(10, 50, 2)
            m[r - 8 : r + 8, c - 8 : c + 8] = True
            args = (m, 1, float(rng.random()), x0, y0, 64, 100, 100)
            pieces.append(piece(*args))
            ours.append(iseg.piece(*args))
    a, b = iseg.stitch(ours, 0.5), stitch(pieces, 0.5)
    assert len(a) == len(b)
    for p, q in zip(a, b, strict=True):
        assert (p.x, p.y, p.label, p.score) == (q.x, q.y, q.label, q.score)
        assert iseg.to_rle(p, 100, 100) == crop_to_rle(q.mask, q.x, q.y, 100, 100)


def test_segmentation_scores_match():
    gt = {
        "images": [{"id": 1, "height": 50, "width": 50}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [5, 5, 10, 10]},
            {"id": 2, "image_id": 1, "category_id": 2, "bbox": [30, 30, 12, 8]},
        ],
    }
    gt = iseg.ground_truth(gt)
    preds = []
    for cid, (x, y, w, h), s in ((1, (5, 6, 10, 9), 0.9), (2, (31, 30, 10, 8), 0.4)):
        p = iseg.Piece(x, y, np.ones((h, w), bool), cid, s, None)
        preds.append(
            {
                "image_id": 1,
                "category_id": cid,
                "score": s,
                "segmentation": iseg.to_rle(p, 50, 50),
            }
        )
    ev = metrics.coco_eval(gt, preds)
    a = iseg.segmentation_scores(iseg.coco_eval(gt, preds), 0.5)
    b = metrics.segmentation_scores(ev, 0.5)
    for k in ("score", "ap50", "map", "f1_macro", "f1_micro"):
        assert np.isclose(a[k], b[k]), k
