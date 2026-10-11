"""Mask R-CNN gating, class weighting, tile augmentation and repeat-factor sampling checks.

python -m pytest tests
"""

import json
import math

import torch

from src.segmentation.data import Tiles, brightness_contrast, flip_rotate
from src.segmentation.model import (
    UNKNOWN,
    build,
    gated_maskrcnn_loss,
    torchvision_fastrcnn_loss,
    torchvision_maskrcnn_loss,
    train_sizes,
    weighted_fastrcnn_loss,
)
from src.segmentation.train import loss_mode


def loss_inputs(masks):
    torch.manual_seed(0)
    boxes = torch.tensor([[4.0, 4.0, 20.0, 20.0], [30.0, 30.0, 60.0, 50.0]])
    return (
        torch.randn(2, 26, 28, 28),  # mask logits for two proposals
        [boxes],  # the proposals, one image
        [masks],  # its ground-truth masks
        [torch.tensor([3, 7])],  # their labels
        [torch.tensor([0, 1])],  # proposal k matched to ground truth k
    )


def test_gated_loss_equals_torchvision_on_real_masks():
    masks = torch.zeros(2, 64, 64, dtype=torch.uint8)
    masks[0, 6:18, 6:18] = 1
    masks[1, 32:48, 32:58] = 1
    args = loss_inputs(masks)
    assert torch.allclose(gated_maskrcnn_loss(*args), torchvision_maskrcnn_loss(*args))


def test_gated_loss_skips_unknown_masks():
    masks = torch.zeros(2, 64, 64, dtype=torch.uint8)
    masks[0, 6:18, 6:18] = 1
    masks[1] = UNKNOWN
    logits, proposals, _, labels, matched = loss_inputs(masks)
    only_first = torchvision_maskrcnn_loss(
        logits[:1], [proposals[0][:1]], [masks[:1]], [labels[0][:1]], [matched[0][:1]]
    )
    gated = gated_maskrcnn_loss(logits, proposals, [masks], labels, matched)
    assert torch.allclose(gated, only_first)
    masks[0] = UNKNOWN
    assert gated_maskrcnn_loss(logits, proposals, [masks], labels, matched) == 0


def test_flip_rotate_moves_boxes_with_masks():
    size = 32
    mask = torch.zeros(1, size, size, dtype=torch.uint8)
    mask[0, 3:9, 20:30] = 1  # rows 3..8, columns 20..29
    box = torch.tensor([[20.0, 3.0, 30.0, 9.0]])
    for seed in range(16):
        torch.manual_seed(seed)
        _, m, b = flip_rotate(torch.zeros(3, size, size), mask.clone(), box, size)
        rows = torch.nonzero(m[0].any(dim=1)).flatten()
        cols = torch.nonzero(m[0].any(dim=0)).flatten()
        expected = [cols[0], rows[0], cols[-1] + 1, rows[-1] + 1]
        assert b[0].tolist() == [float(v) for v in expected]


def test_model_trains_with_a_gated_instance():
    model = build(pretrained=False).train()
    masks = torch.zeros(2, 1024, 1024, dtype=torch.uint8)
    masks[0, 100:140, 100:180] = 1
    masks[1] = UNKNOWN  # a Graph-W instance: box and class only
    target = {
        "boxes": torch.tensor(
            [[100.0, 100.0, 180.0, 140.0], [500.0, 500.0, 560.0, 530.0]]
        ),
        "labels": torch.tensor([1, 2]),
        "masks": masks,
    }
    losses = model([torch.rand(3, 1024, 1024)], [target])
    assert set(losses) >= {"loss_mask", "loss_classifier", "loss_box_reg"}
    assert all(torch.isfinite(v) for v in losses.values())


def test_weighted_class_loss_with_equal_weights_is_torchvision():
    torch.manual_seed(0)
    logits, boxes = torch.randn(6, 26), torch.randn(6, 26 * 4)
    labels, targets = [torch.tensor([0, 0, 3, 7, 0, 3])], [torch.randn(6, 4)]
    plain = torchvision_fastrcnn_loss(logits, boxes, labels, targets)
    weighted = weighted_fastrcnn_loss(torch.ones(26), logits, boxes, labels, targets)
    assert all(torch.allclose(a, b) for a, b in zip(plain, weighted, strict=True))


def tiles_with_one_rare_class(tmp_path):
    """11 tiles: class 1 on 10 of them, class 2 on one, and one tile with neither."""
    images = [{"id": i, "board": "b", "source": "Graph-F"} for i in range(11)]
    anns = [{"image_id": i, "category_id": 1} for i in range(10)]
    anns.append({"image_id": 0, "category_id": 2})
    (tmp_path / "annotations.json").write_text(
        json.dumps({"images": images, "annotations": anns})
    )
    return Tiles(tmp_path, lambda b: True, "graph_f_only")


def test_class_weight_favours_rare_classes_and_keeps_background(tmp_path):
    w = tiles_with_one_rare_class(tmp_path).class_weight(0.5)
    assert w[0] == 1  # background
    assert math.isclose(w[2] / w[1], math.sqrt(10), rel_tol=1e-6)
    assert math.isclose(10 * w[1] + w[2], 11, rel_tol=1e-6)  # instances average 1


def test_repeat_factors_favour_tiles_with_rare_classes(tmp_path):
    r = tiles_with_one_rare_class(tmp_path).repeat_factors(0.5)
    assert math.isclose(r[0], math.sqrt(0.5 * 11 / 1), rel_tol=1e-6)  # class 2: 1 of 11
    assert r[1:].tolist() == [1.0] * 10  # class 1 is common; the empty tile gets 1


def test_scale_jitter_evaluates_at_the_tile_size():
    assert train_sizes(0.0) == [1024]
    sizes = train_sizes(0.25)
    assert sizes == [768, 896, 1152, 1280, 1024]  # the last is the evaluation size
    model = build(pretrained=False, scale_jitter=0.25).eval()
    images, _ = model.transform([torch.rand(3, 1024, 1024)])
    assert images.tensors.shape[-2:] == (1024, 1024)
    model.transform.min_size = (1280,)  # what train_epoch sets for one batch
    images, _ = model.transform([torch.rand(3, 1024, 1024)])
    assert images.tensors.shape[-2:] == (1280, 1280)


def test_validation_loss_is_at_the_tile_size_even_with_jitter():
    model = build(pretrained=False, scale_jitter=0.25)
    loss_mode(model)
    target = {
        "boxes": torch.tensor([[10.0, 10.0, 50.0, 40.0]]),
        "labels": torch.tensor([1]),
        "masks": torch.zeros(1, 1024, 1024, dtype=torch.uint8),
    }
    for _ in range(5):
        images, _ = model.transform([torch.rand(3, 1024, 1024)], [dict(target)])
        assert images.tensors.shape[-2:] == (1024, 1024)
    assert model.roi_heads.training  # still returns losses


def test_brightness_contrast_keeps_range_and_shape():
    torch.manual_seed(0)
    image = torch.rand(3, 64, 64)
    out = brightness_contrast(image.clone())
    assert out.shape == image.shape and out.min() >= 0 and out.max() <= 1
    assert not torch.equal(out, image)  # changed by random factors in [0.8, 1.2]
