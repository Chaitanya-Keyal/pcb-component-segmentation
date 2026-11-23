"""Grad-CAM (src/common/gradcam.py) on the random Mask2Former of the issue: nothing to download."""

import numpy as np
import pytest
import torch
from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation, TimmBackboneConfig

from src.common.gradcam import (
    ADAPTER,
    BACKBONE,
    LAYERS,
    MASK_FEATURES,
    grad_cam,
    heatmap_overlay,
    instance_score,
    normalize,
    semantic_score,
)

SIZE = 128


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    config = Mask2FormerConfig(
        num_labels=25,
        encoder_layers=6,
        decoder_layers=7,
        backbone_config=TimmBackboneConfig(
            backbone="efficientnet_b0", out_indices=(1, 2, 3, 4), use_pretrained_backbone=False
        ),
    )
    return Mask2FormerForUniversalSegmentation(config).eval()


@pytest.fixture(scope="module")
def pixels():
    torch.manual_seed(1)
    return torch.randn(1, 3, SIZE, SIZE)


@pytest.fixture(scope="module")
def outputs(model, pixels):
    with torch.no_grad():
        return model(pixel_values=pixels)


def test_map_has_the_inputs_size_and_is_finite_and_not_negative(model, pixels):
    cam = grad_cam(model, MASK_FEATURES, pixels, semantic_score(1))
    assert cam.shape == (SIZE, SIZE) and cam.dtype == np.float32
    assert np.isfinite(cam).all() and cam.min() >= 0


def test_normalize_scales_to_one_and_keeps_zero_maps(model, pixels):
    cam = grad_cam(model, MASK_FEATURES, pixels, semantic_score(1))
    unit = normalize(cam)
    assert unit.min() >= 0 and unit.max() == pytest.approx(1.0)
    assert not normalize(np.zeros((4, 4), np.float32)).any()


@pytest.mark.parametrize("layer", LAYERS)
def test_every_layer_works_with_and_without_the_wrapper_prefix(model, pixels, layer):
    score = instance_score(0, 1)
    cam = grad_cam(model, layer, pixels, score)
    assert cam.shape == (SIZE, SIZE) and np.isfinite(cam).all()
    assert np.array_equal(cam, grad_cam(model, f"model.{layer}", pixels, score))


def test_the_three_layers_are_the_ones_of_the_issue(model, pixels):
    shapes = {}
    for layer in (MASK_FEATURES, ADAPTER, BACKBONE):
        module = model.get_submodule(f"model.{layer}")
        handle = module.register_forward_hook(lambda _m, _i, out, k=layer: shapes.update({k: out}))
        with torch.no_grad():
            model(pixel_values=pixels)
        handle.remove()
    assert shapes[MASK_FEATURES].shape == (1, 256, SIZE // 4, SIZE // 4)
    assert shapes[ADAPTER].shape == (1, 256, SIZE // 4, SIZE // 4)
    assert shapes[BACKBONE].shape == (1, 320, SIZE // 32, SIZE // 32)


def test_nothing_is_left_behind(model, pixels):
    before = {k: v.clone() for k, v in model.state_dict().items()}
    for layer in LAYERS:
        grad_cam(model, layer, pixels, instance_score(0, 1))
        assert not _hooks(model.get_submodule(f"model.{layer}"))
    assert all(p.grad is None for p in model.parameters())
    assert not model.training
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())


def test_a_failing_score_still_removes_the_hook(model, pixels):
    def broken(_outputs):
        raise RuntimeError("no score")

    with pytest.raises(RuntimeError):
        grad_cam(model, MASK_FEATURES, pixels, broken)
    assert not _hooks(model.get_submodule(f"model.{MASK_FEATURES}"))
    assert all(p.grad is None for p in model.parameters())


def test_unknown_layer_and_batches_are_refused(model, pixels):
    with pytest.raises(AttributeError):
        grad_cam(model, "pixel_level_module.nope", pixels, semantic_score(1))
    with pytest.raises(ValueError):
        grad_cam(model, MASK_FEATURES, pixels.repeat(2, 1, 1, 1), semantic_score(1))


def test_two_queries_give_different_maps(model, pixels):
    a = grad_cam(model, MASK_FEATURES, pixels, instance_score(0, 1))
    b = grad_cam(model, MASK_FEATURES, pixels, instance_score(7, 1))
    assert not np.allclose(a, b)


def test_semantic_score_with_a_region_matches_the_sum_by_hand(model, pixels, outputs):
    probs = outputs.class_queries_logits[0].softmax(-1)  # (queries, 26)
    masks = outputs.masks_queries_logits[0].sigmoid()  # (queries, h, w)
    h, w = masks.shape[-2:]
    region = np.zeros((h, w), bool)
    region[: h // 2, w // 4 :] = True
    for class_id in (1, 13, 25):
        seg = sum(probs[q, class_id - 1] * masks[q] for q in range(len(probs)))
        by_hand = seg[torch.from_numpy(region)].sum()
        assert semantic_score(class_id, region)(outputs) == pytest.approx(float(by_hand), rel=1e-4)
        assert semantic_score(class_id)(outputs) == pytest.approx(float(seg.sum()), rel=1e-4)


def test_instance_score_is_class_logit_plus_mean_mask_logit(outputs):
    logits = outputs.masks_queries_logits[0, 3]
    h, w = logits.shape
    region = np.zeros((h, w), bool)
    region[2:6, 2:6] = True
    expected = outputs.class_queries_logits[0, 3, 4] + logits[torch.from_numpy(region)].mean()
    assert instance_score(3, 5, region)(outputs) == pytest.approx(float(expected), rel=1e-5)
    # without a region: where the mask logit is positive, else the whole map
    positive = logits[logits > 0]
    rest = positive.mean() if len(positive) else logits.mean()
    expected = outputs.class_queries_logits[0, 3, 4] + rest
    assert instance_score(3, 5)(outputs) == pytest.approx(float(expected), rel=1e-5)


def test_region_of_the_wrong_size_is_refused(outputs):
    with pytest.raises(ValueError):
        semantic_score(1, np.ones((3, 3), bool))(outputs)


def test_overlay_is_a_uint8_rgb_image():
    image = np.full((SIZE, SIZE, 3), 100, np.uint8)
    cam = np.zeros((SIZE, SIZE), np.float32)
    cam[:10, :10] = 1.0
    out = heatmap_overlay(image, cam)
    assert out.shape == (SIZE, SIZE, 3) and out.dtype == np.uint8
    assert out[0, 0, 0] > out[0, 0, 2]  # JET's top is red; RGB order, not BGR
    assert out[-1, -1, 2] > out[-1, -1, 0]  # and its bottom is blue


def _hooks(module):
    return list(module._forward_hooks)


def _from_the_input(model, layer, pixel_values, score_fn):
    """Grad-CAM the textbook way: the input needs a gradient, so the graph runs from it."""
    held = []
    handle = model.get_submodule(f"model.{layer}").register_forward_hook(
        lambda _m, _i, out: held.append(out[0] if isinstance(out, tuple) else out)
    )
    try:
        with torch.enable_grad():
            outputs = model(pixel_values=pixel_values.detach().clone().requires_grad_(True))
            (grad,) = torch.autograd.grad(score_fn(outputs), held[0])
            cam = torch.relu((grad.mean(dim=(2, 3), keepdim=True) * held[0]).sum(dim=1))
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)
    cam = torch.nn.functional.interpolate(
        cam[None].detach(), size=pixel_values.shape[-2:], mode="bilinear", align_corners=False
    )
    return cam[0, 0].numpy()


@pytest.mark.parametrize("layer", LAYERS)
@pytest.mark.parametrize("score", ["semantic", "instance"])
def test_the_graph_from_the_layer_gives_the_maps_of_a_graph_from_the_input(
    model, pixels, layer, score
):
    score_fn = semantic_score(3) if score == "semantic" else instance_score(0, 1)
    ours = grad_cam(model, layer, pixels, score_fn)
    assert np.allclose(ours, _from_the_input(model, layer, pixels, score_fn), rtol=1e-5, atol=1e-7)
    assert all(p.requires_grad for p in model.parameters())  # the flags are given back
