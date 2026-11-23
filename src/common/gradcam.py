"""Grad-CAM for the Mask2Former (Question 1(d) and Question 2(c)).

Grad-CAM (Selvaraju et al., ICCV 2017) shows which positions of a spatial layer a score depends
on. With the layer's activation A (C x h x w) and a differentiable score y:

    weight_c = mean over (h, w) of dy/dA_c          how much channel c matters
    cam      = ReLU(sum over c of weight_c x A_c)   where the channels that matter are active

then bilinear upsampling to the input size. It uses activations and their gradients, never the
transformer decoder's attention weights: a gradient map and an attention matrix are different
things and must not be confused.

A board is predicted tile by tile, so grad_cam returns the raw map; stitch the tiles' maps first
and normalize() once per board, or the tiles would not be comparable.

Only torch, numpy and OpenCV are imported: the standalone inference_*.py scripts copy these
functions in.

Layers to support (names under Hugging Face's Mask2FormerForUniversalSegmentation, with or
without the leading "model."):
    pixel_level_module.decoder.mask_projection    (1, 256, H/4, W/4) the pixel decoder's output,
                                                  the map the masks are read from
    pixel_level_module.decoder.adapter_1          (1, 256, H/4, W/4)
    pixel_level_module.encoder._backbone.blocks.6 (1, 320, H/32, W/32) the last backbone stage
The mask-logit size is read from the outputs, never assumed (masks at 1/2 resolution work too).
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F

MASK_FEATURES = "pixel_level_module.decoder.mask_projection"
ADAPTER = "pixel_level_module.decoder.adapter_1"
BACKBONE = "pixel_level_module.encoder._backbone.blocks.6"
LAYERS = (MASK_FEATURES, ADAPTER, BACKBONE)


def _submodule(model, layer):
    """model.get_submodule(layer), also when the name leaves out the leading "model." of the
    Hugging Face wrapper."""
    try:
        return model.get_submodule(layer)
    except AttributeError:
        return model.get_submodule(f"model.{layer}")


def grad_cam(model, layer, pixel_values, score_fn):
    """The Grad-CAM of score_fn at a layer, for one image.

    pixel_values: 1 x 3 x H x W float tensor (already normalized) on the model's device.
    score_fn: outputs -> scalar tensor (semantic_score or instance_score).
    Returns an H x W float32 array at the input size, finite and >= 0, not normalized.

    One forward pass with a hook on the layer, one backward pass from the score. The graph to
    differentiate starts at the layer: the weights are frozen for the pass and the hook hands
    on a copy of the layer's output that needs a gradient, so nothing computed before the layer
    is kept for the backward pass (on a CPU, a 1024 px tile otherwise holds gigabytes of
    activations). The gradient at the layer is the same as with a graph from the input. The
    hook is removed also when an error occurs; the model's mode, weights and requires_grad
    flags are left as they were and no parameter keeps a gradient.
    """
    if pixel_values.ndim != 4 or pixel_values.shape[0] != 1:
        raise ValueError(f"expected one image (1 x 3 x H x W), got {tuple(pixel_values.shape)}")
    module = _submodule(model, layer)
    held = []

    def keep(_module, _inputs, output):
        first = output[0] if isinstance(output, tuple) else output
        start = first.detach().requires_grad_(True)  # where the graph begins
        held.append(start)
        passed = start.clone()  # not a leaf, so later in-place operations stay allowed
        return (passed, *output[1:]) if isinstance(output, tuple) else passed

    flags = [p.requires_grad for p in model.parameters()]
    handle = module.register_forward_hook(keep)
    try:
        model.requires_grad_(False)
        with torch.enable_grad():
            outputs = model(pixel_values=pixel_values.detach())
            activation = held[0]
            (grad,) = torch.autograd.grad(score_fn(outputs), activation)
            weight = grad.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weight * activation).sum(dim=1, keepdim=True))
            cam = F.interpolate(
                cam.detach(), size=pixel_values.shape[-2:], mode="bilinear", align_corners=False
            )
    finally:
        handle.remove()
        for p, flag in zip(model.parameters(), flags, strict=True):
            p.requires_grad_(flag)
        model.zero_grad(set_to_none=True)
    return cam[0, 0].cpu().numpy().astype(np.float32)


def normalize(cam):
    """cam divided by its maximum, so it lies in [0, 1]; an all-zero map stays zero."""
    top = float(cam.max())
    return cam / top if top > 0 else cam


def _as_region(region, like):
    """region (numpy or torch bool, at mask-logit size) as a bool tensor on like's device."""
    region = torch.as_tensor(region, device=like.device).bool()
    if region.shape != like.shape[-2:]:
        raise ValueError(f"region is {tuple(region.shape)}, the mask logits {tuple(like.shape)}")
    return region


def semantic_score(class_id, region=None):
    """A score_fn for a whole class (class_id 1-25), the way Mask2Former builds its semantic map:
    seg[c] = sum over queries q of softmax(class_logits)[q, c] x sigmoid(mask_logits)[q], the
    "no object" column dropped. The score is the sum of seg[class_id - 1] over region (a bool map
    at mask-logit size), or over every pixel when region is None."""

    def score_fn(outputs):
        probs = outputs.class_queries_logits[0].softmax(-1)[:, class_id - 1]
        masks = outputs.masks_queries_logits[0].sigmoid()
        seg = torch.einsum("q,qhw->hw", probs, masks)
        return seg.sum() if region is None else seg[_as_region(region, masks)].sum()

    return score_fn


def instance_score(query, class_id, region=None):
    """A score_fn for query `query` taken as an instance of class_id (1-25; the class is given
    because post-processing can report one query under more than one class): its class logit
    for class_id plus the mean of its mask logits over the instance's own pixels. Those pixels
    are region (the instance's final mask at mask-logit size) when it is given and not empty,
    else where the query's mask logit is positive, else the whole map."""

    def score_fn(outputs):
        logits = outputs.masks_queries_logits[0, query]
        inside = None if region is None else _as_region(region, logits)
        if inside is None or not inside.any():
            inside = logits.detach() > 0
        if not inside.any():
            inside = torch.ones_like(inside)
        return outputs.class_queries_logits[0, query, class_id - 1] + logits[inside].mean()

    return score_fn


def heatmap_overlay(image, cam, alpha=0.5):
    """image (H x W x 3 uint8 RGB) blended with cam (H x W float in [0, 1]) drawn in the JET
    colour map: (1 - alpha) x image + alpha x heat. Returns H x W x 3 uint8 RGB."""
    if image.shape[:2] != cam.shape:
        raise ValueError(f"image is {image.shape[:2]}, the map {cam.shape}")
    heat = cv2.applyColorMap((np.clip(cam, 0, 1) * 255).round().astype(np.uint8), cv2.COLORMAP_JET)
    blended = (1 - alpha) * image.astype(np.float32) + alpha * heat[..., ::-1]  # BGR to RGB
    return np.ascontiguousarray(blended.round().astype(np.uint8))
