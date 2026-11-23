"""Assignment II's model: a compact Mask2Former (Cheng et al., CVPR 2022) for the 25 classes.

Hugging Face's Mask2Former with timm's EfficientNet-B0 (ImageNet weights) in place of the Swin
backbone, and the rest seeded from the COCO instance model
facebook/mask2former-swin-tiny-coco-instance: the pixel decoder (multi-scale deformable
attention) and the first six masked-attention decoder layers load as they are. Only the
layers whose shapes change start fresh: the 1x1 projections of the backbone features (new
channel counts) and the class head (25 classes and "no object").

The backbone's BatchNorm layers are frozen (statistics and scale/shift), as Mask2Former's own
recipe does with its ResNet backbones: batches of 8 tiles, some of them mostly black padding,
give noisy statistics, and frozen layers behave the same in training and inference, so the
averaged (EMA) weights need no statistics of their own.

With mask_stride 2 the pixel decoder gains a stride-2 level fed by the backbone's first stage,
so masks are predicted at 1/2 instead of 1/4 of the input resolution (src/instance/loss.py
explains why small parts need it). COCO has no such level: its stride-4 level is loaded into
ours, and the new one starts fresh.
"""

import os
import pathlib

import torch
from safetensors.torch import load_file
from torch import nn
from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation, TimmBackboneConfig

from src.common.taxonomy import NUM_CLASSES

WEIGHTS = pathlib.Path(os.environ.get("TORCH_HOME", "~/.cache/torch")).expanduser()
WEIGHTS = WEIGHTS / "hub" / "checkpoints"  # filled by scripts/fetch_weights.sh
COCO = "mask2former_swin_tiny_coco_instance.safetensors"
BACKBONE = "efficientnet_b0.ra_in1k.safetensors"
# ImageNet statistics, which both the backbone and the COCO model were trained with.
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def config(m):
    """The Hugging Face config for model settings m (instance.model in config.yml)."""
    stride2 = m["mask_stride"] == 2
    return Mask2FormerConfig(
        num_labels=NUM_CLASSES,
        num_queries=m["num_queries"],
        encoder_layers=m["encoder_layers"],
        # Hugging Face counts the prediction from the initial queries as a layer too.
        decoder_layers=m["decoder_layers"],
        feature_strides=(2, 4, 8, 16, 32) if stride2 else (4, 8, 16, 32),
        common_stride=m["mask_stride"],
        backbone_config=TimmBackboneConfig(
            backbone="efficientnet_b0",
            # EfficientNet-B0's stages at strides 2, 4, 8, 16 and 32
            out_indices=(0, 1, 2, 3, 4) if stride2 else (1, 2, 3, 4),
            use_pretrained_backbone=False,
        ),
    )


def build(m, pretrained=True):
    model = Mask2FormerForUniversalSegmentation(config(m))
    if pretrained:
        load_pretrained(model, m["mask_stride"] == 2)
    for layer in batchnorms(model):
        layer.requires_grad_(False)
    return model


def batchnorms(model):
    backbone = model.model.pixel_level_module.encoder
    return [m for m in backbone.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]


def train_mode(model):
    """Training mode, with the frozen BatchNorm layers kept on their stored statistics."""
    model.train()
    for layer in batchnorms(model):
        layer.eval()


def load_pretrained(model, stride2):
    """ImageNet weights into the backbone, COCO weights into everything else that keeps its
    shape. Returns the names of the parameters that start fresh, after checking that they are
    exactly the ones whose shapes changed, so a renamed layer cannot silently train from
    scratch."""
    for name in (BACKBONE, COCO):
        if not (WEIGHTS / name).exists():
            raise SystemExit(f"{WEIGHTS / name} is missing; run scripts/fetch_weights.sh")
    backbone = model.model.pixel_level_module.encoder._backbone
    missing, _ = backbone.load_state_dict(load_file(WEIGHTS / BACKBONE), strict=False)
    if missing:
        raise RuntimeError(f"backbone weights missing for {missing}")
    coco = load_file(WEIGHTS / COCO)
    if stride2:  # COCO's only extra FPN level is stride 4, named level 1; here it is level 2
        coco = {
            k.replace("decoder.adapter_1.", "decoder.adapter_2.").replace(
                "decoder.layer_1.", "decoder.layer_2."
            ): v
            for k, v in coco.items()
        }
    own = model.state_dict()
    taken = {
        k: v
        for k, v in coco.items()
        if k in own and own[k].shape == v.shape and "._backbone." not in k
    }
    for k, v in coco.items():
        if ".queries_" in k and own[k].shape != v.shape:
            # More queries than COCO's 100: the extra ones start as copies, each a little off.
            rows = len(own[k])
            again = v.repeat(-(-rows // len(v)), 1)[:rows]
            extra = (torch.arange(rows) >= len(v))[:, None]
            taken[k] = again + 0.02 * torch.randn_like(again) * extra
    model.load_state_dict(taken, strict=False)
    fresh = sorted(
        k for k, _ in model.named_parameters() if k not in taken and "._backbone." not in k
    )
    expected = ("input_projections.", "class_predictor.")
    expected += ("adapter_1.", "layer_1.", "adapter_2.0.") if stride2 else ("adapter_1.0.",)
    unexpected = [k for k in fresh if not any(e in k for e in expected)]
    if unexpected:
        raise RuntimeError(f"no pretrained weights for {unexpected}")
    return fresh


def load(path, device="cuda"):
    """A trained model on device and in eval mode, from a run's best.pt or a frozen checkpoint
    (scripts/a2_freeze.py), with what was saved beside the weights."""
    saved = torch.load(path, map_location=device, weights_only=True)
    settings = saved["model"] if "model" in saved else saved["settings"]
    model = Mask2FormerForUniversalSegmentation(config(settings))
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval(), saved


def count_params(model):
    """Every parameter the model holds (all of them run at inference), and the trainable ones."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
