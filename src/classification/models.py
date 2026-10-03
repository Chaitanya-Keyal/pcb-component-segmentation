"""The Exercise 1 candidates: a small CNN trained from scratch and three pretrained
torchvision classifiers, each ending in a new 25-class layer.

Every model is a feature extractor followed by that layer. With use_size, the box's
size is fed in beside the image features: crops are all resized to one square, so
without it a 20 px inductor and a 300 px one look the same.
"""

import torch
import torchvision
from torch import nn

from src.common.taxonomy import NUM_CLASSES

PRETRAINED = (
    "mobilenet_v3_small",
    "regnet_y_400mf",
    "efficientnet_b0",
    "efficientnet_b2",
    "convnext_tiny",
)
MODELS = ("small_cnn", *PRETRAINED)
SIZE_DIM = 32


def conv_bn(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


def small_cnn(widths=(16, 32, 64, 128)):
    """Four stages of two 3x3 convolutions, each halving the size: 64 -> 32 -> 16 -> 8 -> 4.
    Then one number per channel (global average pool): 128 features.
    """
    layers, c_in = [], 3
    for c in widths:
        layers += [conv_bn(c_in, c), conv_bn(c, c), nn.MaxPool2d(2)]
        c_in = c
    layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2)]
    return nn.Sequential(*layers), c_in


def torchvision_features(name, pretrained):
    """A torchvision classifier with its last (ImageNet) layer removed."""
    model = getattr(torchvision.models, name)(weights="DEFAULT" if pretrained else None)
    if hasattr(model, "fc"):  # RegNet
        dim, model.fc = model.fc.in_features, nn.Identity()
    else:  # MobileNet, EfficientNet, ConvNeXt
        dim, model.classifier[-1] = model.classifier[-1].in_features, nn.Identity()
    return model, dim


class Classifier(nn.Module):
    def __init__(self, features, dim, use_size, relative_size=False):
        super().__init__()
        self.features = features
        # The absolute log-sides, plus with relative_size the sides relative to the board's
        # median box (data.to_tensors). BatchNorm scales them to a steady range.
        self.size_inputs = 4 if relative_size else 2
        self.size = (
            nn.Sequential(
                nn.BatchNorm1d(self.size_inputs),
                nn.Linear(self.size_inputs, SIZE_DIM),
                nn.ReLU(),
            )
            if use_size
            else None
        )
        self.head = nn.Linear(dim + (SIZE_DIM if use_size else 0), NUM_CLASSES)

    def forward(self, x, size=None):
        f = self.features(x)
        if self.size is not None:
            f = torch.cat([f, self.size(size[:, : self.size_inputs])], dim=1)
        return self.head(f)


def build(name, pretrained=True, use_size=False, relative_size=False):
    features, dim = (
        small_cnn() if name == "small_cnn" else torchvision_features(name, pretrained)
    )
    return Classifier(features, dim, use_size, relative_size)


def count_params(model):
    """(total, trainable). Trainable is P_i in the efficiency term."""
    params = list(model.parameters())
    return (
        sum(p.numel() for p in params),
        sum(p.numel() for p in params if p.requires_grad),
    )
