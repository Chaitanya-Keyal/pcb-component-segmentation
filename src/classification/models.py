"""The Exercise 1 candidates: a small CNN trained from scratch and three pretrained
torchvision classifiers with their 1000-class ImageNet layer swapped for a 25-class one.
"""

import torchvision
from torch import nn

from src.common.taxonomy import NUM_CLASSES

PRETRAINED = ("mobilenet_v3_small", "regnet_y_400mf", "efficientnet_b0")
MODELS = ("small_cnn", *PRETRAINED)


def conv_bn(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class SmallCNN(nn.Module):
    """Four stages of two 3x3 convolutions, each halving the size: 64 -> 32 -> 16 -> 8 -> 4.
    Then one number per channel (global average pool) and a linear layer to 25 scores.
    """

    def __init__(self, num_classes=NUM_CLASSES, widths=(16, 32, 64, 128)):
        super().__init__()
        layers, c_in = [], 3
        for c in widths:
            layers += [conv_bn(c_in, c), conv_bn(c, c), nn.MaxPool2d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(c_in, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


def build(name, pretrained=True):
    if name == "small_cnn":
        return SmallCNN()
    model = getattr(torchvision.models, name)(weights="DEFAULT" if pretrained else None)
    if hasattr(model, "fc"):  # RegNet
        model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    else:  # MobileNet, EfficientNet
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, NUM_CLASSES)
    return model


def count_params(model):
    """(total, trainable). Trainable is P_i in the efficiency term."""
    params = list(model.parameters())
    return (
        sum(p.numel() for p in params),
        sum(p.numel() for p in params if p.requires_grad),
    )
