"""Exercise 1 model and batching checks.

python -m pytest tests
"""

import pytest
import torch

from src.classification.data import augment, train_batches
from src.classification.models import MODELS, build


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("use_size", [False, True])
def test_models_give_25_scores(name, use_size):
    model = build(name, pretrained=False, use_size=use_size).eval()
    assert model(torch.zeros(2, 3, 64, 64), torch.ones(2, 2)).shape == (2, 25)


@pytest.mark.parametrize(
    ("class_balance", "rare_share"), [(0, 0.1), (0.5, 0.25), (1, 0.5)]
)
def test_class_balance(class_balance, rare_share):
    # 900 crops of class 0 and 100 of class 1. With weight n ** -b per crop, class 1's share
    # of draws is 100 ** (1 - b) / (900 ** (1 - b) + 100 ** (1 - b)): 0.1, 0.25 and 0.5.
    torch.manual_seed(0)
    labels = torch.cat([torch.zeros(900), torch.ones(100)]).long()
    drawn = torch.cat(
        [
            y
            for _ in range(20)
            for _, y in train_batches((labels, labels), 256, class_balance)
        ]
    )
    assert drawn.float().mean().item() == pytest.approx(rare_share, abs=0.02)


def test_augment_keeps_shape_and_range():
    x = torch.rand(64, 3, 16, 16)
    out = augment(x.clone())
    assert out.shape == x.shape and out.min() >= 0 and out.max() <= 1
