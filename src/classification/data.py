"""Crops as GPU tensors, with class-balanced batching and augmentation done on the GPU.

All crops fit in GPU memory (27,621 crops take 340 MB at 64 px, 1.4 GB at 128 px), so
there is no DataLoader: each batch is an index into one tensor, which keeps the GPU busy
with 4 CPUs. A split is (images, labels, sizes).
"""

import collections
import json
import pathlib
import re

import numpy as np
import torch
import torch.nn.functional as F

from src.common.taxonomy import NUM_CLASSES
from src.data.crops import load_crops

# ImageNet statistics; the pretrained models expect inputs normalised with them.
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_tensors(arrays, device):
    """uint8 images as N x 3 x H x W, labels shifted to 0..24 for the loss, and box sizes.

    The size is the log of the box's longer and shorter side, so it does not change when
    augmentation rotates the crop, then the same two relative to the board's median box.
    Photos differ about 50x in pixels per millimetre, so the relative size says more about
    the part than the pixel count. It needs every box of the board, which holds because
    splits are by board (the random_val diagnostic aside); models.py picks the columns.
    """
    images = torch.from_numpy(arrays["images"]).permute(0, 3, 1, 2).contiguous()
    labels = torch.from_numpy(arrays["labels"].astype(np.int64)) - 1
    wh = np.maximum(arrays["bbox"][:, 2:], 1)
    sides = np.log(np.stack([wh.max(1), wh.min(1)], 1))
    boards = arrays["board"]
    median = {b: np.median(sides[boards == b], axis=0) for b in np.unique(boards)}
    relative = sides - np.array([median[b] for b in boards]).reshape(-1, 2)
    sizes = torch.from_numpy(np.concatenate([sides, relative], 1).astype(np.float32))
    return images.to(device), labels.to(device), sizes.to(device)


def val_boards(fold=None):
    """The validation boards: data/val_split.json, or cross-validation fold `fold` of
    data/cv_folds.json."""
    if fold is None:
        sources = json.loads(pathlib.Path("data/val_split.json").read_text())["sources"]
        return [b for s in sources.values() for b in s["val_boards"]]
    return json.loads(pathlib.Path("data/cv_folds.json").read_text())["folds"][fold]


def load_split(crops_path, held_out, device, random_val=0.0, source=None):
    """Official train crops split into train and val by board: val is the held_out boards.

    For comparison with papers that split crops at random, random_val > 0 instead holds out
    that fraction of crops at random (crops of one board can land on both sides), and
    source keeps only one source's crops. Not used to choose anything.
    """
    crops = load_crops(crops_path)
    if source:
        crops = {k: v[crops["source"] == source] for k, v in crops.items()}
    if random_val:
        is_val = np.random.default_rng(0).random(len(crops["labels"])) < random_val
    else:
        is_val = np.isin(crops["board"], held_out)
    train = {k: v[~is_val] for k, v in crops.items()}
    val = {k: v[is_val] for k, v in crops.items()}
    once = torch.from_numpy(board_side_weights(train["board"])).to(device)
    return to_tensors(train, device), to_tensors(val, device), once


def board_side(board):
    """The board side an image shows: GraphPCB has several captures of some sides
    (pcb_8f_cc_3, pcb_8f_cc_5, ...; ML450_Top1, ML450_Top2)."""
    m = re.match(r"pcb_\d+[fb]", board)
    return m.group() if m else re.sub(r"(Top|Bottom)\d+$", r"\1", board)


def board_side_weights(boards):
    """Per crop, 1 / (captures of its board side), so every side counts once in total."""
    sides = [board_side(b) for b in boards]
    captures = collections.defaultdict(set)
    for side, board in zip(sides, boards, strict=True):
        captures[side].add(board)
    return np.array([1 / len(captures[s]) for s in sides], dtype=np.float32)


def train_batches(split, batch_size, class_balance, crop_weight=None):
    """One epoch of random batches, each crop drawn with weight n_class ** -class_balance.

    0 keeps the natural class mix, 1 makes every class equally likely, and 0.5 sits between,
    so rare classes are seen more often without repeating their few crops too much.
    crop_weight, if given, multiplies each crop's weight (board_side_weights).
    """
    labels = split[1]
    weights = crop_weight
    if class_balance:
        counts = torch.bincount(labels, minlength=NUM_CLASSES).float()
        weights = counts[labels] ** -class_balance * (1 if weights is None else weights)
    if weights is None:
        order = torch.randperm(len(labels), device=labels.device)
    else:
        order = torch.multinomial(weights, len(labels), replacement=True)
    for i in range(0, len(order), batch_size):
        idx = order[i : i + batch_size]
        yield tuple(t[idx] for t in split)


def predict_batches(split, batch_size=1024):
    """The crops in order, in fixed-size batches."""
    for i in range(0, len(split[1]), batch_size):
        yield tuple(t[i : i + batch_size] for t in split)


def augment(x):
    """Random 90-degree rotation, horizontal flip, brightness and contrast, per crop.

    Components sit on the board at any right angle and either way round, so rotating or
    flipping a crop leaves its class unchanged. Crops are square, so shapes are kept.
    """
    n = len(x)
    k = torch.randint(4, (n,), device=x.device)
    for r in (1, 2, 3):
        x[k == r] = torch.rot90(x[k == r], r, (2, 3))
    flip = torch.rand(n, device=x.device) < 0.5
    x[flip] = x[flip].flip(3)
    brightness = 1 + 0.2 * (2 * torch.rand(n, 1, 1, 1, device=x.device) - 1)
    contrast = 1 + 0.2 * (2 * torch.rand(n, 1, 1, 1, device=x.device) - 1)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    return (((x - mean) * contrast + mean) * brightness).clamp(0, 1)


def prepare(images, size, do_augment=False):
    """uint8 crops to normalised float inputs at size x size."""
    x = images.float() / 255
    if do_augment:
        x = augment(x)
    if x.shape[-1] != size:
        x = F.interpolate(
            x, size=(size, size), mode="bilinear", align_corners=False, antialias=True
        )
    return (x - MEAN.to(x.device)) / STD.to(x.device)
