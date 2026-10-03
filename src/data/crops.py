"""Component crops for Exercise 1 (classification).

Each annotated box is cut from its board with some surrounding context and
letterboxed to a small square. Letterboxing keeps the aspect ratio, which
carries class information (resistors are long and thin, ICs square-ish). The
unused border is filled with black.

All crops of one split go in a single .npz, because the cluster's network
storage is slow with many small files.
"""

import pathlib

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src.common.taxonomy import ID_TO_ABBREV

# Boards reach 8291x4968, well past Pillow's default bomb threshold.
Image.MAX_IMAGE_PIXELS = None

FIELDS = ("images", "labels", "ann_id", "board", "source", "bbox")


def load_board(path):
    """Board image as an HxWx3 uint8 RGB array."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def crop_instance(board, bbox, size, context_pad):
    """Cut an x,y,w,h box plus context_pad of its size per side, letterboxed to size x size."""
    x, y, w, h = bbox
    height, width = board.shape[:2]
    # Clipping means boxes on the board edge lose context on that side.
    x0, y0 = max(0, int(x - context_pad * w)), max(0, int(y - context_pad * h))
    x1 = min(width, int(np.ceil(x + w + context_pad * w)))
    y1 = min(height, int(np.ceil(y + h + context_pad * h)))
    patch = board[y0:y1, x0:x1]

    ph, pw = patch.shape[:2]
    scale = size / max(ph, pw)
    new_w, new_h = max(1, round(pw * scale)), max(1, round(ph * scale))
    # INTER_AREA avoids aliasing when shrinking; only tiny parts get enlarged.
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(patch, (new_w, new_h), interpolation=interp)

    out = np.zeros((size, size, 3), dtype=np.uint8)
    top, left = (size - new_h) // 2, (size - new_w) // 2
    out[top : top + new_h, left : left + new_w] = resized
    return out


def crop_path(root, split, size, context_pad):
    """crops_<split>_<size>_pad<percent>.npz, e.g. crops_train_128_pad15.npz."""
    return (
        pathlib.Path(root) / f"crops_{split}_{size}_pad{round(context_pad * 100)}.npz"
    )


def save_crops(path, arrays):
    np.savez_compressed(path, **{k: arrays[k] for k in FIELDS})


def load_crops(path):
    """Load a crops .npz into a dict of aligned arrays keyed by FIELDS."""
    with np.load(path) as data:
        return {k: data[k] for k in FIELDS}


def preview_grid(images, labels, per_class=8, seed=0):
    """Random crops, one row per class present, labelled with abbreviation and count."""
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    tile, gap, label_w = images.shape[1] * 2, 4, 64

    grid = Image.new(
        "RGB",
        (label_w + per_class * (tile + gap), len(classes) * (tile + gap)),
        "white",
    )
    draw = ImageDraw.Draw(grid)
    for row, cid in enumerate(classes):
        idx = np.flatnonzero(labels == cid)
        top = row * (tile + gap)
        draw.text(
            (4, top + tile // 2 - 6),
            f"{ID_TO_ABBREV[int(cid)]} {len(idx)}",
            fill="black",
        )
        for col, i in enumerate(
            rng.choice(idx, size=min(per_class, len(idx)), replace=False)
        ):
            tile_im = Image.fromarray(images[i]).resize((tile, tile), Image.NEAREST)
            grid.paste(tile_im, (label_w + col * (tile + gap), top))
    return grid
