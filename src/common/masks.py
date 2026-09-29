"""COCO RLE helpers for masks kept cropped to their component."""

import numpy as np
from pycocotools import mask as mask_utils


def crop_to_rle(mask, x, y, height, width):
    """Board-size COCO RLE of a cropped bool mask placed at (x, y).

    Built from the mask's runs, so no board-size array is allocated. COCO RLE lists
    alternating run lengths of 0s and 1s, reading the image column by column; a zero
    row above and below the crop closes every run inside its own column.
    """
    h, w = mask.shape
    padded = np.zeros((h + 2, w), dtype=np.int8)
    padded[1:-1] = mask
    edges = np.flatnonzero(np.diff(padded.ravel(order="F"))) + 1
    col, row = np.divmod(edges, h + 2)
    starts_ends = (x + col) * height + y + row - 1
    # A run reaching the bottom of the image continues at the top of the next column.
    joined = np.flatnonzero(starts_ends[1:-1:2] == starts_ends[2::2]) * 2 + 1
    starts_ends = np.delete(starts_ends, np.concatenate([joined, joined + 1]))
    counts = np.diff(np.concatenate([[0], starts_ends, [height * width]]))
    if (
        counts[-1] == 0
    ):  # the mask reaches the last pixel, so there is no final run of 0s
        counts = counts[:-1]
    rle = mask_utils.frPyObjects(
        {"counts": counts.tolist(), "size": [height, width]}, height, width
    )
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def decode(rle):
    """Bool mask from a COCO RLE whose counts may be a str, as stored in JSON."""
    counts = rle["counts"]
    return mask_utils.decode(
        dict(rle, counts=counts.encode() if isinstance(counts, str) else counts)
    ).astype(bool)
