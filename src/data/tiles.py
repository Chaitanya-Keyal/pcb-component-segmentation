"""Cut boards into overlapping square tiles and clip instances to them.

A board shorter than a tile along an axis gets one tile on that axis, padded
on the right or bottom with black.
"""

import dataclasses

import numpy as np
from pycocotools import mask as mask_utils

from src.common.masks import decode


def grid_starts(length, tile, overlap):
    """Tile offsets along one axis; the last tile is pulled back to end at the edge."""
    if length <= tile:
        return [0]
    return list(range(0, length - tile, tile - overlap)) + [length - tile]


def tile_grid(width, height, tile, overlap):
    """(x0, y0) of every tile covering a board, row by row."""
    return [
        (x0, y0)
        for y0 in grid_starts(height, tile, overlap)
        for x0 in grid_starts(width, tile, overlap)
    ]


def cut_tile(image, x0, y0, tile):
    crop = image[y0 : y0 + tile, x0 : x0 + tile]
    if crop.shape[:2] == (tile, tile):
        return crop
    out = np.full((tile, tile) + image.shape[2:], 0, dtype=image.dtype)
    out[: crop.shape[0], : crop.shape[1]] = crop
    return out


@dataclasses.dataclass(slots=True)
class BoardMask:
    """One annotation rasterised once, cropped to its extent in board pixels."""

    ann: dict
    x: int
    y: int
    mask: np.ndarray  # bool, (h, w)
    area: int  # full area, the denominator of visible_fraction


def rasterise(ann, width, height):
    """A board-level COCO annotation as a mask cropped to its box.

    Box-only annotations are filled from the bbox, true masks decoded from their RLE.
    """
    x, y, w, h = ann["bbox"]
    if not ann["has_true_mask"]:
        return BoardMask(ann, x, y, np.ones((h, w), dtype=bool), w * h)
    # copy(): a slice would keep the whole board-size mask alive, one per component.
    mask = decode(ann["segmentation"])[y : y + h, x : x + w].copy()
    return BoardMask(ann, x, y, mask, int(mask.sum()))


def board_boxes(masks):
    """[x1, y1, x2, y2] per board mask."""
    boxes = [[m.x, m.y, m.x + m.mask.shape[1], m.y + m.mask.shape[0]] for m in masks]
    return np.array(boxes, dtype=np.int64).reshape(-1, 4)


def encode_rle(part, x, y, buffer):
    """COCO RLE of `part` placed at (x, y) in a tile-sized frame.

    `buffer` is a reused Fortran-order uint8 tile of zeros; it is cleared again
    afterwards, which is much cheaper than allocating a tile per instance.
    """
    h, w = part.shape
    buffer[y : y + h, x : x + w] = part
    rle = mask_utils.encode(buffer)
    buffer[y : y + h, x : x + w] = 0
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def tile_annotations(masks, boxes, x0, y0, tile, min_area, buffer):
    """Annotation fields, in tile coordinates, for every instance visible in a tile."""
    hit = np.flatnonzero(
        (boxes[:, 0] < x0 + tile)
        & (boxes[:, 2] > x0)
        & (boxes[:, 1] < y0 + tile)
        & (boxes[:, 3] > y0)
    )
    for i in hit:
        bm = masks[i]
        ix1, iy1 = max(bm.x, x0), max(bm.y, y0)
        ix2, iy2 = boxes[i, 2:].clip(max=(x0 + tile, y0 + tile))
        part = bm.mask[iy1 - bm.y : iy2 - bm.y, ix1 - bm.x : ix2 - bm.x]
        area = int(part.sum())
        if area < min_area:
            continue
        rows = np.flatnonzero(part.any(axis=1))
        cols = np.flatnonzero(part.any(axis=0))
        x, y = ix1 - x0, iy1 - y0
        yield {
            "category_id": bm.ann["category_id"],
            "bbox": [
                x + int(cols[0]),
                y + int(rows[0]),
                int(cols[-1] - cols[0] + 1),
                int(rows[-1] - rows[0] + 1),
            ],
            "area": area,
            "iscrowd": 0,
            "segmentation": encode_rle(part, x, y, buffer),
            "has_true_mask": bm.ann["has_true_mask"],
            "visible_fraction": round(area / bm.area, 4),
            "source_ann_id": bm.ann["id"],
        }
