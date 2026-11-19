"""Join per-tile predictions into whole-board instances.

Tiles overlap, so a component near a tile edge is seen by two or four tiles: whole in
some, cut off in others. A component bigger than a tile is only ever seen in pieces.
Two predictions from different tiles are taken to be the same component when their
masks agree inside the area their tiles share (IoU >= merge_iou there). Joined
predictions become one instance: the union of their masks, with the class and score of
the most confident one.
"""

import dataclasses

import numpy as np

from src.common.masks import crop_to_rle


@dataclasses.dataclass
class Piece:
    """One predicted mask, cropped to its extent, placed on the board."""

    x: int
    y: int
    mask: np.ndarray  # bool, (h, w)
    label: int
    score: float
    tile: tuple | None  # (x0, y0, x1, y1) of the tile it was predicted in, in board pixels
    origin: tuple | None = None  # set by the caller to find the prediction again (Grad-CAM)

    @property
    def box(self):
        return self.x, self.y, self.x + self.mask.shape[1], self.y + self.mask.shape[0]


def piece(tile_mask, label, score, x0, y0, tile, board_w, board_h):
    """A Piece from a tile-sized mask. Padding past the board edge is cut off."""
    tile_mask = tile_mask[: board_h - y0, : board_w - x0]
    rows = np.flatnonzero(tile_mask.any(axis=1))
    cols = np.flatnonzero(tile_mask.any(axis=0))
    if not len(rows):
        return None
    mask = tile_mask[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    return Piece(
        x0 + int(cols[0]),
        y0 + int(rows[0]),
        mask.astype(bool),
        int(label),
        float(score),
        (x0, y0, x0 + tile, y0 + tile),
    )


def _window(p, x0, y0, x1, y1):
    """p's mask inside the board rectangle, as a (x1 - x0) x (y1 - y0) bool array."""
    out = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    px0, py0, px1, py1 = p.box
    ix0, iy0, ix1, iy1 = max(x0, px0), max(y0, py0), min(x1, px1), min(y1, py1)
    if ix0 < ix1 and iy0 < iy1:
        out[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = p.mask[
            iy0 - py0 : iy1 - py0, ix0 - px0 : ix1 - px0
        ]
    return out


def shared_iou(a, b):
    """IoU of a's and b's masks inside the area their two tiles share."""
    x0, y0 = max(a.tile[0], b.tile[0]), max(a.tile[1], b.tile[1])
    x1, y1 = min(a.tile[2], b.tile[2]), min(a.tile[3], b.tile[3])
    # Only the part of the shared area both pieces reach can hold their intersection.
    ax0, ay0, ax1, ay1 = a.box
    bx0, by0, bx1, by1 = b.box
    x0, y0 = max(x0, min(ax0, bx0)), max(y0, min(ay0, by0))
    x1, y1 = min(x1, max(ax1, bx1)), min(y1, max(ay1, by1))
    if x0 >= x1 or y0 >= y1:
        return 0.0
    ma, mb = _window(a, x0, y0, x1, y1), _window(b, x0, y0, x1, y1)
    union = (ma | mb).sum()
    return float((ma & mb).sum() / union) if union else 0.0


def union(pieces):
    """One instance from several pieces: the union of their masks, with the class and score of
    the most confident one. It belongs to no single tile."""
    x0 = min(p.x for p in pieces)
    y0 = min(p.y for p in pieces)
    x1 = max(p.box[2] for p in pieces)
    y1 = max(p.box[3] for p in pieces)
    mask = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    for p in pieces:
        mask |= _window(p, x0, y0, x1, y1)
    best = max(pieces, key=lambda p: p.score)
    return Piece(x0, y0, mask, best.label, best.score, None, best.origin)


def stitch(pieces, merge_iou=0.5):
    """Merge pieces from different tiles that show the same component."""
    parent = list(range(len(pieces)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    boxes = np.array([p.box for p in pieces]).reshape(-1, 4)
    tiles = np.array([p.tile for p in pieces]).reshape(-1, 4)
    for i in range(len(pieces)):
        rest = slice(i + 1, None)
        # Candidates: later pieces from another tile whose boxes overlap this one.
        near = (
            (boxes[rest, 0] < boxes[i, 2])
            & (boxes[i, 0] < boxes[rest, 2])
            & (boxes[rest, 1] < boxes[i, 3])
            & (boxes[i, 1] < boxes[rest, 3])
            & (tiles[rest] != tiles[i]).any(axis=1)
        )
        for j in i + 1 + np.flatnonzero(near):
            if root(i) != root(j) and shared_iou(pieces[i], pieces[j]) >= merge_iou:
                parent[root(j)] = root(i)

    groups = {}
    for i in range(len(pieces)):
        groups.setdefault(root(i), []).append(pieces[i])
    return [g[0] if len(g) == 1 else union(g) for g in groups.values()]


def to_rle(p, board_h, board_w):
    """Board-size COCO RLE of a piece."""
    return crop_to_rle(p.mask, p.x, p.y, board_h, board_w)
