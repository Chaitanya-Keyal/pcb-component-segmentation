"""Stitching and RLE checks.

python -m pytest tests
"""

import numpy as np
from pycocotools import mask as mask_utils

from src.common.masks import crop_to_rle, decode
from src.segmentation.stitch import piece, stitch


def test_crop_to_rle_matches_pycocotools():
    rng = np.random.default_rng(0)
    for _ in range(500):
        height, width = rng.integers(1, 40, 2)
        h, w = rng.integers(1, height + 1), rng.integers(1, width + 1)
        x, y = rng.integers(0, width - w + 1), rng.integers(0, height - h + 1)
        crop = rng.random((h, w)) < rng.random()
        board = np.zeros((height, width), dtype=np.uint8, order="F")
        board[y : y + h, x : x + w] = crop
        expected = mask_utils.encode(board)
        expected["counts"] = expected["counts"].decode()
        assert crop_to_rle(crop, int(x), int(y), int(height), int(width)) == expected


def pieces_from(board, tile, starts):
    """Cut a labelled board (0 = background, k = component k) into tiles, as a model would see it."""
    out = []
    height, width = board.shape
    for x0 in starts:
        view = board[:, x0 : x0 + tile]
        for k in np.unique(view[view > 0]):
            mask = np.zeros((tile, tile), dtype=bool)
            mask[:height, : view.shape[1]] = view == k
            out.append(piece(mask, 1, 0.9, x0, 0, tile, width, height))
    return out


def test_stitch_rebuilds_components():
    # Two 20 px tiles overlapping by 10 on a 10 x 30 board, all components the same class:
    # 1 is cut by both tiles, 2 sits whole in both, 3 touches 2 but is a separate component.
    board = np.zeros((10, 30), dtype=int)
    board[1:4, 3:27] = 1
    board[5:9, 11:14] = 2
    board[5:9, 14:17] = 3
    merged = stitch(pieces_from(board, 20, [0, 10]))
    assert len(merged) == 3
    for p in merged:
        whole = np.zeros_like(board, dtype=bool)
        whole[p.y : p.y + p.mask.shape[0], p.x : p.x + p.mask.shape[1]] = p.mask
        assert any((whole == (board == k)).all() for k in (1, 2, 3))


def test_decode_accepts_str_counts():
    rle = crop_to_rle(np.ones((2, 2), dtype=bool), 1, 1, 4, 4)
    assert decode(rle).sum() == 4
