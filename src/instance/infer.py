"""Whole-board prediction with the Mask2Former: tile the board, predict each tile, stitch.

Instances (Question 2). Each query becomes one candidate: its most likely of the 25 classes, its
mask (logits upsampled to the tile, kept where the probability passes 0.5) and the score
Mask2Former uses for instances, the class probability times the mask's mean probability inside
itself. Queries scoring below min_score are dropped per tile. Instances cut by tile edges are
joined across tiles as in Assignment I (src/segmentation/stitch.py). With nms, same-class
mask NMS then drops an instance that overlaps a higher-scored one of its class (the teacher's
quality control does the same, Sec. 3, T3).

Semantic map (Question 1). Mask2Former's own semantic inference: a pixel's score for class c is
the sum over queries of (the query's probability of c) x (its mask probability at the pixel).
The map keeps each pixel's best class and that score; where tiles overlap, a pixel is taken
from the tile it lies deepest in (each tile gives up a margin of half the overlap, except at the
board's edges). src/semantic/infer.py turns the pair into the final map with a threshold.

scale enlarges the board before tiling (and maps the predictions back), for photos whose
components appear smaller than in the training boards.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.common.scoring import mask_iou
from src.data.tiles import cut_tile, tile_grid
from src.instance.model import MEAN, STD
from src.segmentation.stitch import Piece, piece, stitch

MIN_SCORE = 0.05  # a query scoring less is not a candidate
MERGE_IOU = 0.5  # pieces of two tiles are one component from this IoU in the area they share
ON_BOARD = 0.5  # with a board region, an instance is kept with at least this share of it on it


def normalize_images(images):
    """uint8 or [0, 1] float RGB batch to the network's input."""
    images = images.float() / 255 if images.dtype == torch.uint8 else images
    mean = torch.tensor(MEAN, device=images.device)[:, None, None]
    std = torch.tensor(STD, device=images.device)[:, None, None]
    return (images - mean) / std


@torch.no_grad()
def predict_tiles(model, tiles, min_score=MIN_SCORE, amp=True):
    """Per tile of a uint8 batch: its candidate instances as (label 1-25, score, bool mask at
    tile size, query), and its semantic pair (best class 1-25 per pixel, uint8; that class's
    score in [0, 1] times 255, uint8). amp: bfloat16 mixed precision, on a GPU."""
    size = tiles.shape[-2:]
    amp = amp and tiles.device.type == "cuda"
    with torch.autocast(tiles.device.type, dtype=torch.bfloat16, enabled=amp):
        out = model(pixel_values=normalize_images(tiles))
    probs = out.class_queries_logits.float().softmax(-1)[..., :-1]
    results = []
    for class_probs, mask_logits in zip(probs, out.masks_queries_logits.float(), strict=True):
        mask_probs = mask_logits.sigmoid()
        semantic = torch.einsum("qc,qhw->chw", class_probs, mask_probs)
        semantic = F.interpolate(semantic[None], size=size, mode="bilinear")[0]
        sem_score, sem_class = semantic.max(0)
        sem = (
            (sem_class + 1).to(torch.uint8).cpu().numpy(),
            (sem_score.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy(),
        )
        top, labels = class_probs.max(-1)
        keep = torch.where(top >= min_score)[0]
        masks = F.interpolate(mask_probs[keep][:, None], size=size, mode="bilinear")[:, 0]
        binary = masks > 0.5
        mask_score = (masks * binary).flatten(1).sum(1) / binary.flatten(1).sum(1).clamp(min=1)
        scores = top[keep] * mask_score
        instances = [
            (int(labels[keep[k]]) + 1, float(scores[k]), binary[k].cpu().numpy(), int(keep[k]))
            for k in torch.where(scores >= min_score)[0].tolist()
        ]
        results.append((instances, sem))
    return results


def mask_nms(pieces, iou):
    """The pieces left when, of two of one class whose masks overlap with IoU >= iou, only the
    higher-scored stays."""
    kept, boxes = [], np.zeros((0, 5))
    for p in sorted(pieces, key=lambda p: -p.score):
        x0, y0, x1, y1 = p.box
        near = np.flatnonzero(
            (boxes[:, 4] == p.label)
            & (boxes[:, 0] < x1)
            & (x0 < boxes[:, 2])
            & (boxes[:, 1] < y1)
            & (y0 < boxes[:, 3])
        )
        if all(mask_iou(p, kept[k]) < iou for k in near):
            kept.append(p)
            boxes = np.vstack([boxes, [x0, y0, x1, y1, p.label]])
    return kept


def predict_board(
    model,
    image,
    tile=1024,
    overlap=256,
    merge_iou=MERGE_IOU,
    scale=1.0,
    batch_size=4,
    amp=True,
    nms=None,
    min_score=MIN_SCORE,
    board=None,
):
    """For an H x W x 3 uint8 RGB board: its stitched instances (Pieces) and its semantic pair
    (class, score x 255; both H x W uint8), all in the board's own pixels. A piece's origin is
    the tile (its corner in the enlarged board) and the query that predicted it.

    board: None, or H x W bool, True where the photo shows the board (src/instance/board.py).
    Tiles that stay more than a tile's width from it are not predicted, and of the rest only
    what lies on it is kept: instances with at least ON_BOARD of their mask on it, and the
    semantic map on it."""
    model.eval()
    device = next(model.parameters()).device
    height, width = image.shape[:2]
    if board is not None and not board.any():
        board = None
    if scale != 1.0:
        size = (round(width * scale), round(height * scale))
        image = cv2.resize(
            image, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        )
    h, w = image.shape[:2]
    starts = tile_grid(w, h, tile, overlap)
    if board is not None:
        starts = near_board(starts, board, tile, w / width, h / height)
    pieces = []
    sem_class, sem_score = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
    for i in range(0, len(starts), batch_size):
        batch = starts[i : i + batch_size]
        tiles = torch.stack(
            [
                torch.from_numpy(cut_tile(image, x0, y0, tile).copy()).permute(2, 0, 1)
                for x0, y0 in batch
            ]
        ).to(device)
        for (x0, y0), (found, sem) in zip(
            batch, predict_tiles(model, tiles, min_score, amp), strict=True
        ):
            for label, score, mask, query in found:
                p = piece(mask, label, score, x0, y0, tile, w, h)
                if p is not None:
                    p.origin = (x0, y0, query)  # in the enlarged board's pixels
                    pieces.append(p)
            # The tile's own part of the board: without the margins it shares with its
            # neighbours, which see those pixels further from their edge.
            left, top = (overlap // 2 if x0 else 0), (overlap // 2 if y0 else 0)
            right = min(x0 + tile - (overlap // 2 if x0 + tile < w else 0), w)
            bottom = min(y0 + tile - (overlap // 2 if y0 + tile < h else 0), h)
            region = slice(y0 + top, bottom), slice(x0 + left, right)
            inner = slice(top, bottom - y0), slice(left, right - x0)
            sem_class[region], sem_score[region] = sem[0][inner], sem[1][inner]
    pieces = stitch(pieces, merge_iou)
    if nms:
        pieces = mask_nms(pieces, nms)
    if scale != 1.0:
        pieces = [
            q for q in (rescale(p, 1 / scale, height, width) for p in pieces) if q is not None
        ]
        sem_class, sem_score = (
            cv2.resize(m, (width, height), interpolation=cv2.INTER_NEAREST)
            for m in (sem_class, sem_score)
        )
    if board is not None:
        return keep_on_board(pieces, (sem_class, sem_score), board)
    return pieces, (sem_class, sem_score)


def near_board(starts, board, tile, sx, sy):
    """The tile corners (in the resized board's pixels; sx, sy its scale) whose tile comes within
    a tile's width of the board's bounding box: the others hold background only."""
    rows, cols = np.flatnonzero(board.any(axis=1)), np.flatnonzero(board.any(axis=0))
    x0, x1 = cols[0] * sx - tile, (cols[-1] + 1) * sx + tile
    y0, y1 = rows[0] * sy - tile, (rows[-1] + 1) * sy + tile
    return [(x, y) for x, y in starts if x < x1 and x + tile > x0 and y < y1 and y + tile > y0]


def keep_on_board(pieces, semantic, board):
    """The pieces with at least ON_BOARD of their mask on the board, and the semantic pair set to
    background (0, 0) off it."""
    kept = []
    for p in pieces:
        h, w = p.mask.shape
        if board[p.y : p.y + h, p.x : p.x + w][p.mask].mean() >= ON_BOARD:
            kept.append(p)
    return kept, tuple(np.where(board, m, 0).astype(np.uint8) for m in semantic)


def rescale(p, factor, height, width):
    """A piece predicted on a resized board, mapped back to the board's own pixels (None if
    nothing of it is left). Shrinking keeps a pixel when most of it was covered."""
    x0, y0 = round(p.x * factor), round(p.y * factor)
    x1 = min(max(round((p.x + p.mask.shape[1]) * factor), x0 + 1), width)
    y1 = min(max(round((p.y + p.mask.shape[0]) * factor), y0 + 1), height)
    if x0 >= x1 or y0 >= y1:
        return None
    mask = cv2.resize(
        p.mask.astype(np.uint8) * 255,
        (x1 - x0, y1 - y0),
        interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_NEAREST,
    )
    mask = mask >= 128
    return Piece(x0, y0, mask, p.label, p.score, None, p.origin) if mask.any() else None
