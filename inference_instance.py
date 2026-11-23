#!/usr/bin/env python3
"""Question 2: instance segmentation of PCB photos with the frozen model.

Written by scripts/build_inference.py from the project's own code (src/); do not edit it by hand.
It imports only installed packages: the model, tiling, stitching, the board step, rendering and
Grad-CAM are all defined below.

    python inference_instance.py --input <photos or folders> \
        --checkpoint checkpoints/best_instance.ckpt --out results/instance \
        [--gradcam] [--layer <module name>] [--device cpu]

run_instance.sh runs it on the sample photos with no arguments. Every setting comes from the
checkpoint: the enlargement, tiling, stitching, board step and threshold it was frozen with.
Per photo it writes <board_id>_rgb.png, _overlay.png (with a legend),
_black_masks.png, _instances.json and, with --gradcam, _gradcam.png; per run summary.json and
run_manifest.json.
"""

import argparse
import dataclasses
import datetime
import hashlib
import importlib.metadata
import json
import pathlib
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools import mask as mask_utils
from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation, TimmBackboneConfig

# From src/common/taxonomy.py


# (class_id, abbreviation, name, hex color), from the assignment table.
# fmt: off
TAXONOMY = [
    (1,  "R",   "Resistor",              "#E53935"),
    (2,  "C",   "Capacitor",             "#1E88E5"),
    (3,  "U",   "Integrated Circuit",    "#00ACC1"),
    (4,  "Q",   "Discrete Transistor",   "#8E24AA"),
    (5,  "J",   "Connector",             "#FB8C00"),
    (6,  "L",   "Inductor",              "#43A047"),
    (7,  "RA",  "Resistor Coil",         "#6D4C41"),
    (8,  "D",   "Diode",                 "#D81B60"),
    (9,  "RN",  "Resistor Network",      "#3949AB"),
    (10, "TP",  "Test Point",            "#C0CA33"),
    (11, "IC",  "Integrated Circuit",    "#00897B"),
    (12, "P",   "Plug",                  "#FFB300"),
    (13, "CR",  "Thyristor",             "#5E35B1"),
    (14, "M",   "Motor",                 "#039BE5"),
    (15, "BTN", "Button",                "#757575"),
    (16, "FB",  "Ferrite Bead",          "#FDD835"),
    (17, "CRA", "CRA",                   "#212121"),
    (18, "SW",  "Switch",                "#7E57C2"),
    (19, "T",   "Transformer",           "#F4511E"),
    (20, "F",   "Fuse",                  "#2E7D32"),
    (21, "V",   "Vacuum Tube",           "#283593"),
    (22, "LED", "Light Emitting Diode",  "#7CB342"),
    (23, "S",   "Switch",                "#546E7A"),
    (24, "QA",  "QA",                    "#C2185B"),
    (25, "JP",  "Jumper Link",           "#F9A825"),
]
# fmt: on


NUM_CLASSES = len(TAXONOMY)


ABBREVS = [row[1] for row in TAXONOMY]


NAMES = [row[2] for row in TAXONOMY]


# From src/common/taxonomy.py


# Names are not unique (3/11 are both "Integrated Circuit", 18/23 both "Switch"),
# so abbreviations are what we key and label on.
ID_TO_ABBREV = {cid: ab for cid, ab, _, _ in TAXONOMY}


ID_TO_HEX = {cid: hx for cid, _, _, hx in TAXONOMY}


def hex_to_rgb(hex_color):
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


# From src/instance/model.py


# ImageNet statistics, which both the backbone and the COCO model were trained with.
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def config(m):
    """The Hugging Face config for model settings m (instance.model in config.yml)."""
    stride2 = m["mask_stride"] == 2
    return Mask2FormerConfig(
        num_labels=NUM_CLASSES,
        num_queries=m["num_queries"],
        encoder_layers=m["encoder_layers"],
        # Hugging Face counts the prediction from the initial queries as a layer too.
        decoder_layers=m["decoder_layers"],
        feature_strides=(2, 4, 8, 16, 32) if stride2 else (4, 8, 16, 32),
        common_stride=m["mask_stride"],
        backbone_config=TimmBackboneConfig(
            backbone="efficientnet_b0",
            # EfficientNet-B0's stages at strides 2, 4, 8, 16 and 32
            out_indices=(0, 1, 2, 3, 4) if stride2 else (1, 2, 3, 4),
            use_pretrained_backbone=False,
        ),
    )


def load(path, device="cuda"):
    """A trained model on device and in eval mode, from a run's best.pt or a frozen checkpoint
    (scripts/a2_freeze.py), with what was saved beside the weights."""
    saved = torch.load(path, map_location=device, weights_only=True)
    settings = saved["model"] if "model" in saved else saved["settings"]
    model = Mask2FormerForUniversalSegmentation(config(settings))
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval(), saved


# From src/data/tiles.py


def grid_starts(length, tile, overlap):
    """Tile offsets along one axis; the last tile is pulled back to end at the edge."""
    if length <= tile:
        return [0]
    return [*range(0, length - tile, tile - overlap), length - tile]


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
    out = np.zeros((tile, tile, *image.shape[2:]), dtype=image.dtype)
    out[: crop.shape[0], : crop.shape[1]] = crop
    return out


# From src/segmentation/stitch.py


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


# From src/common/scoring.py


def intersection(a, b):
    """Shared pixels of two cropped masks placed on the board (objects with x, y and a bool
    mask)."""
    ax1, ay1 = a.x + a.mask.shape[1], a.y + a.mask.shape[0]
    bx1, by1 = b.x + b.mask.shape[1], b.y + b.mask.shape[0]
    x0, y0, x1, y1 = max(a.x, b.x), max(a.y, b.y), min(ax1, bx1), min(ay1, by1)
    if x0 >= x1 or y0 >= y1:
        return 0
    return np.count_nonzero(
        a.mask[y0 - a.y : y1 - a.y, x0 - a.x : x1 - a.x]
        & b.mask[y0 - b.y : y1 - b.y, x0 - b.x : x1 - b.x]
    )


def mask_iou(a, b):
    inter = intersection(a, b)
    union = np.count_nonzero(a.mask) + np.count_nonzero(b.mask) - inter
    return inter / union if union else 0.0


def paint(pieces, height, width):
    """Per pixel, the class of the highest-scoring instance covering it (0 if none) and its
    score."""
    classes = np.zeros((height, width), np.uint8)
    scores = np.zeros((height, width), np.float32)
    for p in sorted(pieces, key=lambda p: p.score):  # higher scores painted last, so they win
        h, w = p.mask.shape
        region = (slice(p.y, p.y + h), slice(p.x, p.x + w))
        classes[region][p.mask] = p.label
        scores[region][p.mask] = p.score
    return classes, scores


# From src/instance/infer.py


MIN_SCORE = 0.05  # a query scoring less is not a candidate


MERGE_IOU = 0.5  # pieces of two tiles are one component from this IoU in the area they share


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


# From src/instance/infer.py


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


# From src/instance/infer.py


ON_BOARD = 0.5  # with a board region, an instance is kept with at least this share of it on it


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


# From src/instance/board.py


BOARD = {
    "side": 1024,  # pixels on the shrunk copy's longer side
    "band": 0.03,  # depth of the edge band the surface is read from, x the longer side
    "plain": 0.5,  # share of the band that must be plain surface
    "colour": 20.0,  # CIELAB distance from the surface's colour that makes a pixel a part
    "window": 0.025,  # the neighbourhood an edge share is taken over, x the longer side
    "dense": 0.06,  # the edge share that makes a pixel textured
    "edge_texture": 0.2,  # a part at the edge with this share of all texture: the board
    "part": 0.002,  # parts smaller than this share of the photo are lint
    "reach": 0.05,  # how far from the largest part another may lie, x the longer side
    "margin": 0.03,  # widening of the hull, x the longer side
    "smallest": 0.003,  # a region under this share of the photo: fail open
    "largest": 0.85,  # a region over this share: fail open
}


def board_region(image, settings=BOARD):
    """H x W bool for an H x W x 3 uint8 RGB photo: True on the board. None when nothing should
    be filtered."""
    height, width = image.shape[:2]
    scale = settings["side"] / max(height, width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    small = cv2.GaussianBlur(cv2.resize(image, size, interpolation=cv2.INTER_AREA), (5, 5), 0)
    grey = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(grey, 50, 150) > 0
    across = np.abs(cv2.Sobel(grey, cv2.CV_32F, 1, 0)) >= np.abs(cv2.Sobel(grey, cv2.CV_32F, 0, 1))
    k = max(3, round(settings["window"] * settings["side"]) | 1)
    # Edges both ways: a board has them, the rail's long straight edges run one way only.
    textured = (
        2
        * np.minimum(
            cv2.blur((edges & across).astype(np.float32), (k, k)),
            cv2.blur((edges & ~across).astype(np.float32), (k, k)),
        )
        >= settings["dense"]
    )
    h, w = grey.shape
    b = max(2, round(settings["band"] * settings["side"]))
    band = np.ones((h, w), bool)
    band[b:-b, b:-b] = False
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    away = np.linalg.norm(lab - np.median(lab[band], axis=0), axis=2) > settings["colour"]
    if (~away & ~textured)[band].mean() < settings["plain"]:
        return None
    parts = cv2.morphologyEx((away | textured).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(parts, connectivity=8)
    texture = np.bincount(labels[textured], minlength=count)
    inside = []
    for i in range(1, count):
        x, y, pw, ph, _ = stats[i]
        if x == 0 or y == 0 or x + pw == w or y + ph == h:
            if texture[i] >= settings["edge_texture"] * max(1, texture[1:].sum()):
                return None
        else:
            inside.append(i)
    if not inside:
        return None
    board = max(inside, key=lambda i: stats[i, cv2.CC_STAT_AREA])
    bx, by, bw, bh, area = stats[board]
    if area < settings["part"] * h * w:  # no board: lint at most
        return None
    r = round(settings["reach"] * settings["side"])
    kept = [
        i
        for i in inside
        if i == board
        or (
            stats[i, cv2.CC_STAT_AREA] >= settings["part"] * h * w
            and stats[i, 0] < bx + bw + r
            and stats[i, 0] + stats[i, 2] > bx - r
            and stats[i, 1] < by + bh + r
            and stats[i, 1] + stats[i, 3] > by - r
        )
    ]
    hull = np.zeros((h, w), np.uint8)
    points = cv2.findNonZero(np.isin(labels, kept).astype(np.uint8))
    cv2.fillConvexPoly(hull, cv2.convexHull(points), 1)
    m = max(1, round(settings["margin"] * settings["side"]))
    hull = cv2.dilate(hull, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * m + 1, 2 * m + 1)))
    edge = hull[0].any() or hull[-1].any() or hull[:, 0].any() or hull[:, -1].any()
    if edge or not settings["smallest"] <= hull.mean() <= settings["largest"]:
        return None
    return cv2.resize(hull, (width, height), interpolation=cv2.INTER_NEAREST) > 0


# From src/semantic/infer.py


def semantic_map(classes, scores, threshold):
    """H x W uint8: 0 background, 1-25 the class. scores are in [0, 1] x 255."""
    return np.where(scores >= threshold * 255, classes, 0).astype(np.uint8)


# From src/common/render.py


FONT = cv2.FONT_HERSHEY_SIMPLEX


PALETTE_RGB = {cid: hex_to_rgb(ID_TO_HEX[cid]) for cid in range(1, NUM_CLASSES + 1)}


def semantic_canvas(semantic: np.ndarray) -> np.ndarray:
    """H x W x 3: exact palette colours on pure black, nothing else drawn.

    0 and 255 stay black (neither is a component), so each colour maps back to exactly one class.
    """
    lut = np.zeros((256, 3), dtype=np.uint8)
    lut[1 : NUM_CLASSES + 1] = [PALETTE_RGB[c] for c in range(1, NUM_CLASSES + 1)]
    return lut[semantic]


def instance_canvas(height: int, width: int, instances: list) -> np.ndarray:
    """H x W x 3: class-coloured masks on pure black, non-overlapping.

    Where two overlap, the higher-scored keeps the pixel; a 1 px outline at 0.6 x the class
    colour inside each mask so touching same-class instances stay apart; the instance id
    written on instances big enough to read.
    """
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    occupied = np.zeros((height, width), dtype=bool)

    ordered = sorted(instances, key=lambda inst: float(inst.get("score", 0.0)), reverse=True)

    for inst in ordered:
        cid = int(inst["class_id"])
        color = PALETTE_RGB.get(cid, (0, 0, 0))
        outline_color = (round(0.6 * color[0]), round(0.6 * color[1]), round(0.6 * color[2]))

        mask = np.asarray(inst["mask"], dtype=bool)
        if mask.size == 0 or not mask.any():
            continue

        mh, mw = mask.shape
        x, y = round(inst["box"][0]), round(inst["box"][1])

        # 1 px inner outline inside the mask
        padded = np.pad(mask, 1, mode="constant", constant_values=False)
        kernel = np.ones((3, 3), dtype=np.uint8)
        eroded = cv2.erode(padded.astype(np.uint8), kernel, iterations=1)[1:-1, 1:-1].astype(bool)
        outline_mask = mask & (~eroded)

        patch = np.zeros((mh, mw, 3), dtype=np.uint8)
        patch[mask] = color
        patch[outline_mask] = outline_color

        inst_id = inst.get("id")
        if inst_id is not None:
            text = str(inst_id)
            font_scale = 0.4
            thickness = 1
            (tw, th), _ = cv2.getTextSize(text, FONT, font_scale, thickness)
            if mw >= tw + 8 and mh >= th + 8:
                tx = (mw - tw) // 2
                ty = (mh + th) // 2
                text_mask = np.zeros((mh, mw), dtype=np.uint8)
                cv2.putText(
                    text_mask, text, (tx, ty), FONT, font_scale, 255, thickness, cv2.LINE_AA
                )
                patch[(text_mask > 0) & mask] = outline_color

        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(width, x + mw)
        y1 = min(height, y + mh)
        if x0 >= x1 or y0 >= y1:
            continue

        crop_claimable = mask[y0 - y : y1 - y, x0 - x : x1 - x] & (~occupied[y0:y1, x0:x1])
        if not crop_claimable.any():
            continue

        patch_crop = patch[y0 - y : y1 - y, x0 - x : x1 - x]
        canvas[y0:y1, x0:x1][crop_claimable] = patch_crop[crop_claimable]
        occupied[y0:y1, x0:x1] |= crop_claimable

    return canvas


# From src/common/render.py


def overlay(image: np.ndarray, canvas: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Canvas blended onto the photo wherever the canvas is not black."""
    out = image.copy()
    mask = (canvas != 0).any(axis=-1)
    if mask.any():
        blended = cv2.addWeighted(canvas, alpha, image, 1.0 - alpha, 0)
        out[mask] = blended[mask]
    return out


def add_legend(image: np.ndarray, rows: list) -> np.ndarray:
    """White side panel; rows = [(class_id, text)], a colour swatch per row.

    The caller formats text, e.g. "R  Resistor  37 (mean score 0.81)".
    """
    font_scale = 0.45
    thickness = 1
    row_height = 20
    y_start = 10

    text_widths = [cv2.getTextSize(text, FONT, font_scale, thickness)[0][0] for _, text in rows]
    width = max([300] + [tw + 45 for tw in text_widths])
    panel = np.full((image.shape[0], width, 3), 255, dtype=np.uint8)

    for k, (cid, text) in enumerate(rows):
        y = y_start + row_height * k
        if y + 14 > panel.shape[0]:
            break
        color = PALETTE_RGB.get(int(cid), (0, 0, 0))
        cv2.rectangle(panel, (8, y), (22, y + 14), color, -1)
        cv2.rectangle(panel, (8, y), (22, y + 14), (0, 0, 0), 1)
        cv2.putText(panel, text, (30, y + 12), FONT, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)

    return np.hstack([image, panel])


def _crop_to_rle(mask: np.ndarray, x: int, y: int, height: int, width: int) -> dict:
    """Board-size COCO RLE of a cropped bool mask placed at (x, y).

    Built from the mask's runs without allocating a board-sized array.
    """
    h, w = mask.shape
    if h == 0 or w == 0 or not mask.any():
        rle = mask_utils.frPyObjects(
            {"counts": [height * width], "size": [height, width]}, height, width
        )
        rle["counts"] = rle["counts"].decode("ascii")
        return rle

    padded = np.zeros((h + 2, w), dtype=np.int8)
    padded[1:-1] = mask
    edges = np.flatnonzero(np.diff(padded.ravel(order="F"))) + 1
    col, row = np.divmod(edges, h + 2)
    starts_ends = (x + col) * height + y + row - 1
    joined = np.flatnonzero(starts_ends[1:-1:2] == starts_ends[2::2]) * 2 + 1
    starts_ends = np.delete(starts_ends, np.concatenate([joined, joined + 1]))
    counts = np.diff(np.concatenate([[0], starts_ends, [height * width]]))
    if counts[-1] == 0:
        counts = counts[:-1]
    rle = mask_utils.frPyObjects(
        {"counts": counts.tolist(), "size": [height, width]}, height, width
    )
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def instances_json(board_id: str, instances: list, height: int, width: int) -> dict:
    """Record instances in the teacher's T4 JSON schema."""
    class_counts = {}
    records = []
    for idx, inst in enumerate(instances, 1):
        cid = int(inst["class_id"])
        abbrev = ID_TO_ABBREV[cid]
        class_counts[abbrev] = class_counts.get(abbrev, 0) + 1

        mask = np.asarray(inst["mask"], dtype=bool)
        box = [round(v) for v in inst["box"]]
        rle = _crop_to_rle(mask, box[0], box[1], height, width)

        records.append(
            {
                "instance_id": int(inst.get("id", idx)),
                "class_id": cid,
                "class": abbrev,
                "score": round(float(inst["score"]), 4),
                "bbox": box,
                "area": int(np.sum(mask)),
                "mask": rle,
            }
        )

    return {
        "board_id": str(board_id),
        "height": int(height),
        "width": int(width),
        "num_instances": len(records),
        "class_counts": class_counts,
        "instances": records,
    }


# From src/common/render.py


def _shrink(img: np.ndarray, max_side: int | None) -> np.ndarray:
    """Shrink so the longer side is at most max_side."""
    if max_side is None:
        return img
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img
    scale = max_side / longest
    new_w = round(w * scale)
    new_h = round(h * scale)
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def save_board(
    out_dir,
    board_id: str,
    image: np.ndarray,
    canvas: np.ndarray,
    rows: list,
    gradcam: np.ndarray | None = None,
    instances: list | None = None,
    max_side: int | None = 2048,
):
    """Write the required DSLR board files with exact naming."""
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. <board_id>_rgb.png (shrunk to max_side)
    rgb_shrunk = _shrink(image, max_side)
    Image.fromarray(rgb_shrunk).save(out / f"{board_id}_rgb.png")

    # 2. <board_id>_overlay.png (overlay shrunk to max_side, then legend panel added)
    over = overlay(image, canvas, alpha=0.5)
    over_shrunk = _shrink(over, max_side)
    over_legend = add_legend(over_shrunk, rows)
    Image.fromarray(over_legend).save(out / f"{board_id}_overlay.png")

    # 3. <board_id>_black_masks.png (always at the photo's full size, never shrunk)
    Image.fromarray(canvas).save(out / f"{board_id}_black_masks.png")

    # 4. <board_id>_gradcam.png (written only when gradcam is passed, shrunk to max_side)
    if gradcam is not None:
        gradcam_shrunk = _shrink(gradcam, max_side)
        Image.fromarray(gradcam_shrunk).save(out / f"{board_id}_gradcam.png")

    # 5. <board_id>_instances.json (written only when instances is passed)
    if instances is not None:
        doc = instances_json(board_id, instances, image.shape[0], image.shape[1])
        (out / f"{board_id}_instances.json").write_text(json.dumps(doc, indent=2) + "\n")


def run_manifest(
    boards: list,
    checkpoint: str,
    threshold: float,
    argv: list | tuple | str,
    started: str,
    finished: str,
) -> dict:
    """Summary record of an inference run."""
    ckpt_path = pathlib.Path(checkpoint)
    sha256 = ""
    if ckpt_path.is_file():
        h = hashlib.sha256()
        with ckpt_path.open("rb") as f:
            while chunk := f.read(65536):
                h.update(chunk)
        sha256 = h.hexdigest()

    command = " ".join(argv) if isinstance(argv, (list, tuple)) else str(argv)

    def _pkg_version(name: str) -> str:
        try:
            mod = sys.modules.get(name)
            if mod and hasattr(mod, "__version__"):
                return str(mod.__version__)
        except Exception:
            pass
        try:
            return str(importlib.metadata.version(name))
        except Exception:
            return "unknown"

    versions = {
        "python": sys.version.split()[0],
        "torch": _pkg_version("torch"),
        "torchvision": _pkg_version("torchvision"),
        "timm": _pkg_version("timm"),
        "transformers": _pkg_version("transformers"),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
    }

    return {
        "boards": boards,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256,
        "threshold": float(threshold),
        "command": command,
        "started": str(started),
        "finished": str(finished),
        "versions": versions,
    }


# From src/common/gradcam.py


def _submodule(model, layer):
    """model.get_submodule(layer), also when the name leaves out the leading "model." of the
    Hugging Face wrapper."""
    try:
        return model.get_submodule(layer)
    except AttributeError:
        return model.get_submodule(f"model.{layer}")


def grad_cam(model, layer, pixel_values, score_fn):
    """The Grad-CAM of score_fn at a layer, for one image.

    pixel_values: 1 x 3 x H x W float tensor (already normalized) on the model's device.
    score_fn: outputs -> scalar tensor (semantic_score or instance_score).
    Returns an H x W float32 array at the input size, finite and >= 0, not normalized.

    One forward pass with a hook on the layer, one backward pass from the score. The graph to
    differentiate starts at the layer: the weights are frozen for the pass and the hook hands
    on a copy of the layer's output that needs a gradient, so nothing computed before the layer
    is kept for the backward pass (on a CPU, a 1024 px tile otherwise holds gigabytes of
    activations). The gradient at the layer is the same as with a graph from the input. The
    hook is removed also when an error occurs; the model's mode, weights and requires_grad
    flags are left as they were and no parameter keeps a gradient.
    """
    if pixel_values.ndim != 4 or pixel_values.shape[0] != 1:
        raise ValueError(f"expected one image (1 x 3 x H x W), got {tuple(pixel_values.shape)}")
    module = _submodule(model, layer)
    held = []

    def keep(_module, _inputs, output):
        first = output[0] if isinstance(output, tuple) else output
        start = first.detach().requires_grad_(True)  # where the graph begins
        held.append(start)
        passed = start.clone()  # not a leaf, so later in-place operations stay allowed
        return (passed, *output[1:]) if isinstance(output, tuple) else passed

    flags = [p.requires_grad for p in model.parameters()]
    handle = module.register_forward_hook(keep)
    try:
        model.requires_grad_(False)
        with torch.enable_grad():
            outputs = model(pixel_values=pixel_values.detach())
            activation = held[0]
            (grad,) = torch.autograd.grad(score_fn(outputs), activation)
            weight = grad.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weight * activation).sum(dim=1, keepdim=True))
            cam = F.interpolate(
                cam.detach(), size=pixel_values.shape[-2:], mode="bilinear", align_corners=False
            )
    finally:
        handle.remove()
        for p, flag in zip(model.parameters(), flags, strict=True):
            p.requires_grad_(flag)
        model.zero_grad(set_to_none=True)
    return cam[0, 0].cpu().numpy().astype(np.float32)


def normalize(cam):
    """cam divided by its maximum, so it lies in [0, 1]; an all-zero map stays zero."""
    top = float(cam.max())
    return cam / top if top > 0 else cam


def _as_region(region, like):
    """region (numpy or torch bool, at mask-logit size) as a bool tensor on like's device."""
    region = torch.as_tensor(region, device=like.device).bool()
    if region.shape != like.shape[-2:]:
        raise ValueError(f"region is {tuple(region.shape)}, the mask logits {tuple(like.shape)}")
    return region


# From src/common/gradcam.py


def semantic_score(class_id, region=None):
    """A score_fn for a whole class (class_id 1-25), the way Mask2Former builds its semantic map:
    seg[c] = sum over queries q of softmax(class_logits)[q, c] x sigmoid(mask_logits)[q], the
    "no object" column dropped. The score is the sum of seg[class_id - 1] over region (a bool map
    at mask-logit size), or over every pixel when region is None."""

    def score_fn(outputs):
        probs = outputs.class_queries_logits[0].softmax(-1)[:, class_id - 1]
        masks = outputs.masks_queries_logits[0].sigmoid()
        seg = torch.einsum("q,qhw->hw", probs, masks)
        return seg.sum() if region is None else seg[_as_region(region, masks)].sum()

    return score_fn


def instance_score(query, class_id, region=None):
    """A score_fn for query `query` taken as an instance of class_id (1-25; the class is given
    because post-processing can report one query under more than one class): its class logit
    for class_id plus the mean of its mask logits over the instance's own pixels. Those pixels
    are region (the instance's final mask at mask-logit size) when it is given and not empty,
    else where the query's mask logit is positive, else the whole map."""

    def score_fn(outputs):
        logits = outputs.masks_queries_logits[0, query]
        inside = None if region is None else _as_region(region, logits)
        if inside is None or not inside.any():
            inside = logits.detach() > 0
        if not inside.any():
            inside = torch.ones_like(inside)
        return outputs.class_queries_logits[0, query, class_id - 1] + logits[inside].mean()

    return score_fn


def heatmap_overlay(image, cam, alpha=0.5):
    """image (H x W x 3 uint8 RGB) blended with cam (H x W float in [0, 1]) drawn in the JET
    colour map: (1 - alpha) x image + alpha x heat. Returns H x W x 3 uint8 RGB."""
    if image.shape[:2] != cam.shape:
        raise ValueError(f"image is {image.shape[:2]}, the map {cam.shape}")
    heat = cv2.applyColorMap((np.clip(cam, 0, 1) * 255).round().astype(np.uint8), cv2.COLORMAP_JET)
    blended = (1 - alpha) * image.astype(np.float32) + alpha * heat[..., ::-1]  # BGR to RGB
    return np.ascontiguousarray(blended.round().astype(np.uint8))


# From src/common/inference.py


PHOTOS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


LAYER = "model.pixel_level_module.decoder.mask_projection"  # the features masks are read from


INSTANCES = 5  # explained per board; Q2(c) asks for five instances over three boards at least


def find_photos(paths):
    """The photos named and every photo under the folders named, in order, each once. In a
    folder, `<name>-mask.png` is not a photo: the DSLR set keeps each photo's board mask beside
    it (rec1.jpg, rec1-mask.png)."""
    found, seen = [], set()
    for path in map(pathlib.Path, paths):
        if path.is_dir():
            here = sorted(
                p
                for p in path.rglob("*")
                if p.suffix.lower() in PHOTOS and not p.stem.endswith("-mask")
            )
        elif path.is_file() and path.suffix.lower() in PHOTOS:
            here = [path]
        else:
            raise SystemExit(f"{path}: neither a photo nor a folder")
        for p in here:
            if p.resolve() not in seen:
                seen.add(p.resolve())
                found.append(p)
    if not found:
        raise SystemExit(f"no photos in {' '.join(paths)}")
    return found


def board_ids(photos):
    """One id per photo: its file name without the suffix, with as many of its folders' names
    in front as it takes to tell it from the other photos of that name."""
    parts = [p.with_suffix("").parts for p in photos]
    depth = [1] * len(photos)
    while True:
        ids = ["_".join(q[-d:]) for q, d in zip(parts, depth, strict=True)]
        clash = [k for k, i in enumerate(ids) if ids.count(i) > 1]
        if not clash:
            return ids
        if all(depth[k] >= len(parts[k]) for k in clash):
            raise SystemExit(f"two photos at {ids[clash[0]]}")
        for k in clash:
            depth[k] = min(depth[k] + 1, len(parts[k]))


# From src/common/inference.py


def instances_of(pieces, threshold):
    """The pieces kept (score at least threshold), highest first, and the same as instances in
    render.py's form, numbered 1, 2, ... in that order."""
    kept = sorted((p for p in pieces if p.score >= threshold), key=lambda p: -p.score)
    instances = []
    for k, p in enumerate(kept, 1):
        # the box is the mask's own extent (mapping back from the enlarged photo can leave an
        # empty row or column at the edge of a piece)
        rows, cols = np.flatnonzero(p.mask.any(axis=1)), np.flatnonzero(p.mask.any(axis=0))
        mask = p.mask[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
        box = [p.x + int(cols[0]), p.y + int(rows[0]), mask.shape[1], mask.shape[0]]
        instances.append(
            {"id": k, "class_id": p.label, "score": round(p.score, 4), "box": box, "mask": mask}
        )
    return kept, instances


def semantic_of(pieces, pair, frozen):
    """The map (0 background, 1-25 the class) and each pixel's score in [0, 1], as frozen: from
    the model's own semantic pair, or painted from the instances."""
    threshold = frozen["thresholds"]["semantic"]
    if frozen["inference"]["semantic_from"] == "instances":
        return paint([p for p in pieces if p.score >= threshold], *pair[0].shape)
    return semantic_map(*pair, threshold), pair[1] / 255


def classes_of(labels, scores, instances):
    """{class id: (how much, mean score)} over the classes present, most first: pixels of the
    map, or instances."""
    if instances is not None:
        found = {}
        for i in instances:
            found.setdefault(i["class_id"], []).append(i["score"])
        totals = {c: (len(s), float(np.mean(s))) for c, s in found.items()}
    else:
        pixels = np.bincount(labels.ravel(), minlength=NUM_CLASSES + 1)
        sums = np.bincount(labels.ravel(), weights=scores.ravel(), minlength=NUM_CLASSES + 1)
        totals = {
            c: (int(pixels[c]), float(sums[c] / pixels[c]))
            for c in range(1, NUM_CLASSES + 1)
            if pixels[c]
        }
    return dict(sorted(totals.items(), key=lambda item: -item[1][0]))


def legend(classes, area, instances):
    """The legend's rows: a class's share of the photo (area: its pixels) or its instances."""
    rows = []
    for c, (n, score) in classes.items():
        what = f"{n}" if instances is not None else f"{100 * n / area:.2f}% of the photo"
        rows.append((c, f"{ABBREVS[c - 1]}  {NAMES[c - 1]}  {what} (mean score {score:.2f})"))
    return rows


# From src/common/inference.py


def class_mean(c, region):
    """A Grad-CAM score for class c on one tile: its semantic score averaged over where c is
    predicted in the tile (region, tile-sized). An average, not a sum, so a tile that shows more
    of the class does not outweigh the rest and the stitched map has no seams."""

    def score_fn(outputs):
        h, w = outputs.masks_queries_logits.shape[-2:]
        small = cv2.resize(region.astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA) > 0
        return semantic_score(c, small)(outputs) / max(1, int(small.sum()))

    score_fn.class_id = c
    return score_fn


def gradcam_record(targets, task, layer):
    """What a board's Grad-CAM map explains, for summary.json: the hooked layer, the score, and the
    target (Question 1: the class; Question 2: each instance with the tile and query that
    predicted it, in the enlarged photo's pixels)."""
    if task == "semantic":
        return {
            "layer": layer,
            "score": "the class's semantic evidence, averaged over where it is predicted in each "
            "tile; tiles blended across their overlap",
            "class": [ABBREVS[c - 1] for c in targets],
        }
    return {
        "layer": layer,
        "score": "the query's logit for the instance's class plus the mean of its mask logits "
        "over its own mask, on the tile that predicted it",
        "instances": [
            {
                "id": k,
                "class": ABBREVS[p.label - 1],
                "score": round(p.score, 4),
                "tile": [int(p.origin[0]), int(p.origin[1])],
                "query": int(p.origin[2]),
            }
            for k, p in enumerate(targets, 1)
        ],
    }


def explain(model, image, labels, kept, frozen, layer, task):
    """The board's Grad-CAM map in [0, 1] at the photo's size, and what it explains: [the
    class] for Question 1, the pieces of the instances for Question 2."""
    f = frozen["inference"]
    e, tile = f["enlarge"], f["tile"]
    height, width = image.shape[:2]
    big = image
    if e != 1.0:  # exactly as predict_board enlarges it
        size = (round(width * e), round(height * e))
        big = cv2.resize(image, size, interpolation=cv2.INTER_AREA if e < 1 else cv2.INTER_LINEAR)
    cam = np.zeros(big.shape[:2], np.float32)
    weight = np.zeros(big.shape[:2], np.float32)
    # Question 1's map is one map cut into tiles: blended with weights that rise across the
    # overlap, so neighbouring tiles meet without a seam. Question 2's maps are separate
    # instances: the largest value is kept where they overlap.
    ramp = np.minimum(np.arange(1, tile + 1), np.arange(tile, 0, -1)).clip(max=f["overlap"])
    window = np.outer(ramp, ramp).astype(np.float32) / f["overlap"] ** 2
    device = next(model.parameters()).device

    def add(x0, y0, score_fn):
        pixels = torch.from_numpy(cut_tile(big, x0, y0, tile).copy()).permute(2, 0, 1)[None]
        part = cam[y0 : y0 + tile, x0 : x0 + tile]
        here = grad_cam(model, layer, normalize_images(pixels.to(device)), score_fn)
        here = here[: part.shape[0], : part.shape[1]]
        if task == "semantic":
            w = window[: part.shape[0], : part.shape[1]]
            part += w * here
            weight[y0 : y0 + tile, x0 : x0 + tile] += w
        else:
            np.maximum(part, here, out=part)

    if task == "semantic":
        pixels = np.bincount(labels.ravel(), minlength=NUM_CLASSES + 1)
        pixels[0] = 0
        targets = [int(pixels.argmax())] if pixels.any() else []
        for c in targets:
            where = (labels == c).astype(np.uint8)
            if e != 1.0:
                where = cv2.resize(where, big.shape[1::-1], interpolation=cv2.INTER_NEAREST)
            for x0, y0 in tile_grid(big.shape[1], big.shape[0], tile, f["overlap"]):
                region = cut_tile(where, x0, y0, tile) > 0
                if region.any():
                    add(x0, y0, class_mean(c, region))
    else:
        targets = kept[:INSTANCES]
        for p in targets:
            x0, y0, query = p.origin
            add(x0, y0, instance_score(query, p.label))
    if task == "semantic":
        cam = np.divide(cam, weight, out=np.zeros_like(cam), where=weight > 0)
    if e != 1.0:
        cam = cv2.resize(cam, (width, height), interpolation=cv2.INTER_AREA)
    return normalize(cam), targets


def explained(image, cam, targets, task, layer):
    """The Grad-CAM picture: the map on the photo, with what it explains written on it."""
    out = heatmap_overlay(image, cam)
    size = max(image.shape[:2]) / 1600  # text that stays readable once the picture is shrunk
    thick = max(1, round(2 * size))

    def text(words, x, y):
        cv2.putText(out, words, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), thick)

    if task == "semantic":
        for c in targets:
            text(f"Grad-CAM: {NAMES[c - 1]} ({ABBREVS[c - 1]}) at {layer}", 20, round(50 * size))
    else:
        # A number at each box, and what the numbers are in one line: labels of neighbouring
        # small parts would cover each other.
        for k, p in enumerate(targets, 1):
            corner = (p.x + p.mask.shape[1], p.y + p.mask.shape[0])
            cv2.rectangle(out, (p.x, p.y), corner, (255, 255, 255), thick)
            text(str(k), p.x, max(p.y - round(8 * size), round(40 * size)))
        what = "  ".join(
            f"{k} {ABBREVS[p.label - 1]} {p.score:.2f}" for k, p in enumerate(targets, 1)
        )
        text(f"Grad-CAM at {layer}: {what}", 20, round(50 * size))
    return out


# From src/common/inference.py


def run(task, photos, checkpoint, out, gradcam=False, layer=LAYER, device="cpu", command=""):
    """Predict every photo, write each board's files, summary.json and run_manifest.json."""
    model, frozen = load(checkpoint, device)
    f, thresholds = frozen["inference"], frozen["thresholds"]
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    started = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    boards, summary = [], {}
    for path, board_id in zip(photos, board_ids(photos), strict=True):
        image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        began = time.time()
        when = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
        board = board_region(image, f["board"]) if f.get("board") else None
        pieces, pair = predict_board(
            model,
            image,
            f["tile"],
            f["overlap"],
            f["merge_iou"],
            f["enlarge"],
            amp=f["amp"],
            nms=f["nms"],
            min_score=f["min_score"],
            board=board,
        )
        kept, instances = instances_of(pieces, thresholds["instance"])
        labels, scores = semantic_of(pieces, pair, frozen)
        if task == "semantic":
            canvas, given = semantic_canvas(labels), None
        else:
            canvas, given = instance_canvas(*image.shape[:2], instances), instances
        classes = classes_of(labels, scores, given)
        picture, explained_what = None, None
        if gradcam:
            cam, targets = explain(model, image, labels, kept, frozen, layer, task)
            picture = explained(image, cam, targets, task, layer)
            explained_what = gradcam_record(targets, task, layer)
        rows = legend(classes, labels.size, given)
        save_board(out, board_id, image, canvas, rows, gradcam=picture, instances=given)
        height, width = image.shape[:2]
        boards.append(
            {
                "board_id": board_id,
                "file": str(path),
                "height": height,
                "width": width,
                "board_share": None if board is None else round(float(board.mean()), 4),
                "started": when,
            }
        )
        summary[board_id] = {
            "seconds": round(time.time() - began, 1),
            "classes": {
                ABBREVS[c - 1]: {
                    "pixels" if given is None else "instances": n,
                    "mean_score": round(s, 4),
                }
                for c, (n, s) in classes.items()
            },
        }
        if explained_what:
            summary[board_id]["gradcam"] = explained_what
        print(f"{board_id}: {len(classes)} classes, {summary[board_id]['seconds']}s", flush=True)
    finished = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    threshold = thresholds["semantic" if task == "semantic" else "instance"]
    manifest = run_manifest(boards, str(checkpoint), threshold, command, started, finished)
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main(task):
    parser = argparse.ArgumentParser(
        description=f"The frozen model's {task} segmentation of PCB photos (Question "
        f"{1 if task == 'semantic' else 2}): the four images per board"
        + ("" if task == "semantic" else " and its instances")
        + ", and run_manifest.json."
    )
    parser.add_argument("--input", nargs="+", required=True, help="photos, or folders of photos")
    parser.add_argument("--checkpoint", required=True, help=f"best_{task}.ckpt")
    parser.add_argument("--out", required=True, help="the folder the outputs go to")
    parser.add_argument("--gradcam", action="store_true", help="also each board's Grad-CAM map")
    parser.add_argument("--layer", default=LAYER, help="the layer Grad-CAM reads")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    photos = find_photos(args.input)
    command = " ".join([pathlib.Path(sys.argv[0]).name, *sys.argv[1:]])
    run(task, photos, args.checkpoint, args.out, args.gradcam, args.layer, args.device, command)


if __name__ == "__main__":
    main("instance")
