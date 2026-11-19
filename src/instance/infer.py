"""Whole-board prediction with the Mask2Former: tile the board, predict each tile, stitch.

Each query becomes one candidate instance: its most likely of the 25 classes, its mask (logits
upsampled to the tile, kept where the probability passes 0.5) and the score Mask2Former uses for
instances, the class probability times the mask's mean probability inside itself. Queries scoring
below min_score are dropped per tile. Instances cut by tile edges are joined across tiles as in
Assignment I (src/segmentation/stitch.py).

scale resizes the board before tiling (and the predictions back), for photos whose components
appear at a different size than in the training boards.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.data.tiles import cut_tile, tile_grid
from src.instance.model import MEAN, STD
from src.segmentation.stitch import Piece, piece, stitch


def normalize(images):
    """uint8 or [0, 1] float RGB batch to the network's input."""
    images = images.float() / 255 if images.dtype == torch.uint8 else images
    mean = torch.tensor(MEAN, device=images.device)[:, None, None]
    std = torch.tensor(STD, device=images.device)[:, None, None]
    return (images - mean) / std


@torch.no_grad()
def predict_tiles(model, tiles, min_score=0.05, amp=True):
    """(label 1-25, score, bool mask at tile size) per kept query, per tile of a uint8 batch.
    amp: bfloat16 mixed precision, on a GPU."""
    size = tiles.shape[-2:]
    amp = amp and tiles.device.type == "cuda"
    with torch.autocast(tiles.device.type, dtype=torch.bfloat16, enabled=amp):
        out = model(pixel_values=normalize(tiles))
    probs = out.class_queries_logits.float().softmax(-1)[..., :-1]
    results = []
    for class_probs, mask_logits in zip(probs, out.masks_queries_logits.float(), strict=True):
        top, labels = class_probs.max(-1)
        keep = torch.where(top >= min_score)[0]
        masks = F.interpolate(mask_logits[keep][:, None], size=size, mode="bilinear")[:, 0]
        masks = masks.sigmoid()
        binary = masks > 0.5
        mask_score = (masks * binary).flatten(1).sum(1) / binary.flatten(1).sum(1).clamp(min=1)
        scores = top[keep] * mask_score
        tile_results = []
        for k in torch.where(scores >= min_score)[0].tolist():
            tile_results.append(
                (int(labels[keep[k]]) + 1, float(scores[k]), binary[k].cpu().numpy())
            )
        results.append(tile_results)
    return results


def predict_board(
    model, image, tile=1024, overlap=256, merge_iou=0.5, scale=1.0, batch_size=4, amp=True
):
    """Stitched instances (Pieces, in the board's own pixels) for an H x W x 3 uint8 RGB board."""
    model.eval()
    device = next(model.parameters()).device
    height, width = image.shape[:2]
    if scale != 1.0:
        size = (round(width * scale), round(height * scale))
        image = cv2.resize(
            image, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        )
    h, w = image.shape[:2]
    starts = tile_grid(w, h, tile, overlap)
    pieces = []
    for i in range(0, len(starts), batch_size):
        batch = starts[i : i + batch_size]
        tiles = torch.stack(
            [
                torch.from_numpy(cut_tile(image, x0, y0, tile).copy()).permute(2, 0, 1)
                for x0, y0 in batch
            ]
        ).to(device)
        for (x0, y0), found in zip(batch, predict_tiles(model, tiles, amp=amp), strict=True):
            for label, score, mask in found:
                p = piece(mask, label, score, x0, y0, tile, w, h)
                if p is not None:
                    pieces.append(p)
    pieces = stitch(pieces, merge_iou)
    return pieces if scale == 1.0 else [rescale(p, 1 / scale, height, width) for p in pieces]


def rescale(p, factor, height, width):
    """A piece predicted on a resized board, mapped back to the board's own pixels."""
    x0, y0 = round(p.x * factor), round(p.y * factor)
    x1 = min(round((p.x + p.mask.shape[1]) * factor), width)
    y1 = min(round((p.y + p.mask.shape[0]) * factor), height)
    mask = cv2.resize(
        p.mask.astype(np.uint8), (max(x1 - x0, 1), max(y1 - y0, 1)), interpolation=cv2.INTER_NEAREST
    )
    return Piece(x0, y0, mask.astype(bool), p.label, p.score, None)
