"""Draw component overlays in the assignment palette.

draw_boxes() renders Exercise 1 outputs (class-colored boxes) and draw_masks()
renders Exercise 2 outputs (translucent instance masks). Geometry is given in
board coordinates and multiplied by `scale`, so a large board can be shrunk
first with fit_image() and still be drawn with readable line widths.
"""

import cv2
import numpy as np
from PIL import Image

from src.common.masks import decode
from src.common.taxonomy import ID_TO_ABBREV, ID_TO_HEX, NAMES, hex_to_rgb

Image.MAX_IMAGE_PIXELS = None
FONT = cv2.FONT_HERSHEY_SIMPLEX


def color(class_id):
    return hex_to_rgb(ID_TO_HEX[int(class_id)])


def load_image(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def save_image(path, image):
    Image.fromarray(image).save(path)


def fit_image(image, max_side):
    """Shrink so the longer side is at most max_side. Returns (image, scale)."""
    scale = min(1.0, max_side / max(image.shape[:2]))
    if scale == 1.0:
        return image.copy(), scale
    size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA), scale


def mask_polygons(mask, x=0, y=0):
    """Outline polygons of a bool mask whose top-left pixel sits at (x, y) on the board."""
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return [
        (c.reshape(-1, 2) + (x, y)).reshape(-1).tolist()
        for c in contours
        if len(c) >= 3
    ]


def rle_to_polygons(rle):
    """COCO RLE to COCO polygons, so every mask can be drawn the same way."""
    return mask_polygons(decode(rle))


def _label(image, text, x, y, rgb):
    (w, h), base = cv2.getTextSize(text, FONT, 0.4, 1)
    y = max(y, h + base)
    cv2.rectangle(image, (x, y - h - base), (x + w, y), rgb, -1)
    cv2.putText(image, text, (x, y - base), FONT, 0.4, (255, 255, 255), 1, cv2.LINE_AA)


def draw_boxes(
    image, boxes, class_ids, scores=None, scale=1.0, thickness=2, labels=True
):
    """[x, y, w, h] boxes in class colors, optionally tagged with class and score."""
    out = image.copy()
    for i, (box, cid) in enumerate(zip(boxes, class_ids, strict=True)):
        x, y, w, h = (round(v * scale) for v in box)
        cv2.rectangle(out, (x, y), (x + w, y + h), color(cid), thickness)
        if labels:
            text = (
                ID_TO_ABBREV[cid]
                if scores is None
                else f"{ID_TO_ABBREV[cid]} {scores[i]:.2f}"
            )
            _label(out, text, x, y, color(cid))
    return out


def draw_masks(image, polygons, class_ids, alpha=0.45, scale=1.0, outline_only=None):
    """Translucent class-colored fill plus an outline per instance.

    polygons: one COCO polygon list per instance. Instances flagged in
    outline_only (Graph-W, whose "mask" is only its box) get no fill, so a box
    rectangle is never mistaken for a real outline.
    """
    shapes = [
        [np.round(np.asarray(p).reshape(-1, 2) * scale).astype(np.int32) for p in polys]
        for polys in polygons
    ]
    outline_only = outline_only or [False] * len(shapes)
    fill = image.copy()
    for pts, cid, bare in zip(shapes, class_ids, outline_only, strict=True):
        if not bare:
            cv2.fillPoly(fill, pts, color(cid))
    out = cv2.addWeighted(fill, alpha, image, 1 - alpha, 0)
    for pts, cid, bare in zip(shapes, class_ids, outline_only, strict=True):
        cv2.polylines(out, pts, True, color(cid), 2 if bare else 1)
    return out


def add_legend(image, class_ids, notes=()):
    """Attach a white side panel listing the classes present, with counts."""
    ids, counts = np.unique(np.asarray(class_ids, dtype=int), return_counts=True)
    lines = [
        (cid, f"{ID_TO_ABBREV[cid]:<4s}{NAMES[cid - 1]} ({n})")
        for cid, n in zip(ids, counts, strict=True)
    ]
    # Wide enough for the longest line, so notes are not cut off.
    width = max(
        [320]
        + [cv2.getTextSize(t, FONT, 0.45, 1)[0][0] + 40 for _, t in lines]
        + [cv2.getTextSize(n, FONT, 0.4, 1)[0][0] + 16 for n in notes]
    )
    panel = np.full((image.shape[0], width, 3), 255, np.uint8)
    for k, (cid, text) in enumerate(lines):
        y = 10 + 20 * k
        cv2.rectangle(panel, (8, y), (22, y + 14), color(cid), -1)
        cv2.putText(panel, text, (30, y + 12), FONT, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    for k, note in enumerate(notes):
        cv2.putText(
            panel,
            note,
            (8, 30 + 20 * (len(lines) + k)),
            FONT,
            0.4,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
    return np.hstack([image, panel])
