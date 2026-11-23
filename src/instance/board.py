"""Where the board is in a photo, from the photo alone.

A DSLR photo is mostly background: a dark cloth with lint and scratches, and a metal rail and a
light strip along one side. The teacher's reference keeps nothing off the board (Sec. 3, T3) and
counts a component predicted on background as a false positive (Sec. 6), so prediction keeps
only what lies on the board (src/instance/infer.py; the rules are in docs/notes/assignment2.md,
"Keeping the answer on the board"). No learned weight is involved. On a copy of the photo
shrunk to `side` pixels on its longer side:

1. The surface. A band along the photo's edge (`band` deep) is read: its typical colour is the
   surface the board lies on. Unless at least `plain` of the band is that colour and without
   texture, the board does not lie on a plain surface (it fills the photo, as the source boards
   do), and nothing is filtered.
2. The board's parts: pixels whose colour is more than `colour` (CIELAB distance) from the
   surface's, or that are textured: around them, at least a `dense` share of edge pixels, counted
   apart for edges across and along the image and the smaller kept (a board is dense with parts,
   traces and print running both ways; lint and scratches are sparse, and the rail's long
   straight edges all run one way). A dark board on the dark cloth is found by its texture.
3. Parts that reach the photo's edge are not the board (the strip and the rail are such), unless
   one holds `edge_texture` or more of all the texture: then the board itself reaches the edge,
   and nothing is filtered. Of the rest, the largest is the board (if it covers at least `part`
   of the photo; else there is none, and nothing is filtered); parts of at least `part` within
   `reach` of it belong to it too (smaller or farther ones are lint).
4. The region: the convex hull of those parts, widened by `margin`. It errs towards too
   much board: a region too large only filters less. It fails open, so that nothing is filtered,
   when it reaches the photo's edge or covers less than `smallest` or more than `largest` of it.
"""

import cv2
import numpy as np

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
