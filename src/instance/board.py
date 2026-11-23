"""Where the board is in a photo, from the photo alone.

A DSLR photo is mostly background: a dark cloth with lint and scratches, and a metal rail and a
light strip along one side. The teacher's reference keeps nothing off the board (Sec. 3, T3) and
counts a component predicted on background as a false positive (Sec. 6), so prediction keeps
only what lies on the board (src/instance/infer.py; the rules are in docs/notes/assignment2.md,
"Keeping the answer on the board"). No learned weight is involved:

1. a grey copy of the photo, shrunk to `side` pixels on its longer side;
2. its edges, and around every pixel the share of edge pixels, counted apart for edges across
   and along the image and the smaller of the two kept: high on a board, which is dense with
   parts, traces and print running both ways; low on cloth, where lint and scratches are
   sparse, and along the rail, whose long straight edges all run one way;
3. the blobs where that share is high: the largest and those at least `keep` times its size;
4. their convex hull, widened by `margin`.

It errs towards too much board: a region too large only filters less. It fails open, so that
nothing is filtered, when the region is implausible: no blob, a region outside [`smallest`,
`largest`] of the photo, or one that reaches the photo's edge. A DSLR board lies inside the
frame; a board that fills the photo, as the source boards do, reaches its edge, and so does a
region that took in a piece of the rail.
"""

import cv2
import numpy as np

BOARD = {
    "side": 1024,  # pixels on the shrunk copy's longer side
    "window": 0.025,  # the neighbourhood an edge share is taken over, x the longer side
    "dense": 0.06,  # the edge share that counts as board
    "keep": 0.2,  # blobs at least this x the largest one are board too
    "margin": 0.03,  # widening of the hull, x the longer side
    "smallest": 0.003,  # a region under this share of the photo: fail open
    "largest": 0.85,  # a region over this share: the board fills the photo, fail open
}


def board_region(image, settings=BOARD):
    """H x W bool for an H x W x 3 uint8 RGB photo: True on the board. None when nothing should
    be filtered."""
    height, width = image.shape[:2]
    scale = settings["side"] / max(height, width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    grey = cv2.cvtColor(cv2.resize(image, size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    grey = cv2.GaussianBlur(grey, (3, 3), 0)
    edges = cv2.Canny(grey, 50, 150) > 0
    across = np.abs(cv2.Sobel(grey, cv2.CV_32F, 1, 0)) >= np.abs(cv2.Sobel(grey, cv2.CV_32F, 0, 1))
    k = max(3, round(settings["window"] * settings["side"]) | 1)
    # Edges both ways: a board has them, the rail's long straight edges run one way only.
    share = 2 * np.minimum(
        cv2.blur((edges & across).astype(np.float32), (k, k)),
        cv2.blur((edges & ~across).astype(np.float32), (k, k)),
    )
    dense = cv2.morphologyEx(
        (share >= settings["dense"]).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dense, connectivity=8)
    if count < 2:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    kept = 1 + np.flatnonzero(areas >= settings["keep"] * areas.max())
    h, w = grey.shape
    hull = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(
        hull, cv2.convexHull(cv2.findNonZero(np.isin(labels, kept).astype(np.uint8))), 1
    )
    m = max(1, round(settings["margin"] * settings["side"]))
    hull = cv2.dilate(hull, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * m + 1, 2 * m + 1)))
    edge = hull[0].any() or hull[-1].any() or hull[:, 0].any() or hull[:, -1].any()
    if edge or not settings["smallest"] <= hull.mean() <= settings["largest"]:
        return None
    return cv2.resize(hull, (width, height), interpolation=cv2.INTER_NEAREST) > 0
