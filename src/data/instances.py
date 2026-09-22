"""Recover per-instance annotations from the two GraphPCB sources.

The sources are annotated incompatibly (see docs/DATA_AUDIT.md), so everything
downstream consumes the canonical records produced here instead of touching raw
files:

    Graph-F  colour-coded SEMANTIC mask PNG  ->  instances via per-colour connected
             components.  Masks are real pixel masks.
    Graph-W  PASCAL-VOC XML, boxes only      ->  instances with a rectangular mask
             derived from the box.  ``has_true_mask`` is False on these, and the
             training code uses that flag to withhold mask supervision.

Every record carries ``has_true_mask`` so that a box-derived rectangle can never be
mistaken for ground truth further down the pipeline.
"""

from __future__ import annotations

import dataclasses
import pathlib
import re
import xml.etree.ElementTree as ET
from typing import Iterator, List

import cv2
import numpy as np
from PIL import Image

from src.common.source_maps import (
    GRAPH_F_BACKGROUND,
    GRAPH_F_COLOR_TO_ID,
    map_graph_w,
)
from src.common.taxonomy import IGNORE_ID

Image.MAX_IMAGE_PIXELS = None  # boards reach 8291x4968; the bomb guard is noise here

# "resistor R10" -> ("resistor", "R10");  '"emi filter" EM5' -> ("emi filter", "EM5")
_NAME_RE = re.compile(r'^\s*(?:"(?P<quoted>[^"]+)"|(?P<bare>\S+))\s*(?P<rest>.*?)\s*$')


def split_object_name(name: str) -> tuple[str, str]:
    m = _NAME_RE.match(name)
    if not m:
        return name.strip(), ""
    return (m.group("quoted") or m.group("bare")), m.group("rest")


@dataclasses.dataclass(slots=True)
class Instance:
    """One component instance on one board, in that board's pixel coordinates."""

    class_id: int                 # canonical 1..25
    bbox: tuple[int, int, int, int]   # x, y, w, h
    area: int                     # mask area in px (box area when has_true_mask is False)
    has_true_mask: bool
    mask: np.ndarray | None = None    # bool array cropped to bbox; None for box-derived
    source: str = ""
    board: str = ""

    @property
    def rect_mask(self) -> np.ndarray:
        """Mask cropped to bbox, filling the box when no true mask exists."""
        if self.mask is not None:
            return self.mask
        _, _, w, h = self.bbox
        return np.ones((h, w), dtype=bool)


# ----------------------------------------------------------------------------------
# Graph-F: semantic mask -> instances
# ----------------------------------------------------------------------------------
def graph_f_instances(
    mask_path: str | pathlib.Path,
    min_area: int = 16,
    connectivity: int = 8,
) -> List[Instance]:
    """Split a colour-coded semantic mask into instances.

    One connected component of one class colour = one instance.  This is an
    approximation: two components of the SAME class that physically touch merge into
    a single instance.  On PCBs that is rare (components are separated by solder
    mask), but it is a real ceiling on Exercise 2 and is reported, not hidden - see
    ``scripts/build_annotations.py --report-merges``.
    """
    path = pathlib.Path(mask_path)
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))

    board = path.stem.removesuffix("_mask")
    flat = (rgb[:, :, 0].astype(np.uint32) << 16) | (rgb[:, :, 1].astype(np.uint32) << 8) | rgb[:, :, 2]
    out: List[Instance] = []

    for hex_color, class_id in GRAPH_F_COLOR_TO_ID.items():
        r, g, b = int(hex_color[1:3], 16), int(hex_color[3:5], 16), int(hex_color[5:7], 16)
        key = (r << 16) | (g << 8) | b
        binary = (flat == key).astype(np.uint8)
        if not binary.any():
            continue
        n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=connectivity)
        for i in range(1, n):  # 0 is background
            x, y, w, h, area = (int(v) for v in stats[i])
            if area < min_area:
                continue
            out.append(
                Instance(
                    class_id=class_id,
                    bbox=(x, y, w, h),
                    area=area,
                    has_true_mask=True,
                    mask=(labels[y : y + h, x : x + w] == i),
                    source="Graph-F",
                    board=board,
                )
            )
    return out


def graph_f_unknown_colors(mask_path: str | pathlib.Path) -> set[str]:
    """Colours present in a mask that the canonical map does not cover (should be empty)."""
    with Image.open(pathlib.Path(mask_path)) as im:
        cols = {"#%02X%02X%02X" % c for _, c in (im.convert("RGB").getcolors(1 << 24) or [])}
    return cols - set(GRAPH_F_COLOR_TO_ID) - {GRAPH_F_BACKGROUND}


# ----------------------------------------------------------------------------------
# Graph-W: VOC boxes -> instances (no true masks)
# ----------------------------------------------------------------------------------
def graph_w_instances(xml_path: str | pathlib.Path) -> tuple[List[Instance], dict]:
    """Parse one Graph-W VOC XML.  Returns (kept instances, per-type ignored counts)."""
    path = pathlib.Path(xml_path)
    root = ET.parse(path).getroot()
    size = root.find("size")
    W, H = int(size.findtext("width")), int(size.findtext("height"))

    out: List[Instance] = []
    ignored: dict[str, int] = {}
    for obj in root.iter("object"):
        type_name, designator = split_object_name(obj.findtext("name", ""))
        class_id = map_graph_w(type_name, designator)
        if class_id == IGNORE_ID:
            ignored[type_name] = ignored.get(type_name, 0) + 1
            continue
        bb = obj.find("bndbox")
        # VOC is inclusive and occasionally spills past the image; clamp before use.
        x1 = max(0, min(W - 1, int(float(bb.findtext("xmin")))))
        y1 = max(0, min(H - 1, int(float(bb.findtext("ymin")))))
        x2 = max(0, min(W, int(float(bb.findtext("xmax")))))
        y2 = max(0, min(H, int(float(bb.findtext("ymax")))))
        w, h = x2 - x1, y2 - y1
        if w <= 0 or h <= 0:
            ignored["(degenerate box)"] = ignored.get("(degenerate box)", 0) + 1
            continue
        out.append(
            Instance(
                class_id=class_id,
                bbox=(x1, y1, w, h),
                area=w * h,
                has_true_mask=False,
                mask=None,
                source="Graph-W",
                board=path.stem,
            )
        )
    return out, ignored


def board_size(image_or_xml: str | pathlib.Path) -> tuple[int, int]:
    """(width, height) for a board, from its XML or its mask/image."""
    p = pathlib.Path(image_or_xml)
    if p.suffix.lower() == ".xml":
        size = ET.parse(p).getroot().find("size")
        return int(size.findtext("width")), int(size.findtext("height"))
    with Image.open(p) as im:
        return im.size


def iter_masks(root: str | pathlib.Path) -> Iterator[pathlib.Path]:
    yield from sorted(pathlib.Path(root, "GraphPCB/Graph-F/mask_dir").glob("*_mask.png"))


def iter_xmls(root: str | pathlib.Path) -> Iterator[pathlib.Path]:
    yield from sorted(pathlib.Path(root, "GraphPCB/Graph-W/mask_dir").glob("*.xml"))
