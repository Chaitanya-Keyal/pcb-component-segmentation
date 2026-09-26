"""Recover per-instance annotations from the two GraphPCB sources.

The sources are annotated differently, so everything downstream reads the
Instance records produced here instead of the raw files.

Graph-F has color-coded semantic masks; instances come from per-color connected
components and have real pixel masks. Graph-W has VOC boxes only, so its
instances get a rectangular mask derived from the box and has_true_mask=False.
"""

from __future__ import annotations

import dataclasses
import pathlib
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterator

import cv2
import numpy as np
from PIL import Image

from src.common.source_maps import (
    GRAPH_F_BACKGROUND,
    GRAPH_F_COLOR_TO_ID,
    map_graph_w,
)
from src.common.taxonomy import IGNORE_ID

# Boards reach 8291x4968, well past Pillow's default bomb threshold.
Image.MAX_IMAGE_PIXELS = None

# "resistor R10" -> ("resistor", "R10");  '"emi filter" EM5' -> ("emi filter", "EM5")
_NAME_RE = re.compile(r'^\s*(?:"(?P<quoted>[^"]+)"|(?P<bare>\S+))\s*(?P<rest>.*?)\s*$')


def split_object_name(name: str) -> tuple[str, str]:
    """Split a Graph-W object name into (component type, designator)."""
    m = _NAME_RE.match(name)
    if not m:
        return name.strip(), ""
    return (m.group("quoted") or m.group("bare")), m.group("rest")


@dataclasses.dataclass(slots=True)
class Instance:
    """One component instance, in its board's pixel coordinates."""

    class_id: int
    bbox: tuple[int, int, int, int]  # x, y, w, h
    area: int  # mask area, or box area when has_true_mask is False
    has_true_mask: bool
    mask: np.ndarray | None = None  # bool array cropped to bbox
    source: str = ""
    board: str = ""

    @property
    def rect_mask(self) -> np.ndarray:
        """Mask cropped to bbox, filled solid when there is no true mask."""
        if self.mask is not None:
            return self.mask
        _, _, w, h = self.bbox
        return np.ones((h, w), dtype=bool)


def graph_f_instances(
    mask_path: str | pathlib.Path,
    min_area: int = 16,
    connectivity: int = 8,
) -> list[Instance]:
    """Split a color-coded semantic mask into instances.

    One connected component of one class color becomes one instance. Two
    components of the same class that touch will merge into a single instance,
    which is rare on a PCB but is a real ceiling on Exercise 2.
    """
    path = pathlib.Path(mask_path)
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))

    board = path.stem.removesuffix("_mask")
    packed = (
        (rgb[:, :, 0].astype(np.uint32) << 16)
        | (rgb[:, :, 1].astype(np.uint32) << 8)
        | rgb[:, :, 2]
    )
    out: list[Instance] = []

    for hex_color, class_id in GRAPH_F_COLOR_TO_ID.items():
        r, g, b = (
            int(hex_color[1:3], 16),
            int(hex_color[3:5], 16),
            int(hex_color[5:7], 16),
        )
        binary = (packed == ((r << 16) | (g << 8) | b)).astype(np.uint8)
        if not binary.any():
            continue
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary, connectivity=connectivity
        )
        for i in range(1, count):  # label 0 is background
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
    """Colors in a mask that the canonical map does not cover. Should be empty."""
    with Image.open(pathlib.Path(mask_path)) as im:
        colors = {
            "#{:02X}{:02X}{:02X}".format(*c)
            for _, c in im.convert("RGB").getcolors(1 << 24)
        }
    return colors - set(GRAPH_F_COLOR_TO_ID) - {GRAPH_F_BACKGROUND}


def graph_w_instances(xml_path: str | pathlib.Path) -> tuple[list[Instance], dict]:
    """Parse one Graph-W VOC file into (kept instances, ignored counts by type)."""
    path = pathlib.Path(xml_path)
    root = ET.parse(path).getroot()
    size = root.find("size")
    width, height = int(size.findtext("width")), int(size.findtext("height"))

    out: list[Instance] = []
    ignored: dict[str, int] = {}
    for obj in root.iter("object"):
        type_name, designator = split_object_name(obj.findtext("name", ""))
        class_id = map_graph_w(type_name, designator)
        if class_id == IGNORE_ID:
            ignored[type_name] = ignored.get(type_name, 0) + 1
            continue

        # VOC coordinates are inclusive and occasionally spill past the image.
        box = obj.find("bndbox")
        x1 = max(0, min(width - 1, int(float(box.findtext("xmin")))))
        y1 = max(0, min(height - 1, int(float(box.findtext("ymin")))))
        x2 = max(0, min(width, int(float(box.findtext("xmax")))))
        y2 = max(0, min(height, int(float(box.findtext("ymax")))))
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
                source="Graph-W",
                board=path.stem,
            )
        )
    return out, ignored


def board_size(image_or_xml: str | pathlib.Path) -> tuple[int, int]:
    """Board (width, height), read from its XML or its mask/image."""
    p = pathlib.Path(image_or_xml)
    if p.suffix.lower() == ".xml":
        size = ET.parse(p).getroot().find("size")
        return int(size.findtext("width")), int(size.findtext("height"))
    with Image.open(p) as im:
        return im.size


def iter_masks(root: str | pathlib.Path) -> Iterator[pathlib.Path]:
    yield from sorted(
        pathlib.Path(root, "GraphPCB/Graph-F/mask_dir").glob("*_mask.png")
    )


def iter_xmls(root: str | pathlib.Path) -> Iterator[pathlib.Path]:
    yield from sorted(pathlib.Path(root, "GraphPCB/Graph-W/mask_dir").glob("*.xml"))
