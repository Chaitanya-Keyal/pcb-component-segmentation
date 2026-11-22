"""Board renders, instance JSON and run manifest for DSLR outputs.

Draws and writes the four images and instances JSON required per processed DSLR board,
plus the run manifest JSON.
"""

import hashlib
import importlib.metadata
import json
import pathlib
import sys

import cv2
import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

from src.common.taxonomy import ID_TO_ABBREV, ID_TO_HEX, NUM_CLASSES, hex_to_rgb

Image.MAX_IMAGE_PIXELS = None
FONT = cv2.FONT_HERSHEY_SIMPLEX

PALETTE_RGB = {cid: hex_to_rgb(ID_TO_HEX[cid]) for cid in range(1, NUM_CLASSES + 1)}

_SEMANTIC_LUT = np.zeros((256, 3), dtype=np.uint8)
for _cid, _rgb in PALETTE_RGB.items():
    _SEMANTIC_LUT[_cid] = _rgb


def semantic_canvas(semantic: np.ndarray) -> np.ndarray:
    """H x W x 3: exact palette colours on pure black, nothing else drawn.

    0 and 255 stay black (neither is a component), so each colour maps back to exactly one class.
    """
    return _SEMANTIC_LUT[semantic]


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

    # 2. <board_id>_overlay.png (overlay with legend panel, shrunk to max_side)
    over = overlay(image, canvas, alpha=0.5)
    over_legend = add_legend(over, rows)
    over_shrunk = _shrink(over_legend, max_side)
    Image.fromarray(over_shrunk).save(out / f"{board_id}_overlay.png")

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
