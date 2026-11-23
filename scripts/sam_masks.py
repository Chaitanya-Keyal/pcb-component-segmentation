"""Masks from SAM for the source boards: the mask shapes the grading reference has.

    python -m scripts.sam_masks
    python -m scripts.sam_masks --all     # SAM's mask of every training component, unchecked

The instructor's teacher turns each box it detects into a mask with SAM ViT-H (Kirillov et al.,
ICCV 2023; Sec. 3, T2), and Sec. 3 allows using that teacher on source-domain training data. So
every source component's box is given to the same SAM, and its mask replaces ours where it can
be trusted. SAM supplies the shape only; the class stays the annotation's.

- Graph-W (boxes, no masks): SAM's mask is kept unless it covers under 15% of the box or puts
  over 30% of its area outside it (a SAM failure); then the box stays.
- Graph-F (human masks): SAM's mask is kept if it is the same object as the human mask: IoU
  >= 0.5 with it, and at least 80% of it covered. Otherwise the human mask stays. (Graph-F's
  instances are connected regions of one class, so one can be two touching parts; where SAM
  outlines only the larger, the IoU can still pass 0.5, but the coverage does not.)

Each board is cut into the training tiles (1024 px, 256 px overlap); SAM encodes a tile once and
is prompted with every box lying wholly inside it. A box no tile holds whole (over 256 px, or
at a corner) is prompted on its own crop with some context around it.

Writes data/interim/combined_<split>_sam.json for train and test (has_true_mask true wherever a
mask was kept, mask_source "sam", "box" or "source"), and docs/evidence/sam_masks.json: how
many masks of each kind, and how well SAM's masks agree with Graph-F's human ones.

--all writes data/interim/combined_train_samall.json instead: every training component gets
SAM's mask of its box by the teacher pipeline's own rule (it fits the box, else the box itself:
scripts/a2_teacher.py), with no check against a human mask. A teacher has no human mask to
check against, so where SAM and the annotator disagree, this is the shape its reference has.
"""

import argparse
import collections
import json
import os
import pathlib

import numpy as np
import torch

from src.common.masks import crop_to_rle
from src.common.scoring import intersection
from src.common.viz import load_image
from src.data.tiles import BoardMask, cut_tile, rasterise, tile_grid

INTERIM = pathlib.Path("data/interim")
IMAGES = pathlib.Path("data/raw/graphpcb/GraphPCB")
WEIGHTS = pathlib.Path(os.environ.get("TORCH_HOME", "~/.cache/torch")).expanduser()
SAM = WEIGHTS / "hub" / "checkpoints" / "sam_vit_h_4b8939.pth"
TILE, OVERLAP = 1024, 256
MIN_COVER, MAX_SPILL = 0.15, 0.30  # Graph-W: of the box covered, of the mask outside it
MIN_IOU, MIN_COVERED = 0.5, 0.8  # Graph-F: with the human mask, and of the human mask


def prompt(predictor, image, boxes):
    """SAM masks (bool, image size) for [x1, y1, x2, y2] boxes on an RGB image."""
    predictor.set_image(image)
    out = []
    for i in range(0, len(boxes), 64):
        b = torch.tensor(boxes[i : i + 64], dtype=torch.float32, device=predictor.device)
        b = predictor.transform.apply_boxes_torch(b, image.shape[:2])
        masks, _, _ = predictor.predict_torch(None, None, boxes=b, multimask_output=False)
        out += list(masks[:, 0].cpu().numpy())
    return out


def cropped(mask):
    """(the mask cropped to its extent, x, y), or None for an empty mask."""
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if not len(rows):
        return None
    return mask[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1], int(cols[0]), int(rows[0])


def fits_box(mask, x, y, bbox):
    """Graph-W's check of a SAM mask placed at (x, y) against its box."""
    bx, by, bw, bh = bbox
    x0, y0 = max(x, bx), max(y, by)
    x1, y1 = min(x + mask.shape[1], bx + bw), min(y + mask.shape[0], by + bh)
    inside = mask[y0 - y : y1 - y, x0 - x : x1 - x].sum() if x0 < x1 and y0 < y1 else 0
    area = mask.sum()
    return inside >= MIN_COVER * bw * bh and area - inside <= MAX_SPILL * area


def same_object(sam, human):
    """Graph-F's check of SAM's mask against the human one (BoardMasks): (passes, IoU)."""
    inter = intersection(sam, human)
    area = np.count_nonzero(sam.mask)
    iou = inter / (area + human.area - inter)
    return iou >= MIN_IOU and inter >= MIN_COVERED * human.area, iou


def board_masks(predictor, image, anns):
    """{annotation id: SAM's mask as (cropped mask, x, y) on the board, or None if empty}."""
    height, width = image.shape[:2]
    starts = tile_grid(width, height, TILE, OVERLAP)
    boxes = {
        a["id"]: (
            a["bbox"][0],
            a["bbox"][1],
            a["bbox"][0] + a["bbox"][2],
            a["bbox"][1] + a["bbox"][3],
        )
        for a in anns
    }
    by_tile, alone = collections.defaultdict(list), []
    for k, (x1, y1, x2, y2) in boxes.items():
        home = next(
            (
                (x0, y0)
                for x0, y0 in starts
                if x0 <= x1 and y0 <= y1 and x2 <= x0 + TILE and y2 <= y0 + TILE
            ),
            None,
        )
        (by_tile[home] if home else alone).append(k)
    out = {}
    for (x0, y0), ids in by_tile.items():
        local = [
            [boxes[k][0] - x0, boxes[k][1] - y0, boxes[k][2] - x0, boxes[k][3] - y0] for k in ids
        ]
        masks = prompt(predictor, cut_tile(image, x0, y0, TILE), local)
        for k, m in zip(ids, masks, strict=True):
            c = cropped(m[: height - y0, : width - x0])  # without the padding past the board
            out[k] = None if c is None else (c[0], c[1] + x0, c[2] + y0)
    for k in alone:
        x1, y1, x2, y2 = boxes[k]
        pad = max(x2 - x1, y2 - y1) // 4 + 16
        cx0, cy0 = max(x1 - pad, 0), max(y1 - pad, 0)
        crop = image[cy0 : min(y2 + pad, height), cx0 : min(x2 + pad, width)]
        b = [x1 - cx0, y1 - cy0, x2 - cx0, y2 - cy0]
        c = cropped(prompt(predictor, crop, [b])[0])
        out[k] = None if c is None else (c[0], c[1] + cx0, c[2] + cy0)
    return out


def every_component(predictor):
    """SAM's mask of every training component's box where it fits the box, else the box."""
    doc = json.loads((INTERIM / "combined_train.json").read_text())
    anns = collections.defaultdict(list)
    for a in doc["annotations"]:
        anns[a["image_id"]].append(a)
    counts = collections.Counter()
    for im in doc["images"]:
        if not (IMAGES / im["file_name"]).exists():
            continue
        found = board_masks(predictor, load_image(IMAGES / im["file_name"]), anns[im["id"]])
        for a in anns[im["id"]]:
            got = found[a["id"]]
            if got is None or not fits_box(*got, a["bbox"]):
                x, y, w, h = (int(v) for v in a["bbox"])
                x, y = max(x, 0), max(y, 0)
                w, h = max(min(w, im["width"] - x), 1), max(min(h, im["height"] - y), 1)
                got, a["mask_source"] = (np.ones((h, w), bool), x, y), "box"
            else:
                a["mask_source"] = "sam"
            mask, x, y = got
            a["segmentation"] = crop_to_rle(mask, x, y, im["height"], im["width"])
            a["bbox"] = [x, y, mask.shape[1], mask.shape[0]]
            a["area"] = int(mask.sum())
            a["has_true_mask"] = True
            counts[f"{im['source']}: {a['mask_source']}"] += 1
    (INTERIM / "combined_train_samall.json").write_text(json.dumps(doc))
    print(f"train, every component: {dict(sorted(counts.items()))}", flush=True)
    evidence = {"train": {"masks": dict(sorted(counts.items()))}}
    path = pathlib.Path("docs/evidence/sam_masks_all.json")
    path.write_text(json.dumps(evidence, indent=2) + "\n")


def main():
    from segment_anything import SamPredictor, sam_model_registry  # only this script needs it

    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="every component, unchecked")
    args = parser.parse_args()
    if not SAM.exists():
        raise SystemExit(f"{SAM} is missing; run scripts/fetch_weights.sh")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = SamPredictor(sam_model_registry["vit_h"](checkpoint=str(SAM)).to(device).eval())
    if args.all:
        every_component(predictor)
        return
    evidence = {}
    for split in ("train", "test"):
        doc = json.loads((INTERIM / f"combined_{split}.json").read_text())
        anns = collections.defaultdict(list)
        for a in doc["annotations"]:
            anns[a["image_id"]].append(a)
        counts, ious = collections.Counter(), []
        for im in doc["images"]:
            if not (IMAGES / im["file_name"]).exists():  # only part of Graph-F is off the cluster
                continue
            found = board_masks(predictor, load_image(IMAGES / im["file_name"]), anns[im["id"]])
            for a in anns[im["id"]]:
                got = found[a["id"]]
                if im["source"] == "Graph-W":
                    ok, kept = got is not None and fits_box(*got, a["bbox"]), "box"
                else:
                    ok, iou = False, 0.0
                    if got is not None:
                        ok, iou = same_object(BoardMask(a, got[1], got[2], got[0], 0), rasterise(a))
                    ious.append(iou)
                    kept = "source"
                a["mask_source"] = "sam" if ok else kept
                counts[f"{im['source']}: {a['mask_source']}"] += 1
                if ok:
                    mask, x, y = got
                    a["segmentation"] = crop_to_rle(mask, x, y, im["height"], im["width"])
                    a["bbox"] = [x, y, mask.shape[1], mask.shape[0]]
                    a["area"] = int(mask.sum())
                    a["has_true_mask"] = True
        (INTERIM / f"combined_{split}_sam.json").write_text(json.dumps(doc))
        ious = np.array(ious)
        evidence[split] = {
            "masks": dict(sorted(counts.items())),
            "graph_f_sam_vs_source_mask_iou": {
                "median": round(float(np.median(ious)), 3),
                "p10": round(float(np.percentile(ious, 10)), 3),
                "share_at_least_0.5": round(float((ious >= 0.5).mean()), 3),
                "share_at_least_0.8": round(float((ious >= 0.8).mean()), 3),
            }
            if len(ious)
            else None,
        }
        print(f"{split}: {evidence[split]}", flush=True)
    pathlib.Path("docs/evidence/sam_masks.json").write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
