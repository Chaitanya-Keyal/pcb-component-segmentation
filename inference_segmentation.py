#!/usr/bin/env python3
"""Standalone inference and evaluation for Exercise 2, PCB component instance segmentation.

This file imports only external packages. The taxonomy, palette, model, tiling, stitching,
metrics and drawing are all defined here rather than imported from src/, so it runs
from a clean checkout with nothing beside it but a checkpoint.

Each board is cut into overlapping tiles (the checkpoint's, 1024 px), every tile is
predicted, and the pieces are joined back into whole-board instances: two pieces from
different tiles are one component when their masks agree (IoU >= 0.5) inside the area the
two tiles share. The
annotation file is optional: without it the script predicts and draws every image in
--images (point it at a folder of board photos), and so does --no-eval for the images the
file lists, without scoring them.

Usage:
    python inference_segmentation.py \
        --checkpoint  checkpoints/best_segment.ckpt \
        --images      <folder the annotation file_name paths are relative to> \
        [--annotations <COCO json with instance masks for those boards>] \
        --out         results/segmentation \
        [--threshold 0.5] [--classes R,C,U] [--device cpu] [--no-eval]

Outputs:
    <out>/<board>.png        the board with translucent masks for the predictions scoring
                             at least t, in the assignment palette
    <out>/predictions.json   every prediction as a COCO result (RLE mask, box, class, score)
    <out>/metrics.json       S_seg, AP50, mAP@[0.50:0.95], mask P/R/F1 at IoU 0.50 to 0.95,
                             per class, and per source when the images name one
"""

import argparse
import contextlib
import dataclasses
import io
import json
import pathlib
import sys

import cv2
import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2

# Canonical 25-class taxonomy and palette, from the assignment.
# fmt: off
TAXONOMY = [
    (1,  "R",   "Resistor",             "#E53935"),
    (2,  "C",   "Capacitor",            "#1E88E5"),
    (3,  "U",   "Integrated Circuit",   "#00ACC1"),
    (4,  "Q",   "Discrete Transistor",  "#8E24AA"),
    (5,  "J",   "Connector",            "#FB8C00"),
    (6,  "L",   "Inductor",             "#43A047"),
    (7,  "RA",  "Resistor Coil",        "#6D4C41"),
    (8,  "D",   "Diode",                "#D81B60"),
    (9,  "RN",  "Resistor Network",     "#3949AB"),
    (10, "TP",  "Test Point",           "#C0CA33"),
    (11, "IC",  "Integrated Circuit",   "#00897B"),
    (12, "P",   "Plug",                 "#FFB300"),
    (13, "CR",  "Thyristor",            "#5E35B1"),
    (14, "M",   "Motor",                "#039BE5"),
    (15, "BTN", "Button",               "#757575"),
    (16, "FB",  "Ferrite Bead",         "#FDD835"),
    (17, "CRA", "CRA",                  "#212121"),
    (18, "SW",  "Switch",               "#7E57C2"),
    (19, "T",   "Transformer",          "#F4511E"),
    (20, "F",   "Fuse",                 "#2E7D32"),
    (21, "V",   "Vacuum Tube",          "#283593"),
    (22, "LED", "Light Emitting Diode", "#7CB342"),
    (23, "S",   "Switch",               "#546E7A"),
    (24, "QA",  "QA",                   "#C2185B"),
    (25, "JP",  "Jumper Link",          "#F9A825"),
]
# fmt: on
NUM_CLASSES = len(TAXONOMY)
ABBREVS = [ab for _, ab, _, _ in TAXONOMY]
NAMES = [nm for _, _, nm, _ in TAXONOMY]
MAX_DETS = 10_000  # a board holds up to about 1000 parts; COCO's default 100 cuts them off
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

Image.MAX_IMAGE_PIXELS = None  # boards reach 8291 x 4968
FONT = cv2.FONT_HERSHEY_SIMPLEX


def rgb(class_id):
    h = TAXONOMY[class_id - 1][3].lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def load_board(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def board_name(file_name):
    """An output name for an image without a board name: its path without the suffix, with
    folders joined by _, so images with the same file name in two folders stay apart."""
    return str(pathlib.Path(file_name).with_suffix("")).replace("/", "_")


def load_model(path, device):
    """torchvision's Mask R-CNN v2 with 26-way (25 classes + background) box and mask
    heads. Tiles are predicted at their own size (1024 px); the final model trained with
    scale jitter, but a tile is predicted at its own size either way."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    s = ckpt["settings"]
    model = maskrcnn_resnet50_fpn_v2(
        weights=None,
        weights_backbone=None,
        num_classes=NUM_CLASSES + 1,
        min_size=s["tile"],
        max_size=s["tile"],
        box_detections_per_img=s["detections_per_tile"],
        box_score_thresh=s["min_score"],
    )
    model.load_state_dict(ckpt["state_dict"])
    # Training started from COCO weights, so torchvision kept the first backbone stages
    # (conv1, layer1) frozen; the trainable count is the one in the efficiency term.
    for name, p in model.backbone.body.named_parameters():
        p.requires_grad_(name.startswith(("layer2", "layer3", "layer4")))
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model.to(device).eval(), ckpt, params


def grid_starts(length, tile, overlap):
    """Tile offsets along one axis; the last tile is pulled back to end at the edge."""
    if length <= tile:
        return [0]
    return [*range(0, length - tile, tile - overlap), length - tile]


def cut_tile(image, x0, y0, tile):
    """A tile x tile crop; a board smaller than a tile is padded with black."""
    crop = image[y0 : y0 + tile, x0 : x0 + tile]
    if crop.shape[:2] == (tile, tile):
        return crop
    out = np.zeros((tile, tile, 3), dtype=image.dtype)
    out[: crop.shape[0], : crop.shape[1]] = crop
    return out


@dataclasses.dataclass
class Piece:
    """One predicted mask, cropped to its extent, placed on the board."""

    x: int
    y: int
    mask: np.ndarray  # bool, (h, w)
    label: int
    score: float
    tile: tuple | None  # (x0, y0, x1, y1) of the tile it came from

    @property
    def box(self):
        return self.x, self.y, self.x + self.mask.shape[1], self.y + self.mask.shape[0]


def piece(tile_mask, label, score, x0, y0, tile, board_w, board_h):
    """A Piece from a tile-size mask; padding past the board edge is cut off."""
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


def window(p, x0, y0, x1, y1):
    """p's mask inside a board rectangle, as a (y1 - y0) x (x1 - x0) bool array."""
    out = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    px0, py0, px1, py1 = p.box
    ix0, iy0, ix1, iy1 = max(x0, px0), max(y0, py0), min(x1, px1), min(y1, py1)
    if ix0 < ix1 and iy0 < iy1:
        out[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = p.mask[
            iy0 - py0 : iy1 - py0, ix0 - px0 : ix1 - px0
        ]
    return out


def shared_iou(a, b):
    """IoU of two pieces' masks inside the area their tiles share (and both reach)."""
    x0, y0 = max(a.tile[0], b.tile[0]), max(a.tile[1], b.tile[1])
    x1, y1 = min(a.tile[2], b.tile[2]), min(a.tile[3], b.tile[3])
    ax0, ay0, ax1, ay1 = a.box
    bx0, by0, bx1, by1 = b.box
    x0, y0 = max(x0, min(ax0, bx0)), max(y0, min(ay0, by0))
    x1, y1 = min(x1, max(ax1, bx1)), min(y1, max(ay1, by1))
    if x0 >= x1 or y0 >= y1:
        return 0.0
    ma, mb = window(a, x0, y0, x1, y1), window(b, x0, y0, x1, y1)
    union = (ma | mb).sum()
    return float((ma & mb).sum() / union) if union else 0.0


def join(pieces):
    """One instance from several pieces: the union of their masks, with the class and
    score of the most confident one."""
    x0, y0 = min(p.x for p in pieces), min(p.y for p in pieces)
    x1, y1 = max(p.box[2] for p in pieces), max(p.box[3] for p in pieces)
    mask = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    for p in pieces:
        mask |= window(p, x0, y0, x1, y1)
    best = max(pieces, key=lambda p: p.score)
    return Piece(x0, y0, mask, best.label, best.score, None)


def stitch(pieces, merge_iou):
    """Merge pieces from different tiles that show the same component (union-find)."""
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
    return [g[0] if len(g) == 1 else join(g) for g in groups.values()]


@torch.no_grad()
def predict_board(model, image, settings, device, batch_size=4):
    """Whole-board instances (Pieces) for an H x W x 3 uint8 RGB image. On a GPU the
    forward pass runs in bfloat16 as in training where the GPU has it (Ampere and newer),
    elsewhere in 32 bits."""
    tile, overlap = settings["tile"], settings["overlap"]
    height, width = image.shape[:2]
    half = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    starts = [
        (x0, y0)
        for y0 in grid_starts(height, tile, overlap)
        for x0 in grid_starts(width, tile, overlap)
    ]
    pieces = []
    for i in range(0, len(starts), batch_size):
        batch = starts[i : i + batch_size]
        tiles = [
            torch.from_numpy(np.ascontiguousarray(cut_tile(image, x0, y0, tile)))
            .permute(2, 0, 1)
            .to(device)
            .float()
            / 255
            for x0, y0 in batch
        ]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=half):
            outputs = model(tiles)
        for (x0, y0), out in zip(batch, outputs, strict=True):
            masks = (out["masks"][:, 0] > 0.5).cpu().numpy()
            for m, label, score in zip(
                masks, out["labels"].tolist(), out["scores"].tolist(), strict=True
            ):
                p = piece(m, label, score, x0, y0, tile, width, height)
                if p is not None:
                    pieces.append(p)
    return stitch(pieces, settings["merge_iou"])


def to_rle(p, height, width):
    """Board-size COCO RLE of a piece, built from its runs without a board-size array.
    COCO RLE lists alternating runs of 0s and 1s, column by column; a zero row above and
    below the crop closes every run inside its own column."""
    h, w = p.mask.shape
    padded = np.zeros((h + 2, w), dtype=np.int8)
    padded[1:-1] = p.mask
    edges = np.flatnonzero(np.diff(padded.ravel(order="F"))) + 1
    col, row = np.divmod(edges, h + 2)
    starts_ends = (p.x + col) * height + p.y + row - 1
    # A run reaching the bottom of the image continues at the top of the next column.
    joined = np.flatnonzero(starts_ends[1:-1:2] == starts_ends[2::2]) * 2 + 1
    starts_ends = np.delete(starts_ends, np.concatenate([joined, joined + 1]))
    counts = np.diff(np.concatenate([[0], starts_ends, [height * width]]))
    if counts[-1] == 0:  # the mask reaches the last pixel: no final run of 0s
        counts = counts[:-1]
    rle = mask_utils.frPyObjects(
        {"counts": counts.tolist(), "size": [height, width]}, height, width
    )
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def _div(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def ground_truth(doc):
    """A COCO ground truth from the annotation file. Annotations with only a box (as
    Graph-W's) are scored against the box rectangle."""
    anns = []
    for a in doc["annotations"]:
        a = dict(a)
        x, y, w, h = a["bbox"]
        if not a.get("segmentation"):
            a["segmentation"] = [[x, y, x + w, y, x + w, y + h, x, y + h]]
        a.setdefault("area", w * h)
        a.setdefault("iscrowd", 0)
        anns.append(a)
    cats = [{"id": cid, "name": ab} for cid, ab, _, _ in TAXONOMY]
    return {"images": doc["images"], "annotations": anns, "categories": cats}


def coco_eval(gt, predictions):
    with contextlib.redirect_stdout(io.StringIO()):  # pycocotools prints progress
        coco = COCO()
        coco.dataset = gt
        coco.createIndex()
        ev = COCOeval(coco, coco.loadRes([dict(p) for p in predictions]), "segm")
        ev.params.maxDets = [MAX_DETS]
        ev.params.areaRng, ev.params.areaRngLbl = [[0, 1e10]], ["all"]
        ev.evaluate()
        ev.accumulate()
    return ev


def segmentation_scores(ev, threshold, classes=None):
    """S_seg = 0.2 AP50 + 0.5 mAP@[0.50:0.95] + 0.3 F1_mask. AP from COCO's mask evaluation
    over all predictions. Mask F1 counts COCO's matches (same class) among predictions
    scoring at least t, at IoU 0.5, macro over the classes present (or the given class
    ids); P, R and F1 also at every IoU cutoff 0.50 to 0.95, and micro (every instance
    pooled) beside them."""
    prec = ev.eval["precision"][:, :, :, 0, -1]  # [IoU cutoff, recall level, class]
    ap = np.where(prec[0, 0] > -1, prec.clip(min=0).mean(axis=1), 0)  # [IoU, class]
    ious = ev.params.iouThrs
    tp = np.zeros((len(ious), NUM_CLASSES))
    n_pred, n_gt = np.zeros((2, NUM_CLASSES))
    for e in ev.evalImgs:
        if e is None:
            continue
        k = e["category_id"] - 1
        kept = np.asarray(e["dtScores"]) >= threshold
        tp[:, k] += (np.asarray(e["dtMatches"])[:, kept] > 0).sum(axis=1)
        n_pred[k] += kept.sum()
        n_gt[k] += (np.asarray(e["gtIgnore"]) == 0).sum()

    ids = np.arange(1, NUM_CLASSES + 1)
    keep = n_gt > 0 if classes is None else np.isin(ids, classes)
    pool = np.ones(NUM_CLASSES, bool) if classes is None else keep

    def prf(t):
        p, r = _div(t, n_pred), _div(t, n_gt)
        f1 = _div(2 * p * r, p + r)
        pm = _div(t[pool].sum(), n_pred[pool].sum())
        rm = _div(t[pool].sum(), n_gt[pool].sum())

        def mean(v):
            return float(v[keep].mean()) if keep.any() else 0.0

        return (
            p,
            r,
            f1,
            {
                "p_macro": mean(p),
                "r_macro": mean(r),
                "f1_macro": mean(f1),
                "p_micro": float(pm),
                "r_micro": float(rm),
                "f1_micro": float(_div(2 * pm * rm, pm + rm)),
            },
        )

    p, r, f1, at50 = prf(tp[0])
    has_ap = keep & (prec[0, 0] > -1)
    ap50 = float(ap[0][has_ap].mean()) if has_ap.any() else 0.0
    map_ = float(ap[:, has_ap].mean()) if has_ap.any() else 0.0
    return {
        "score": 0.2 * ap50 + 0.5 * map_ + 0.3 * at50["f1_macro"],
        "ap50": ap50,
        "map": map_,
        **at50,
        "score_f1_micro": 0.2 * ap50 + 0.5 * map_ + 0.3 * at50["f1_micro"],
        "threshold": float(threshold),
        "n_classes": int(keep.sum()),
        "classes": [ABBREVS[i] for i in np.flatnonzero(keep)],
        "mask_by_iou": {f"{iou:.2f}": prf(t)[3] for iou, t in zip(ious, tp, strict=True)},
        "per_class": {
            ABBREVS[k]: {
                "ap50": float(ap[0, k]),
                "map": float(ap[:, k].mean()),
                "precision": float(p[k]),
                "recall": float(r[k]),
                "f1": float(f1[k]),
                "support": int(n_gt[k]),
            }
            for k in range(NUM_CLASSES)
            if n_gt[k] or n_pred[k]
        },
    }


def draw_board(image, pieces, max_side, alpha=0.45):
    """The board shrunk to max_side with a translucent class-colored fill and an outline
    per instance, plus a legend of the classes drawn."""
    scale = min(1.0, max_side / max(image.shape[:2]))
    size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
    base = cv2.resize(image, size, interpolation=cv2.INTER_AREA) if scale < 1 else image.copy()
    shapes = []
    for p in pieces:
        contours, _ = cv2.findContours(
            p.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        shapes.append(
            [
                np.round((c.reshape(-1, 2) + np.array([p.x, p.y])) * scale).astype(np.int32)
                for c in contours
            ]
        )
    fill = base.copy()
    for pts, p in zip(shapes, pieces, strict=True):
        cv2.fillPoly(fill, pts, rgb(p.label))
    out = cv2.addWeighted(fill, alpha, base, 1 - alpha, 0)
    for pts, p in zip(shapes, pieces, strict=True):
        cv2.polylines(out, pts, True, rgb(p.label), 1)
    ids, counts = np.unique([p.label for p in pieces], return_counts=True)
    panel = np.full((out.shape[0], 300, 3), 255, np.uint8)
    for k, (cid, n) in enumerate(zip(ids, counts, strict=True)):
        y = 10 + 20 * k
        cv2.rectangle(panel, (8, y), (22, y + 14), rgb(int(cid)), -1)
        text = f"{ABBREVS[cid - 1]:<4s}{NAMES[cid - 1]} ({n})"
        cv2.putText(panel, text, (30, y + 12), FONT, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return np.hstack([out, panel])


def parse_classes(text):
    """'R,C,U' or '1,2,3' to class ids, checked when the arguments are read."""
    ids = []
    for t in (t.strip().upper() for t in text.split(",")):
        if t in ABBREVS:
            ids.append(ABBREVS.index(t) + 1)
        elif t.isdigit() and 1 <= int(t) <= NUM_CLASSES:
            ids.append(int(t))
        else:
            raise argparse.ArgumentTypeError(f"unknown class {t!r}")
    return ids


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--checkpoint", default="checkpoints/best_segment.ckpt")
    p.add_argument("--images", required=True, help="folder the file_name paths are relative to")
    p.add_argument("--annotations", help="COCO json; without it every image in --images")
    p.add_argument("--out", default="results/segmentation")
    p.add_argument("--threshold", type=float, help="confidence t; default: t* in the checkpoint")
    p.add_argument(
        "--classes",
        type=parse_classes,
        help="classes to average over, e.g. R,C,U; default: those present",
    )
    p.add_argument("--device", default="cuda", help="cuda or cpu; falls back to cpu")
    p.add_argument("--max-side", type=int, default=2000, help="longer side of saved images")
    p.add_argument("--no-eval", action="store_true", help="predict and draw only")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA not available, running on CPU (slow: minutes per board)")
        args.device = "cpu"
    device = torch.device(args.device)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not pathlib.Path(args.checkpoint).exists():
        sys.exit(
            f"{args.checkpoint} not found: best_segment.ckpt (184 MB) ships in the "
            "submission zip, not the repository; put it in checkpoints/"
        )

    model, ckpt, params = load_model(args.checkpoint, device)
    threshold = ckpt["threshold"] if args.threshold is None else args.threshold
    print(f"Mask R-CNN v2, {params:,} trainable parameters, t = {threshold}, {device}")

    images_dir = pathlib.Path(args.images)
    if args.annotations:
        doc = json.loads(pathlib.Path(args.annotations).read_text())
    else:
        files = sorted(f for f in images_dir.rglob("*") if f.suffix.lower() in IMAGE_SUFFIXES)
        doc = {
            "images": [
                {"id": i, "file_name": str(f.relative_to(images_dir))}
                for i, f in enumerate(files, 1)
            ],
            "annotations": [],
        }
    evaluate = bool(args.annotations) and not args.no_eval

    predictions = []
    for im in doc["images"]:
        image = load_board(images_dir / im["file_name"])
        height, width = image.shape[:2]
        im.setdefault("height", height)
        im.setdefault("width", width)
        name = im.get("board") or board_name(im["file_name"])
        pieces = predict_board(model, image, ckpt["settings"], device)
        for p in pieces:
            predictions.append(
                {
                    "image_id": im["id"],
                    "board": name,
                    "category_id": p.label,
                    "class": ABBREVS[p.label - 1],
                    "bbox": [p.x, p.y, int(p.mask.shape[1]), int(p.mask.shape[0])],
                    "score": p.score,
                    "segmentation": to_rle(p, height, width),
                }
            )
        shown = [p for p in pieces if p.score >= threshold]
        Image.fromarray(draw_board(image, shown, args.max_side)).save(out / f"{name}.png")
        print(f"{name}: {len(pieces)} predictions, {len(shown)} at t or above")

    (out / "predictions.json").write_text(json.dumps(predictions) + "\n")
    if not evaluate:
        print("no annotations (or --no-eval): predictions and images only")
        return
    if not predictions:
        sys.exit("nothing predicted, nothing to score")
    gt = ground_truth(doc)
    scores = segmentation_scores(coco_eval(gt, predictions), threshold, args.classes)
    scores["trainable_params"] = params
    sources = sorted({im["source"] for im in doc["images"] if "source" in im})
    if len(sources) > 1:
        scores["by_source"] = {}
        for src in sources:
            ids = {im["id"] for im in gt["images"] if im.get("source") == src}
            part = dict(
                gt,
                images=[im for im in gt["images"] if im["id"] in ids],
                annotations=[a for a in gt["annotations"] if a["image_id"] in ids],
            )
            preds = [p for p in predictions if p["image_id"] in ids]
            if preds:
                s = segmentation_scores(coco_eval(part, preds), threshold, args.classes)
                scores["by_source"][src] = {
                    k: s[k] for k in ("score", "ap50", "map", "f1_macro", "f1_micro")
                }
    (out / "metrics.json").write_text(json.dumps(scores, indent=2) + "\n")
    by_iou = scores["mask_by_iou"]
    print(
        f"S_seg {scores['score']:.4f}  AP50 {scores['ap50']:.4f}  mAP {scores['map']:.4f}"
        f"  mask F1 {scores['f1_macro']:.4f}  ({scores['n_classes']} classes)\n"
        "mask F1 at IoU 0.5 / 0.6 / 0.7 / 0.95: "
        + " / ".join(f"{by_iou[k]['f1_macro']:.3f}" for k in ("0.50", "0.60", "0.70", "0.95"))
    )


if __name__ == "__main__":
    sys.exit(main())
