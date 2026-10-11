#!/usr/bin/env python3
"""Standalone inference and evaluation for Exercise 1, PCB component classification.

This file imports only external packages. The taxonomy, palette, model, pre- and
post-processing, metrics and visualization are all defined here rather than imported
from src/, so it runs from a clean checkout with nothing beside it but a checkpoint.

The task gives the boxes: every annotated box is cut from its board, classified, and
drawn on the board in its predicted class's colour. Category ids in the annotation file
are optional; without them (or with --no-eval) the script predicts and draws only.

Usage:
    python inference_classification.py \
        --checkpoint  checkpoints/best_classification.ckpt \
        --images      <folder the annotation file_name paths are relative to> \
        --annotations <COCO json with the component boxes of those boards> \
        --out         results/classification \
        [--threshold 0.3] [--classes R,C,U] [--device cpu] [--no-eval]

Outputs:
    <out>/<board>.png        the board, each box in its predicted class's colour (boxes
                             whose top probability is below t are drawn white)
    <out>/predictions.json   per box: board, annotation id, box, predicted class, score
    <out>/metrics.json       S_cls, macro and micro P/R/F1, accuracy, per-class values
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from torch import nn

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
ABSTAIN_RGB = (255, 255, 255)  # boxes below t; white is not a class colour

Image.MAX_IMAGE_PIXELS = None  # boards reach 8291 x 4968
FONT = cv2.FONT_HERSHEY_SIMPLEX
# ImageNet statistics; the pretrained backbone expects inputs normalised with them.
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def rgb(class_id):
    h = TAXONOMY[class_id - 1][3].lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


# --- model --------------------------------------------------------------------------


class Classifier(nn.Module):
    """A torchvision backbone without its ImageNet layer, plus the box's two log-sides
    (BatchNorm, then 32 features) beside the image features, then a 25-class layer."""

    def __init__(self, name, use_size):
        super().__init__()
        self.features = getattr(torchvision.models, name)(weights=None)
        if hasattr(self.features, "fc"):  # RegNet
            dim, self.features.fc = self.features.fc.in_features, nn.Identity()
        else:  # MobileNet, EfficientNet, ConvNeXt
            dim = self.features.classifier[-1].in_features
            self.features.classifier[-1] = nn.Identity()
        self.size = (
            nn.Sequential(nn.BatchNorm1d(2), nn.Linear(2, 32), nn.ReLU())
            if use_size
            else None
        )
        self.head = nn.Linear(dim + (32 if use_size else 0), NUM_CLASSES)

    def forward(self, x, size):
        f = self.features(x)
        if self.size is not None:
            f = torch.cat([f, self.size(size)], dim=1)
        return self.head(f)


def load_model(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    s = ckpt["settings"]
    model = Classifier(ckpt["model"], s["use_size"])
    model.load_state_dict(ckpt["state_dict"])
    params = sum(p.numel() for p in model.parameters())
    return model.to(device).eval(), ckpt, params


# --- pre-processing -----------------------------------------------------------------


def load_board(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def crop_instance(board, bbox, size, context_pad):
    """The x, y, w, h box plus context_pad of its size per side (clipped at the board's
    edge), scaled to fit size x size keeping its aspect ratio, centred on black."""
    x, y, w, h = bbox
    height, width = board.shape[:2]
    x0, y0 = max(0, int(x - context_pad * w)), max(0, int(y - context_pad * h))
    x1 = min(width, int(np.ceil(x + w + context_pad * w)))
    y1 = min(height, int(np.ceil(y + h + context_pad * h)))
    patch = board[y0:y1, x0:x1]
    ph, pw = patch.shape[:2]
    scale = size / max(ph, pw)
    new_w, new_h = max(1, round(pw * scale)), max(1, round(ph * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(patch, (new_w, new_h), interpolation=interp)
    out = np.zeros((size, size, 3), dtype=np.uint8)
    top, left = (size - new_h) // 2, (size - new_w) // 2
    out[top : top + new_h, left : left + new_w] = resized
    return out


def box_sides(bboxes):
    """log of each box's longer and shorter side, sides at least 1 px."""
    wh = np.maximum(np.asarray(bboxes, np.float32).reshape(-1, 4)[:, 2:], 1)
    return np.log(np.stack([wh.max(1), wh.min(1)], 1)).astype(np.float32)


def prepare(crops, input_size):
    """uint8 N x H x W x 3 crops to normalised float N x 3 x input_size x input_size."""
    x = torch.from_numpy(crops).permute(0, 3, 1, 2).float() / 255
    if x.shape[-1] != input_size:
        x = F.interpolate(
            x,
            size=(input_size,) * 2,
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
    return (x - MEAN) / STD


@torch.no_grad()
def predict(model, crops, sides, input_size, device, batch_size):
    """Class probabilities, N x 25. On a GPU the forward pass runs in 16 bits as in
    training (bfloat16 where supported), on a CPU in 32 bits."""
    half = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
        else torch.float16
    )
    probs = []
    for i in range(0, len(crops), batch_size):
        x = prepare(crops[i : i + batch_size], input_size).to(device)
        size = torch.from_numpy(sides[i : i + batch_size]).to(device)
        with torch.autocast(device.type, dtype=half, enabled=device.type == "cuda"):
            logits = model(x, size).float()
        probs.append(logits.softmax(dim=1).cpu())
    return torch.cat(probs).numpy() if probs else np.zeros((0, NUM_CLASSES))


# --- metrics ------------------------------------------------------------------------


def _div(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def _count(class_ids):
    return np.bincount(np.asarray(class_ids, int), minlength=NUM_CLASSES + 1)[1:]


def classification_scores(labels, probs, threshold, classes=None):
    """S_cls = 0.2 P_macro + 0.2 R_macro + 0.6 F1_macro. A box gets its top class when that
    class's probability reaches t, else no prediction (a miss, left out of precision).
    Macro averages run over the classes present in labels, or over the given class ids."""
    pred = probs.argmax(axis=1) + 1
    kept = probs.max(axis=1) >= threshold
    tp = _count(labels[kept & (pred == labels)])
    n_pred, n_true = _count(pred[kept]), _count(labels)
    p, r = _div(tp, n_pred), _div(tp, n_true)
    f1 = _div(2 * p * r, p + r)
    ids = np.arange(1, NUM_CLASSES + 1)
    keep = n_true > 0 if classes is None else np.isin(ids, classes)
    pool = np.ones(NUM_CLASSES, bool) if classes is None else keep
    pm, rm = (
        _div(tp[pool].sum(), n_pred[pool].sum()),
        _div(tp[pool].sum(), n_true[pool].sum()),
    )

    def mean(v):
        return float(v[keep].mean()) if keep.any() else 0.0

    out = {
        "score": 0.2 * mean(p) + 0.2 * mean(r) + 0.6 * mean(f1),
        "p_macro": mean(p),
        "r_macro": mean(r),
        "f1_macro": mean(f1),
        "p_micro": float(pm),
        "r_micro": float(rm),
        "f1_micro": float(_div(2 * pm * rm, pm + rm)),
        "accuracy": float((pred == labels).mean()) if len(labels) else 0.0,
        "threshold": float(threshold),
        "n_boxes": len(labels),
        "n_classes": int(keep.sum()),
        "classes": [ABBREVS[i] for i in np.flatnonzero(keep)],
        "per_class": {
            ABBREVS[k]: {
                "precision": float(p[k]),
                "recall": float(r[k]),
                "f1": float(f1[k]),
                "support": int(n_true[k]),
            }
            for k in range(NUM_CLASSES)
            if n_true[k] or n_pred[k]
        },
    }
    return out


# --- visualisation ------------------------------------------------------------------


def draw_board(board, boxes, class_ids, scores, max_side):
    """The board shrunk to max_side, each box in its class colour with a label; boxes
    without a prediction (class 0) in white; a legend of the classes drawn."""
    scale = min(1.0, max_side / max(board.shape[:2]))
    size = (round(board.shape[1] * scale), round(board.shape[0] * scale))
    out = (
        cv2.resize(board, size, interpolation=cv2.INTER_AREA)
        if scale < 1
        else board.copy()
    )
    for box, cid, sc in zip(boxes, class_ids, scores, strict=True):
        x, y, w, h = (round(v * scale) for v in box)
        col = rgb(cid) if cid else ABSTAIN_RGB
        cv2.rectangle(out, (x, y), (x + w, y + h), col, 2)
        if cid:
            text = f"{ABBREVS[cid - 1]} {sc:.2f}"
            (tw, th), base = cv2.getTextSize(text, FONT, 0.4, 1)
            ty = max(y, th + base)
            cv2.rectangle(out, (x, ty - th - base), (x + tw, ty), col, -1)
            cv2.putText(
                out, text, (x, ty - base), FONT, 0.4, (255, 255, 255), 1, cv2.LINE_AA
            )
    ids, counts = np.unique([c for c in class_ids if c], return_counts=True)
    lines = [
        (int(c), f"{ABBREVS[c - 1]:<4s}{NAMES[c - 1]} ({n})")
        for c, n in zip(ids, counts)
    ]
    lines.append((0, f"no prediction ({sum(1 for c in class_ids if not c)})"))
    panel = np.full((out.shape[0], 300, 3), 255, np.uint8)
    for k, (cid, text) in enumerate(lines):
        y = 10 + 20 * k
        cv2.rectangle(
            panel,
            (8, y),
            (22, y + 14),
            rgb(cid) if cid else (0, 0, 0),
            1 if not cid else -1,
        )
        cv2.putText(panel, text, (30, y + 12), FONT, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return np.hstack([out, panel])


# --- main ---------------------------------------------------------------------------


def parse_classes(text):
    """'R,C,U' or '1,2,3' to class ids."""
    if not text:
        return None
    return [int(t) if t.isdigit() else ABBREVS.index(t) + 1 for t in text.split(",")]


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--checkpoint", default="checkpoints/best_classification.ckpt")
    p.add_argument(
        "--images", required=True, help="folder the file_name paths are relative to"
    )
    p.add_argument(
        "--annotations", required=True, help="COCO json with the component boxes"
    )
    p.add_argument("--out", default="results/classification")
    p.add_argument(
        "--threshold", type=float, help="confidence t; default: t* in the checkpoint"
    )
    p.add_argument(
        "--classes", help="classes to average over, e.g. R,C,U; default: those present"
    )
    p.add_argument("--device", default="cuda", help="cuda or cpu; falls back to cpu")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument(
        "--max-side", type=int, default=2000, help="longer side of saved images"
    )
    p.add_argument("--no-eval", action="store_true", help="predict and draw only")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA not available, running on CPU")
        args.device = "cpu"
    device = torch.device(args.device)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model, ckpt, params = load_model(args.checkpoint, device)
    s = ckpt["settings"]
    threshold = ckpt["threshold"] if args.threshold is None else args.threshold
    print(f"{ckpt['model']}, {params:,} parameters, t = {threshold}, {device}")

    doc = json.loads(pathlib.Path(args.annotations).read_text())
    anns = {}
    for a in doc["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)
    evaluate = not args.no_eval and all("category_id" in a for a in doc["annotations"])

    predictions, labels, all_probs = [], [], []
    for im in doc["images"]:
        board_anns = anns.get(im["id"], [])
        name = im.get("board") or pathlib.Path(im["file_name"]).stem
        board = load_board(pathlib.Path(args.images) / im["file_name"])
        boxes = [a["bbox"] for a in board_anns]
        crops = (
            np.stack(
                [
                    crop_instance(board, b, s["crop_size"], s["context_pad"])
                    for b in boxes
                ]
            )
            if boxes
            else np.zeros((0, s["crop_size"], s["crop_size"], 3), np.uint8)
        )
        probs = predict(
            model, crops, box_sides(boxes), ckpt["input_size"], device, args.batch_size
        )
        top, conf = probs.argmax(axis=1) + 1, probs.max(axis=1)
        pred = np.where(conf >= threshold, top, 0)
        for a, c, sc in zip(board_anns, pred, conf, strict=True):
            predictions.append(
                {
                    "board": name,
                    "image_id": im["id"],
                    "annotation_id": a.get("id"),
                    "bbox": a["bbox"],
                    "category_id": int(c) or None,
                    "class": ABBREVS[c - 1] if c else None,
                    "score": float(sc),
                }
            )
        all_probs.append(probs)
        if evaluate:
            labels += [a["category_id"] for a in board_anns]
        image = draw_board(board, boxes, [int(c) for c in pred], conf, args.max_side)
        Image.fromarray(image).save(out / f"{name}.png")
        print(f"{name}: {len(boxes)} boxes")

    (out / "predictions.json").write_text(json.dumps(predictions) + "\n")
    if not evaluate:
        print("no category ids (or --no-eval): predictions and images only")
        return
    scores = classification_scores(
        np.asarray(labels),
        np.concatenate(all_probs),
        threshold,
        parse_classes(args.classes),
    )
    scores["trainable_params"] = params
    (out / "metrics.json").write_text(json.dumps(scores, indent=2) + "\n")
    print(
        f"S_cls {scores['score']:.4f}  P {scores['p_macro']:.4f}  R {scores['r_macro']:.4f}"
        f"  F1 {scores['f1_macro']:.4f}  accuracy {scores['accuracy']:.4f}"
        f"  ({scores['n_classes']} classes, {scores['n_boxes']} boxes)"
    )


if __name__ == "__main__":
    sys.exit(main())
