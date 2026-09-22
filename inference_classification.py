#!/usr/bin/env python3
"""Standalone inference + evaluation for Exercise 1 (PCB component classification).

CS F425 Deep Learning - Project Assignment I | Group 04 (CSF425_2026_04)

STANDALONE BY REQUIREMENT: this file imports only external packages. Every
project-specific piece - taxonomy, palette, model construction, pre/post-processing,
metrics and visualization - is defined inline below and is intentionally duplicated
from src/ rather than imported from it, so that the file runs from a clean checkout
with nothing but the checkpoint beside it.

Usage
-----
    python inference_classification.py \
        --checkpoint checkpoints/best_classification.ckpt \
        --images     <dir of test board images> \
        --annotations <COCO-style json with component boxes for those boards> \
        --out        results/classification \
        [--threshold 0.5] [--device cuda] [--no-eval]

Outputs
-------
    <out>/<board>_pred.png     board with each component box colored by predicted class
    <out>/predictions.json     per-instance {board, box, pred_class_id, score}
    <out>/metrics.json         macro P/R/F1 + per-class values (skipped with --no-eval)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

# ---------------------------------------------------------------------------
# Canonical 25-class taxonomy and palette (assignment Sec. 3). Duplicated here on
# purpose: this file must not import from src/.
# ---------------------------------------------------------------------------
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
NUM_CLASSES = len(TAXONOMY)
ID_TO_ABBREV = {cid: ab for cid, ab, _, _ in TAXONOMY}
ID_TO_HEX = {cid: hx for cid, _, _, hx in TAXONOMY}


def hex_to_rgb(h: str):
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


# ---------------------------------------------------------------------------
# TODO(exercise-1): inline the chosen classifier definition + preprocessing here,
# load the state dict from --checkpoint, run it over the annotated boxes, draw the
# colored-box overlay, and emit predictions.json / metrics.json.
# Filled in once the architecture is frozen; see src/classification/ for the
# training-side implementation that this file mirrors.
# ---------------------------------------------------------------------------


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default="checkpoints/best_classification.ckpt")
    p.add_argument("--images", required=True, help="directory of test board images")
    p.add_argument("--annotations", required=True, help="component boxes for those boards")
    p.add_argument("--out", default="results/classification")
    p.add_argument("--threshold", type=float, default=None,
                   help="confidence t*; default reads the frozen value from the checkpoint")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--no-eval", action="store_true", help="predict + visualize only, skip metrics")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    pathlib.Path(args.out).mkdir(parents=True, exist_ok=True)
    print(json.dumps(vars(args), indent=2))
    raise SystemExit(
        "inference_classification.py: model definition not yet frozen.\n"
        "This placeholder keeps the mandatory filename and CLI stable; it is filled "
        "in once Exercise 1's architecture is selected."
    )


if __name__ == "__main__":
    sys.exit(main())
