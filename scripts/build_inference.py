"""Put the standalone inference scripts together from the project's own code.

    python -m scripts.build_inference     # writes inference_semantic.py, inference_instance.py

Sec. 7 asks for one independent Python file per task that imports only installed packages. So
that such a file cannot drift from the code that was validated, it is not written by hand: the
functions, classes and constants named in PARTS are copied as they stand in src/, in this
order, after the imports they need, with the task's entry point at the end.
tests/test_standalone.py runs the result beside src/, compares what the two predict, and checks
that the two files in the repository are what this script writes.
"""

import ast
import pathlib

IMPORTS = """\
import argparse
import dataclasses
import datetime
import hashlib
import importlib.metadata
import json
import pathlib
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools import mask as mask_utils
from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation, TimmBackboneConfig
"""
PARTS = (  # the classes, the model, tiling, stitching, the board, the two answers, the outputs
    ("src/common/taxonomy.py", ("TAXONOMY", "NUM_CLASSES", "ABBREVS", "NAMES")),
    ("src/common/taxonomy.py", ("ID_TO_ABBREV", "ID_TO_HEX", "hex_to_rgb")),
    ("src/instance/model.py", ("MEAN", "config", "load")),
    ("src/data/tiles.py", ("grid_starts", "tile_grid", "cut_tile")),
    ("src/segmentation/stitch.py", ("Piece", "piece", "_window", "shared_iou", "union", "stitch")),
    ("src/common/scoring.py", ("intersection", "mask_iou", "paint")),
    ("src/instance/infer.py", ("MIN_SCORE", "MERGE_IOU", "normalize_images", "predict_tiles")),
    ("src/instance/infer.py", ("mask_nms", "predict_board", "rescale")),
    ("src/instance/infer.py", ("ON_BOARD", "near_board", "keep_on_board")),
    ("src/instance/board.py", ("BOARD", "board_region")),
    ("src/semantic/infer.py", ("semantic_map",)),
    ("src/common/render.py", ("FONT", "PALETTE_RGB", "semantic_canvas", "instance_canvas")),
    ("src/common/render.py", ("overlay", "add_legend", "_crop_to_rle", "instances_json")),
    ("src/common/render.py", ("_shrink", "save_board", "run_manifest")),
    ("src/common/gradcam.py", ("_submodule", "grad_cam", "normalize", "_as_region")),
    ("src/common/gradcam.py", ("semantic_score", "instance_score", "heatmap_overlay")),
    ("src/common/inference.py", ("PHOTOS", "LAYER", "INSTANCES", "find_photos", "board_ids")),
    ("src/common/inference.py", ("instances_of", "semantic_of", "classes_of", "legend")),
    ("src/common/inference.py", ("gradcam_record", "class_mean", "explain", "explained")),
    ("src/common/inference.py", ("run", "main")),
)
HEADER = '''#!/usr/bin/env python3
"""Question {number}: {what} of PCB photos with the frozen model.

Written by scripts/build_inference.py from the project's own code (src/); do not edit it by hand.
It imports only installed packages: the model, tiling, stitching, the board step, rendering and
Grad-CAM are all defined below.

    python inference_{task}.py --input <photos or folders> \\
        --checkpoint checkpoints/best_{task}.ckpt --out results/{task} \\
        [--gradcam] [--layer <module name>] [--device cpu]

run_{task}.sh runs it on the sample photos with no arguments. Every setting comes from the
checkpoint: the enlargement, tiling, stitching, board step and threshold it was frozen with.
Per photo it writes <board_id>_rgb.png, _overlay.png (with a legend),
_black_masks.png{extra} and, with --gradcam, _gradcam.png; per run summary.json and
run_manifest.json.
"""
'''
TASKS = {
    "semantic": (1, "semantic segmentation", ""),
    "instance": (2, "instance segmentation", ", _instances.json"),
}


def take(path, names):
    """The named top-level definitions of a module as source text, in the module's order, each
    with the comment lines right above it."""
    text = pathlib.Path(path).read_text()
    lines, found, out = text.splitlines(), set(), []
    for node in ast.parse(text).body:
        if isinstance(node, ast.Assign):
            target = node.targets[0]
            targets = target.elts if isinstance(target, ast.Tuple) else [target]
            # an assignment to an attribute or an item (a library setting) names nothing
            mine = {t.id for t in targets if isinstance(t, ast.Name)}
        else:
            mine = {getattr(node, "name", None)}
        if not mine & set(names):
            continue
        found |= mine & set(names)
        start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])]) - 1
        while start and lines[start - 1].startswith("#"):
            start -= 1
        end = node.end_lineno
        if lines[end : end + 1] == ["# fmt: on"]:
            end += 1
        out.append("\n".join(lines[start:end]))
    if found != set(names):
        raise SystemExit(f"{path} has no {sorted(set(names) - found)}")
    return out


def core():
    """The imports and every part, as one module's text."""
    blocks = []
    for path, names in PARTS:
        blocks.append(f"# From {path}")
        blocks += take(path, names)
    return IMPORTS + "\n" + "\n\n\n".join(blocks) + "\n"


def standalone(task):
    """The text of inference_<task>.py."""
    number, what, extra = TASKS[task]
    head = HEADER.format(number=number, what=what, task=task, extra=extra)
    return head + "\n" + core() + f'\n\nif __name__ == "__main__":\n    main("{task}")\n'


def main():
    for task in TASKS:
        pathlib.Path(f"inference_{task}.py").write_text(standalone(task))
        print(f"inference_{task}.py")


if __name__ == "__main__":
    main()
