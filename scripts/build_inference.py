"""Put the standalone inference code together from the project's own.

Sec. 7 asks for one independent Python file per task that imports only installed packages. So
that such a file cannot drift from the code that was validated, it is not written by hand: the
functions, classes and constants named in PARTS are copied as they stand in src/, in this
order, after the imports they need. tests/test_standalone.py runs the result beside src/ and
compares what the two predict.
"""

import ast
import pathlib

IMPORTS = """\
import dataclasses

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation, TimmBackboneConfig
"""
PARTS = (  # what prediction needs: the classes, the model, tiling, stitching, the two outputs
    ("src/common/taxonomy.py", ("TAXONOMY", "NUM_CLASSES", "ABBREVS", "NAMES")),
    ("src/instance/model.py", ("MEAN", "config", "load")),
    ("src/data/tiles.py", ("grid_starts", "tile_grid", "cut_tile")),
    ("src/segmentation/stitch.py", ("Piece", "piece", "_window", "shared_iou", "union", "stitch")),
    ("src/common/scoring.py", ("intersection", "mask_iou")),
    ("src/instance/infer.py", ("MIN_SCORE", "MERGE_IOU", "normalize_images", "predict_tiles")),
    ("src/instance/infer.py", ("mask_nms", "predict_board", "rescale")),
    ("src/instance/infer.py", ("ON_BOARD", "near_board", "keep_on_board")),
    ("src/instance/board.py", ("BOARD", "board_region")),
    ("src/semantic/infer.py", ("semantic_map",)),
)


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
    blocks = [IMPORTS.rstrip()]
    for path, names in PARTS:
        blocks.append(f"# From {path}")
        blocks += take(path, names)
    return "\n\n\n".join(blocks) + "\n"
