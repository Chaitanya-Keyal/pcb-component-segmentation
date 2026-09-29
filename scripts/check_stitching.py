"""Check the stitcher by feeding it the ground-truth tiles as if they were predictions.

    python -m scripts.check_stitching [--split train]

The tile cuts are exactly where a model's predictions would be cut, so the rebuilt
boards should score close to 1.0 against the board-level ground truth. The tiles are
also scored without merging, to show what stitching fixes. Draws the board with the
most merges to data/interim/stitch_check.png.
"""

import argparse
import collections
import json
import pathlib

import cv2
import numpy as np
import yaml
from pycocotools import mask as mask_utils

from src.common import metrics
from src.common.viz import add_legend, draw_masks, fit_image, load_image, save_image
from src.segmentation.stitch import piece, stitch, to_rle

INTERIM = pathlib.Path("data/interim")
IMAGES = pathlib.Path("data/raw/graphpcb/GraphPCB")


def tile_pieces(split):
    """{board: [Piece]} from the tile ground truth, every piece with score 1."""
    doc = json.loads((INTERIM / "tiles" / split / "annotations.json").read_text())
    tiles = {im["id"]: im for im in doc["images"]}
    boards = collections.defaultdict(list)
    for a in doc["annotations"]:
        t = tiles[a["image_id"]]
        rle = dict(a["segmentation"], counts=a["segmentation"]["counts"].encode())
        p = piece(
            mask_utils.decode(rle),
            a["category_id"],
            1.0,
            t["x0"],
            t["y0"],
            t["width"],
            t["board_width"],
            t["board_height"],
        )
        boards[t["board"]].append(p)
    return boards


def board_gt(split, boards):
    """Board-level COCO ground truth restricted to the given boards."""
    doc = json.loads((INTERIM / f"combined_{split}.json").read_text())
    images = [im for im in doc["images"] if im["board"] in boards]
    ids = {im["id"] for im in images}
    anns = [a for a in doc["annotations"] if a["image_id"] in ids]
    return dict(doc, images=images, annotations=anns)


def predictions(pieces_by_board, images):
    out = []
    for im in images:
        for p in pieces_by_board.get(im["board"], []):
            out.append(
                {
                    "image_id": im["id"],
                    "category_id": p.label,
                    "segmentation": to_rle(p, im["height"], im["width"]),
                    "score": p.score,
                }
            )
    return out


def polygons(p):
    contours, _ = cv2.findContours(
        p.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return [(c.reshape(-1, 2) + (p.x, p.y)).reshape(-1).tolist() for c in contours]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train")
    parser.add_argument("--merge-iou", type=float, default=0.5)
    args = parser.parse_args()

    raw = tile_pieces(args.split)
    stitched = {b: stitch(ps, args.merge_iou) for b, ps in raw.items()}
    gt = board_gt(args.split, raw)
    print(
        f"{args.split}: {len(gt['images'])} boards, {len(gt['annotations'])} components, "
        f"{sum(map(len, raw.values()))} tile pieces, "
        f"{sum(map(len, stitched.values()))} after stitching"
    )

    for source in ("all", "Graph-W", "Graph-F"):
        images = [im for im in gt["images"] if source in ("all", im["source"])]
        if not images:
            continue
        ids = {im["id"] for im in images}
        sub = dict(
            gt,
            images=images,
            annotations=[a for a in gt["annotations"] if a["image_id"] in ids],
        )
        for name, pieces in (("tiles as they are", raw), ("stitched", stitched)):
            s = metrics.segmentation_scores(
                metrics.coco_eval(sub, predictions(pieces, images))
            )
            print(
                f"  {source:8s} {name:18s} AP50 {s['ap50']:.4f}  mAP {s['map']:.4f}  "
                f"mask F1 {s['f1_macro_present']:.4f}  S_seg {s['score']:.4f}"
            )

    board = max(raw, key=lambda b: len(raw[b]) - len(stitched[b]))
    im = next(i for i in gt["images"] if i["board"] == board)
    vis = yaml.safe_load(pathlib.Path("config.yml").read_text())["visualization"]
    image, scale = fit_image(load_image(IMAGES / im["file_name"]), 2400)
    shown = stitched[board]
    image = draw_masks(
        image,
        [polygons(p) for p in shown],
        [p.label for p in shown],
        vis["overlay_alpha"],
        scale,
    )
    notes = [f"{board}: {len(raw[board])} tile pieces -> {len(shown)} instances"]
    save_image(
        INTERIM / "stitch_check.png", add_legend(image, [p.label for p in shown], notes)
    )
    print(f"drew {board} to {INTERIM / 'stitch_check.png'}")


if __name__ == "__main__":
    main()
