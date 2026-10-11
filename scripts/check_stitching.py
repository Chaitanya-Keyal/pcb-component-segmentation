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

import yaml

from src.common import metrics
from src.common.masks import decode
from src.common.viz import (
    add_legend,
    draw_masks,
    fit_image,
    load_image,
    mask_polygons,
    save_image,
)
from src.segmentation.infer import to_coco
from src.segmentation.stitch import piece, stitch
from src.segmentation.train import IMAGES, INTERIM, board_gt, subset


def tile_pieces(split):
    """{board: [Piece]} from the tile ground truth, every piece with score 1."""
    doc = json.loads((INTERIM / "tiles" / split / "annotations.json").read_text())
    tiles = {im["id"]: im for im in doc["images"]}
    boards = collections.defaultdict(list)
    for a in doc["annotations"]:
        t = tiles[a["image_id"]]
        p = piece(
            decode(a["segmentation"]),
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


def predictions(pieces_by_board, images):
    """The pieces as COCO results, every board in images."""
    return [
        p
        for im in images
        for p in to_coco(pieces_by_board.get(im["board"], []), im["id"], im["height"], im["width"])
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train")
    args = parser.parse_args()
    cfg = yaml.safe_load(pathlib.Path("config.yml").read_text())

    raw = tile_pieces(args.split)
    stitched = {b: stitch(ps, cfg["segmentation"]["train"]["merge_iou"]) for b, ps in raw.items()}
    gt = board_gt(args.split, set(raw))
    print(
        f"{args.split}: {len(gt['images'])} boards, {len(gt['annotations'])} components, "
        f"{sum(map(len, raw.values()))} tile pieces, "
        f"{sum(map(len, stitched.values()))} after stitching"
    )

    for source in ("all", "Graph-W", "Graph-F"):
        sub = gt if source == "all" else subset(gt, [], source)[0]
        if not sub["images"]:
            continue
        images = sub["images"]
        for name, pieces in (("tiles as they are", raw), ("stitched", stitched)):
            s = metrics.segmentation_scores(metrics.coco_eval(sub, predictions(pieces, images)))
            print(
                f"  {source:8s} {name:18s} AP50 {s['ap50']:.4f}  mAP {s['map']:.4f}  "
                f"mask F1 {s['f1_macro']:.4f}  S_seg {s['score']:.4f}"
            )

    board = max(raw, key=lambda b: len(raw[b]) - len(stitched[b]))
    im = next(i for i in gt["images"] if i["board"] == board)
    image, scale = fit_image(load_image(IMAGES / im["file_name"]), 2400)
    shown = stitched[board]
    image = draw_masks(
        image,
        [mask_polygons(p.mask, p.x, p.y) for p in shown],
        [p.label for p in shown],
        cfg["visualization"]["overlay_alpha"],
        scale,
    )
    notes = [f"{board}: {len(raw[board])} tile pieces -> {len(shown)} instances"]
    save_image(INTERIM / "stitch_check.png", add_legend(image, [p.label for p in shown], notes))
    print(f"drew {board} to {INTERIM / 'stitch_check.png'}")


if __name__ == "__main__":
    main()
