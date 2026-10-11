"""Ground truth beside a checkpoint's predictions, on validation boards, drawn the same way.

    python -m scripts.compare_seg checkpoints/seg/maskrcnn_v2_s1337/best.pt

For the Graph-W and the Graph-F validation board with the most parts, writes
results/segmentation/compare/<board>.png: ground truth on the left (what a perfect model would
draw; Graph-W's ground truth is only box rectangles, drawn unfilled), predictions at t* on the
right. Test is not read.
"""

import argparse
import pathlib

import numpy as np
import torch
import yaml

from src.common.splits import val_boards
from src.common.viz import (
    add_legend,
    draw_masks,
    fit_image,
    load_image,
    mask_polygons,
    rle_to_polygons,
    save_image,
)
from src.segmentation.infer import predict_board
from src.segmentation.model import build
from src.segmentation.train import IMAGES, board_gt

OUT = pathlib.Path("results/segmentation/compare")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    args = parser.parse_args()
    alpha = yaml.safe_load(pathlib.Path("config.yml").read_text())["visualization"][
        "overlay_alpha"
    ]
    saved = torch.load(args.checkpoint, map_location="cuda", weights_only=False)
    s, t_star = saved["settings"], saved["threshold"]
    model = build(False, s["detections_per_tile"], s["min_score"]).cuda()
    model.load_state_dict(saved["state_dict"])
    gt = board_gt("train", set(val_boards()))
    count = {im["id"]: 0 for im in gt["images"]}
    for a in gt["annotations"]:
        count[a["image_id"]] += 1
    OUT.mkdir(parents=True, exist_ok=True)
    for source in ("Graph-W", "Graph-F"):
        im = max(
            (im for im in gt["images"] if im["source"] == source),
            key=lambda im: count[im["id"]],
        )
        anns = [a for a in gt["annotations"] if a["image_id"] == im["id"]]
        board = load_image(IMAGES / im["file_name"])
        pieces = [
            p
            for p in predict_board(
                model, board, s["tile"], s["overlap"], s["merge_iou"]
            )
            if p.score >= t_star
        ]
        image, scale = fit_image(board, 2400)
        truth = draw_masks(
            image,
            [
                a["segmentation"]
                if isinstance(a["segmentation"], list)
                else rle_to_polygons(a["segmentation"])
                for a in anns
            ],
            [a["category_id"] for a in anns],
            alpha,
            scale,
            [not a["has_true_mask"] for a in anns],
        )
        predicted = draw_masks(
            image,
            [mask_polygons(p.mask, p.x, p.y) for p in pieces],
            [p.label for p in pieces],
            alpha,
            scale,
        )
        gap = np.full((image.shape[0], 20, 3), 255, dtype=np.uint8)
        notes = [
            f"{im['board']} ({source}, validation)",
            f"left: ground truth, {len(anns)} parts",
            f"right: predicted at t* = {t_star:.2f}, {len(pieces)} parts",
        ]
        ids = [a["category_id"] for a in anns] + [p.label for p in pieces]
        save_image(
            OUT / f"{im['board']}.png",
            add_legend(np.concatenate([truth, gap, predicted], 1), ids, notes),
        )
        print(f"{im['board']}: {len(anns)} true parts, {len(pieces)} predicted")


if __name__ == "__main__":
    main()
