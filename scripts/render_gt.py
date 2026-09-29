"""Render ground-truth overlays to check the labels by eye.

    python -m scripts.render_gt [board ...]

Writes <board>_boxes.png (Exercise 1 style) and <board>_masks.png (Exercise 2
style) to data/interim/gt_preview. Graph-W masks are only box rectangles, so
they are drawn as outlines without fill.
"""

import collections
import json
import pathlib
import sys

import yaml

from src.common.viz import (
    add_legend,
    draw_boxes,
    draw_masks,
    fit_image,
    load_image,
    rle_to_polygons,
    save_image,
)

INTERIM = pathlib.Path("data/interim")
IMAGES = pathlib.Path("data/raw/graphpcb/GraphPCB")
OUT = INTERIM / "gt_preview"
# Two small Graph-W boards, plus four Graph-F boards that together hold all 25 classes.
DEFAULT = [
    "ACM-109_Top",
    "ArduinoMega_Top",
    "pcb_4f_cc_2",
    "pcb_8f_cc_2",
    "pcb_7f_cc_2",
    "pcb_1f_cc_2",
]


def load_boards():
    boards = {}
    for path in sorted(INTERIM.glob("graph_[wf]_*.json")):
        doc = json.loads(path.read_text())
        anns = collections.defaultdict(list)
        for a in doc["annotations"]:
            anns[a["image_id"]].append(a)
        boards.update({im["board"]: (im, anns[im["id"]]) for im in doc["images"]})
    return boards


def main():
    vis = yaml.safe_load(pathlib.Path("config.yml").read_text())["visualization"]
    boards = load_boards()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or DEFAULT:
        im, anns = boards[name]
        image, scale = fit_image(load_image(IMAGES / im["file_name"]), 2400)
        ids = [a["category_id"] for a in anns]
        outline_only = [not a["has_true_mask"] for a in anns]
        notes = [f"{name} {im['width']}x{im['height']}, shown at {scale:.2f}x"]
        if any(outline_only):
            notes.append("Unfilled = box only, no true mask")

        boxes = draw_boxes(
            image,
            [a["bbox"] for a in anns],
            ids,
            scale=scale,
            thickness=vis["box_thickness"],
        )
        masks = draw_masks(
            image,
            [
                a["segmentation"]
                if isinstance(a["segmentation"], list)
                else rle_to_polygons(a["segmentation"])
                for a in anns
            ],
            ids,
            vis["overlay_alpha"],
            scale,
            outline_only,
        )
        save_image(OUT / f"{name}_boxes.png", add_legend(boxes, ids, notes))
        save_image(OUT / f"{name}_masks.png", add_legend(masks, ids, notes))
        print(f"{name}: {len(anns)} instances")


if __name__ == "__main__":
    main()
