"""Cut every board into overlapping tiles with per-tile instance masks.

    python -m scripts.build_tiles

Reads the board-level COCO files and writes, per official split, tile images and
one COCO file with RLE masks at tile resolution to data/interim/tiles/<split>.
Settings come from segmentation.tiling in config.yml. Boards whose image is not
on disk are skipped, since only part of Graph-F exists off the cluster.
"""

import collections
import json
import pathlib
import random

import cv2
import numpy as np
import yaml

from src.common.viz import draw_masks, rle_to_polygons, save_image
from src.data.tiles import board_boxes, cut_tile, rasterise, tile_annotations, tile_grid

INTERIM = pathlib.Path("data/interim")
IMAGES = pathlib.Path("data/raw/graphpcb/GraphPCB")
OUT = INTERIM / "tiles"


def load_boards(split):
    """(categories, [(image entry, annotations)]) over both sources of a split."""
    boards = []
    for source in ("graph_w", "graph_f"):
        doc = json.loads((INTERIM / f"{source}_{split}.json").read_text())
        anns = collections.defaultdict(list)
        for a in doc["annotations"]:
            anns[a["image_id"]].append(a)
        boards += [
            (im, anns[im["id"]])
            for im in sorted(doc["images"], key=lambda im: im["board"])
        ]
    return doc["categories"], boards


def preview(doc, alpha):
    """The busiest tile with its masks drawn on, for eyeballing."""
    busiest = collections.Counter(
        a["image_id"] for a in doc["annotations"]
    ).most_common(1)[0][0]
    entry = doc["images"][busiest - 1]
    anns = [a for a in doc["annotations"] if a["image_id"] == busiest]
    image = cv2.cvtColor(
        cv2.imread(str(OUT / "train" / entry["file_name"])), cv2.COLOR_BGR2RGB
    )
    return draw_masks(
        image,
        [rle_to_polygons(a["segmentation"]) for a in anns],
        [a["category_id"] for a in anns],
        alpha,
        outline_only=[not a["has_true_mask"] for a in anns],
    )


def main():
    cfg = yaml.safe_load(pathlib.Path("config.yml").read_text())
    t = cfg["segmentation"]["tiling"]
    tile, overlap, min_area = t["tile"], t["overlap"], t["min_instance_area_px"]
    rng = random.Random(cfg["project"]["seed"])
    buffer = np.zeros((tile, tile), dtype=np.uint8, order="F")

    for split in ("train", "test"):
        categories, boards = load_boards(split)
        (OUT / split / "images").mkdir(parents=True, exist_ok=True)
        doc = {"categories": categories, "images": [], "annotations": []}
        stats = collections.Counter()

        for board, anns in boards:
            path = IMAGES / board["file_name"]
            if not path.exists():
                stats["skipped boards"] += 1
                continue
            image = cv2.imread(str(path))
            width, height = board["width"], board["height"]
            masks = [rasterise(a, width, height) for a in anns]
            boxes = board_boxes(masks)

            for x0, y0 in tile_grid(width, height, tile, overlap):
                tile_anns = list(
                    tile_annotations(masks, boxes, x0, y0, tile, min_area, buffer)
                )
                # Test keeps every tile, since inference has to cover whole boards.
                if (
                    not tile_anns
                    and split == "train"
                    and rng.random() < t["drop_empty_tile_prob"]
                ):
                    stats["empty dropped"] += 1
                    continue
                name = f"{board['board']}__x{x0}_y{y0}.jpg"
                cv2.imwrite(
                    str(OUT / split / "images" / name),
                    cut_tile(image, x0, y0, tile),
                    [cv2.IMWRITE_JPEG_QUALITY, 95],
                )
                entry = {
                    "id": len(doc["images"]) + 1,
                    "file_name": f"images/{name}",
                    "width": tile,
                    "height": tile,
                    "source": board["source"],
                    "board": board["board"],
                    "x0": x0,
                    "y0": y0,
                    "board_width": width,
                    "board_height": height,
                }
                doc["images"].append(entry)
                for a in tile_anns:
                    a.update(id=len(doc["annotations"]) + 1, image_id=entry["id"])
                    doc["annotations"].append(a)

        (OUT / split / "annotations.json").write_text(json.dumps(doc))
        n_tiles, n_anns = len(doc["images"]), len(doc["annotations"])
        print(f"{split}: {n_tiles} tiles, {n_anns} instances, {dict(stats)}")
        if split == "train":
            save_image(
                OUT / "preview.png", preview(doc, cfg["visualization"]["overlay_alpha"])
            )


if __name__ == "__main__":
    main()
