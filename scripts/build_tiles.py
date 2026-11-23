"""Cut every board into overlapping tiles with per-tile instance masks.

    python -m scripts.build_tiles
    python -m scripts.build_tiles --sam   # Assignment II: the same training tiles, with
                                          # SAM's masks (after scripts/sam_masks.py)

Reads the board-level COCO files and writes, per official split, tile images and
one COCO file with RLE masks at tile resolution to data/interim/tiles/<split>.
Settings come from segmentation.tiling in config.yml. Boards whose image is not
on disk are skipped, since only part of Graph-F exists off the cluster.
"""

import argparse
import collections
import json
import pathlib
import random

import cv2
import numpy as np
import yaml

from src.common.viz import draw_masks, load_image, rle_to_polygons, save_image
from src.data.tiles import board_boxes, cut_tile, rasterise, tile_annotations, tile_grid

INTERIM = pathlib.Path("data/interim")
IMAGES = pathlib.Path("data/raw/graphpcb/GraphPCB")
OUT = INTERIM / "tiles"


def load_boards(split):
    """(categories, [(image entry, annotations)]) over both sources of a split."""
    boards, categories = [], None
    for source in ("graph_w", "graph_f"):
        doc = json.loads((INTERIM / f"{source}_{split}.json").read_text())
        categories = categories or doc["categories"]
        anns = collections.defaultdict(list)
        for a in doc["annotations"]:
            anns[a["image_id"]].append(a)
        boards += [(im, anns[im["id"]]) for im in sorted(doc["images"], key=lambda im: im["board"])]
    return categories, boards


def preview(doc, alpha):
    """The busiest tile with its masks drawn on, for eyeballing."""
    busiest = collections.Counter(a["image_id"] for a in doc["annotations"]).most_common(1)[0][0]
    entry = doc["images"][busiest - 1]
    anns = [a for a in doc["annotations"] if a["image_id"] == busiest]
    image = load_image(OUT / "train" / entry["file_name"])
    return draw_masks(
        image,
        [rle_to_polygons(a["segmentation"]) for a in anns],
        [a["category_id"] for a in anns],
        alpha,
        outline_only=[not a["has_true_mask"] for a in anns],
    )


def mask_tiles(name, tile, min_area, buffer):
    """train/annotations_<name>.json: the tiles of train/annotations.json, each with its
    instances cut from data/interim/combined_train_<name>.json. Reusing the tile list keeps the
    set of tiles identical (cutting again would redraw which empty tiles are dropped)."""
    doc = json.loads((OUT / "train" / "annotations.json").read_text())
    boards = json.loads((INTERIM / f"combined_train_{name}.json").read_text())
    anns = collections.defaultdict(list)
    for a in boards["annotations"]:
        anns[a["image_id"]].append(a)
    by_name = {im["board"]: im for im in boards["images"]}
    tiles = collections.defaultdict(list)
    for t in doc["images"]:
        tiles[t["board"]].append(t)
    out = {"categories": doc["categories"], "images": doc["images"], "annotations": []}
    for board, board_tiles in tiles.items():
        masks = [rasterise(a) for a in anns[by_name[board]["id"]]]
        boxes = board_boxes(masks)
        for t in board_tiles:
            for a in tile_annotations(masks, boxes, t["x0"], t["y0"], tile, min_area, buffer):
                a.update(id=len(out["annotations"]) + 1, image_id=t["id"])
                out["annotations"].append(a)
    (OUT / "train" / f"annotations_{name}.json").write_text(json.dumps(out))
    print(f"train: {len(out['images'])} tiles, {len(out['annotations'])} instances ({name} masks)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sam", action="store_true", help="only write train/annotations_sam.json")
    parser.add_argument("--masks", help="only write train/annotations_<this>.json: samall, teacher")
    args = parser.parse_args()
    cfg = yaml.safe_load(pathlib.Path("config.yml").read_text())
    t = cfg["segmentation"]["tiling"]
    tile, overlap, min_area = t["tile"], t["overlap"], t["min_instance_area_px"]
    rng = random.Random(cfg["project"]["seed"])
    buffer = np.zeros((tile, tile), dtype=np.uint8, order="F")
    if args.sam or args.masks:
        mask_tiles(args.masks or "sam", tile, min_area, buffer)
        return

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
            masks = [rasterise(a) for a in anns]
            boxes = board_boxes(masks)

            for x0, y0 in tile_grid(width, height, tile, overlap):
                tile_anns = list(tile_annotations(masks, boxes, x0, y0, tile, min_area, buffer))
                # Test keeps every tile, since inference has to cover whole boards.
                if not tile_anns and split == "train" and rng.random() < t["drop_empty_tile_prob"]:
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
            save_image(OUT / "preview.png", preview(doc, cfg["visualization"]["overlay_alpha"]))


if __name__ == "__main__":
    main()
