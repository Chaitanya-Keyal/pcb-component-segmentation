"""Build the Exercise 1 crop dataset from the COCO annotations.

    python -m scripts.build_crops

Writes crops_<split>_<size>_pad<percent>.npz for every size in classification.crop.sizes
and the context_pad in config.yml, plus preview_grid.png, to data/interim/crops.
--sizes and --context-pad build other variants, e.g. --sizes 128 --context-pad 0.5. Every
row keeps its board and source, so the loader can split by board. Boards whose
image is not on disk are skipped, since only part of Graph-F exists off the cluster.
"""

import argparse
import collections
import json
import pathlib

import numpy as np
import yaml

from src.data.crops import (
    crop_instance,
    crop_path,
    load_board,
    preview_grid,
    save_crops,
)

INTERIM = pathlib.Path("data/interim")
IMAGES = pathlib.Path("data/raw/graphpcb/GraphPCB")
OUT = INTERIM / "crops"


def build_split(split, size, pad):
    rows = collections.defaultdict(list)
    skipped = 0
    for source in ("graph_w", "graph_f"):
        doc = json.loads((INTERIM / f"{source}_{split}.json").read_text())
        anns = collections.defaultdict(list)
        for a in doc["annotations"]:
            anns[a["image_id"]].append(a)
        for im in doc["images"]:
            path = IMAGES / im["file_name"]
            if not path.exists():
                skipped += 1
                continue
            board = load_board(
                path
            )  # decode once per board; Graph-F PNGs take seconds each
            for a in anns[im["id"]]:
                rows["images"].append(crop_instance(board, a["bbox"], size, pad))
                rows["labels"].append(a["category_id"])
                rows["ann_id"].append(a["id"])
                rows["board"].append(im["board"])
                rows["source"].append(im["source"])
                rows["bbox"].append(a["bbox"])
    arrays = {k: np.asarray(v) for k, v in rows.items()}
    arrays["bbox"] = arrays["bbox"].astype(np.float32)
    return arrays, skipped


def main():
    crop = yaml.safe_load(pathlib.Path("config.yml").read_text())["classification"][
        "crop"
    ]
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=crop["sizes"])
    parser.add_argument("--context-pad", type=float, default=crop["context_pad"])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for size in args.sizes:
        for split in ("train", "test"):
            arrays, skipped = build_split(split, size, args.context_pad)
            save_crops(crop_path(OUT, split, size, args.context_pad), arrays)
            counts = collections.Counter(arrays["labels"].tolist())
            print(
                f"{split} {size}px: {len(arrays['labels'])} crops, {skipped} boards skipped"
            )
            print(f"  per class {dict(sorted(counts.items()))}")
            if split == "train" and size == args.sizes[0]:
                preview_grid(arrays["images"], arrays["labels"]).save(
                    OUT / "preview_grid.png"
                )


if __name__ == "__main__":
    main()
