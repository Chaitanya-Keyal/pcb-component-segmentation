"""Check the prepared data before anything trains on it.

    python -m scripts.check_data

Every check is an assert, so a broken invariant stops the run with a message.
Needs the full dataset, so run it on the cluster.
"""

import collections
import json
import pathlib

from pycocotools import mask as mask_utils

from scripts.make_val_split import physical_board
from src.data.crops import load_crops

INTERIM = pathlib.Path("data/interim")
# Validated against GraphPCB's published counts, see docs/DATA_AUDIT.md.
EXPECTED = {
    ("graph_w", "train"): 4974,
    ("graph_w", "test"): 2006,
    ("graph_f", "train"): 22647,
    ("graph_f", "test"): 3818,
}


def check_counts():
    anns = {}
    for (source, split), n in EXPECTED.items():
        doc = json.loads((INTERIM / f"{source}_{split}.json").read_text())
        assert len(doc["annotations"]) == n, (
            f"{source} {split}: {len(doc['annotations'])} != {n}"
        )
        board = {im["id"]: im["board"] for im in doc["images"]}
        anns[split] = anns.get(split, {}) | {
            a["id"]: (a["category_id"], board[a["image_id"]])
            for a in doc["annotations"]
        }
    print(
        f"ok  annotation counts match the validated totals ({sum(EXPECTED.values())})"
    )
    return anns


def check_splits():
    official = json.loads(pathlib.Path("data/official_splits.json").read_text())[
        "splits"
    ]
    val = json.loads(pathlib.Path("data/val_split.json").read_text())["sources"]
    for source, key in (("Graph-W", "Graph-W"), ("Graph-F", "Graph-F")):
        # Graph-F boards are split into connected-component images, e.g. pcb_8f_cc_3.
        name = (
            (lambda g: g["board"])
            if source == "Graph-W"
            else (lambda g: f"{g['board']}_cc_{g['cc']}")
        )
        train = {name(g) for g in official[key]["train"]["graphs"]}
        test = {name(g) for g in official[key]["test"]["graphs"]}
        val_boards = set(val[source]["val_boards"])
        assert not train & test, f"{source}: images in both train and test"
        assert val_boards <= train, (
            f"{source}: val boards outside the official train split"
        )
        fit = {physical_board(source, b) for b in train - val_boards}
        held = {physical_board(source, b) for b in val_boards}
        assert not fit & held, (
            f"{source}: a physical board is in both train and val: {fit & held}"
        )
    print(
        "ok  train/test share no image; val is inside train and shares no physical board with it"
    )


def check_crops(anns):
    for path in sorted((INTERIM / "crops").glob("crops_*.npz")):
        split = path.stem.split("_")[1]
        c = load_crops(path)
        assert len(c["labels"]) == len(anns[split]), (
            f"{path.name}: {len(c['labels'])} crops for {len(anns[split])} annotations"
        )
        for ann_id, label, board in zip(
            c["ann_id"], c["labels"], c["board"], strict=True
        ):
            assert anns[split][ann_id] == (label, board), (
                f"crop {ann_id} does not match its annotation"
            )
        flat = c["images"].reshape(len(c["images"]), -1).std(axis=1)
        assert (flat > 0).all(), f"{path.name}: {(flat == 0).sum()} blank crops"
    print("ok  one crop per annotation, labels and boards match, no blank crops")


def check_tiles(anns):
    for split in ("train", "test"):
        doc = json.loads((INTERIM / "tiles" / split / "annotations.json").read_text())
        images = {im["id"]: im for im in doc["images"]}
        for im in doc["images"]:
            assert (INTERIM / "tiles" / split / im["file_name"]).exists(), (
                f"missing {im['file_name']}"
            )
        seen = collections.defaultdict(float)
        for a in doc["annotations"]:
            m = mask_utils.decode(
                dict(a["segmentation"], counts=a["segmentation"]["counts"].encode())
            )
            size = images[a["image_id"]]["width"]
            assert m.shape == (size, size) and m.sum() == a["area"] > 0, (
                f"tile annotation {a['id']} mask is off"
            )
            assert anns[split][a["source_ann_id"]][0] == a["category_id"], (
                f"tile annotation {a['id']} changed class"
            )
            seen[a["source_ann_id"]] += a["visible_fraction"]
        lost = set(anns[split]) - set(seen)
        assert not lost, f"{split}: {len(lost)} components appear in no tile"
        partial = sum(v < 0.99 for v in seen.values())
        assert not partial, (
            f"{split}: {partial} components are only partly covered by tiles"
        )
        print(
            f"ok  {split} tiles: {len(doc['images'])} images on disk, every mask valid, "
            f"all {len(seen)} components fully covered"
        )


def main():
    anns = check_counts()
    check_splits()
    check_crops(anns)
    check_tiles(anns)
    print("all checks passed")


if __name__ == "__main__":
    main()
