"""Carve a validation set out of the official train split.

Boards are grouped by physical board (front and back, or repeat photos of the same
board, go together) so no board is seen in both train and val. Among many random
group assignments near the target fraction, keep the best one by, in order:
  1. no class loses all its training instances to val,
  2. as many classes as possible appear in both train and val,
  3. each class has close to the target fraction of its instances in val.

    python -m scripts.make_val_split
"""

import collections
import json
import pathlib
import random
import re

import yaml

from src.common.taxonomy import ID_TO_ABBREV

SOURCES = {
    "Graph-W": "data/interim/graph_w_train.json",
    "Graph-F": "data/interim/graph_f_train.json",
}
TRIALS = 5000


def physical_board(source, board):
    if source == "Graph-F":
        return re.match(r"pcb_\d+", board).group()  # pcb_8f_cc_3 -> pcb_8
    return re.sub(r"_(Top|Bottom)\d*$", "", board)  # ML450_Top2 -> ML450


def split_source(source, path, fraction, rng):
    coco = json.loads(pathlib.Path(path).read_text())
    board_of = {im["id"]: im["board"] for im in coco["images"]}
    groups = collections.defaultdict(collections.Counter)  # group -> class counts
    members = collections.defaultdict(set)  # group -> boards
    for ann in coco["annotations"]:
        board = board_of[ann["image_id"]]
        g = physical_board(source, board)
        groups[g][ann["category_id"]] += 1
        members[g].add(board)
    all_c = sum(groups.values(), collections.Counter())
    total = sum(all_c.values())

    best = None
    for _ in range(TRIALS):
        order = list(groups)
        rng.shuffle(order)
        val, n = [], 0
        for g in order:
            if n >= fraction * total:
                break
            val.append(g)
            n += sum(groups[g].values())
        val_c = sum((groups[g] for g in val), collections.Counter())
        both = [c for c in all_c if 0 < val_c[c] < all_c[c]]
        train_complete = all(val_c[c] < all_c[c] for c in all_c)
        drift = sum(abs(val_c[c] / all_c[c] - fraction) for c in both) / max(
            len(both), 1
        )
        score = (train_complete, len(both), -drift)
        if best is None or score > best[0]:
            best = (score, sorted(val))

    val = best[1]
    counts = {"train": collections.Counter(), "val": collections.Counter()}
    for g, c in groups.items():
        counts["val" if g in val else "train"].update(c)
    return {
        "val_groups": val,
        "val_boards": sorted(b for g in val for b in members[g]),
        "val_instance_fraction": round(sum(counts["val"].values()) / total, 3),
        "class_counts": {
            ID_TO_ABBREV[c]: [counts["train"][c], counts["val"][c]]
            for c in sorted(set(counts["train"]) | set(counts["val"]))
        },
    }


def main():
    cfg = yaml.safe_load(pathlib.Path("config.yml").read_text())["data"]
    rng = random.Random(cfg["val_seed"])
    out = {
        "note": (
            "Validation boards carved from the official train split, grouped by physical board."
        ),
        "val_fraction": cfg["val_fraction"],
        "seed": cfg["val_seed"],
        "sources": {
            s: split_source(s, p, cfg["val_fraction"], rng) for s, p in SOURCES.items()
        },
    }
    pathlib.Path("data/val_split.json").write_text(json.dumps(out, indent=2))
    for s, r in out["sources"].items():
        print(
            f"{s}: {len(r['val_groups'])} val groups, {len(r['val_boards'])} val boards, "
            f"{r['val_instance_fraction']:.1%} of instances"
        )
        print("  class  train  val")
        for ab, (tr, va) in r["class_counts"].items():
            print(
                f"  {ab:5s} {tr:6d} {va:4d}" + ("   <- not in val" if va == 0 else "")
            )


if __name__ == "__main__":
    main()
