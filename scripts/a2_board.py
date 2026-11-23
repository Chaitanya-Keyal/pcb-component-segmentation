"""Evidence for keeping the answer on the board (src/instance/board.py; the rules are in
docs/notes/assignment2.md, "Keeping the answer on the board").

    python -m scripts.a2_board source     # every source photo: no annotated instance falls off

source: over every source board (training, validation and test), sharp and lowres, the board
region found in the photo, and every annotated instance with less than half of its mask in it.
A photo where the step fails open is left as it is, so nothing of it can be lost. Written to
results/plots/board/source.json.
"""

import argparse
import collections
import json
import pathlib

from src.common.viz import load_image
from src.data.tiles import rasterise
from src.instance.board import board_region
from src.instance.train import IMAGES, lowres, reference_file
from src.segmentation.stitch import Piece

OUT = pathlib.Path("results/plots/board")
LOWRES = 3


def boards(split):
    """(board name, RGB image, reference instances, 1) for each board of a split, one at a time:
    the images of all of them do not fit in memory together."""
    doc = json.loads(reference_file(split).read_text())
    anns = collections.defaultdict(list)
    for a in doc["annotations"]:
        anns[a["image_id"]].append(a)
    for im in sorted(doc["images"], key=lambda im: im["board"]):
        if not (IMAGES / im["file_name"]).exists():
            continue
        refs = []
        for a in anns[im["id"]]:
            m = rasterise(a)
            refs.append(Piece(m.x, m.y, m.mask, a["category_id"], 1.0, None))
        yield im["board"], load_image(IMAGES / im["file_name"]), refs, 1


def on_board(p, region):
    """The share of a piece's mask inside the region."""
    h, w = p.mask.shape
    return float(region[p.y : p.y + h, p.x : p.x + w][p.mask].mean())


def source():
    record = {"lost_below": 0.5, "rows": {}, "lost": []}
    for split in ("train", "test"):
        for board in boards(split):
            for condition, (name, image, refs, _) in (
                ("sharp", board),
                ("lowres", lowres([board], LOWRES)[0]),
            ):
                row = record["rows"].setdefault(
                    f"{split} {condition}",
                    {"photos": 0, "fail_open": 0, "instances": 0, "filtered_photos": 0, "lost": 0},
                )
                row["photos"] += 1
                row["instances"] += len(refs)
                region = board_region(image)
                if region is None:
                    row["fail_open"] += 1
                    continue
                row["filtered_photos"] += 1
                for p in refs:
                    share = on_board(p, region)
                    if share < record["lost_below"]:
                        row["lost"] += 1
                        record["lost"].append([split, condition, name, p.label, round(share, 3)])
                print(f"{split} {condition} {name}: region {region.mean():.0%}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "source.json").write_text(json.dumps(record, indent=1) + "\n")
    for key, row in record["rows"].items():
        print(key, row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["source"])
    args = parser.parse_args()
    {"source": source}[args.what]()
