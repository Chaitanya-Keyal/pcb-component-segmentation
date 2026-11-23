"""The frozen model and the Assignment I baseline on a fixed sample of the PCB DSLR photos.

    python -m scripts.a2_dslr [--boards 12]
    python -m scripts.a2_dslr --board-from <run>   # the board step's folders, by filtering
    python -m scripts.a2_dslr --link <folder>      # the sample as links, for the launchers

The sample is fixed by rule, before any prediction exists: the dataset's boards (its pcb<N>
folders) in a seeded random order, and of each its first photo (the lowest rec number). The
first --boards of them are predicted, so a larger sample later only adds to this one. A
photo's id is <board folder>_<photo>, e.g. pcb69_rec1.

Each photo is predicted exactly as checkpoints/best_instance.ckpt says (enlarged, tiled,
stitched: src/instance/infer.py), and by the baseline at the same enlargement. Nothing is
scored, and of the dataset only the photos are read. data/interim/dslr/<run>/<photo id>.npz
keeps every candidate instance (class, score, box, mask, and the tile and query it came from,
which Grad-CAM needs) and the semantic pair; done.json lists the photos with their sizes and
the seconds they took, once all are there.

These files stay unopened until no run can be added any more (the last final model is frozen):
a look at them before that could steer a choice that must rest on source data alone.
"""

import argparse
import collections
import json
import pathlib
import random
import time

import cv2
import numpy as np
import torch

from scripts import a1_baseline
from scripts.a2_runs import BASELINE, DSLR, SEED
from src.data.tiles import tile_grid
from src.instance.board import board_region
from src.instance.infer import keep_on_board, predict_board
from src.instance.model import load
from src.segmentation import model as baseline_model
from src.segmentation.stitch import Piece

PHOTOS = pathlib.Path("data/raw/pcb_dslr")
FROZEN_MODEL = "checkpoints/best_instance.ckpt"


def sample(n):
    """The photos of the first n boards of the fixed order."""
    boards = collections.defaultdict(list)
    for photo in PHOTOS.glob("part_*/pcb*/rec*.jpg"):
        boards[photo.parent.name].append(photo)
    order = sorted(boards, key=lambda b: int(b.removeprefix("pcb")))
    random.Random(SEED).shuffle(order)
    return [min(boards[b], key=lambda p: int(p.stem.removeprefix("rec"))) for b in order[:n]]


def save(path, pieces, semantic):
    """Instances as flat arrays (masks bit-packed, one after another) and the semantic pair."""
    arrays = {
        "labels": np.array([p.label for p in pieces], np.int16),
        "scores": np.array([p.score for p in pieces], np.float32),
        "boxes": np.array([[p.x, p.y, *p.mask.shape[::-1]] for p in pieces], np.int32),  # x y w h
        "origins": np.array([p.origin or (-1, -1, -1) for p in pieces], np.int32),
        "masks": np.packbits(
            np.concatenate([p.mask.ravel() for p in pieces] or [np.zeros(0, bool)])
        ),
    }
    if semantic is not None:
        arrays |= {"sem_class": semantic[0], "sem_score": semantic[1]}
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def read(path):
    """What save() wrote: (instances as Pieces, the semantic pair or None)."""
    a = np.load(path)
    bits, pieces, start = np.unpackbits(a["masks"]), [], 0
    for label, score, (x, y, w, h), origin in zip(
        a["labels"],
        a["scores"],
        a["boxes"].reshape(-1, 4),
        a["origins"].reshape(-1, 3),
        strict=True,
    ):
        mask = bits[start : start + w * h].reshape(h, w).astype(bool)
        start += w * h
        origin = None if origin[2] < 0 else tuple(int(v) for v in origin)
        pieces.append(Piece(int(x), int(y), mask, int(label), float(score), None, origin))
    return pieces, (a["sem_class"], a["sem_score"]) if "sem_class" in a else None


def run(name, photos, predict, tile, overlap, enlarge):
    """Predict the photos the run's folder lacks (photos.json lists those it has), then write
    done.json."""
    out = DSLR / name
    out.mkdir(parents=True, exist_ok=True)
    listed = {}
    if (out / "photos.json").exists():
        listed = json.loads((out / "photos.json").read_text())
    for photo in photos:
        board_id = f"{photo.parent.name}_{photo.stem}"
        if (out / f"{board_id}.npz").exists() and board_id in listed:
            continue
        image = cv2.cvtColor(cv2.imread(str(photo)), cv2.COLOR_BGR2RGB)
        started = time.time()
        pieces, semantic = predict(image)
        seconds = time.time() - started
        save(out / f"{board_id}.npz", pieces, semantic)
        height, width = image.shape[:2]
        listed[board_id] = {
            "file": str(photo.relative_to(PHOTOS)),
            "height": height,
            "width": width,
            "tiles": len(tile_grid(round(width * enlarge), round(height * enlarge), tile, overlap)),
            "seconds": round(seconds, 1),
            "candidates": len(pieces),
        }
        (out / "photos.json").write_text(json.dumps(listed, indent=2) + "\n")
        print(f"{name} {board_id}: {listed[board_id]}", flush=True)
    wanted = [f"{p.parent.name}_{p.stem}" for p in photos]
    done = {"enlarge": enlarge, "photos": {b: listed[b] for b in wanted}}
    (out / "done.json").write_text(json.dumps(done, indent=2) + "\n")


def board_from(run):
    """<run>_board and the baseline's _board folder from the folders predicted without the board
    step: each photo's predictions kept where the step keeps them. The same as predicting with
    the step, since skipping tiles far from the board changes nothing that is kept
    (scripts/a2_board.py checked it on 28 boards); used once the step is frozen on, so the
    photos need not be predicted again. Opens the predictions: only after the last freeze."""
    frozen = torch.load(FROZEN_MODEL, map_location="cpu", weights_only=True)
    if not frozen["inference"].get("board"):
        raise SystemExit("the frozen checkpoint has no board step")
    for name in (run, BASELINE):
        source, target = DSLR / name, DSLR / f"{name}_board"
        done = json.loads((source / "done.json").read_text())
        target.mkdir(parents=True, exist_ok=True)
        for photo, meta in done["photos"].items():
            pieces, semantic = read(source / f"{photo}.npz")
            image = cv2.cvtColor(cv2.imread(str(PHOTOS / meta["file"])), cv2.COLOR_BGR2RGB)
            region = board_region(image, frozen["inference"]["board"])
            if region is not None:
                pieces, kept = keep_on_board(pieces, semantic or (), region)
                semantic = kept or None
            meta["board_share"] = None if region is None else round(float(region.mean()), 4)
            save(target / f"{photo}.npz", pieces, semantic)
            print(f"{target.name} {photo}: {len(pieces)} kept, board {meta['board_share']}")
        (target / "photos.json").write_text(json.dumps(done["photos"], indent=2) + "\n")
        (target / "done.json").write_text(json.dumps(done | {"from": name}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--boards", type=int, default=12)
    parser.add_argument("--board-from", help="derive the board step's folders from this run's")
    parser.add_argument("--link", help="a folder of links to the sample photos, <board>/<photo>")
    args = parser.parse_args()
    if args.board_from:
        board_from(args.board_from)
        return
    if args.link:
        for photo in sample(args.boards):
            link = pathlib.Path(args.link) / photo.parent.name / photo.name
            link.parent.mkdir(parents=True, exist_ok=True)
            link.unlink(missing_ok=True)
            link.symlink_to(photo.resolve())
        return
    photos = sample(args.boards)
    if not photos:
        raise SystemExit(f"no photos under {PHOTOS}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, frozen = load(FROZEN_MODEL, device)
    f = frozen["inference"]
    # With the board step on, its own folders: the photos predicted without it are not reused.
    board, suffix = f.get("board"), "_board" if f.get("board") else ""

    def region(image):
        return board_region(image, board) if board else None

    def ours(image):
        return predict_board(
            model,
            image,
            f["tile"],
            f["overlap"],
            f["merge_iou"],
            f["enlarge"],
            amp=f["amp"],
            nms=f["nms"],
            min_score=f["min_score"],
            board=region(image),
        )

    run(frozen["run"] + suffix, photos, ours, f["tile"], f["overlap"], f["enlarge"])
    old, saved = baseline_model.load(a1_baseline.CHECKPOINT, device)
    s = saved["settings"]

    def baseline(image):
        pieces, where = a1_baseline.predict(old, s, image, f["enlarge"]), region(image)
        return (pieces if where is None else keep_on_board(pieces, (), where)[0]), None

    run(BASELINE + suffix, photos, baseline, s["tile"], s["overlap"], f["enlarge"])


if __name__ == "__main__":
    main()
