"""Our own copy of the grading teacher, to see on source data what such a teacher does.

    python -m scripts.a2_teacher train          # YOLO26-L on the source training tiles
    python -m scripts.a2_teacher predict        # its instances on the validation boards
    python -m scripts.a2_teacher score <run>    # how far a validated run agrees with it
    python -m scripts.a2_teacher dslr           # its instances on the sample of DSLR photos
    python -m scripts.a2_teacher copies --seed 2   # two copies against each other

--seed N trains and predicts another copy (kept under ..._sN): how far two copies agree with
each other is the most any student could agree with one of them. --conf keeps only the
teacher's instances at or above a confidence as the reference (score, copies): the
instructor's threshold is unknown, so a finding should hold at more than one.

The benchmark marks measure agreement with the instructor's teacher: a YOLO26-L adapted on the
25-class source data, each of its boxes turned into a mask by SAM (Sec. 3, T1 to T4). That
teacher and its outputs are not ours to see, but Sec. 3 lets students run YOLO26-L + SAM and use
it on source data. This builds one the same way and runs it on source boards it was not trained
on, to learn which classes a teacher of this kind emits at all, what it misses, and how far our
model agrees with it there. It is a diagnostic: the instructor's training settings are unknown
to us, so this is not his teacher. Nothing is chosen by it.

train: Ultralytics YOLO26-L from its COCO weights, on the tiles of the training boards outside
the validation split. Boxes and classes only: class, box and confidence are what T2 hands to
SAM. 1024 px tiles, the library's own recipe otherwise.

predict: every validation board, sharp and lowres (enlarged as our model sees it). Tiles are
predicted, a box that a neighbouring tile shows better is dropped, each remaining box becomes
SAM ViT-H's mask (the box itself where SAM fails, as in scripts/sam_masks.py), and same-class
mask NMS removes duplicates (T3). The instances are written like a run's validation predictions
(scripts/a2_valdump.py), under teacher_yolo26l.

score: a validated run's kept predictions (scripts/a2_valdump.py) scored against the teacher's
instances exactly as Sec. 6 scores a student, and the teacher itself against the annotations,
per class. results/plots/teacher/<run>.json keeps both.

dslr: the fixed sample of DSLR photos (scripts/a2_dslr.py), enlarged as the frozen model
enlarges them and at their own size, for the report's teacher-reference diagnostic (Q1(e)).
Like our own DSLR predictions these files stay unopened until the last final model is frozen.

Ultralytics is not a dependency of the project: its own would replace our OpenCV build. It is
installed alone into .teacher/ and loaded from there only by this script:

    uv pip install --no-deps --target .teacher --python .venv/bin/python <packages>

with ultralytics, ultralytics-thop, psutil, polars and polars-runtime-32 as the packages.
"""

import argparse
import collections
import json
import os
import pathlib
import sys
import time

import cv2
import numpy as np
import torch
import yaml

from scripts import sam_masks
from scripts.a2_dslr import read, save
from scripts.a2_runs import SEED, VAL_PRED
from src.common.scoring import Scores
from src.common.splits import val_boards
from src.common.taxonomy import ABBREVS
from src.data.tiles import cut_tile, tile_grid
from src.instance.infer import mask_nms, rescale
from src.segmentation.stitch import Piece

SITE = pathlib.Path(".teacher")
WEIGHTS = sam_masks.WEIGHTS / "hub" / "checkpoints" / "yolo26l.pt"
TILES = pathlib.Path(os.environ.get("TILES", "data/interim/tiles/train"))
RUN = pathlib.Path("checkpoints/teacher/yolo26l")
NAME = "teacher_yolo26l"
EPOCHS = 50
CONF = 0.25  # the library's default confidence for a detection
TILE, OVERLAP = sam_masks.TILE, sam_masks.OVERLAP
SAME_BOX = 0.6  # of the smaller box inside the other: two tiles' boxes of one component


def yolo():
    sys.path.insert(0, str(SITE.resolve()))
    from ultralytics import YOLO

    return YOLO


def export(folder):
    """The tiles as a YOLO detection dataset in folder: the images linked, a label file each
    (class, then the box's centre and size as fractions of the tile)."""
    held_out = set(val_boards())
    doc = json.loads((TILES / "annotations.json").read_text())
    anns = collections.defaultdict(list)
    for a in doc["annotations"]:
        anns[a["image_id"]].append(a)
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            (folder / kind / split).mkdir(parents=True, exist_ok=True)
    for im in doc["images"]:
        split = "val" if im["board"] in held_out else "train"
        stem = pathlib.Path(im["file_name"]).stem
        link = folder / "images" / split / f"{stem}.jpg"
        if not link.exists():
            try:
                os.link(TILES / im["file_name"], link)
            except OSError:  # another disk: a symbolic link does too
                link.symlink_to((TILES / im["file_name"]).resolve())
        lines = []
        for a in anns[im["id"]]:
            (x, y, w, h), tw, th = a["bbox"], im["width"], im["height"]
            box = (x + w / 2) / tw, (y + h / 2) / th, w / tw, h / th
            lines.append(" ".join([str(a["category_id"] - 1), *(f"{v:.6f}" for v in box)]))
        (folder / "labels" / split / f"{stem}.txt").write_text("\n".join(lines))
    data = {"path": str(folder.resolve()), "train": "images/train", "val": "images/val"}
    data["names"] = dict(enumerate(ABBREVS))
    (folder / "data.yaml").write_text(yaml.safe_dump(data))
    return folder / "data.yaml"


def copy(seed):
    """A copy's training folder and the name its predictions are kept under."""
    tag = "" if seed == SEED else f"_s{seed}"
    return RUN.with_name(RUN.name + tag), NAME + tag


def train(epochs, batch, seed):
    data = export(TILES.parent / "yolo")
    run, _ = copy(seed)
    last = run / "weights" / "last.pt"
    small = pathlib.Path("yolo26n.pt")  # the library tests mixed precision with this model
    if not small.exists() and WEIGHTS.with_name(small.name).exists():
        small.symlink_to(WEIGHTS.with_name(small.name))  # here, so that it is not fetched
    model = yolo()(str(last if last.exists() else WEIGHTS))
    model.train(
        data=str(data),
        resume=last.exists(),
        epochs=epochs,
        imgsz=TILE,
        batch=batch,
        workers=3,
        seed=seed,
        project=str(run.parent.resolve()),
        name=run.name,
        exist_ok=True,
        plots=False,
        device=0 if torch.cuda.is_available() else "cpu",
    )
    small.unlink(missing_ok=True)
    metrics = {k: round(float(v), 4) for k, v in model.metrics.results_dict.items()}
    (run / "done.json").write_text(json.dumps({"epochs": epochs, "val": metrics}, indent=2) + "\n")
    print(metrics)


def detect(model, image):
    """The detector's boxes on a whole RGB board: (x1, y1, x2, y2, class 1-25, confidence)
    rows, highest confidence first. Every tile is predicted; where two tiles show one
    component (same class, most of the smaller box inside the other), the better box stays."""
    height, width = image.shape[:2]
    rows = []
    starts = tile_grid(width, height, TILE, OVERLAP)
    for i in range(0, len(starts), 8):
        batch = starts[i : i + 8]
        tiles = [cv2.cvtColor(cut_tile(image, x0, y0, TILE), cv2.COLOR_RGB2BGR) for x0, y0 in batch]
        for (x0, y0), result in zip(
            batch, model.predict(tiles, imgsz=TILE, conf=CONF, verbose=False), strict=True
        ):
            b = result.boxes
            found = zip(b.xyxy.tolist(), b.cls.tolist(), b.conf.tolist(), strict=True)
            for (x1, y1, x2, y2), c, s in found:
                x1, y1 = max(x1 + x0, 0), max(y1 + y0, 0)
                x2, y2 = min(x2 + x0, width), min(y2 + y0, height)
                if x2 - x1 >= 1 and y2 - y1 >= 1:
                    rows.append((x1, y1, x2, y2, int(c) + 1, s, x0, y0))
    kept = []
    for r in sorted(rows, key=lambda r: -r[5]):
        for k in kept:
            if k[4] != r[4] or k[6:] == r[6:]:
                continue  # another class, or the same tile (the detector gives one box each)
            iw = min(r[2], k[2]) - max(r[0], k[0])
            ih = min(r[3], k[3]) - max(r[1], k[1])
            smaller = min((r[2] - r[0]) * (r[3] - r[1]), (k[2] - k[0]) * (k[3] - k[1]))
            if iw > 0 and ih > 0 and iw * ih >= SAME_BOX * smaller:
                break
        else:
            kept.append(r)
    return [r[:6] for r in kept]


def instances(model, predictor, image):
    """The teacher's instances for a board: its boxes as SAM's masks, duplicates removed."""
    boxes = detect(model, image)
    anns = [
        {"id": i, "bbox": [int(x1), int(y1), max(round(x2 - x1), 1), max(round(y2 - y1), 1)]}
        for i, (x1, y1, x2, y2, _, _) in enumerate(boxes)
    ]
    masks = sam_masks.board_masks(predictor, image, anns)
    pieces = []
    for a, (_, _, _, _, label, score) in zip(anns, boxes, strict=True):
        got = masks[a["id"]]
        if got is None or not sam_masks.fits_box(*got, a["bbox"]):
            x, y, w, h = a["bbox"]
            got = (np.ones((h, w), bool), x, y)
        pieces.append(Piece(got[1], got[2], got[0], label, float(score), None))
    return mask_nms(pieces, 0.5)


def loaded(make_predictor, seed=SEED):
    """The copy's detector and SAM. The last weights: the library's "best" ones are picked on
    tiles of the very boards it is then scored on."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return yolo()(str(copy(seed)[0] / "weights" / "last.pt")), make_predictor(device)


def on_board(model, predictor, image, enlarge):
    """The teacher's instances for a board that is enlarged first, in the board's own pixels."""
    height, width = image.shape[:2]
    if enlarge == 1.0:
        return instances(model, predictor, image)
    size = (round(width * enlarge), round(height * enlarge))
    pieces = instances(model, predictor, cv2.resize(image, size, interpolation=cv2.INTER_LINEAR))
    pieces = [rescale(p, 1 / enlarge, height, width) for p in pieces]
    return [p for p in pieces if p is not None]


def dslr(make_predictor, boards):
    from scripts import a2_dslr
    from scripts.a2_runs import FROZEN

    model, predictor = loaded(make_predictor)
    for enlarge in (json.loads(FROZEN.read_text())["inference"]["enlarge"], 1.0):

        def teacher(image, enlarge=enlarge):
            return on_board(model, predictor, image, enlarge), None

        name = f"{NAME}_x{enlarge:g}"
        a2_dslr.run(name, a2_dslr.sample(boards), teacher, TILE, OVERLAP, enlarge)


def predict(make_predictor, seed):
    from src.instance.train import load_boards, lowres, settings

    s, _ = settings([])
    model, predictor = loaded(make_predictor, seed)
    name = copy(seed)[1]
    held_out = set(val_boards())
    sharp = load_boards("train", lambda b: b in held_out)
    conditions = {
        "sharp": (sharp, 1.0),
        "lowres": (lowres(sharp, s["lowres_factor"]), s["enlarge"]),
    }
    done = {}
    for condition, (boards, enlarge) in conditions.items():
        out = VAL_PRED / name / condition
        out.mkdir(parents=True, exist_ok=True)
        for board, image, _, unit in boards:
            height, width = image.shape[:2]
            if not (out / f"{board}.npz").exists():
                started = time.time()
                pieces = on_board(model, predictor, image, enlarge)
                save(out / f"{board}.npz", pieces, None)
                print(f"{condition} {board}: {len(pieces)} instances, {time.time() - started:.0f}s")
            done.setdefault(condition, {})[board] = [height, width, unit]
    (VAL_PRED / name / "done.json").write_text(json.dumps(done, indent=2) + "\n")


def sam_predictor(device):
    from segment_anything import SamPredictor, sam_model_registry

    sam = sam_model_registry["vit_h"](checkpoint=str(sam_masks.SAM))
    return SamPredictor(sam.to(device).eval())


def per_class(scores, t):
    part = scores.instance()
    return {
        ABBREVS[c]: [
            int(part["per_class_ref"][c]),
            int(part["per_class_pred"][t, c]),
            int(part["per_class_tp"][t, c]),
        ]
        for c in range(len(ABBREVS))
        if part["per_class_ref"][c] or part["per_class_pred"][t, c]
    }


def copies(seed, conf):
    """The first copy and the one of this seed, each scored against the other's instances."""
    names = NAME, copy(seed)[1]
    done = json.loads((VAL_PRED / NAME / "done.json").read_text())
    out = {"confidence": conf}
    for condition, boards in done.items():
        out[condition] = {}
        for ours, reference in (names, names[::-1]):
            scores = None
            for board, (height, width, unit) in boards.items():
                scores = scores or Scores(unit)
                preds, _ = read(VAL_PRED / ours / condition / f"{board}.npz")
                refs, _ = read(VAL_PRED / reference / condition / f"{board}.npz")
                scores.add_board(preds, [r for r in refs if r.score >= conf], height, width)
            out[condition][f"{ours}_vs_{reference}"] = scores.summary()
            print(f"{condition}: {ours} against {reference}: {scores.summary()}")
    path = pathlib.Path("results/plots/teacher")
    path.mkdir(parents=True, exist_ok=True)
    (path / f"copies_conf{conf:g}.json").write_text(json.dumps(out, indent=2) + "\n")


def score(run, conf):
    """The run against the teacher (the teacher's instances at or above the confidence as the
    reference, the run's own thresholds from its validation), and the teacher against the
    annotations."""
    thresholds = json.loads(pathlib.Path("instance_stats.json").read_text())["trials"]
    row = next(t for t in thresholds if t["run_id"] == run)
    semantic = json.loads(pathlib.Path("semantic_stats.json").read_text())["trials"]
    t_sem = next(t for t in semantic if t["run_id"] == run)["threshold"]
    done = json.loads((VAL_PRED / NAME / "done.json").read_text())
    out = {"run": run, "instance_threshold": row["threshold"], "semantic_threshold": t_sem}
    out["teacher_confidence"] = conf
    for condition, boards in done.items():
        agreement, teacher_quality = None, None
        for name, (height, width, unit) in boards.items():
            agreement = agreement or Scores(unit)
            teacher_quality = teacher_quality or Scores(unit)
            teacher, _ = read(VAL_PRED / NAME / condition / f"{name}.npz")
            teacher = [p for p in teacher if p.score >= conf]
            ours, pair = read(VAL_PRED / run / condition / f"{name}.npz")
            annotated, _ = read(VAL_PRED / run / condition / f"{name}_ref.npz")
            agreement.add_board(ours, teacher, height, width, pair)
            teacher_quality.add_board(teacher, annotated, height, width)
        best = agreement.summary()
        part = agreement.instance()
        at = int(np.argmin(np.abs(part["thresholds"] - row["threshold"])))
        own = teacher_quality.summary()
        out[condition] = {
            "run_vs_teacher_best_thresholds": best,
            "run_vs_teacher_f1_at_its_threshold": round(float(part["f1"][at]), 4),
            "run_vs_teacher_per_class_ref_pred_tp": per_class(agreement, at),
            "teacher_vs_annotations": own,
            "teacher_vs_annotations_per_class_ref_pred_tp": per_class(teacher_quality, 0),
        }
        print(f"{condition}: {run} against the teacher: {best}")
        print(
            f"{condition}: F1 at the run's own threshold {row['threshold']}: {part['f1'][at]:.4f}"
        )
        print(f"{condition}: the teacher against the annotations: {own}")
    path = pathlib.Path("results/plots/teacher")
    path.mkdir(parents=True, exist_ok=True)
    name = run if conf == CONF else f"{run}_conf{conf:g}"
    (path / f"{name}.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("train", "predict", "score", "dslr", "copies"))
    parser.add_argument("run", nargs="?")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--boards", type=int, default=12, help="of the DSLR sample")
    parser.add_argument("--conf", type=float, default=CONF, help="of the reference's instances")
    args = parser.parse_args()
    if args.what == "train":
        train(args.epochs, args.batch, args.seed)
    elif args.what == "predict":
        predict(sam_predictor, args.seed)
    elif args.what == "dslr":
        dslr(sam_predictor, args.boards)
    elif args.what == "copies":
        copies(args.seed, args.conf)
    else:
        score(args.run, args.conf)
