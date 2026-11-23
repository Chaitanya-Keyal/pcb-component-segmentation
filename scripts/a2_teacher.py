"""Our own copy of the grading teacher, to see on source data what such a teacher does.

    python -m scripts.a2_teacher train          # YOLO26-L on the source training tiles
    python -m scripts.a2_teacher predict        # its instances on the validation boards
    python -m scripts.a2_teacher score <run>    # how far a validated run agrees with it
    python -m scripts.a2_teacher dslr           # its instances on the sample of DSLR photos
    python -m scripts.a2_teacher copies --copy s2  # that copy and the first against each other
    python -m scripts.a2_teacher label --copy g0   # a fold copy labels the boards it never saw
    python -m scripts.a2_teacher labels            # those labels as one annotation file
    python -m scripts.a2_teacher enlargements      # the first copy on coarse boards, by enlargement
    python -m scripts.a2_teacher ceiling           # the parameter ceiling of Sec. 3, counted
    python -m scripts.a2_teacher diagnostic <run>  # Q1(e): the frozen run against it on DSLR

--copy names another copy than the first (kept under ..._<name>): s<N> another seed, r640
another recipe (640 px and 100 epochs: the judge of docs/notes/assignment2.md), g<K> the copy
trained without the boards of group K. How far two copies agree is the most a student could
agree with one of them. --conf keeps only the teacher's instances at or above a confidence as
the reference (score, copies): the instructor's threshold is unknown, so a finding should hold
at more than one.

label, labels: for the run trained on teacher labels. The physical boards of the training set
outside validation are dealt into FOLDS groups; copy g<K> is trained without group K and
predicts its boards, sharp, so every board's labels come from a copy that has seen no photo of
that board (the validation boards' from the first copy). labels writes them as
data/interim/combined_train_teacher.json, from which scripts/build_tiles.py --masks teacher
cuts the training tiles' annotations.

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
from scripts.make_val_split import physical_board
from src.common.masks import crop_to_rle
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
CURVES = (
    ("thresholds", "precision", "recall", "f1"),
    ("thresholds", "p_macro", "r_macro", "f1_macro", "miou"),
)
TILE, OVERLAP = sam_masks.TILE, sam_masks.OVERLAP
SAME_BOX = 0.6  # of the smaller box inside the other: two tiles' boxes of one component
RECIPES = {"": (TILE, EPOCHS), "r640": (640, 100), "g": (TILE, 30)}  # image size and epochs:
# the copies, the judge, and the copies that label (g<K>): shorter, checked by their own gate
FOLDS = 5
LABELS = pathlib.Path("data/interim/teacher_labels")  # <board>.npz, written by label


def yolo():
    sys.path.insert(0, str(SITE.resolve()))
    from ultralytics import YOLO

    return YOLO


def folds():
    """The training boards outside the validation split, in FOLDS groups of about as many
    images. A physical board (both sides and every repeat photo, as the validation split
    groups them: Graph-F has up to nine photos of one side) is never split, so a copy has seen
    no photo of a board it labels. The largest boards are placed first, each in the group
    that is smallest so far."""
    doc = json.loads((sam_masks.INTERIM / "combined_train.json").read_text())
    held_out = set(val_boards())
    physical = collections.defaultdict(list)
    for im in doc["images"]:
        if im["board"] not in held_out:
            physical[physical_board(im["source"], im["board"])].append(im["board"])
    groups = [set() for _ in range(FOLDS)]
    for _, boards in sorted(physical.items(), key=lambda item: (-len(item[1]), item[0])):
        min(groups, key=len).update(boards)
    return groups


def export(folder, fold=None):
    """The tiles as a YOLO detection dataset in folder: the images linked, a label file each
    (class, then the box's centre and size as fractions of the tile). The library's own
    validation tiles are those of the validation boards; for a fold copy, those of its fold,
    and the validation boards are left out altogether."""
    left_out = set() if fold is None else set(val_boards())
    held_out = set(val_boards()) if fold is None else folds()[fold]
    doc = json.loads((TILES / "annotations.json").read_text())
    anns = collections.defaultdict(list)
    for a in doc["annotations"]:
        anns[a["image_id"]].append(a)
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            (folder / kind / split).mkdir(parents=True, exist_ok=True)
    for im in doc["images"]:
        if im["board"] in left_out:
            continue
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


def copy(tag=""):
    """A copy's training folder, the name its predictions are kept under and its image size.
    tag: "" for the first copy, else its name (see the top of the file)."""
    suffix = f"_{tag}" if tag else ""
    return RUN.with_name(RUN.name + suffix), NAME + suffix, recipe(tag)[0]


def recipe(tag):
    return RECIPES.get("g" if tag.startswith("g") else tag, RECIPES[""])


def train(tag, epochs, batch):
    fold = int(tag[1:]) if tag.startswith("g") else None
    seed = int(tag[1:]) if tag.startswith("s") else SEED
    data = export(TILES.parent / ("yolo" if fold is None else f"yolo_{tag}"), fold)
    run, _, size = copy(tag)
    epochs = epochs or recipe(tag)[1]
    last = run / "weights" / "last.pt"
    small = pathlib.Path("yolo26n.pt")  # the library tests mixed precision with this model
    if not small.exists() and WEIGHTS.with_name(small.name).exists():
        small.symlink_to(WEIGHTS.with_name(small.name))  # here, so that it is not fetched
    model = yolo()(str(last if last.exists() else WEIGHTS))
    model.train(
        data=str(data),
        resume=last.exists(),
        epochs=epochs,
        imgsz=size,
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


def detect(model, image, size=TILE):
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
            batch, model.predict(tiles, imgsz=size, conf=CONF, verbose=False), strict=True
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


def instances(model, predictor, image, size=TILE):
    """The teacher's instances for a board: its boxes as SAM's masks, duplicates removed."""
    boxes = detect(model, image, size)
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


def loaded(make_predictor, tag=""):
    """The copy's detector, SAM, and the copy's image size. The last weights: the library's
    "best" ones are picked on tiles of the very boards it is then scored on."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run, _, size = copy(tag)
    return yolo()(str(run / "weights" / "last.pt")), make_predictor(device), size


def on_board(model, predictor, image, enlarge, size=TILE):
    """The teacher's instances for a board that is enlarged first, in the board's own pixels."""
    height, width = image.shape[:2]
    if enlarge == 1.0:
        return instances(model, predictor, image, size)
    larger = (round(width * enlarge), round(height * enlarge))
    larger = cv2.resize(image, larger, interpolation=cv2.INTER_LINEAR)
    pieces = instances(model, predictor, larger, size)
    pieces = [rescale(p, 1 / enlarge, height, width) for p in pieces]
    return [p for p in pieces if p is not None]


def dslr(make_predictor, boards):
    from scripts import a2_dslr
    from scripts.a2_runs import FROZEN

    model, predictor, size = loaded(make_predictor)
    for enlarge in (json.loads(FROZEN.read_text())["inference"]["enlarge"], 1.0):

        def teacher(image, enlarge=enlarge):
            return on_board(model, predictor, image, enlarge, size), None

        name = f"{NAME}_x{enlarge:g}"
        a2_dslr.run(name, a2_dslr.sample(boards), teacher, TILE, OVERLAP, enlarge)


def label(make_predictor, tag):
    """A fold copy's instances on the boards of its fold, which it was not trained on."""
    from src.instance.train import load_boards

    model, predictor, size = loaded(make_predictor, tag)
    mine = folds()[int(tag[1:])]
    LABELS.mkdir(parents=True, exist_ok=True)
    for board, image, _, _ in load_boards("train", lambda b: b in mine):
        if not (LABELS / f"{board}.npz").exists():
            pieces = on_board(model, predictor, image, 1.0, size)
            save(LABELS / f"{board}.npz", pieces, None)
            print(f"{tag} {board}: {len(pieces)} instances", flush=True)
    (LABELS / f"{tag}.json").write_text(json.dumps(sorted(mine)) + "\n")


def labels():
    """Every training board with the instances of a copy that was not trained on it, in the
    layout of combined_train_sam.json."""
    doc = json.loads((sam_masks.INTERIM / "combined_train.json").read_text())
    held_out = set(val_boards())
    out = {**doc, "annotations": []}
    boards = 0
    for im in doc["images"]:
        folder = VAL_PRED / NAME / "sharp" if im["board"] in held_out else LABELS
        if not (folder / f"{im['board']}.npz").exists():
            continue  # a board whose image is not on this machine
        boards += 1
        for p in read(folder / f"{im['board']}.npz")[0]:
            if p.score >= CONF:
                out["annotations"].append(
                    {
                        "id": len(out["annotations"]) + 1,
                        "image_id": im["id"],
                        "category_id": p.label,
                        "bbox": [p.x, p.y, p.mask.shape[1], p.mask.shape[0]],
                        "segmentation": crop_to_rle(p.mask, p.x, p.y, im["height"], im["width"]),
                        "area": int(p.mask.sum()),
                        "iscrowd": 0,
                        "has_true_mask": True,
                        "score": round(p.score, 4),
                    }
                )
    path = sam_masks.INTERIM / "combined_train_teacher.json"
    path.write_text(json.dumps(out))
    print(f"{path}: {len(out['annotations'])} instances on {boards} boards")


def enlargements(make_predictor, factors=(1.0, 2.0, 4.0)):
    """How far the first copy's output on a coarse board depends on how much the board is
    enlarged first: the lowres validation boards at each factor, scored against its own output
    at the planned factor (predict's lowres boards) and the other way round. The instructor's
    teacher sees the DSLR photos at a size we do not know."""
    from src.instance.train import load_boards, lowres, settings

    s, _ = settings([])
    model, predictor, size = loaded(make_predictor)
    held_out = set(val_boards())
    boards = lowres(load_boards("train", lambda b: b in held_out), s["lowres_factor"])
    out = {"planned": s["enlarge"]}
    for e in factors:
        folder = VAL_PRED / NAME / f"lowres_x{e:g}"
        folder.mkdir(parents=True, exist_ok=True)
        ways = Scores(boards[0][3]), Scores(boards[0][3])
        for board, image, _, _ in boards:
            if not (folder / f"{board}.npz").exists():
                save(folder / f"{board}.npz", on_board(model, predictor, image, e, size), None)
            mine, _ = read(folder / f"{board}.npz")
            planned, _ = read(VAL_PRED / NAME / "lowres" / f"{board}.npz")
            ways[0].add_board(mine, planned, *image.shape[:2])
            ways[1].add_board(planned, mine, *image.shape[:2])
        rows = [w.summary() for w in ways]
        out[f"x{e:g}"] = {
            "instances": sum(len(read(p)[0]) for p in folder.glob("*.npz")),
            "against_planned": rows[0],
            "planned_against_it": rows[1],
            "c2_mean": round((rows[0]["c2"] + rows[1]["c2"]) / 2, 4),
        }
        print(
            f"x{e:g}: {out[f'x{e:g}']['instances']} instances, C2 with the planned"
            f" enlargement, mean of both directions: {out[f'x{e:g}']['c2_mean']}",
            flush=True,
        )
    path = pathlib.Path("results/plots/teacher")
    path.mkdir(parents=True, exist_ok=True)
    (path / "enlargements.json").write_text(json.dumps(out, indent=2) + "\n")


def diagnostic(run):
    """The teacher-reference diagnostic of Q1(e) and Q2(d): the frozen run's predictions on the
    sample of DSLR photos (scripts/a2_dslr.py; those the board step kept, when it is frozen on)
    scored against the first copy's instances on the same photos at confidence CONF, as Sec. 6
    scores a student: at the run's frozen thresholds, and at the thresholds that would suit this
    reference best; against the copy's predictions with the photo enlarged as ours, and at its
    own size. The Assignment I baseline, predicted the same way, is scored against the same
    reference at its own threshold (Q2(a) on the DSLR protocol). The reference is cleaned the
    way the instructor's T3 cleans the teacher's: an instance with less than half of its mask on
    the dataset's whole-board mask is dropped (the masks serve this evaluation only; nothing is
    chosen with them). Our copy is not the instructor's teacher, so this is a diagnostic, not a
    benchmark score; the frozen-threshold numbers go into the stats files as pseudo_metrics.
    Run it only once the last final model is frozen: until then these files stay unopened."""
    from scripts.a2_board import on_board
    from scripts.a2_dslr import PHOTOS
    from scripts.a2_runs import BASELINE, DSLR, FROZEN

    frozen = json.loads(FROZEN.read_text())
    if frozen["final_run"] != run:
        raise SystemExit(f"{run} is not the frozen model ({frozen['final_run']} is)")
    suffix = "_board" if frozen["inference"].get("board") else ""
    mine = DSLR / (run + suffix)
    ours = json.loads((mine / "done.json").read_text())["photos"]
    t = frozen["thresholds"]
    out = {"run": run, "predictions": mine.name, "teacher": f"{NAME} at confidence {CONF}"}
    out["thresholds"] = t

    def board_mask(meta):
        """The dataset's whole-board mask of a photo (True on the board), or None."""
        mask = (PHOTOS / meta["file"]).with_name(f"{pathlib.Path(meta['file']).stem}-mask.png")
        board = cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE)
        return None if board is None else board > 0

    def reference(e):
        """Each photo's copy instances at confidence CONF on the board, and how many were off."""
        refs, dropped = {}, 0
        for photo, meta in ours.items():
            found = [r for r in read(DSLR / f"{NAME}_x{e}" / f"{photo}.npz")[0] if r.score >= CONF]
            board = board_mask(meta)
            if board is not None:
                kept = [r for r in found if on_board(r, board) >= 0.5]
                dropped, found = dropped + len(found) - len(kept), kept
            refs[photo] = found
        return refs, dropped

    def off_board(folder, ti, ts):
        """What a model keeps off the dataset's board masks at its thresholds: instances with
        less than half of their mask on the board, and semantic pixels, per class and per photo
        (reported only, like everything read from the masks)."""
        found = json.loads((folder / "done.json").read_text())["photos"]
        by_class = collections.defaultdict(lambda: [0, 0, 0, 0])  # instances, off; pixels, off
        photos = {}
        for photo, meta in ours.items():
            board = board_mask(meta)
            if board is None:
                continue
            pieces, pair = read(folder / f"{photo}.npz")
            kept = [p for p in pieces if p.score >= ti]
            for p in kept:
                row = by_class[ABBREVS[p.label - 1]]
                row[0] += 1
                row[1] += on_board(p, board) < 0.5
            largest = max((int(p.mask.sum()) for p in kept), default=0)
            photos[photo] = {
                "board_found": found[photo].get("board_share") is not None,
                "instances": len(kept),
                "instances_off": sum(on_board(p, board) < 0.5 for p in kept),
                "largest_instance_share_of_photo": round(largest / board.size, 4),
            }
            if pair is not None:
                painted = np.where(pair[1] >= ts * 255, pair[0], 0)
                every = np.bincount(painted.ravel(), minlength=len(ABBREVS) + 1)
                off = np.bincount(painted[~board], minlength=len(ABBREVS) + 1)
                for c in np.flatnonzero(every[1:]):
                    by_class[ABBREVS[c]][2] += int(every[c + 1])
                    by_class[ABBREVS[c]][3] += int(off[c + 1])
                photos[photo] |= {"pixels": int(every[1:].sum()), "pixels_off": int(off[1:].sum())}
        keys = ("instances", "instances_off", "pixels", "pixels_off")
        totals = {k: sum(r[i] for r in by_class.values()) for i, k in enumerate(keys)}
        return totals | {
            "by_class": {c: dict(zip(keys, r, strict=True)) for c, r in sorted(by_class.items())},
            "photos": photos,
        }

    def scored(folder, refs, ti, ts):
        scores = Scores()
        for photo, meta in ours.items():
            pieces, pair = read(folder / f"{photo}.npz")
            scores.add_board(pieces, refs[photo], meta["height"], meta["width"], pair)
        part, sem = scores.instance(), scores.semantic()
        i = int(np.argmin(np.abs(part["thresholds"] - ti)))
        j = int(np.argmin(np.abs(sem["thresholds"] - ts)))
        f1_sem, miou, f1 = float(sem["f1_macro"][j]), float(sem["miou"][j]), float(part["f1"][i])
        return {
            "at_the_frozen_thresholds": {
                "c1": round(0.75 * f1_sem + 0.25 * miou, 4),
                "f1_sem": round(f1_sem, 4),
                "miou": round(miou, 4),
                "c2": round(0.75 * f1 + 0.25 * float(part["ap50"]), 4),
                "f1_inst": round(f1, 4),
                "precision_inst": round(float(part["precision"][i]), 4),
                "recall_inst": round(float(part["recall"][i]), 4),
                "ap50": round(float(part["ap50"]), 4),
                "map": round(float(part["map"]), 4),
            },
            "at_the_best_thresholds_for_this_reference": scores.summary(),
            "per_class": {
                c: {
                    "reference": ref,
                    "predicted": pred,
                    "matched": tp,
                    "precision": round(tp / pred, 4) if pred else None,
                    "recall": round(tp / ref, 4) if ref else None,
                }
                for c, (ref, pred, tp) in per_class(scores, i).items()
            },
            "instance_curves": {k: np.round(part[k], 4).tolist() for k in CURVES[0]},
            "semantic_curves": {k: np.round(sem[k], 4).tolist() for k in CURVES[1]},
            "photos": len(ours),
        }

    deployed = f"{frozen['inference']['enlarge']:g}"
    for e in (deployed, "1"):
        refs, dropped = reference(e)
        out[f"teacher_enlarged_{e}x"] = scored(mine, refs, t["instance"], t["semantic"])
        out[f"teacher_enlarged_{e}x"]["reference_instances_off_the_board_dropped"] = dropped
        print(f"teacher enlarged {e}x: {out[f'teacher_enlarged_{e}x']['at_the_frozen_thresholds']}")
        if e == deployed and (DSLR / (BASELINE + suffix) / "done.json").exists():
            rows = json.loads(pathlib.Path("instance_stats.json").read_text())["trials"]
            own = next(r["threshold"] for r in rows if r["run_id"] == BASELINE)
            base = scored(DSLR / (BASELINE + suffix), refs, own, own)
            out["baseline_against_the_same_reference"] = base | {"run": BASELINE, "threshold": own}
            print(f"baseline at {own}: {base['at_the_frozen_thresholds']}")
            out["off_the_board"] = {
                "ours": off_board(mine, t["instance"], t["semantic"]),
                "baseline": off_board(DSLR / (BASELINE + suffix), own, own),
            }
            for who, o in out["off_the_board"].items():
                totals = {k: v for k, v in o.items() if k not in ("by_class", "photos")}
                print(f"off the board, {who}: {totals}")
    path = pathlib.Path("results/plots/teacher")
    path.mkdir(parents=True, exist_ok=True)
    (path / f"dslr_{run}.json").write_text(json.dumps(out, indent=2) + "\n")
    at = out[f"teacher_enlarged_{deployed}x"]["at_the_frozen_thresholds"]
    reference_text = (
        f"our teacher copy ({NAME}, confidence {CONF}, the photo enlarged {deployed}x, cleaned "
        f"with the board masks) on the {len(ours)} sample DSLR photos: pseudo-reference "
        "agreement, not accuracy"
    )
    for task, keys in (
        ("instance", ("c2", "f1_inst", "precision_inst", "recall_inst", "ap50", "map")),
        ("semantic", ("c1", "f1_sem", "miou")),
    ):
        stats_path = pathlib.Path(f"{task}_stats.json")
        if not stats_path.exists():
            continue
        doc = json.loads(stats_path.read_text())
        for row in doc["trials"]:
            if row.get("run_id") == run:
                row["pseudo_metrics"] = {"reference": reference_text} | {k: at[k] for k in keys}
        stats_path.write_text(json.dumps(doc, indent=2) + "\n")


def ceiling():
    """The parameter ceiling of Sec. 3 counted: YOLO26-M-seg as the library builds it from its
    own model file (no weights) and fused for inference (each BatchNorm folded into its
    convolution), with COCO's 80 classes and with our 25; YOLO26-L-seg beside it. The largest
    model with the full efficiency factor is the ceiling over 1.1 squared."""
    yolo()
    from ultralytics.nn.tasks import SegmentationModel

    out = {}
    for scale in ("m", "l"):
        for classes in (80, 25):
            model = SegmentationModel(f"yolo26{scale}-seg.yaml", nc=classes, verbose=False)
            built = sum(p.numel() for p in model.parameters())
            model.fuse(verbose=False)
            fused = sum(p.numel() for p in model.parameters())
            out[f"yolo26{scale}-seg, {classes} classes"] = {"as_built": built, "fused": fused}
    p_max = out["yolo26m-seg, 80 classes"]["fused"]
    out["full_efficiency_factor_up_to"] = int(p_max / 1.1**2)
    path = pathlib.Path("docs/evidence/parameter_ceiling.json")
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


def predict(make_predictor, tag):
    from src.instance.train import load_boards, lowres, settings

    s, _ = settings([])
    model, predictor, size = loaded(make_predictor, tag)
    name = copy(tag)[1]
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
                pieces = on_board(model, predictor, image, enlarge, size)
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


def copies(tag, conf):
    """The first copy and another, each scored against the other's instances."""
    names = NAME, copy(tag)[1]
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
    # what the gates of docs/notes/assignment2.md read: C2 on the sharp boards, both directions
    out["sharp_c2_mean"] = round(float(np.mean([v["c2"] for v in out["sharp"].values()])), 4)
    print(f"sharp C2, mean of both directions: {out['sharp_c2_mean']}")
    path = pathlib.Path("results/plots/teacher")
    path.mkdir(parents=True, exist_ok=True)
    name = f"copies_{tag}" + ("" if conf == CONF else f"_conf{conf:g}")
    (path / f"{name}.json").write_text(json.dumps(out, indent=2) + "\n")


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
    whats = ("train", "predict", "score", "dslr", "copies", "label", "labels", "enlargements")
    whats += ("ceiling", "diagnostic")
    parser.add_argument("what", choices=whats)
    parser.add_argument("run", nargs="?")
    parser.add_argument("--epochs", type=int, help="default: the copy's recipe")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--copy", default="", help="another copy than the first: s2, r640, g0")
    parser.add_argument("--boards", type=int, default=12, help="of the DSLR sample")
    parser.add_argument("--conf", type=float, default=CONF, help="of the reference's instances")
    args = parser.parse_args()
    if args.what == "train":
        train(args.copy, args.epochs, args.batch)
    elif args.what == "predict":
        predict(sam_predictor, args.copy)
    elif args.what == "dslr":
        dslr(sam_predictor, args.boards)
    elif args.what == "copies":
        copies(args.copy, args.conf)
    elif args.what == "label":
        label(sam_predictor, args.copy)
    elif args.what == "labels":
        labels()
    elif args.what == "enlargements":
        enlargements(sam_predictor)
    elif args.what == "ceiling":
        ceiling()
    elif args.what == "diagnostic":
        diagnostic(args.run)
    else:
        score(args.run, args.conf)
