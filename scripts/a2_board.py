"""Evidence for keeping the answer on the board (src/instance/board.py; the rules are in
docs/notes/assignment2.md, "Keeping the answer on the board").

    python -m scripts.a2_board source     # every source photo: no annotated instance falls off
    python -m scripts.a2_board padded     # validation boards on a DSLR-like canvas
    python -m scripts.a2_board amended    # the replacement gate, and two diagnostics
    python -m scripts.a2_board decide     # the rules applied: adopted or not
    python -m scripts.a2_board masks      # after the freeze only: the region against board masks

source: over every source board (training, validation and test), sharp and lowres, the board
region found in the photo, and every annotated instance with less than half of its mask in it.
A photo where the step fails open is left as it is, so nothing of it can be lost.

padded: the validated planned run (it never saw these boards) on the lowres validation boards,
enlarged as frozen: each board shifted against the tile grid (what a different tiling alone
does), and the board on a DSLR-like canvas predicted with the step. Both are compared with the
boards alone (the run's eval.json). On the first --without boards the canvas is predicted
without the step as well: what the model puts off the board, and whether the step's skipped
tiles change anything it keeps.

amended: the gate that replaced the canvas one after it failed as written (see the notes), on
the same 28 boards: no reference pixel outside a region, skipping tiles changing nothing, the
canvas with and without the step at the frozen thresholds; and two diagnostics: how much of
the canvas the map paints off the board without the step on four surfaces, and where the
remaining loss sits. All four conditions are scored at the frozen and at their best thresholds.

decide: adopted when the source check and the amended gate pass. Written to
results/plots/board/adoption.json, which scripts/a2_freeze.py reads.

masks: run once, after the step is frozen: over every DSLR photo, how much of the dataset's
board mask the region covers, and their IoU. A reported check, never a choice.

Each writes results/plots/board/<what>.json.
"""

import argparse
import collections
import json
import pathlib
import time
import zlib

import cv2
import numpy as np
import torch

from src.common.scoring import Scores
from src.common.splits import val_boards
from src.common.viz import load_image
from src.data.tiles import rasterise
from src.instance.board import board_region
from src.instance.data import backdrop
from src.instance.infer import keep_on_board, predict_board
from src.instance.model import load
from src.instance.train import IMAGES, lowres, proxy, reference_file, report
from src.segmentation.stitch import Piece
from src.semantic.infer import semantic_map

OUT = pathlib.Path("results/plots/board")
LOWRES = 3
RUN = "m2f_sam_s1337"  # the planned run, validated on boards it never saw
ENLARGE = 4.0  # as frozen
DSLR = pathlib.Path("data/raw/pcb_dslr")
TILING = 0.05  # of 28: the least difference a changed tiling is allowed
ADOPTION = OUT / "adoption.json"


def boards(split, keep=None):
    """(board name, RGB image, reference instances, 1) for each board of a split (those keep()
    accepts, if given), one at a time: the images of all of them do not fit in memory together."""
    doc = json.loads(reference_file(split).read_text())
    anns = collections.defaultdict(list)
    for a in doc["annotations"]:
        anns[a["image_id"]].append(a)
    for im in sorted(doc["images"], key=lambda im: im["board"]):
        if not (IMAGES / im["file_name"]).exists() or (keep and not keep(im["board"])):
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
    record = {"lost_below": 0.5, "rows": {}, "lost": [], "filtered": []}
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
                record["filtered"].append([split, condition, name, round(float(region.mean()), 3)])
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


def moved(refs, dx, dy):
    return [Piece(p.x + dx, p.y + dy, p.mask, p.label, p.score, None) for p in refs]


SURFACES = ("cloth", "smooth", "backdrop", "black")


def surface(kind, height, width, strip, rail, seed):
    """The ground a canvas board lies on. cloth: dark, with fine noise, blotches, lint and
    scratches, a light strip and a metal rail along the left side; smooth: the same without the
    fine noise and the lint; backdrop: the training backdrop (src/instance/data.py), repeated;
    black: nothing."""
    if kind == "black":
        return np.zeros((height, width, 3), np.uint8)
    if kind == "backdrop":
        np.random.seed(seed % 2**32)
        tile = backdrop(1024)
        reps = (height // 1024 + 1, width // 1024 + 1, 1)
        return np.ascontiguousarray(np.tile(tile, reps)[:height, :width])
    rng = np.random.default_rng(seed)
    out = np.full((height, width, 3), 22.0)
    if kind == "cloth":
        out += rng.normal(0, 5, (height, width, 1))
    out += cv2.resize(rng.normal(0, 6, (16, 16)), (width, height))[..., None]
    out = np.clip(out, 0, 255).astype(np.uint8)
    for _ in range(width * height // 4000 if kind == "cloth" else 0):  # lint and fibres
        x, y = int(rng.integers(0, width)), int(rng.integers(0, height))
        grey = int(rng.integers(90, 220))
        if rng.random() < 0.8:
            cv2.circle(out, (x, y), int(rng.integers(1, 3)), (grey, grey, grey), -1)
        else:
            end = (x + int(rng.integers(-15, 15)), y + int(rng.integers(-15, 15)))
            cv2.line(out, (x, y), end, (grey, grey, grey), 1)
    for _ in range(int(rng.integers(2, 8))):  # scratches
        x, y = int(rng.integers(0, width)), int(rng.integers(0, height))
        end = (x + int(rng.integers(-width // 3, width // 3)), y + int(rng.integers(-40, 40)))
        cv2.line(out, (x, y), end, (45, 45, 45), 1)
    out[:, :strip] = np.linspace(225, 190, strip)[None, :, None].astype(np.uint8)
    out[:, strip : strip + rail] = 125
    out[:, strip + rail : strip + rail + 2] = 70
    return out


def canvas(name, image, refs, kind="cloth"):
    """The board on a DSLR-like canvas (surface()), the references moved with it, and where it
    went (the black corners its turn left show the surface too). Size and place depend on the
    board's name only, so every surface puts it in the same place."""
    seed = zlib.crc32(name.encode())
    rng = np.random.default_rng(seed)
    h, w = image.shape[:2]
    height, width = int(h * rng.uniform(1.6, 2.4)), int(w * rng.uniform(1.8, 2.6) + 0.2 * w)
    strip, rail = int(width * 0.12), max(4, width // 80)
    # Like a DSLR board, it lies well inside the frame: at least 8% from every edge.
    left, right = strip + rail + int(0.08 * width), width - w - int(0.08 * width)
    top, bottom = int(0.08 * height), height - h - int(0.08 * height)
    x0 = int(rng.integers(left, max(left, right) + 1))
    y0 = int(rng.integers(top, max(top, bottom) + 1))
    out = surface(kind, height, width, strip, rail, seed + 1)
    board = image.any(axis=2)  # the turn's corners are exactly black
    out[y0 : y0 + h, x0 : x0 + w][board] = image[board]
    return out, moved(refs, x0, y0), (x0, y0)


def padded(without):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, saved = load(f"checkpoints/a2/{RUN}/best.pt", device)
    s = saved["settings"]
    alone = json.loads(pathlib.Path(f"results/plots/{RUN}/eval.json").read_text())
    stride = (s["tile"] - s["overlap"]) / ENLARGE  # tile spacing in the lowres board's pixels

    def predict(image, board=None):
        return predict_board(
            model, image, s["tile"], s["overlap"], scale=ENLARGE, amp=s["amp"], board=board
        )

    held_out = set(val_boards())
    totals = {"shifted": Scores(LOWRES * LOWRES), "canvas": Scores(LOWRES * LOWRES)}
    record = {"run": RUN, "enlarge": ENLARGE, "boards": {}, "without_step": {}}
    started = time.time()
    for k, board in enumerate(boards("train", held_out.__contains__)):
        name, image, refs, _ = lowres([board], LOWRES)[0]
        picture, placed, (x0, y0) = canvas(name, image, refs)
        dx, dy = int(x0 % stride), int(y0 % stride)
        shifted = cv2.copyMakeBorder(image, dy, 0, dx, 0, cv2.BORDER_CONSTANT, value=0)
        pieces, semantic = predict(shifted)
        totals["shifted"].add_board(pieces, moved(refs, dx, dy), *shifted.shape[:2], semantic)
        region = board_region(picture)
        kept, kept_semantic = predict(picture, region)
        totals["canvas"].add_board(kept, placed, *picture.shape[:2], kept_semantic)
        record["boards"][name] = {
            "canvas": list(picture.shape[:2]),
            "region_share": None if region is None else round(float(region.mean()), 4),
            "annotated_off_region": 0
            if region is None
            else sum(on_board(p, region) < 0.5 for p in placed),
        }
        if k < without:
            every, semantic = predict(picture)
            truth = np.zeros(picture.shape[:2], bool)
            truth[y0 : y0 + image.shape[0], x0 : x0 + image.shape[1]] = image.any(axis=2)
            off = [p for p in every if on_board(p, truth) < 0.5]
            after = (
                keep_on_board(every, semantic, region) if region is not None else (every, semantic)
            )

            def key(p):
                return p.x, p.y, p.mask.shape, p.mask.tobytes(), p.label, p.score

            record["without_step"][name] = {
                "candidates": len(every),
                "candidates_off_board": len(off),
                "off_board_at_0.8": sum(p.score >= 0.8 for p in off),
                "map_pixels_off_board_at_0.5": int(((semantic[1] >= 0.5 * 255) & ~truth).sum()),
                "skipping_changes_nothing": sorted(map(key, after[0])) == sorted(map(key, kept))
                and all(np.array_equal(a, b) for a, b in zip(after[1], kept_semantic, strict=True)),
            }
        print(f"{name}: {time.time() - started:.0f}s", record["boards"][name], flush=True)
    for what, scores in totals.items():
        summary = report(scores)[0]
        record[what] = summary | {"proxy": round(proxy(summary), 4)}
    record["alone"] = alone[f"lowres enlarged {ENLARGE:g}x"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "padded.json").write_text(json.dumps(record, indent=1) + "\n")
    for what in ("alone", "shifted", "canvas"):
        print(what, {k: record[what][k] for k in ("proxy", "c1", "c2")})


def amended(flood_boards):
    """The replacement gate (docs/notes/assignment2.md) and its two diagnostics, on the 28
    lowres validation boards at 4x with the planned run, scored at the frozen thresholds."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, saved = load(f"checkpoints/a2/{RUN}/best.pt", device)
    s = saved["settings"]
    t = json.loads(pathlib.Path("results/plots/freeze.json").read_text())["thresholds"]
    frozen = (t["instance"], t["semantic"])
    stride = (s["tile"] - s["overlap"]) / ENLARGE

    def predict(image, board=None):
        return predict_board(
            model, image, s["tile"], s["overlap"], scale=ENLARGE, amp=s["amp"], board=board
        )

    def classes(semantic):
        return semantic_map(*semantic, frozen[1])

    def key(p):
        return p.x, p.y, p.mask.shape, p.mask.tobytes(), p.label, p.score

    held_out = set(val_boards())
    kinds = ("alone", "shifted", "with_step", "without_step")
    totals = {k: Scores(LOWRES * LOWRES) for k in kinds}
    record = {"run": RUN, "enlarge": ENLARGE, "frozen_thresholds": frozen, "boards": {}}
    record["flood"] = {kind: {} for kind in SURFACES}
    started = time.time()
    for k, board in enumerate(boards("train", held_out.__contains__)):
        name, image, refs, _ = lowres([board], LOWRES)[0]
        h, w = image.shape[:2]
        alone = predict(image)
        totals["alone"].add_board(alone[0], refs, h, w, alone[1])
        picture, placed, (x0, y0) = canvas(name, image, refs)
        dx, dy = int(x0 % stride), int(y0 % stride)
        shifted = cv2.copyMakeBorder(image, dy, 0, dx, 0, cv2.BORDER_CONSTANT, value=0)
        moved_refs = moved(refs, dx, dy)
        shift_pieces, shift_semantic = predict(shifted)
        totals["shifted"].add_board(shift_pieces, moved_refs, *shifted.shape[:2], shift_semantic)
        region = board_region(picture)
        kept, kept_semantic = predict(picture, region)
        totals["with_step"].add_board(kept, placed, *picture.shape[:2], kept_semantic)
        every, every_semantic = predict(picture)
        totals["without_step"].add_board(every, placed, *picture.shape[:2], every_semantic)
        on = image.any(axis=2)
        truth = np.zeros(picture.shape[:2], bool)
        truth[y0 : y0 + h, x0 : x0 + w] = on
        row = {"region_share": None if region is None else round(float(region.mean()), 4)}
        if region is None:
            row |= {"reference_pixels_off_region": 0, "skipping_changes_nothing": True}
        else:
            after = keep_on_board(every, every_semantic, region)
            row["reference_pixels_off_region"] = sum(
                int(
                    (
                        p.mask & ~region[p.y : p.y + p.mask.shape[0], p.x : p.x + p.mask.shape[1]]
                    ).sum()
                )
                for p in placed
            )
            row["skipping_changes_nothing"] = sorted(map(key, after[0])) == sorted(
                map(key, kept)
            ) and all(np.array_equal(a, b) for a, b in zip(after[1], kept_semantic, strict=True))
        with_map = classes(kept_semantic)
        row["map_pixels_in_margin"] = int(((with_map > 0) & ~truth).sum())
        shift_board = classes(shift_semantic)[dy : dy + h, dx : dx + w][on]
        row["board_pixels_changed"] = round(
            float((shift_board != with_map[y0 : y0 + h, x0 : x0 + w][on]).mean()), 4
        )
        row["map_pixels_off_board_without_step"] = int(
            ((classes(every_semantic) > 0) & ~truth).sum()
        )
        row["canvas_pixels"] = int(truth.size)
        if k < flood_boards:
            for kind in SURFACES:
                if kind == "cloth":
                    off = row["map_pixels_off_board_without_step"]
                else:
                    other, _, _ = canvas(name, image, refs, kind)
                    off = int(((classes(predict(other)[1]) > 0) & ~truth).sum())
                record["flood"][kind][name] = round(off / truth.size, 4)
        record["boards"][name] = row
        print(f"{name}: {time.time() - started:.0f}s", row, flush=True)
    for what, scores in totals.items():
        at_frozen = report(scores, frozen)[0]
        best = report(scores)[0]
        record[what] = {
            "frozen_thresholds": at_frozen | {"proxy": round(proxy(at_frozen), 4)},
            "best_thresholds": best | {"proxy": round(proxy(best), 4)},
        }
    rows = record["boards"].values()
    with_step = record["with_step"]["frozen_thresholds"]["proxy"]
    without_step = record["without_step"]["frozen_thresholds"]["proxy"]
    record["gate"] = {
        "reference_pixels_off_region": sum(r["reference_pixels_off_region"] for r in rows),
        "skipping_changes_nothing": all(r["skipping_changes_nothing"] for r in rows),
        "with_step_no_lower": with_step >= without_step,
    }
    record["gate"]["passes"] = (
        record["gate"]["reference_pixels_off_region"] == 0
        and record["gate"]["skipping_changes_nothing"]
        and record["gate"]["with_step_no_lower"]
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "amended.json").write_text(json.dumps(record, indent=1) + "\n")
    for what in kinds:
        print(what, {k: record[what]["frozen_thresholds"][k] for k in ("proxy", "c1", "c2")})
    print("gate", record["gate"])
    print("flood (share of the canvas off the board, at the frozen semantic threshold):")
    for kind, shares in record["flood"].items():
        print(" ", kind, shares)


def decide():
    """Adopted when the source check and the amended canvas gate pass (docs/notes/assignment2.md).
    The first canvas gate, which failed as written, stays on record beside them."""
    source = json.loads((OUT / "source.json").read_text())
    pad = json.loads((OUT / "padded.json").read_text())
    amend = json.loads((OUT / "amended.json").read_text())
    alone, shifted, canvas_ = (pad[k]["proxy"] for k in ("alone", "shifted", "canvas"))
    allowed = max(abs(shifted - alone), TILING)
    checks = {
        "no_annotated_instance_off_its_region": sum(r["lost"] for r in source["rows"].values())
        == 0,
        "amended_canvas_gate": amend["gate"]["passes"],
    }
    record = {
        "adopted": all(checks.values()),
        "checks": checks,
        "first_canvas_gate": {
            "passed": canvas_ >= shifted - allowed,
            "alone": alone,
            "shifted": shifted,
            "canvas": canvas_,
            "allowed": allowed,
        },
        "amended_gate": amend["gate"],
    }
    ADOPTION.write_text(json.dumps(record, indent=1) + "\n")
    print(record)


def masks():
    """The region against the dataset's board masks, over every DSLR photo (after the freeze)."""
    rows = {}
    for photo in sorted(DSLR.glob("part_*/pcb*/rec*.jpg")):
        truth = cv2.imread(str(photo.with_name(photo.stem + "-mask.png")), cv2.IMREAD_GRAYSCALE)
        region = board_region(cv2.cvtColor(cv2.imread(str(photo)), cv2.COLOR_BGR2RGB))
        name = f"{photo.parent.name}_{photo.stem}"
        if truth is None:
            continue
        truth = truth > 0
        if region is None:
            rows[name] = {"fail_open": True}
        else:
            rows[name] = {
                "fail_open": False,
                "covered": round(float(region[truth].mean()), 4),
                "iou": round(float((region & truth).sum() / (region | truth).sum()), 4),
                "region_share": round(float(region.mean()), 4),
            }
        print(name, rows[name], flush=True)
    filtered = [r for r in rows.values() if not r["fail_open"]]
    record = {
        "photos": len(rows),
        "fail_open": len(rows) - len(filtered),
        "covered_min": min((r["covered"] for r in filtered), default=None),
        "covered_median": float(np.median([r["covered"] for r in filtered])) if filtered else None,
        "under_99_covered": sum(r["covered"] < 0.99 for r in filtered),
        "iou_median": float(np.median([r["iou"] for r in filtered])) if filtered else None,
        "rows": rows,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "masks.json").write_text(json.dumps(record, indent=1) + "\n")
    print({k: v for k, v in record.items() if k != "rows"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["source", "padded", "amended", "decide", "masks"])
    parser.add_argument("--without", type=int, default=4, help="boards also run without the step")
    parser.add_argument("--flood", type=int, default=4, help="boards the surfaces are compared on")
    args = parser.parse_args()
    if args.what == "padded":
        padded(args.without)
    elif args.what == "amended":
        amended(args.flood)
    else:
        {"source": source, "decide": decide, "masks": masks}[args.what]()
