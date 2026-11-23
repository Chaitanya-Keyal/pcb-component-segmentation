"""What the two standalone inference scripts do with a frozen checkpoint.

    python inference_instance.py --input PHOTO_OR_FOLDER ... --checkpoint CKPT --out FOLDER
        [--gradcam] [--layer NAME]

inference_semantic.py and inference_instance.py are this module, the code it calls and the
rendering and Grad-CAM code, put together by scripts/build_inference.py, so that the standalone
files predict what was validated.

Every photo found under --input is predicted as the checkpoint was frozen (scripts/a2_freeze.py):
enlarged, cut into overlapping tiles, each tile predicted, the pieces stitched and mapped back to
the photo's pixels (src/instance/infer.py). The thresholds frozen beside the weights then give
the answers:
- semantic (Question 1): each pixel keeps its best class where that class's score passes the
  semantic threshold, and is background (0) elsewhere, which also stands for "not sure";
- instance (Question 2): the candidates scoring at least the instance threshold, numbered 1, 2,
  ... from the highest score.
src/common/render.py draws and writes each board's files and run_manifest.json; summary.json
adds each board's classes with their size or count and mean score. A board's id is its file
name, with its folders' names in front where two photos share a name (pcb3/rec1.jpg ->
pcb3_rec1).

--gradcam adds each board's Grad-CAM map (src/common/gradcam.py) at --layer: for Question 1, of
the class covering most of the photo, on every tile that shows it; for Question 2, of its
INSTANCES highest-scored instances, each on the tile and query that predicted it. The tiles'
maps are put together in the enlarged photo (where tiles overlap, the larger value), brought
back to the photo's size and normalised once per board.
"""

import argparse
import datetime
import json
import pathlib
import sys
import time

import cv2
import numpy as np
import torch

from src.common.gradcam import grad_cam, heatmap_overlay, instance_score, normalize, semantic_score
from src.common.render import instance_canvas, run_manifest, save_board, semantic_canvas
from src.common.scoring import paint
from src.common.taxonomy import ABBREVS, NAMES, NUM_CLASSES
from src.data.tiles import cut_tile, tile_grid
from src.instance.board import board_region
from src.instance.infer import normalize_images, predict_board
from src.instance.model import load
from src.semantic.infer import semantic_map

PHOTOS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
LAYER = "model.pixel_level_module.decoder.mask_projection"  # the features masks are read from
INSTANCES = 5  # explained per board; Q2(c) asks for five instances over three boards at least


def find_photos(paths):
    """The photos named and every photo under the folders named, in order, each once. In a
    folder, `<name>-mask.png` is not a photo: the DSLR set keeps each photo's board mask beside
    it (rec1.jpg, rec1-mask.png)."""
    found, seen = [], set()
    for path in map(pathlib.Path, paths):
        if path.is_dir():
            here = sorted(
                p
                for p in path.rglob("*")
                if p.suffix.lower() in PHOTOS and not p.stem.endswith("-mask")
            )
        elif path.is_file() and path.suffix.lower() in PHOTOS:
            here = [path]
        else:
            raise SystemExit(f"{path}: neither a photo nor a folder")
        for p in here:
            if p.resolve() not in seen:
                seen.add(p.resolve())
                found.append(p)
    if not found:
        raise SystemExit(f"no photos in {' '.join(paths)}")
    return found


def board_ids(photos):
    """One id per photo: its file name without the suffix, with as many of its folders' names
    in front as it takes to tell it from the other photos of that name."""
    parts = [p.with_suffix("").parts for p in photos]
    depth = [1] * len(photos)
    while True:
        ids = ["_".join(q[-d:]) for q, d in zip(parts, depth, strict=True)]
        clash = [k for k, i in enumerate(ids) if ids.count(i) > 1]
        if not clash:
            return ids
        if all(depth[k] >= len(parts[k]) for k in clash):
            raise SystemExit(f"two photos at {ids[clash[0]]}")
        for k in clash:
            depth[k] = min(depth[k] + 1, len(parts[k]))


def instances_of(pieces, threshold):
    """The pieces kept (score at least threshold), highest first, and the same as instances in
    render.py's form, numbered 1, 2, ... in that order."""
    kept = sorted((p for p in pieces if p.score >= threshold), key=lambda p: -p.score)
    instances = []
    for k, p in enumerate(kept, 1):
        # the box is the mask's own extent (mapping back from the enlarged photo can leave an
        # empty row or column at the edge of a piece)
        rows, cols = np.flatnonzero(p.mask.any(axis=1)), np.flatnonzero(p.mask.any(axis=0))
        mask = p.mask[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
        box = [p.x + int(cols[0]), p.y + int(rows[0]), mask.shape[1], mask.shape[0]]
        instances.append(
            {"id": k, "class_id": p.label, "score": round(p.score, 4), "box": box, "mask": mask}
        )
    return kept, instances


def semantic_of(pieces, pair, frozen):
    """The map (0 background, 1-25 the class) and each pixel's score in [0, 1], as frozen: from
    the model's own semantic pair, or painted from the instances."""
    threshold = frozen["thresholds"]["semantic"]
    if frozen["inference"]["semantic_from"] == "instances":
        return paint([p for p in pieces if p.score >= threshold], *pair[0].shape)
    return semantic_map(*pair, threshold), pair[1] / 255


def classes_of(labels, scores, instances):
    """{class id: (how much, mean score)} over the classes present, most first: pixels of the
    map, or instances."""
    if instances is not None:
        found = {}
        for i in instances:
            found.setdefault(i["class_id"], []).append(i["score"])
        totals = {c: (len(s), float(np.mean(s))) for c, s in found.items()}
    else:
        pixels = np.bincount(labels.ravel(), minlength=NUM_CLASSES + 1)
        sums = np.bincount(labels.ravel(), weights=scores.ravel(), minlength=NUM_CLASSES + 1)
        totals = {
            c: (int(pixels[c]), float(sums[c] / pixels[c]))
            for c in range(1, NUM_CLASSES + 1)
            if pixels[c]
        }
    return dict(sorted(totals.items(), key=lambda item: -item[1][0]))


def legend(classes, area, instances):
    """The legend's rows: a class's share of the photo (area: its pixels) or its instances."""
    rows = []
    for c, (n, score) in classes.items():
        what = f"{n}" if instances is not None else f"{100 * n / area:.2f}% of the photo"
        rows.append((c, f"{ABBREVS[c - 1]}  {NAMES[c - 1]}  {what} (mean score {score:.2f})"))
    return rows


def class_mean(c, region):
    """A Grad-CAM score for class c on one tile: its semantic score averaged over where c is
    predicted in the tile (region, tile-sized). An average, not a sum, so a tile that shows more
    of the class does not outweigh the rest and the stitched map has no seams."""

    def score_fn(outputs):
        h, w = outputs.masks_queries_logits.shape[-2:]
        small = cv2.resize(region.astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA) > 0
        return semantic_score(c, small)(outputs) / max(1, int(small.sum()))

    score_fn.class_id = c
    return score_fn


def gradcam_record(targets, task, layer):
    """What a board's Grad-CAM map explains, for summary.json: the hooked layer, the score, and the
    target (Question 1: the class; Question 2: each instance with the tile and query that
    predicted it, in the enlarged photo's pixels)."""
    if task == "semantic":
        return {
            "layer": layer,
            "score": "the class's semantic evidence, averaged over where it is predicted in each "
            "tile; tiles blended across their overlap",
            "class": [ABBREVS[c - 1] for c in targets],
        }
    return {
        "layer": layer,
        "score": "the query's logit for the instance's class plus the mean of its mask logits "
        "over its own mask, on the tile that predicted it",
        "instances": [
            {
                "id": k,
                "class": ABBREVS[p.label - 1],
                "score": round(p.score, 4),
                "tile": [int(p.origin[0]), int(p.origin[1])],
                "query": int(p.origin[2]),
            }
            for k, p in enumerate(targets, 1)
        ],
    }


def explain(model, image, labels, kept, frozen, layer, task):
    """The board's Grad-CAM map in [0, 1] at the photo's size, and what it explains: [the
    class] for Question 1, the pieces of the instances for Question 2."""
    f = frozen["inference"]
    e, tile = f["enlarge"], f["tile"]
    height, width = image.shape[:2]
    big = image
    if e != 1.0:  # exactly as predict_board enlarges it
        size = (round(width * e), round(height * e))
        big = cv2.resize(image, size, interpolation=cv2.INTER_AREA if e < 1 else cv2.INTER_LINEAR)
    cam = np.zeros(big.shape[:2], np.float32)
    weight = np.zeros(big.shape[:2], np.float32)
    # Question 1's map is one map cut into tiles: blended with weights that rise across the
    # overlap, so neighbouring tiles meet without a seam. Question 2's maps are separate
    # instances: the largest value is kept where they overlap.
    ramp = np.minimum(np.arange(1, tile + 1), np.arange(tile, 0, -1)).clip(max=f["overlap"])
    window = np.outer(ramp, ramp).astype(np.float32) / f["overlap"] ** 2
    device = next(model.parameters()).device

    def add(x0, y0, score_fn):
        pixels = torch.from_numpy(cut_tile(big, x0, y0, tile).copy()).permute(2, 0, 1)[None]
        part = cam[y0 : y0 + tile, x0 : x0 + tile]
        here = grad_cam(model, layer, normalize_images(pixels.to(device)), score_fn)
        here = here[: part.shape[0], : part.shape[1]]
        if task == "semantic":
            w = window[: part.shape[0], : part.shape[1]]
            part += w * here
            weight[y0 : y0 + tile, x0 : x0 + tile] += w
        else:
            np.maximum(part, here, out=part)

    if task == "semantic":
        pixels = np.bincount(labels.ravel(), minlength=NUM_CLASSES + 1)
        pixels[0] = 0
        targets = [int(pixels.argmax())] if pixels.any() else []
        for c in targets:
            where = (labels == c).astype(np.uint8)
            if e != 1.0:
                where = cv2.resize(where, big.shape[1::-1], interpolation=cv2.INTER_NEAREST)
            for x0, y0 in tile_grid(big.shape[1], big.shape[0], tile, f["overlap"]):
                region = cut_tile(where, x0, y0, tile) > 0
                if region.any():
                    add(x0, y0, class_mean(c, region))
    else:
        targets = kept[:INSTANCES]
        for p in targets:
            x0, y0, query = p.origin
            add(x0, y0, instance_score(query, p.label))
    if task == "semantic":
        cam = np.divide(cam, weight, out=np.zeros_like(cam), where=weight > 0)
    if e != 1.0:
        cam = cv2.resize(cam, (width, height), interpolation=cv2.INTER_AREA)
    return normalize(cam), targets


def explained(image, cam, targets, task, layer):
    """The Grad-CAM picture: the map on the photo, with what it explains written on it."""
    out = heatmap_overlay(image, cam)
    size = max(image.shape[:2]) / 1600  # text that stays readable once the picture is shrunk
    thick = max(1, round(2 * size))

    def text(words, x, y):
        cv2.putText(out, words, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), thick)

    if task == "semantic":
        for c in targets:
            text(f"Grad-CAM: {NAMES[c - 1]} ({ABBREVS[c - 1]}) at {layer}", 20, round(50 * size))
    else:
        # A number at each box, and what the numbers are in one line: labels of neighbouring
        # small parts would cover each other.
        for k, p in enumerate(targets, 1):
            corner = (p.x + p.mask.shape[1], p.y + p.mask.shape[0])
            cv2.rectangle(out, (p.x, p.y), corner, (255, 255, 255), thick)
            text(str(k), p.x, max(p.y - round(8 * size), round(40 * size)))
        what = "  ".join(
            f"{k} {ABBREVS[p.label - 1]} {p.score:.2f}" for k, p in enumerate(targets, 1)
        )
        text(f"Grad-CAM at {layer}: {what}", 20, round(50 * size))
    return out


def run(task, photos, checkpoint, out, gradcam=False, layer=LAYER, device="cpu", command=""):
    """Predict every photo, write each board's files, summary.json and run_manifest.json."""
    model, frozen = load(checkpoint, device)
    f, thresholds = frozen["inference"], frozen["thresholds"]
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    started = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    boards, summary = [], {}
    for path, board_id in zip(photos, board_ids(photos), strict=True):
        image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        began = time.time()
        when = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
        board = board_region(image, f["board"]) if f.get("board") else None
        pieces, pair = predict_board(
            model,
            image,
            f["tile"],
            f["overlap"],
            f["merge_iou"],
            f["enlarge"],
            amp=f["amp"],
            nms=f["nms"],
            min_score=f["min_score"],
            board=board,
        )
        kept, instances = instances_of(pieces, thresholds["instance"])
        labels, scores = semantic_of(pieces, pair, frozen)
        if task == "semantic":
            canvas, given = semantic_canvas(labels), None
        else:
            canvas, given = instance_canvas(*image.shape[:2], instances), instances
        classes = classes_of(labels, scores, given)
        picture, explained_what = None, None
        if gradcam:
            cam, targets = explain(model, image, labels, kept, frozen, layer, task)
            picture = explained(image, cam, targets, task, layer)
            explained_what = gradcam_record(targets, task, layer)
        rows = legend(classes, labels.size, given)
        save_board(out, board_id, image, canvas, rows, gradcam=picture, instances=given)
        height, width = image.shape[:2]
        boards.append(
            {
                "board_id": board_id,
                "file": str(path),
                "height": height,
                "width": width,
                "board_share": None if board is None else round(float(board.mean()), 4),
                "started": when,
            }
        )
        summary[board_id] = {
            "seconds": round(time.time() - began, 1),
            "classes": {
                ABBREVS[c - 1]: {
                    "pixels" if given is None else "instances": n,
                    "mean_score": round(s, 4),
                }
                for c, (n, s) in classes.items()
            },
        }
        if explained_what:
            summary[board_id]["gradcam"] = explained_what
        print(f"{board_id}: {len(classes)} classes, {summary[board_id]['seconds']}s", flush=True)
    finished = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    threshold = thresholds["semantic" if task == "semantic" else "instance"]
    manifest = run_manifest(boards, str(checkpoint), threshold, command, started, finished)
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main(task):
    parser = argparse.ArgumentParser(
        description=f"The frozen model's {task} segmentation of PCB photos (Question "
        f"{1 if task == 'semantic' else 2}): the four images per board"
        + ("" if task == "semantic" else " and its instances")
        + ", and run_manifest.json."
    )
    parser.add_argument("--input", nargs="+", required=True, help="photos, or folders of photos")
    parser.add_argument("--checkpoint", required=True, help=f"best_{task}.ckpt")
    parser.add_argument("--out", required=True, help="the folder the outputs go to")
    parser.add_argument("--gradcam", action="store_true", help="also each board's Grad-CAM map")
    parser.add_argument("--layer", default=LAYER, help="the layer Grad-CAM reads")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    photos = find_photos(args.input)
    command = " ".join([pathlib.Path(sys.argv[0]).name, *sys.argv[1:]])
    run(task, photos, args.checkpoint, args.out, args.gradcam, args.layer, args.device, command)
