"""Train the compact Mask2Former on the source tiles; score it on whole source boards.

    python -m src.instance.train --name m2f
    python -m src.instance.train --name m2f_points --set match=points --set loss=points
    python -m src.instance.train --probe      # a few timed steps of everything, on 2 boards; its
                                              # stats go to a temporary folder

Settings: instance.model and instance.train in config.yml, then --set overrides (keys of
either). A run is named <name>_s<seed>:
    checkpoints/a2/<run>/last.pt   every epoch, so a stopped job resumes; deleted once logged
    checkpoints/a2/<run>/best.pt   the averaged (EMA) weights of the validated epoch with the
                                   highest 12 C1 + 16 C2, the benchmark marks' weights
    results/plots/<run>/           loss and threshold plots, and the resolved settings
and one row each goes to instance_stats.json and semantic_stats.json.

Every score comes from whole boards (tiled, predicted, stitched; infer.py) against one fixed
reference, so runs compare fairly: the boards' annotations with SAM's masks when they exist
(scripts/sam_masks.py: the shapes the grading reference has), else as annotated. Each board is
scored twice: as it is ("sharp"), and the way a DSLR photo shows a board ("lowres"): lying at an
angle on a dark surface and lowres_factor times coarser (the DSLR photos are about 3x coarser
than the sources). The board and its reference masks are turned and shrunk, and the model
predicts the small board the way it will predict a DSLR photo, enlarged by `enlarge`. The
checkpoint is chosen by the mean of the two; the thresholds on lowres, the condition the model
will be used in. The official source test
boards are scored once at the end, for reporting only: no run trains on them and nothing is
chosen on them.

With --set final=true the run trains on every official train board, stops at stop_epoch and
keeps the thresholds given, all taken from a validated run.
"""

import argparse
import collections
import copy
import json
import math
import os
import pathlib
import random
import shutil
import tempfile
import time
import zlib

import cv2
import numpy as np
import torch
import yaml

from src.common import plots, stats
from src.common.scoring import INSTANCE_THRESHOLDS, SEMANTIC_THRESHOLDS, SIZES, Scores
from src.common.splits import val_boards
from src.common.taxonomy import ABBREVS, NUM_CLASSES
from src.common.viz import load_image
from src.data.tiles import rasterise, tile_grid
from src.instance.data import Tiles, collate, colour, move_patch, worker_setup
from src.instance.infer import normalize_images, predict_board
from src.instance.loss import Criterion, decoder_layers
from src.instance.model import build, count_params, train_mode
from src.segmentation.stitch import Piece

INTERIM = pathlib.Path("data/interim")
IMAGES = pathlib.Path("data/raw/graphpcb/GraphPCB")
TILES = pathlib.Path(os.environ.get("TILES", INTERIM / "tiles" / "train"))
INSTANCE_STATS, SEMANTIC_STATS = (
    pathlib.Path("instance_stats.json"),
    pathlib.Path("semantic_stats.json"),
)
MASK_FILES = {"source": "annotations.json", "sam": "annotations_sam.json"}
MASK_FILES |= {"samall": "annotations_samall.json", "teacher": "annotations_teacher.json"}
LABELS = {  # what a run's labels are (data_source in the stats files)
    "source": "Graph-F: its own masks; Graph-W: its boxes as masks",
    "sam": "SAM's mask of every component's box, where it passes the check",
    "samall": "SAM's mask of every component's box where it fits the box, else the box",
    "teacher": "the instances of our own YOLO26-L + SAM teacher copies on the sharp training"
    " boards, each board labelled by a copy not trained on it (scripts/a2_teacher.py)",
}
TEACHERS = {  # teacher_version: the teacher whose outputs a run was trained on
    "teacher": "our copy: Ultralytics YOLO26-L from COCO weights, 50 epochs on the source"
    " training tiles, + SAM ViT-H on its boxes at confidence 0.25; never the instructor's",
}
# The benchmark marks' weights (Sec. 6): B1 = 12 for C1, B2 = 16 for C2.
WEIGHTS_C1_C2 = (12, 16)


def settings(overrides):
    cfg = yaml.safe_load(pathlib.Path("config.yml").read_text())
    s = {**cfg["instance"]["model"], **cfg["instance"]["train"]}
    s["tile"], s["overlap"] = (
        cfg["segmentation"]["tiling"]["tile"],
        cfg["segmentation"]["tiling"]["overlap"],
    )
    for item in overrides:
        key, value = item.split("=", 1)
        if key not in s:
            raise SystemExit(f"unknown setting {key!r}; known: {sorted(s)}")
        s[key] = yaml.safe_load(value)
    return s, cfg["project"]["seed"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="m2f", help="run name, before the seed")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--probe", action="store_true", help="a few timed steps of everything")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def reference_file(split, sam=True):
    """The board-level annotations every run is scored against (see the module docstring), or
    with sam=False the annotations as they are."""
    with_sam = INTERIM / f"combined_{split}_sam.json"
    return with_sam if sam and with_sam.exists() else INTERIM / f"combined_{split}.json"


def load_boards(split, keep, smallest=None, sam=True):
    """[(board name, RGB image, reference instances, 1)] for the boards kept whose image is on
    disk; with smallest, only that many, the smallest ones (the probe). The last item is the
    source-board pixels one pixel stands for (see lowres())."""
    doc = json.loads(reference_file(split, sam).read_text())
    anns = collections.defaultdict(list)
    for a in doc["annotations"]:
        anns[a["image_id"]].append(a)
    images = [
        im
        for im in sorted(doc["images"], key=lambda im: im["board"])
        if keep(im["board"]) and (IMAGES / im["file_name"]).exists()
    ]
    if smallest:
        images = sorted(images, key=lambda im: im["width"] * im["height"])[:smallest]
    boards = []
    for im in images:
        refs = []
        for a in anns[im["id"]]:
            m = rasterise(a)
            refs.append(Piece(m.x, m.y, m.mask, a["category_id"], 1.0, None))
        boards.append((im["board"], load_image(IMAGES / im["file_name"]), refs, 1))
    return boards


def shrink_piece(p, k, height, width):
    """A reference mask on a board shrunk k times: the small pixels it covers at least half of,
    or None if there are none."""
    x0, y0 = p.x // k, p.y // k
    x1, y1 = -(-(p.x + p.mask.shape[1]) // k), -(-(p.y + p.mask.shape[0]) // k)
    canvas = np.zeros(((y1 - y0) * k, (x1 - x0) * k), np.float32)
    canvas[p.y - y0 * k :, p.x - x0 * k :][: p.mask.shape[0], : p.mask.shape[1]] = p.mask
    small = canvas.reshape(y1 - y0, k, x1 - x0, k).mean((1, 3)) >= 0.5
    small = small[: height - y0, : width - x0]
    rows, cols = np.flatnonzero(small.any(axis=1)), np.flatnonzero(small.any(axis=0))
    if not len(rows):
        return None
    mask = small[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    return Piece(x0 + int(cols[0]), y0 + int(rows[0]), mask, p.label, p.score, None)


def turn_piece(p, matrix, width, height):
    """A reference mask moved by the 2 x 3 `matrix` into a width x height frame, or None if
    nothing of it is left."""
    moved = move_patch(p.mask, p.x, p.y, matrix, width, height)
    if moved is None:
        return None
    x, y, mask = moved[0], moved[1], moved[2] >= 0.5
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if not len(rows):
        return None
    mask = mask[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    return Piece(x + int(cols[0]), y + int(rows[0]), mask, p.label, p.score, None)


def lowres(boards, k):
    """The boards the way the DSLR photos show theirs: lying at an angle (set by the board's
    name, so it never changes) on a black surface, and k times coarser. Images and reference
    masks are turned at full resolution, then block-averaged."""
    out = []
    for name, image, refs, _ in boards:
        h, w = image.shape[:2]
        turn = cv2.getRotationMatrix2D((w / 2, h / 2), zlib.crc32(name.encode()) % 360, 1.0)
        cos, sin = abs(turn[0, 0]), abs(turn[0, 1])
        width, height = math.ceil(w * cos + h * sin), math.ceil(w * sin + h * cos)
        turn[:, 2] += (width - w) / 2, (height - h) / 2
        image = cv2.warpAffine(image, turn, (width, height), flags=cv2.INTER_LINEAR)
        h, w = height // k, width // k
        small = cv2.resize(image[: h * k, : w * k], (w, h), interpolation=cv2.INTER_AREA)
        small_refs = []
        for r in refs:
            q = turn_piece(r, turn, width, height)
            q = q and shrink_piece(q, k, h, w)
            if q is not None:
                small_refs.append(q)
        out.append((name, small, small_refs, k * k))
    return out


def evaluate(model, boards, s, enlarge=1.0, painted=False):
    """Sec. 6 scores of the model on whole boards (each predicted enlarged by `enlarge`), the
    seconds spent predicting (tiling and stitching included, scoring not), and the tiles
    predicted. painted: score the semantic map painted from the instances instead of the
    model's own."""
    scores, seconds, tiles = Scores(boards[0][3] if boards else 1), 0.0, 0
    for _, image, refs, _ in boards:
        height, width = image.shape[:2]
        started = time.time()
        pieces, semantic = predict_board(
            model, image, s["tile"], s["overlap"], scale=enlarge, amp=s["amp"], nms=s["nms"]
        )
        seconds += time.time() - started
        scores.add_board(pieces, refs, height, width, None if painted else semantic)
        tiles += len(
            tile_grid(round(width * enlarge), round(height * enlarge), s["tile"], s["overlap"])
        )
    return scores, seconds, tiles


def proxy(summary):
    """The benchmark marks' weighting of C1 and C2."""
    return WEIGHTS_C1_C2[0] * summary["c1"] + WEIGHTS_C1_C2[1] * summary["c2"]


def validation_score(model, sharp, lowres, s):
    """What the checkpoint is chosen by, the proxy's mean over the sharp and lowres boards, and
    the two proxies it is the mean of."""
    a = proxy(evaluate(model, sharp, s)[0].summary())
    b = proxy(evaluate(model, lowres, s, s["enlarge"])[0].summary())
    return (a + b) / 2, {"sharp": round(a, 4), "lowres": round(b, 4)}


def save(obj, path):
    """torch.save through a temporary file: a job stopped while writing leaves the old file."""
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def param_groups(model, s):
    """AdamW groups as Mask2Former trains: the backbone at backbone_lr x lr, and no weight decay
    on norms, biases and embeddings (the queries and level embeddings)."""
    groups = collections.defaultdict(list)
    for name, p in model.named_parameters():
        if p.requires_grad:
            no_decay = p.ndim == 1 or "embed" in name or "queries_features" in name
            groups[("._backbone." in name, no_decay)].append(p)
    return [
        {
            "params": params,
            "lr": s["lr"] * (s["backbone_lr"] if backbone else 1.0),
            "weight_decay": 0.0 if no_decay else s["weight_decay"],
        }
        for (backbone, no_decay), params in groups.items()
    ]


def warmup_poly(warmup, total):
    """Linear warmup, then Mask2Former's poly decay: lr x (1 - step / total) ^ 0.9."""

    def factor(step):
        return min(1.0, (step + 1) / warmup) * max(0.0, 1 - step / total) ** 0.9

    return factor


class EMA:
    """An exponential moving average of the weights, the model that is evaluated and kept. The
    decay ramps up over the first few thousand steps, so early weights fade quickly."""

    def __init__(self, model, decay):
        self.module = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay, self.updates = decay, 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = self.decay * (1 - math.exp(-self.updates / 2000))
        for e, m in zip(
            self.module.state_dict().values(), model.state_dict().values(), strict=True
        ):
            if e.dtype.is_floating_point:
                e.mul_(d).add_(m.detach(), alpha=1 - d)
            else:
                e.copy_(m)


def train_epoch(model, ema, criterion, loader, optimizer, scheduler, s, device, max_steps=None):
    """One pass over the training tiles: the mean weighted loss, the final layer's terms, and
    the seconds spent waiting for data versus computing."""
    train_mode(model)
    amp = s["amp"] and device.type == "cuda"
    sums, steps, wait, busy = collections.Counter(), 0, 0.0, 0.0
    tick = time.time()
    for images, targets in loader:
        started = time.time()
        wait += started - tick
        images = colour(images.to(device, non_blocking=True).float() / 255)
        targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            out = model(pixel_values=normalize_images(images), output_auxiliary_logits=True)
        loss, terms = criterion(decoder_layers(out), targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), s["clip_norm"])
        optimizer.step()
        scheduler.step()
        ema.update(model)
        sums["loss"] += loss.item()
        for k in ("loss_cross_entropy", "loss_mask", "loss_dice"):
            sums[k] += terms[k].item()
        steps += 1
        tick = time.time()
        busy += tick - started
        if max_steps and steps == max_steps:
            break
    return {k: v / steps for k, v in sums.items()}, wait, busy


@torch.no_grad()
def val_loss(model, criterion, loader, device, amp, max_steps=None):
    model.eval()
    amp = amp and device.type == "cuda"
    total, steps = 0.0, 0
    for images, targets in loader:
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        images = images.to(device).float() / 255
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            out = model(pixel_values=normalize_images(images), output_auxiliary_logits=True)
        total += criterion(decoder_layers(out), targets)[0].item()
        steps += 1
        if max_steps and steps == max_steps:
            break
    return total / max(steps, 1)


def make_loaders(s, held_out, device, workers):
    masks = TILES / MASK_FILES[s["masks"]]
    made = INTERIM / "tiles" / "train" / masks.name  # a label file made after the tiles were staged
    if not masks.exists() and made.exists():
        shutil.copyfile(made, masks)
    if not masks.exists():
        raise SystemExit(f"{masks} is missing (masks={s['masks']})")
    train_set = Tiles(
        TILES,
        masks.name,
        lambda b: b not in held_out,
        True,
        s["crop"],
        s["scale_range"],
        s["rotate"],
        s["degrade"],
    )
    args = {
        "batch_size": s["batch_size"],
        "num_workers": workers,
        "collate_fn": collate,
        "pin_memory": device.type == "cuda",
        "worker_init_fn": worker_setup,
        "persistent_workers": workers > 0,
    }
    if s["repeat_threshold"] > 0:
        # As many draws per epoch as a plain shuffle, so only the mix changes.
        weights = train_set.repeat_factors(s["repeat_threshold"])
        args["sampler"] = torch.utils.data.WeightedRandomSampler(weights, len(train_set))
    else:
        args["shuffle"] = True
    train_loader = torch.utils.data.DataLoader(train_set, drop_last=True, **args)
    if not held_out:
        return train_loader, None
    args.pop("sampler", None)
    args.pop("shuffle", None)
    val_set = Tiles(TILES, masks.name, lambda b: b in held_out)
    return train_loader, torch.utils.data.DataLoader(val_set, **args)


def per_class(summary_curves, index):
    """{class: values} at one threshold index, for the classes with any reference or prediction."""
    out = {}
    for c, ab in enumerate(ABBREVS):
        row = {k: summary_curves[k][index][c] for k in summary_curves}
        if any(row.values()):
            out[ab] = {k: round(float(v), 4) for k, v in row.items()}
    return out


def report(scores, thresholds=None):
    """The rounded Sec. 6 summary, the curves and the per-class tables at the chosen thresholds
    (chosen on these boards, or given)."""
    summary = scores.summary()
    ins, sem = scores.instance(), scores.semantic()
    if thresholds:  # a final run, or the held-out test boards: thresholds come from validation
        i = int(np.argmin(np.abs(INSTANCE_THRESHOLDS - thresholds[0])))
        j = int(np.argmin(np.abs(SEMANTIC_THRESHOLDS - thresholds[1])))
        summary.update(
            instance_threshold=float(INSTANCE_THRESHOLDS[i]),
            f1_inst=float(ins["f1"][i]),
            precision_inst=float(ins["precision"][i]),
            recall_inst=float(ins["recall"][i]),
            mean_iou_matched=float(ins["mean_iou_matched"][i]),
            mean_dice_matched=float(ins["mean_dice_matched"][i]),
            c2=0.75 * float(ins["f1"][i]) + 0.25 * ins["ap50"],
            semantic_threshold=float(SEMANTIC_THRESHOLDS[j]),
            f1_sem=float(sem["f1_macro"][j]),
            miou=float(sem["miou"][j]),
            c1=0.75 * float(sem["f1_macro"][j]) + 0.25 * float(sem["miou"][j]),
        )
    i = int(np.argmin(np.abs(INSTANCE_THRESHOLDS - summary["instance_threshold"])))
    j = int(np.argmin(np.abs(SEMANTIC_THRESHOLDS - summary["semantic_threshold"])))
    instance = {
        "c2": summary["c2"],
        "f1": summary["f1_inst"],
        "precision": summary["precision_inst"],
        "recall": summary["recall_inst"],
        "ap50": summary["ap50"],
        "map": summary["map"],
        "mean_iou_matched": summary["mean_iou_matched"],
        "mean_dice_matched": summary["mean_dice_matched"],
        "recall_by_size": {
            name: {
                "recall": round(float(ins["recall_by_size"][i][k]), 4),
                "reference": int(ins["ref_by_size"][k]),
            }
            for k, name in enumerate(SIZES)
        },
        "threshold": summary["instance_threshold"],
        "per_class": per_class(
            {
                "precision": ins["per_class_precision"],
                "recall": ins["per_class_recall"],
                "f1": ins["per_class_f1"],
                "predicted": ins["per_class_pred"],
                "reference": np.broadcast_to(ins["per_class_ref"], ins["per_class_pred"].shape),
            },
            i,
        ),
        "curves": {
            k: ins[k].round(4).tolist() for k in ("thresholds", "f1", "precision", "recall")
        },
    }
    semantic = {
        "c1": summary["c1"],
        "f1_macro": summary["f1_sem"],
        "miou": summary["miou"],
        "threshold": summary["semantic_threshold"],
        "classes_scored": sem["classes"].tolist(),
        "per_class": per_class(
            {
                "precision": sem["precision"],
                "recall": sem["recall"],
                "f1": sem["f1"],
                "iou": sem["iou"],
                "support_px": np.broadcast_to(sem["support"], sem["f1"].shape),
            },
            j,
        ),
        "curves": {
            "thresholds": sem["thresholds"].tolist(),
            **{k: sem[k].round(4).tolist() for k in ("p_macro", "r_macro", "f1_macro", "miou")},
        },
    }
    rounded = {k: round(v, 4) if isinstance(v, float) else v for k, v in summary.items()}
    return rounded, instance, semantic


def write_plots(out_dir, run, state, val_parts):
    """The loss per epoch and, for a validated run, the scores over the thresholds."""
    plots.loss_curves(
        {"train": state["train_loss"]} | ({"val": state["val_loss"]} if state["val_loss"] else {}),
        out_dir / "loss.png",
        f"{run}: loss (all decoder layers, weighted)",
    )
    if val_parts is None:
        return
    instance, semantic = val_parts
    c = instance["curves"]
    plots.lines(
        c["thresholds"],
        {"Precision": c["precision"], "Recall": c["recall"], "F1": c["f1"]},
        instance["threshold"],
        out_dir / "instance_threshold.png",
        f"{run}: instance P, R, F1 (IoU 0.5), source val, lowres",
    )
    c = semantic["curves"]
    plots.lines(
        c["thresholds"],
        {"Precision": c["p_macro"], "Recall": c["r_macro"], "F1": c["f1_macro"], "mIoU": c["miou"]},
        semantic["threshold"],
        out_dir / "semantic_threshold.png",
        f"{run}: semantic macro P, R, F1 and mIoU, source val, lowres",
    )


def main():
    args = parse_args()
    s, default_seed = settings(args.set)
    seed = default_seed if args.seed is None else args.seed
    run = f"{args.name}_s{seed}" if not args.probe else "probe"
    logged = stats.load(INSTANCE_STATS, "instance", stats.A2_SCHEMA_DOC)["trials"]
    if not args.probe and any(t["run_id"] == run for t in logged):
        print(f"{run} is already in {INSTANCE_STATS}; skipped")
        return
    validate = not s["final"]
    if not validate and None in (s["stop_epoch"], s["instance_threshold"], s["semantic_threshold"]):
        raise SystemExit("final needs stop_epoch and both thresholds, from a validated run")
    ckpt_dir, out_dir = pathlib.Path("checkpoints/a2") / run, pathlib.Path("results/plots") / run
    stats_files = INSTANCE_STATS, SEMANTIC_STATS
    if args.probe:
        out_dir = pathlib.Path(tempfile.mkdtemp(prefix="a2_probe_"))
        stats_files = out_dir / "instance_stats.json", out_dir / "semantic_stats.json"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "settings.json").write_text(json.dumps({"seed": seed, **s}, indent=2) + "\n")

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    device = torch.device(args.device)
    if args.probe:
        s.update(epochs=2, val_from=1, val_every=1)
    max_steps = (20 if device.type == "cuda" else 2) if args.probe else None
    held_out = set(val_boards()) if validate else set()
    workers = s["workers"] if device.type == "cuda" else 0
    train_loader, val_loader = make_loaders(s, held_out, device, workers)
    val = (
        load_boards("train", lambda b: b in held_out, 2 if args.probe else None) if validate else []
    )
    val_low = lowres(val, s["lowres_factor"])

    model = build(s).to(device)
    params_total, params_trainable = count_params(model)
    criterion = Criterion(NUM_CLASSES, s["match"], s["loss"]).to(device)
    optimizer = torch.optim.AdamW(
        param_groups(model, s), lr=s["lr"], weight_decay=s["weight_decay"]
    )
    steps_per_epoch = min(len(train_loader), max_steps or len(train_loader))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, warmup_poly(s["warmup_iters"], s["epochs"] * steps_per_epoch)
    )
    ema = EMA(model, s["ema_decay"])
    print(
        f"{run}: {params_total:,} parameters, {len(train_loader.dataset)} train tiles, "
        f"{len(val)} val boards, match {s['match']}, loss {s['loss']}, masks {s['masks']}, "
        f"mask stride {s['mask_stride']}, {device}",
        flush=True,
    )

    state = {
        "epoch": 0,
        "best": -1.0,
        "best_epoch": 0,
        "train_seconds": 0.0,
        "train_loss": [],
        "val_loss": [],
        "val_proxy": [],
        "val_parts": {},
    }
    last, best = ckpt_dir / "last.pt", ckpt_dir / "best.pt"
    if last.exists() and not args.probe:
        saved = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        ema.module.load_state_dict(saved["ema"])
        ema.updates = saved["ema_updates"]
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        state |= saved["state"]
        print(f"resuming after epoch {state['epoch']}", flush=True)

    end = s["stop_epoch"] or s["epochs"]
    for epoch in range(state["epoch"] + 1, end + 1):
        started = time.time()
        terms, wait, busy = train_epoch(
            model, ema, criterion, train_loader, optimizer, scheduler, s, device, max_steps
        )
        state["train_loss"].append(round(terms["loss"], 5))
        if val_loader is not None:
            state["val_loss"].append(
                round(val_loss(ema.module, criterion, val_loader, device, s["amp"], max_steps), 5)
            )
        score = None
        if validate and (
            epoch == end
            or (epoch >= s["val_from"] and (epoch - s["val_from"]) % s["val_every"] == 0)
        ):
            score, parts = validation_score(ema.module, val, val_low, s)
            state["val_parts"][str(epoch)] = parts
        state["val_proxy"].append(score)
        if not validate or (score is not None and score > state["best"]):
            state["best"], state["best_epoch"] = (score if score is not None else -1.0), epoch
            save({"settings": s, "epoch": epoch, "state_dict": ema.module.state_dict()}, best)
        state["train_seconds"] += time.time() - started
        state["epoch"] = epoch
        save(
            {
                "model": model.state_dict(),
                "ema": ema.module.state_dict(),
                "ema_updates": ema.updates,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "state": state,
            },
            last,
        )
        memory = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
        print(
            f"epoch {epoch:3d}  loss {terms['loss']:.3f} (ce {terms['loss_cross_entropy']:.3f} "
            f"bce {terms['loss_mask']:.3f} dice {terms['loss_dice']:.3f})"
            + (f"  val loss {state['val_loss'][-1]:.3f}" if state["val_loss"] else "")
            + ("" if score is None else f"  val 12 C1 + 16 C2 (sharp/lowres mean) {score:.3f}")
            + ("  *" if validate and state["best_epoch"] == epoch else "")
            + f"  {time.time() - started:.0f}s ({busy / steps_per_epoch:.2f}s/step, "
            f"{wait:.0f}s waiting for data)  peak {memory:.1f} GB",
            flush=True,
        )

    if args.probe:
        saved = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        print(f"probe: the resume file reloads (epoch {saved['state']['epoch']})", flush=True)

    # Freeze the chosen weights and thresholds (validation only), then score the held-out
    # source test boards once.
    chosen = torch.load(best, map_location=device, weights_only=False)
    model.load_state_dict(chosen["state_dict"])
    train_peak = None
    if device.type == "cuda":  # from here on the peak is inference's
        train_peak = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        del optimizer, ema
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    eval_started = time.time()
    results, seconds, tiles = {}, 0.0, 0
    if validate:
        low, sec, n = evaluate(model, val_low, s, s["enlarge"])
        results["source_val_lowres"] = report(low)
        thresholds = tuple(
            results["source_val_lowres"][0][f"{t}_threshold"] for t in ("instance", "semantic")
        )
        sharp, sec2, n2 = evaluate(model, val, s)
        results["source_val"] = report(sharp, thresholds)
        seconds, tiles = sec + sec2, n + n2
    else:
        thresholds = (s["instance_threshold"], s["semantic_threshold"])
    test = load_boards("test", lambda b: True, 2 if args.probe else None)
    for name, boards, enlarge in (
        ("source_test", test, 1.0),
        ("source_test_lowres", lowres(test, s["lowres_factor"]), s["enlarge"]),
    ):
        scores, sec, n = evaluate(model, boards, s, enlarge)
        results[name] = report(scores, thresholds)
        seconds, tiles = seconds + sec, tiles + n
    chosen["thresholds"] = {"instance": thresholds[0], "semantic": thresholds[1]}
    save(chosen, best)
    eval_seconds = time.time() - eval_started
    write_plots(out_dir, run, state, results["source_val_lowres"][1:] if validate else None)

    cuda = device.type == "cuda"
    runtime = {
        "train_seconds": round(state["train_seconds"], 1),
        "eval_seconds": round(eval_seconds, 1),
        "ms_per_tile": round(1000 * seconds / max(tiles, 1), 1),
        "train_peak_gpu_gb": train_peak,
        "inference_peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)
        if cuda
        else None,
        "device": torch.cuda.get_device_name(device) if cuda else "cpu",
    }
    data_source = {
        "train": "official train boards of Graph-W and Graph-F"
        + (", less the validation boards" if validate else ", all of them"),
        "masks": LABELS[s["masks"]],
        "selection": "source validation boards"
        if validate
        else "stop_epoch and thresholds of a validated run",
        "external_data": "none",
        "r_i": 1.0,
    }
    common = {
        "run_id": run,
        "seed": seed,
        "train_loss": state["train_loss"],
        "val_loss": state["val_loss"],
        "params_total": params_total,
        "params_inference": params_total,
        "params_trainable": params_trainable,
        "runtime": runtime,
        "data_source": data_source,
        "checkpoint": str(best),
        "teacher_version": TEACHERS.get(s["masks"], "none"),
        "pseudo_metrics": None,
    }
    for path, task, part, threshold in (
        (stats_files[0], "instance", 1, thresholds[0]),
        (stats_files[1], "semantic", 2, thresholds[1]),
    ):
        val_metrics = {
            "best_epoch": state["best_epoch"],
            "selection_score_per_epoch": [v and round(v, 4) for v in state["val_proxy"]],
            "selection_score_parts": state["val_parts"],
            "lowres": {
                "boards": "turned by an angle set by their name, on black",
                "shrunk_by": s["lowres_factor"],
                "predicted_enlarged_by": s["enlarge"],
            },
            "thresholds_from": "source_val_lowres" if validate else "a validated run",
        }
        for name, r in results.items():
            val_metrics[name] = r[part] | {"summary": r[0]}
        stats.append_trial(
            path,
            task,
            {**common, "task": task, "val_metrics": val_metrics, "threshold": threshold},
            stats.A2_SCHEMA_DOC,
        )
    last.unlink()
    if args.probe:
        best.unlink()
        print(f"probe: plots and stats in {out_dir}")
    print(f"best epoch {state['best_epoch']}, thresholds {thresholds}")
    for name, r in results.items():
        print(f"{name:20s} {r[0]}")


if __name__ == "__main__":
    main()
