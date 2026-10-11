"""Train one Exercise 2 trial, pick t* on validation, then score test once.

    python -m src.segmentation.train
    python -m src.segmentation.train --name maskrcnn_naive --set box_only_supervision=both_naive

Settings come from segmentation.train in config.yml, plus segmentation.tiling and
box_only_supervision, then any --set overrides. A run is named <name>_s<seed>:
    checkpoints/seg/<run>/last.pt   every epoch, so a stopped job resumes where it left off;
                                    deleted once the run is logged
    checkpoints/seg/<run>/best.pt   the validated epoch with the best S_seg, plus t*
    results/segmentation/<run>/     plots, overlays and the resolved settings
and its row is added to segmentation_stats.json. A run that already has a row is skipped.
With --set fold=k the run validates on cross-validation fold k of data/cv_folds.json
instead, and is named <name>_fold<k>.

Validation and test are scored on whole boards: every board is tiled, predicted and
stitched (infer.py), then compared with the board-level ground truth.

With --set final=true the run trains on every official train board with no validation:
it stops at stop_epoch and uses the threshold given, both taken from validated runs
(scripts/pick_final_seg.py).
"""

import argparse
import collections
import json
import math
import os
import pathlib
import time

import torch
import yaml

from src.common import metrics, plots, stats
from src.common.source_maps import EXTERNAL_DATA
from src.common.splits import val_boards
from src.common.taxonomy import ABBREVS
from src.common.viz import (
    add_legend,
    draw_masks,
    fit_image,
    load_image,
    mask_polygons,
    save_image,
)
from src.segmentation.data import Tiles, collate
from src.segmentation.infer import predict_board, to_coco
from src.segmentation.model import build, train_sizes, weight_classes

INTERIM = pathlib.Path("data/interim")
IMAGES = pathlib.Path("data/raw/graphpcb/GraphPCB")
STATS = pathlib.Path("segmentation_stats.json")
# Training tiles; a Slurm job copies them to the node's own disk and points TILES there,
# since the shared filesystem is slow at reading thousands of small files.
TILES = pathlib.Path(os.environ.get("TILES", INTERIM / "tiles" / "train"))
LOSS_TERMS = (
    "loss_classifier",
    "loss_box_reg",
    "loss_mask",
    "loss_objectness",
    "loss_rpn_box_reg",
)


def settings(overrides):
    cfg = yaml.safe_load(pathlib.Path("config.yml").read_text())
    seg = cfg["segmentation"]
    s = {
        **seg["train"],
        "tile": seg["tiling"]["tile"],
        "overlap": seg["tiling"]["overlap"],
        "box_only_supervision": seg["box_only_supervision"],
    }
    for item in overrides:
        key, value = item.split("=", 1)
        if key not in s:
            raise SystemExit(f"unknown setting {key!r}; known: {sorted(s)}")
        s[key] = yaml.safe_load(value)
    return s, cfg["project"]["seed"], cfg["visualization"]["overlay_alpha"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="maskrcnn_v2", help="trial name")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    return parser.parse_args()


def already_logged(name, seed):
    trials = stats.load(STATS, "segmentation")["trials"]
    return any(t["config_name"] == name and t["seed"] == seed for t in trials)


def board_gt(split, keep=None):
    """Board-level COCO ground truth, limited to boards in `keep` whose image is on disk."""
    doc = json.loads((INTERIM / f"combined_{split}.json").read_text())
    images = [
        im
        for im in doc["images"]
        if (keep is None or im["board"] in keep) and (IMAGES / im["file_name"]).exists()
    ]
    ids = {im["id"] for im in images}
    anns = [a for a in doc["annotations"] if a["image_id"] in ids]
    return dict(doc, images=images, annotations=anns)


def predict_boards(model, gt, s):
    """COCO predictions for every board in gt, plus the stitched pieces per board."""
    preds, pieces = [], {}
    for im in gt["images"]:
        pieces[im["board"]] = predict_board(
            model,
            load_image(IMAGES / im["file_name"]),
            s["tile"],
            s["overlap"],
            s["merge_iou"],
        )
        preds += to_coco(pieces[im["board"]], im["id"], im["height"], im["width"])
    return preds, pieces


def evaluate(gt, preds):
    """COCO evaluation and the scores at every threshold; None if nothing was predicted."""
    if not preds:
        return None, None
    ev = metrics.coco_eval(gt, preds)
    return ev, metrics.sweep(lambda t: metrics.segmentation_scores(ev, t))


def subset(gt, preds, source):
    images = [im for im in gt["images"] if im["source"] == source]
    ids = {im["id"] for im in images}
    return (
        dict(
            gt,
            images=images,
            annotations=[a for a in gt["annotations"] if a["image_id"] in ids],
        ),
        [p for p in preds if p["image_id"] in ids],
    )


def by_source(gt, preds, threshold):
    """The headline scores on each source's boards alone."""
    out = {}
    for source in ("Graph-W", "Graph-F"):
        ev, _ = evaluate(*subset(gt, preds, source))
        if ev is not None:
            part = metrics.segmentation_scores(ev, threshold)
            out[source] = {
                k: round(float(part[k]), 4)
                for k in ("score", "ap50", "map", "f1_micro", "f1_macro")
            }
    return out


def summary(s, threshold):
    keys = (
        "score",
        "ap50",
        "map",
        "f1_macro",
        "p_macro",
        "r_macro",
        "score_f1_micro",
        "f1_micro",
        "p_micro",
        "r_micro",
    )
    out = {k: round(float(s[k]), 4) for k in keys}
    out["n_classes"] = s["n_classes"]  # classes averaged: those with ground truth
    out["threshold"] = threshold
    out["mask_by_iou"] = {
        iou: {k: round(float(v), 4) for k, v in at.items()}
        for iou, at in s["by_iou"].items()
    }
    out["per_class"] = {
        ab: {
            "ap50": round(float(s["ap50_per_class"][i]), 4),
            "map": round(float(s["map_per_class"][i]), 4),
            "precision": round(float(s["precision"][i]), 4),
            "recall": round(float(s["recall"][i]), 4),
            "f1": round(float(s["f1"][i]), 4),
            "support": int(s["support"][i]),
        }
        for i, ab in enumerate(ABBREVS)
    }
    return out


def to_device(images, targets, device):
    return (
        [im.to(device, non_blocking=True) for im in images],
        [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets],
    )


def make_loaders(s, held_out, device):
    """Training tiles, shuffled or drawn by repeat factor, and the validation tiles
    (None for a final run)."""
    mode = s["box_only_supervision"]
    train_set = Tiles(
        TILES,
        lambda b: b not in held_out,
        mode,
        augment=True,
        colour=s["colour_jitter"],
    )
    loader_args = {
        "batch_size": s["batch_size"],
        "num_workers": s["workers"],
        "collate_fn": collate,
        "pin_memory": device.type == "cuda",
    }
    if s["repeat_threshold"] > 0:
        # Same number of draws per epoch as a plain shuffle, so only the mix changes.
        loader_args["sampler"] = torch.utils.data.WeightedRandomSampler(
            train_set.repeat_factors(s["repeat_threshold"]), len(train_set)
        )
    else:
        loader_args["shuffle"] = True
    train_loader = torch.utils.data.DataLoader(train_set, drop_last=True, **loader_args)
    if not held_out:
        return train_loader, None
    loader_args.pop("sampler", None)
    loader_args.pop("shuffle", None)
    val_set = Tiles(TILES, lambda b: b in held_out, mode)
    return train_loader, torch.utils.data.DataLoader(val_set, **loader_args)


def warmup_cosine(optimizer, warmup_steps, total_steps):
    """Learning rate rises linearly for warmup_steps, then follows a cosine down to 0."""

    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def train_epoch(model, loader, optimizer, scheduler, device, sizes):
    """One pass over the training tiles; the mean of each loss term. With scale jitter
    (several sizes), each batch is resized to one size drawn from sizes; one size per batch
    rather than per tile, since a batch is padded to its largest tile."""
    model.train()
    sums, steps = collections.Counter(), 0
    for images, targets in loader:
        if len(sizes) > 1:
            model.transform.min_size = (sizes[int(torch.randint(len(sizes), ()))],)
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            losses = model(*to_device(images, targets, device))
        loss = sum(losses.values())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        sums.update({k: v.item() for k, v in losses.items()})
        steps += 1
    model.transform.min_size = (sizes[-1],)  # evaluation at the tile size
    return {k: sums[k] / steps for k in LOSS_TERMS}


def loss_mode(model):
    """Mask R-CNN only returns losses in train mode. For validation, BatchNorm layers go to
    eval mode, keeping their statistics untouched, and so does the resize step, which with
    scale jitter would otherwise pick a random size: validation loss is always at 1024 px."""
    model.train()
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()
    model.transform.eval()


@torch.no_grad()
def val_loss(model, loader, device):
    """Mean loss terms on the validation tiles (see loss_mode)."""
    loss_mode(model)
    sums, n = collections.Counter(), 0
    for images, targets in loader:
        losses = model(*to_device(images, targets, device))
        sums.update({k: v.item() for k, v in losses.items()})
        n += 1
    return {k: sums[k] / max(n, 1) for k in LOSS_TERMS}


def write_plots(out_dir, run, state, t_star, curves, test_s):
    """Loss terms, P/R/F1 over t (curves: {split: sweep}), test PR and per-class scores."""
    total = {
        split: [
            round(sum(v), 5)
            for v in zip(*state[f"{split}_terms"].values(), strict=True)
        ]
        for split in ("train", "val")
    }
    plots.loss_curves(
        {"train total": total["train"]}
        | ({"val total": total["val"]} if total["val"] else {})
        | {f"train {k[5:]}": v for k, v in state["train_terms"].items()},
        out_dir / "loss.png",
        f"{run}: loss terms",
    )
    for split, c in curves.items():
        plots.threshold_curves(
            metrics.THRESHOLDS,
            c,
            t_star,
            out_dir / f"threshold_{split}.png",
            f"{run}: {split} mask P(t), R(t), F1(t)",
        )
        plots.f1_by_iou(
            metrics.THRESHOLDS,
            c,
            t_star,
            out_dir / f"f1_iou_{split}.png",
            f"{run}: {split} mask F1(t) at IoU cutoffs",
        )
    plots.pr_curve(
        test_s["pr_recall"],
        test_s["pr_precision"],
        out_dir / "pr_test.png",
        f"{run}: test precision-recall at IoU 0.5",
    )
    plots.per_class(
        {
            "AP50": test_s["ap50_per_class"],
            "mAP": test_s["map_per_class"],
            "mask F1": test_s["f1"],
        },
        out_dir / "per_class_test.png",
        f"{run}: test, t* = {t_star:.2f}",
    )
    return total


def write_overlays(out_dir, gt, pieces, t_star, alpha):
    """Predicted masks at t* on one Graph-W and two Graph-F boards, the first by name."""
    images = sorted(gt["images"], key=lambda im: im["board"])
    w = [im for im in images if im["source"] == "Graph-W"]
    f = [im for im in images if im["source"] == "Graph-F"]
    for im in w[:1] + f[:2]:
        shown = [p for p in pieces[im["board"]] if p.score >= t_star]
        image, scale = fit_image(load_image(IMAGES / im["file_name"]), 2400)
        image = draw_masks(
            image,
            [mask_polygons(p.mask, p.x, p.y) for p in shown],
            [p.label for p in shown],
            alpha,
            scale,
        )
        notes = [f"{im['board']}: {len(shown)} predicted at t* = {t_star:.2f}"]
        save_image(
            out_dir / f"overlay_{im['board']}.png",
            add_legend(image, [p.label for p in shown], notes),
        )


def main():
    args = parse_args()
    s, default_seed, alpha = settings(args.set)
    seed = default_seed if args.seed is None else args.seed
    name = args.name if s["fold"] is None else f"{args.name}_fold{s['fold']}"
    if already_logged(name, seed):
        print(f"{name} seed {seed} is already in {STATS}; skipped")
        return
    validate = not s["final"]
    if not validate and (s["threshold"] is None or s["stop_epoch"] is None):
        raise SystemExit(
            "final needs threshold and stop_epoch, from the validated runs"
        )
    run = f"{name}_s{seed}"
    ckpt_dir = pathlib.Path("checkpoints/seg") / run
    out_dir = pathlib.Path("results/segmentation") / run
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "settings.json").write_text(
        json.dumps({"seed": seed, **s}, indent=2) + "\n"
    )

    torch.manual_seed(seed)
    device = torch.device(args.device)
    held_out = set(val_boards(s["fold"])) if validate else set()
    train_loader, val_loader = make_loaders(s, held_out, device)
    if s["class_weight"]:
        weight_classes(train_loader.dataset.class_weight(s["class_weight"]))
    val_gt = board_gt("train", held_out) if validate else None

    model = build(
        s["pretrained"], s["detections_per_tile"], s["min_score"], s["scale_jitter"]
    ).to(device)
    sizes = train_sizes(s["scale_jitter"])
    params = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in params)
    print(
        f"{run}: {total_params:,} params ({trainable_params:,} trainable), "
        f"{len(train_loader.dataset)} train tiles, "
        + (
            f"{len(val_loader.dataset)} val tiles, {len(val_gt['images'])} val boards, "
            if validate
            else "no validation (final), "
        )
        + f"{s['box_only_supervision']}, {device}",
        flush=True,
    )

    optimizer = torch.optim.SGD(
        params, lr=s["lr"], momentum=s["momentum"], weight_decay=s["weight_decay"]
    )
    scheduler = warmup_cosine(
        optimizer, s["warmup_iters"], s["epochs"] * len(train_loader)
    )
    state = {
        "epoch": 0,
        "best_score": -1.0,
        "best_epoch": 0,
        "train_seconds": 0.0,
        "train_terms": {k: [] for k in LOSS_TERMS},
        "val_terms": {k: [] for k in LOSS_TERMS},
        "val_score": [],
    }
    last, best = ckpt_dir / "last.pt", ckpt_dir / "best.pt"
    if last.exists():
        saved = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        state = saved["state"]
        print(f"resuming after epoch {state['epoch']}")

    # The schedule always spans s["epochs"]; stop_epoch ends training early at the epoch the
    # validated runs picked, so a final run matches them step for step.
    for epoch in range(state["epoch"] + 1, (s["stop_epoch"] or s["epochs"]) + 1):
        started = time.time()
        terms = train_epoch(model, train_loader, optimizer, scheduler, device, sizes)
        for k, v in terms.items():
            state["train_terms"][k].append(round(v, 5))
        score = None
        if validate:
            for k, v in val_loss(model, val_loader, device).items():
                state["val_terms"][k].append(round(v, 5))
            if epoch % s["val_every"] == 0 or epoch == s["epochs"]:
                _, curves = evaluate(val_gt, predict_boards(model, val_gt, s)[0])
                score = 0.0 if curves is None else float(curves["score"].max())
        state["val_score"].append(score)
        # A final run has no validation, so every epoch replaces best.pt and the last one
        # (stop_epoch) is kept.
        if not validate or (score is not None and score > state["best_score"]):
            state["best_score"] = -1.0 if score is None else score
            state["best_epoch"] = epoch
            torch.save(
                {
                    "model": "maskrcnn_resnet50_fpn_v2",
                    "settings": s,
                    "epoch": epoch,
                    "state_dict": model.state_dict(),
                },
                best,
            )
        state["train_seconds"] += time.time() - started
        state["epoch"] = epoch
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "state": state,
            },
            last,
        )
        print(
            f"epoch {epoch:3d}  train loss {sum(terms.values()):.4f}"
            + (
                f"  val loss {sum(v[-1] for v in state['val_terms'].values()):.4f}"
                if validate
                else ""
            )
            + ("" if score is None else f"  val S {score:.4f}")
            + ("  *" if validate and state["best_epoch"] == epoch else "")
            + f"  {time.time() - started:.0f}s",
            flush=True,
        )

    # Freeze the best epoch and its threshold using validation only. A final run has no
    # validation boards: its threshold comes from the validated runs (settings).
    started = time.time()
    chosen = torch.load(best, map_location=device, weights_only=False)
    model.load_state_dict(chosen["state_dict"])
    curves = {}
    if validate:
        val_ev, curves["val"] = evaluate(val_gt, predict_boards(model, val_gt, s)[0])
        t_star = round(metrics.best_threshold(curves["val"]), 2)
    else:
        t_star = s["threshold"]
    chosen["threshold"] = t_star
    torch.save(chosen, best)

    # The only place the test split is read.
    test_gt = board_gt("test")
    test_preds, test_pieces = predict_boards(model, test_gt, s)
    test_ev, curves["test"] = evaluate(test_gt, test_preds)
    test_s = metrics.segmentation_scores(test_ev, t_star)
    test_by_source = by_source(test_gt, test_preds, t_star)
    eval_seconds = time.time() - started

    total = write_plots(out_dir, run, state, t_star, curves, test_s)
    write_overlays(out_dir, test_gt, test_pieces, t_star, alpha)

    if validate:
        val_s = metrics.segmentation_scores(val_ev, t_star)
        val_metrics = {
            **summary(val_s, t_star),
            "best_epoch": state["best_epoch"],
            "score_per_epoch": state["val_score"],
            "loss_terms": {"train": state["train_terms"], "val": state["val_terms"]},
        }
    else:
        val_metrics = {
            "held_out": False,
            "note": "trained on every official train board; its validation "
            "estimate is the validated runs its settings came from",
            "best_epoch": state["best_epoch"],
            "loss_terms": {"train": state["train_terms"]},
        }
    stats.append_trial(
        STATS,
        "segmentation",
        {
            "config_name": name,
            "seed": seed,
            "epochs": state["epoch"],
            "total_params": total_params,
            "trainable_params": trainable_params,
            "train_loss": total["train"],
            "val_loss": total["val"],
            "val_metrics": val_metrics,
            "test_metrics": {**summary(test_s, t_star), "by_source": test_by_source},
            "threshold": t_star,
            "data_ratio": EXTERNAL_DATA["data_ratio_r"],
            "runtime": {
                "train_seconds": round(state["train_seconds"], 1),
                "eval_seconds": round(eval_seconds, 1),
                "device": torch.cuda.get_device_name(device)
                if device.type == "cuda"
                else "cpu",
                "world_size": 1,
            },
            "checkpoint_name": str(best),
        },
    )
    last.unlink()  # only kept for resuming; the run is logged, and it is twice best.pt's size
    print(f"best epoch {state['best_epoch']}, t* = {t_star:.2f}")
    if validate:
        print(
            f"val  S {val_s['score']:.4f}  AP50 {val_s['ap50']:.4f}  "
            f"mAP {val_s['map']:.4f}  mask F1 {val_s['f1_macro']:.4f}"
        )
    print(
        f"test S {test_s['score']:.4f}  AP50 {test_s['ap50']:.4f}  "
        f"mAP {test_s['map']:.4f}  mask F1 {test_s['f1_macro']:.4f}\n"
        f"test by source {test_by_source}"
    )


if __name__ == "__main__":
    main()
