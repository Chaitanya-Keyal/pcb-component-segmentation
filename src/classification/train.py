"""Train one Exercise 1 trial, pick t* on validation, then score test once.

    python -m src.classification.train --model efficientnet_b0
    python -m src.classification.train --model small_cnn --name small_cnn_no_aug --set augment=false

Settings come from classification.train in config.yml, then the model's entry under
classification.models, then any --set overrides. A run is named <name>_s<seed>:
    checkpoints/cls/<run>/last.pt   every epoch, so a stopped job resumes where it left off
    checkpoints/cls/<run>/best.pt   the epoch with the best validation score, plus t*
    results/classification/<run>/   plots and the resolved settings
and its row is added to classification_stats.json.
"""

import argparse
import json
import math
import pathlib
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from src.classification.data import (
    load_split,
    predict_batches,
    prepare,
    to_tensors,
    train_batches,
)
from src.classification.models import MODELS, build, count_params
from src.common import metrics, plots, stats
from src.common.source_maps import EXTERNAL_DATA
from src.common.splits import val_boards
from src.common.taxonomy import ABBREVS, NUM_CLASSES
from src.data.crops import crop_path, load_crops

CROPS = pathlib.Path("data/interim/crops")
STATS = pathlib.Path("classification_stats.json")


def settings(model, overrides):
    cfg = yaml.safe_load(pathlib.Path("config.yml").read_text())
    cls = cfg["classification"]
    s = {
        **cls["train"],
        "context_pad": cls["crop"]["context_pad"],
        **cls["models"][model],
    }
    for item in overrides:
        key, value = item.split("=", 1)
        if key not in s:
            raise SystemExit(f"unknown setting {key!r}; known: {sorted(s)}")
        s[key] = yaml.safe_load(value)
        if isinstance(s[key], str):  # YAML reads 1e-3 as text; it needs 1.0e-3
            try:
                s[key] = float(s[key])
            except ValueError:
                pass
    return s, cfg["project"]["seed"]


def half_dtype(device):
    """16-bit type for the forward pass: bfloat16 on GPUs that have it (Ampere and newer),
    float16 on older ones such as Kaggle's T4, which then needs loss scaling."""
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
        return torch.bfloat16
    return torch.float16


def autocast(device):
    return torch.autocast(
        device.type, dtype=half_dtype(device), enabled=device.type == "cuda"
    )


@torch.no_grad()
def predict(model, split, input_size, label_smoothing, tta=False, bias=None):
    """Class probabilities (N x 25, numpy) and the mean loss.

    With tta (test-time augmentation) the probabilities are averaged over the 8 flips and
    right-angle turns of each crop, the same ones training uses. The loss is always from the
    crop as it is. bias, one number per class, is added to the logits (tune_class_bias.py).
    """
    model.eval()
    probs, loss = [], 0.0
    for x, y, box in predict_batches(split):
        x = prepare(x, input_size)
        views = [x.rot90(k, (2, 3)) for k in range(4)]
        if tta:
            views += [v.flip(3) for v in views]
        with autocast(x.device):
            logits = [model(v, box).float() for v in (views if tta else views[:1])]
        loss += F.cross_entropy(
            logits[0], y, label_smoothing=label_smoothing, reduction="sum"
        ).item()
        if bias is not None:
            logits = [lg + bias for lg in logits]
        probs.append(torch.stack([lg.softmax(dim=1) for lg in logits]).mean(0).cpu())
    return torch.cat(probs).numpy(), loss / len(split[1])


def sweep(labels, probs):
    return metrics.sweep(lambda t: metrics.classification_scores(labels, probs, t))


def summary(result, threshold):
    """A split's stats-row metrics: macro and per-class values at t*, and accuracy."""
    s = result["scores"]
    out = {
        k: round(float(s[k]), 4) for k in ("score", "p_macro", "r_macro", "f1_macro")
    }
    out["n_classes"] = s["n_classes"]  # classes averaged: those present
    out["threshold"] = threshold
    out["per_class"] = {
        ab: {
            "precision": round(float(s["precision"][i]), 4),
            "recall": round(float(s["recall"][i]), 4),
            "f1": round(float(s["f1"][i]), 4),
            "support": int(s["support"][i]),
        }
        for i, ab in enumerate(ABBREVS)
    }
    out["accuracy"] = round(result["accuracy"], 4)
    return out


def warmup_cosine(optimizer, warmup_steps, total_steps):
    """Learning rate rises linearly for warmup_steps, then follows a cosine down to 0."""

    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def accuracy(labels, probs):
    """Share of crops whose top class is right, ignoring the threshold."""
    return float((probs.argmax(axis=1) + 1 == labels).mean())


def evaluate(labels, probs, threshold):
    """One split's scores at t*, its P/R/F1 sweep over thresholds, and accuracy."""
    return {
        "labels": labels,
        "probs": probs,
        "scores": metrics.classification_scores(labels, probs, threshold),
        "curves": sweep(labels, probs),
        "accuracy": accuracy(labels, probs),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--name", help="trial name, defaults to the model name")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    return parser.parse_args()


def loss_weight(labels, class_weight):
    """Class-weighted loss: each class's loss scaled by n_class ** -class_weight, averaging 1
    over the classes present. An alternative to class_balance, which reweights sampling.
    None for the plain loss."""
    if not class_weight:
        return None
    counts = torch.bincount(labels, minlength=NUM_CLASSES).float()
    weight = torch.where(counts > 0, counts.clamp(min=1) ** -class_weight, 0.0)
    return weight * (counts > 0).sum() / weight.sum()


def train_epoch(model, batches, optimizer, scheduler, scaler, s, weight):
    """One pass over the sampled batches. Returns the summed loss and correct count."""
    model.train()
    if s["head_only"]:
        model.features.eval()  # frozen features keep their BatchNorm statistics
    device = next(model.parameters()).device
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), device=device)
    for x, y, box in batches:
        with autocast(device):
            logits = model(prepare(x, s["input_size"], s["augment"]), box)
            loss = F.cross_entropy(
                logits, y, weight=weight, label_smoothing=s["label_smoothing"]
            )
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        loss_sum += loss.detach() * len(y)
        correct += (logits.argmax(dim=1) == y).sum()
    return loss_sum.item(), correct.item()


def write_plots(out_dir, run, state, t_star, results):
    """results: {"test": evaluate(...)} plus "val" for a validated run."""
    validated = "val" in results
    plots.loss_curves(
        {"train loss": state["train_loss"]}
        | ({"val loss": state["val_loss"]} if validated else {}),
        out_dir / "loss.png",
        f"{run}\nloss",
    )
    plots.loss_curves(
        {"train accuracy": state["train_accuracy"]}
        | ({"val accuracy": state["val_accuracy"]} if validated else {}),
        out_dir / "accuracy.png",
        f"{run}\naccuracy (argmax, no threshold)",
    )
    # Validation's per-class and confusion plots are for diagnosis: validation, never
    # test, may guide changes.
    for split, r in results.items():
        plots.threshold_curves(
            metrics.THRESHOLDS,
            r["curves"],
            t_star,
            out_dir / f"threshold_{split}.png",
            f"{run}\n{split} P(t), R(t), F1(t)",
        )
        plots.per_class(
            {
                "precision": r["scores"]["precision"],
                "recall": r["scores"]["recall"],
                "F1": r["scores"]["f1"],
            },
            out_dir / f"per_class_{split}.png",
            f"{run}\n{split}, t* = {t_star:.2f}",
        )
        plots.confusion(
            metrics.confusion_matrix(r["labels"], r["probs"].argmax(axis=1) + 1),
            out_dir / f"confusion_{split}.png",
            f"{run}\n{split} confusion",
        )
    test = results["test"]["curves"]
    plots.pr_curve(
        test["r_macro"],
        test["p_macro"],
        out_dir / "pr_test.png",
        f"{run}\ntest macro P vs R over t",
        "macro recall",
        "macro precision",
    )


HISTORY = ("train_loss", "val_loss", "val_score", "train_accuracy", "val_accuracy")


def run_name(args, s):
    """The trial name; cross-validation runs are grouped by the name before _fold<k>."""
    name = args.name or args.model
    return name if s["fold"] is None else f"{name}_fold{s['fold']}"


def make_model(name, s, device):
    """The model, and its (total, trainable) parameter counts."""
    model = build(name, s["pretrained"], s["use_size"], s["relative_size"]).to(device)
    if s["init_from"]:
        start = torch.load(s["init_from"], map_location=device, weights_only=False)
        model.load_state_dict(start["state_dict"])
    # Counted before any freezing: every weight was trained at some stage, so all count.
    params = count_params(model)
    if s["head_only"]:
        model.features.requires_grad_(False)
    return model, params


def make_optimizer(model, s, n_train, device):
    """AdamW, the warmup-cosine schedule over every epoch, and the float16 loss scaler."""
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=s["lr"],
        weight_decay=s["weight_decay"],
    )
    steps_per_epoch = math.ceil(n_train / s["batch_size"])
    scheduler = warmup_cosine(
        optimizer, s["warmup_epochs"] * steps_per_epoch, s["epochs"] * steps_per_epoch
    )
    # float16 gradients can underflow to 0; the scaler multiplies the loss up before the
    # backward pass and divides the gradients back down. It does nothing with bfloat16.
    scaler = torch.amp.GradScaler(
        device.type,
        enabled=device.type == "cuda" and half_dtype(device) == torch.float16,
    )
    return optimizer, scheduler, scaler


def main():
    args = parse_args()
    s, default_seed = settings(args.model, args.set)
    validate = not s["final"]
    if not validate and (s["threshold"] is None or s["stop_epoch"] is None):
        raise SystemExit(
            "final needs threshold and stop_epoch, from the validated runs"
        )
    name = run_name(args, s)
    seed = default_seed if args.seed is None else args.seed
    run = f"{name}_s{seed}"
    ckpt_dir = pathlib.Path("checkpoints/cls") / run
    out_dir = pathlib.Path("results/classification") / run
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "settings.json").write_text(
        json.dumps({"model": args.model, "seed": seed, **s}, indent=2) + "\n"
    )

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(args.device)
    train, val, board_once = load_split(
        crop_path(CROPS, "train", s["crop_size"], s["context_pad"]),
        val_boards(s["fold"]) if validate else [],
        device,
        s["random_val"],
        s["source"],
    )
    val_labels = val[1].cpu().numpy() + 1  # back to class ids 1..25 for scoring
    input_size, ls = s["input_size"], s["label_smoothing"]
    weight = loss_weight(train[1], s["class_weight"])

    model, (total_params, trainable_params) = make_model(args.model, s, device)
    bias = None
    if s["class_bias"]:
        bias = torch.tensor(
            json.loads(pathlib.Path(s["class_bias"]).read_text())["bias"], device=device
        )
    print(
        f"{run}\n{total_params:,} params ({trainable_params:,} trainable), "
        f"{len(train[1])} train / {len(val[1])} val crops, "
        f"{s['crop_size']}px crops at {input_size}px, {device}"
    )

    optimizer, scheduler, scaler = make_optimizer(model, s, len(train[1]), device)
    state = {"epoch": 0, "best_score": -1.0, "best_epoch": 0, "train_seconds": 0.0}
    state |= {k: [] for k in HISTORY}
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
        batches = train_batches(
            train,
            s["batch_size"],
            s["class_balance"],
            board_once if s["board_once"] else None,
        )
        loss_sum, correct = train_epoch(
            model, batches, optimizer, scheduler, scaler, s, weight
        )
        val_loss = val_score = val_acc = None
        if validate:
            probs, val_loss = predict(model, val, input_size, ls, s["tta"], bias)
            val_score = float(sweep(val_labels, probs)["score"].max())
            val_acc = accuracy(val_labels, probs)
        state["train_seconds"] += time.time() - started
        state["epoch"] = epoch
        state["train_loss"].append(round(loss_sum / len(train[1]), 5))
        # On augmented crops as drawn by the sampler, so a rough guide next to val accuracy.
        state["train_accuracy"].append(round(correct / len(train[1]), 5))
        for key, value in (
            ("val_loss", val_loss),
            ("val_score", val_score),
            ("val_accuracy", val_acc),
        ):
            state[key].append(None if value is None else round(value, 5))
        # A final run has no validation, so every epoch replaces best.pt and the last one
        # (stop_epoch) is kept.
        if not validate or val_score > state["best_score"]:
            state["best_score"], state["best_epoch"] = val_score, epoch
            torch.save(
                {
                    "model": args.model,
                    "input_size": input_size,
                    "settings": s,
                    "epoch": epoch,
                    "state_dict": model.state_dict(),
                },
                best,
            )
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "state": state,
            },
            last,
        )
        val_text = (
            f"  val loss {val_loss:.4f}  val S {val_score:.4f}" if validate else ""
        )
        print(
            f"epoch {epoch:3d}  train loss {state['train_loss'][-1]:.4f}{val_text}"
            f"{'  *' if state['best_epoch'] == epoch else ''}  "
            f"{time.time() - started:.0f}s",
            flush=True,
        )

    # Freeze the best epoch and its threshold using validation only. A final run has no
    # validation boards: its threshold comes from the validated runs (settings).
    started = time.time()
    chosen = torch.load(best, map_location=device, weights_only=False)
    model.load_state_dict(chosen["state_dict"])
    if validate:
        val_probs, _ = predict(model, val, input_size, ls, s["tta"], bias)
        t_star = round(metrics.best_threshold(sweep(val_labels, val_probs)), 2)
    else:
        t_star = s["threshold"]
    chosen["threshold"] = t_star
    torch.save(chosen, best)

    # The only place the test split is read.
    test = to_tensors(
        load_crops(crop_path(CROPS, "test", s["crop_size"], s["context_pad"])), device
    )
    test_probs, _ = predict(model, test, input_size, ls, s["tta"], bias)
    results = {"test": evaluate(test[1].cpu().numpy() + 1, test_probs, t_star)}
    if validate:
        results["val"] = evaluate(val_labels, val_probs, t_star)
    np.savez_compressed(
        ckpt_dir / "probs.npz", **{k: r["probs"] for k, r in results.items()}
    )
    eval_seconds = time.time() - started
    write_plots(out_dir, run, state, t_star, results)

    if validate:
        val_metrics = {
            **summary(results["val"], t_star),
            "best_epoch": state["best_epoch"],
            "score_per_epoch": state["val_score"],
            "accuracy_per_epoch": state["val_accuracy"],
        }
    else:
        val_metrics = {
            "held_out": False,
            "note": "trained on every official train board; its validation "
            "estimate is the validated runs its settings came from",
            "best_epoch": state["best_epoch"],
        }
    stats.append_trial(
        STATS,
        "classification",
        {
            "config_name": name,
            "seed": seed,
            "epochs": state["epoch"],
            "total_params": total_params,
            "trainable_params": trainable_params,
            "train_loss": state["train_loss"],
            "val_loss": state["val_loss"],
            "val_metrics": val_metrics,
            "test_metrics": summary(results["test"], t_star),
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
    lines = [f"best epoch {state['best_epoch']}, t* = {t_star:.2f}"]
    for split in ("val", "test") if validate else ("test",):
        r = results[split]["scores"]
        lines.append(
            f"{split:<4} S {r['score']:.4f}  P {r['p_macro']:.4f}  "
            f"R {r['r_macro']:.4f}  F1 {r['f1_macro']:.4f}"
        )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
