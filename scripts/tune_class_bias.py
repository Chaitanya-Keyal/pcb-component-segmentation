"""Tune one logit bias per class to maximise the validation score, on cross-validation predictions.

    python -m scripts.tune_class_bias efficientnet_crop128_size

A rare class mistaken for a common look-alike (L for R) costs the rare class's F1 a lot and
the common class's almost nothing, so shifting the decision toward rare classes can raise
the macro score. The biases are tuned on out-of-fold predictions: each training board is
predicted by the fold model that did not train on it (the <name>_fold<k> runs), so all 152
training boards are used and none is predicted by a model that saw it.

The gain is estimated honestly by nested cross-validation: tune on four folds' predictions,
measure on the fifth, rotate. The final biases, tuned on all five, are written to
results/classification/<name>_class_bias.json for the trainer's class_bias setting.
Test data is never read.
"""

import argparse
import json
import pathlib

import numpy as np

from src.classification.data import val_boards
from src.common import metrics
from src.common.taxonomy import NUM_CLASSES
from src.data.crops import crop_path

STEPS = (-1.0, -0.5, -0.25, 0.25, 0.5, 1.0)


def score(labels, logp, bias):
    z = logp + bias
    p = np.exp(z - z.max(axis=1, keepdims=True))
    return metrics.classification_scores(labels, p / p.sum(axis=1, keepdims=True))[
        "score"
    ]


def tune(labels, logp, passes=4):
    """Coordinate ascent: nudge one class's bias at a time while the score improves."""
    bias = np.zeros(NUM_CLASSES)
    best = score(labels, logp, bias)
    present = np.unique(labels) - 1
    for _ in range(passes):
        improved = False
        for c in present:
            for step in STEPS:
                trial = bias.copy()
                trial[c] = np.clip(trial[c] + step, -3, 3)
                s = score(labels, logp, trial)
                if s > best + 1e-6:
                    bias, best, improved = trial, s, True
        if not improved:
            break
    return bias


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="configuration whose _fold<k> runs to use")
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    # Every crops file lists the same crops in the same order; only labels and boards are read.
    with np.load(crop_path("data/interim/crops", "train", 64, 0.15)) as d:
        all_labels, all_boards = d["labels"], d["board"]
    folds = []
    for k in range(5):
        run = f"{args.name}_fold{k}_s{args.seed}"
        probs = np.load(pathlib.Path("checkpoints/cls") / run / "probs.npz")["val"]
        labels = all_labels[np.isin(all_boards, val_boards(k))]
        assert len(labels) == len(probs), f"{run}: predictions do not match fold {k}"
        folds.append((labels, np.log(np.clip(probs, 1e-9, 1))))

    gains = []
    for k in range(5):
        rest = [f for j, f in enumerate(folds) if j != k]
        bias = tune(
            np.concatenate([f[0] for f in rest]), np.concatenate([f[1] for f in rest])
        )
        before = score(*folds[k], np.zeros(NUM_CLASSES))
        after = score(*folds[k], bias)
        gains.append(after - before)
        print(f"fold {k}: score {before:.4f} -> {after:.4f} ({after - before:+.4f})")
    print(f"nested estimate of the gain: {np.mean(gains):+.4f} +- {np.std(gains):.4f}")

    bias = tune(
        np.concatenate([f[0] for f in folds]), np.concatenate([f[1] for f in folds])
    )
    out = pathlib.Path("results/classification") / f"{args.name}_class_bias.json"
    out.write_text(
        json.dumps(
            {
                "bias": [round(float(b), 3) for b in bias],
                "tuned_on": f"{args.name}_fold0..4_s{args.seed} out-of-fold predictions",
                "nested_cv_gain": [round(float(g), 4) for g in gains],
            },
            indent=2,
        )
        + "\n"
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
