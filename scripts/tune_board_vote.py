"""Board vote for look-alike classes that never share a board, checked by nested cross-validation.

    python -m scripts.tune_board_vote efficientnet_crop128_size_224_weighted_loss

Labels are the letter printed beside each part, and a board uses one letter per kind of
part: of the 43 training boards with IC, 3 also have U; CR and D share 2 of 24, S and SW 1
of 17, RA and RN none of 10. So the board as a whole says which letter of a pair it uses.
For each pair, the board's share s = sum P(a) / sum (P(a) + P(b)) over its boxes; each box
keeps its P(a) + P(b) but shifts its own split by strength * logit(s). Strength 0 changes
nothing. Only the boxes of the board are used, which inference has anyway.

The strength and t* are tuned on four folds' out-of-fold predictions and scored on the
fifth, against t* alone tuned the same way. The rule, fixed before running: adopt the vote
if the mean gain is at least +0.003 and at most one fold gets worse. The strength tuned on
all five folds goes to results/classification/<name>_board_vote.json. Test data is never read.
"""

import argparse
import collections
import json
import pathlib

import numpy as np

from src.classification.data import val_boards
from src.common import metrics
from src.common.taxonomy import ABBREVS

PAIRS = (("IC", "U"), ("CR", "D"), ("S", "SW"), ("RA", "RN"))
STRENGTHS = np.arange(0, 3.01, 0.25)
MIN_GAIN = 0.003


def board_vote(probs, boards, strength):
    """probs (N, 25) with boards (N,): each pair's probabilities pulled toward the board's letter."""
    out = probs.copy()
    if strength == 0:
        return out
    logit = lambda p: np.log(p) - np.log1p(-p)  # noqa: E731
    for a, b in PAIRS:
        ia, ib = ABBREVS.index(a), ABBREVS.index(b)
        for board in np.unique(boards):
            rows = boards == board
            pa, pb = probs[rows, ia], probs[rows, ib]
            share = np.clip(pa.sum() / max(pa.sum() + pb.sum(), 1e-9), 1e-4, 1 - 1e-4)
            both = pa + pb
            own = np.clip(pa / np.maximum(both, 1e-9), 1e-6, 1 - 1e-6)
            new = 1 / (1 + np.exp(-(logit(own) + strength * logit(share))))
            out[rows, ia], out[rows, ib] = both * new, both * (1 - new)
    return out


def tune(folds, strengths):
    """(strength, t*) with the best score over the given folds' predictions together."""
    labels = np.concatenate([f[0] for f in folds])
    best = (-1.0, 0.0, 0.0)
    for k in strengths:
        probs = np.concatenate([board_vote(p, b, k) for _, p, b in folds])
        curves = metrics.sweep(
            lambda t: metrics.classification_scores(labels, probs, t)
        )
        t = metrics.best_threshold(curves)
        best = max(best, (curves["score"].max(), -k, t))  # ties go to the weaker vote
    return -best[1], best[2]


def score(fold, strength, t):
    labels, probs, boards = fold
    return metrics.classification_scores(
        labels, board_vote(probs, boards, strength), t
    )["score"]


def train_rows():
    """Labels and boards of every training crop, in the order of the crops files
    (scripts/build_crops.py: Graph-W then Graph-F, images then their boxes in file order)."""
    labels, boards = [], []
    for source in ("graph_w", "graph_f"):
        doc = json.loads(pathlib.Path(f"data/interim/{source}_train.json").read_text())
        anns = collections.defaultdict(list)
        for a in doc["annotations"]:
            anns[a["image_id"]].append(a["category_id"])
        for im in doc["images"]:
            labels += anns[im["id"]]
            boards += [im["board"]] * len(anns[im["id"]])
    return np.array(labels), np.array(boards)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="configuration whose _fold<k> runs to use")
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    all_labels, all_boards = train_rows()
    folds = []
    for k in range(5):
        run = f"{args.name}_fold{k}_s{args.seed}"
        probs = np.load(pathlib.Path("checkpoints/cls") / run / "probs.npz")["val"]
        rows = np.isin(all_boards, val_boards(k))
        assert rows.sum() == len(probs), f"{run}: predictions do not match fold {k}"
        folds.append((all_labels[rows], probs, all_boards[rows]))

    gains = []
    for k in range(5):
        rest = [f for j, f in enumerate(folds) if j != k]
        _, t0 = tune(rest, [0.0])
        strength, t = tune(rest, STRENGTHS)
        before, after = score(folds[k], 0.0, t0), score(folds[k], strength, t)
        gains.append(after - before)
        print(
            f"fold {k}: strength {strength:.2f}, score {before:.4f} -> {after:.4f} "
            f"({after - before:+.4f})"
        )
    mean, worse = float(np.mean(gains)), sum(g < 0 for g in gains)
    adopt = mean >= MIN_GAIN and worse <= 1
    print(f"nested estimate of the gain: {mean:+.4f} +- {np.std(gains):.4f}, ", end="")
    print(f"{worse} fold(s) worse: {'adopt' if adopt else 'reject'}")

    strength, t = tune(folds, STRENGTHS)
    out = pathlib.Path("results/classification") / f"{args.name}_board_vote.json"
    out.write_text(
        json.dumps(
            {
                "pairs": PAIRS,
                "strength": float(strength) if adopt else 0.0,
                "tuned_strength": float(strength),
                "threshold_with_vote": t,
                "nested_cv_gain": [round(float(g), 4) for g in gains],
                "adopted": bool(adopt),
                "rule": f"adopt if the mean nested gain is at least {MIN_GAIN} "
                "and at most one fold gets worse",
                "tuned_on": f"{args.name}_fold0..4_s{args.seed} out-of-fold predictions",
            },
            indent=2,
        )
        + "\n"
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
