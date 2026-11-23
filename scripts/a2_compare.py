"""Two validated runs compared board by board: is one really better, or is it the boards?

    python -m scripts.a2_compare m2f_sam_s1337 m2f_sam_points_s1337

Both runs' kept validation predictions (scripts/a2_valdump.py) are scored the way a run is
chosen (the mean over the sharp and lowres boards of 12 C1 + 16 C2, each at its best
thresholds): on the validation boards, and on 2,000 resamples of them drawn with replacement,
the same boards for both runs each time (a paired bootstrap). The difference in the selection
score comes with its 95% interval and the share of resamples in which the first run is ahead,
which is what the band of scripts/a2_runs.py stands in for. Runs on a CPU.
"""

import argparse
import json

import numpy as np

from scripts.a2_dslr import read
from scripts.a2_runs import SEED, VAL_PRED
from src.common.scoring import Scores, candidate_pairs

RECALLS = np.linspace(0, 1, 101)  # where COCO reads the precision
RESAMPLES = 2000


def parts(pieces, refs, height, width, semantic=None, unit=1):
    """What one board adds to the scores, in a form that can be summed over boards: the counts
    behind instance F1 and the semantic measures at every threshold (src/common/scoring.py),
    and for AP50 every prediction's class, score and whether COCO's matching gives it a
    reference (best score first, each takes the free same-class reference it overlaps most)."""
    one = Scores(unit)
    one.add_board(pieces, refs, height, width, semantic)
    wants = {}
    for _, i, j in candidate_pairs(pieces, refs):  # IoU >= 0.5, highest first
        wants.setdefault(i, []).append(j)
    taken, hit = set(), np.zeros(len(pieces), bool)
    scores = np.array([p.score for p in pieces])
    for i in np.argsort(-scores, kind="stable"):
        free = next((j for j in wants.get(int(i), ()) if j not in taken), None)
        if free is not None:
            taken.add(free)
            hit[i] = True
    labels = np.array([p.label for p in pieces], int)
    counts = {"tp": one.tp, "n_pred": one.n_pred, "n_ref": one.n_ref, "confusion": one.confusion}
    return counts | {"labels": labels, "scores": scores, "hit": hit}


def score(boards):
    """(12 C1 + 16 C2, C1, C2) of a list of boards' parts, each at its best threshold."""
    tp, n_pred, n_ref, confusion = (
        sum(b[k] for b in boards) for k in ("tp", "n_pred", "n_ref", "confusion")
    )
    f1 = (2 * tp.sum(1) / np.maximum(n_pred.sum(1) + n_ref.sum(), 1)).max()
    labels, scores, hit = (
        np.concatenate([b[k] for b in boards]) for k in ("labels", "scores", "hit")
    )
    aps = []
    for c in np.flatnonzero(n_ref):
        of_class = labels == c + 1
        order = np.argsort(-scores[of_class], kind="stable")
        tps = np.cumsum(hit[of_class][order])
        precision = tps / np.maximum(np.arange(1, len(tps) + 1), 1)
        precision = np.maximum.accumulate(precision[::-1])[::-1]  # COCO's envelope
        at = np.searchsorted(tps / n_ref[c], RECALLS, side="left")
        reached = at < len(tps)
        aps.append((precision[at[reached]].sum() / len(RECALLS)) if len(tps) else 0.0)
    c2 = 0.75 * f1 + 0.25 * (np.mean(aps) if aps else 0.0)
    hits = np.diagonal(confusion[:, 1:, 1:], axis1=1, axis2=2).astype(float)
    pred, ref = confusion[:, :, 1:].sum(1), confusion[:, 1:, :].sum(2)
    present = ref[0] > 0
    f1_sem = (2 * hits / np.maximum(pred + ref, 1))[:, present].mean(1)
    miou = (hits / np.maximum(pred + ref - hits, 1))[:, present].mean(1)
    c1 = (0.75 * f1_sem + 0.25 * miou).max() if present.any() else 0.0
    return 12 * c1 + 16 * c2, c1, c2


def load(run, reference=None, conditions=None, masks_only=False):
    """{condition: [each validation board's parts]} from the run's kept predictions, scored
    against the annotations kept beside them, or against the instances of a teacher copy
    (reference: the name its predictions are kept under). conditions: only these. masks_only:
    without the copy's instances that are a filled box (SAM's mask failed its check there)."""
    done = json.loads((VAL_PRED / run / "done.json").read_text())
    out = {}
    for condition, boards in done.items():
        if conditions and condition not in conditions:
            continue
        out[condition] = []
        for name, (height, width, unit) in sorted(boards.items()):
            pieces, semantic = read(VAL_PRED / run / condition / f"{name}.npz")
            ref = VAL_PRED / (reference or run) / condition
            refs, _ = read(ref / (f"{name}.npz" if reference else f"{name}_ref.npz"))
            if masks_only:
                refs = [r for r in refs if not r.mask.all()]
            out[condition].append(parts(pieces, refs, height, width, semantic, unit))
    return out


def selection(run, picked):
    """The selection score over the boards picked (indices, repeats allowed)."""
    return float(np.mean([score([boards[i] for i in picked])[0] for boards in run.values()]))


def compare(a, b, resamples=RESAMPLES):
    n = len(next(iter(a.values())))
    everything = np.arange(n)
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(resamples):
        picked = rng.integers(0, n, n)
        diffs.append(selection(a, picked) - selection(b, picked))
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {
        "first": round(selection(a, everything), 4),
        "second": round(selection(b, everything), 4),
        "difference": round(selection(a, everything) - selection(b, everything), 4),
        "interval_95": [round(float(low), 4), round(float(high), 4)],
        "first_ahead_in": round(float(np.mean(np.array(diffs) > 0)), 3),
        "boards": n,
        "resamples": resamples,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("first")
    parser.add_argument("second")
    args = parser.parse_args()
    runs = [load(args.first), load(args.second)]
    for name, run in zip((args.first, args.second), runs, strict=True):
        for condition, boards in run.items():
            total, c1, c2 = score(boards)
            print(f"{name} {condition}: 12 C1 + 16 C2 = {total:.4f} (C1 {c1:.4f}, C2 {c2:.4f})")
    result = compare(*runs)
    print(json.dumps(result, indent=2))
    out = VAL_PRED / f"compare_{args.first}_{args.second}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
