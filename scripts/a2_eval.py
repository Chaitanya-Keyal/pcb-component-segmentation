"""Score a trained run again on the source validation boards, with one thing changed.

    python -m scripts.a2_eval m2f_sam_s1337 --enlarge 1.5 2 3 4   # lowres, at each enlargement
    python -m scripts.a2_eval m2f_sam_s1337 --annotated           # against the masks as annotated
    python -m scripts.a2_eval m2f_sam_s1337 --painted             # semantic map from the instances
    python -m scripts.a2_eval m2f_sam_s1337 --nms 0.5             # same-class mask NMS

Every row is scored like the run's own validation (src/instance/train.py): the sharp boards
(unless --enlarge is given) and the lowres ones, each at its best thresholds on these boards.
--enlarge chooses the factor the DSLR photos are enlarged by at inference: the lowres boards
are the DSLR photos' stand-in, so the factor with the best lowres score is the one to use, with
the thresholds found there. Rows are added to results/plots/<run>/eval.json. Validation boards
only; a run trained on every board (a final run) has none held out and is refused.
"""

import argparse
import json
import pathlib

import torch

from src.common.splits import val_boards
from src.instance.model import load
from src.instance.train import evaluate, load_boards, lowres, proxy, report


def label(enlarge=None, annotated=False, painted=False, nms=None):
    """A row's name: what was changed, then the boards (sharp when no enlargement is given)."""
    what = (
        ("annotated masks, " if annotated else "")
        + ("painted map, " if painted else "")
        + (f"NMS {nms:g}, " if nms else "")
    )
    return what + (f"lowres enlarged {enlarge:g}x" if enlarge else "sharp")


def score(run, enlarge=None, annotated=False, painted=False, nms=None):
    """Score the rows, add them to the run's eval.json, and return all of its rows."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, saved = load(f"checkpoints/a2/{run}/best.pt", device)
    s = saved["settings"] | {"nms": nms}
    if s["final"]:
        raise SystemExit(f"{run} was trained on the validation boards too")
    held_out = set(val_boards())
    sharp = load_boards("train", lambda b: b in held_out, sam=not annotated)
    small = lowres(sharp, s["lowres_factor"])
    rows = {}
    for e in enlarge or [s["enlarge"]]:
        low = report(evaluate(model, small, s, e, painted)[0])[0]
        rows[label(e, annotated, painted, nms)] = low | {"proxy": round(proxy(low), 4)}
    if not enlarge:
        full = report(evaluate(model, sharp, s, painted=painted)[0])[0]
        rows[label(None, annotated, painted, nms)] = full | {"proxy": round(proxy(full), 4)}
    for name, row in rows.items():
        print(f"{name:40s} {row}", flush=True)
    path = pathlib.Path(f"results/plots/{run}/eval.json")
    rows = (json.loads(path.read_text()) if path.exists() else {}) | rows
    path.write_text(json.dumps(rows, indent=2) + "\n")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--enlarge", type=float, nargs="+")
    parser.add_argument("--annotated", action="store_true")
    parser.add_argument("--painted", action="store_true")
    parser.add_argument("--nms", type=float)
    score(**vars(parser.parse_args()))
