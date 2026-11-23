"""A validated run's raw predictions on the source validation boards, kept for analysis.

    python -m scripts.a2_valdump m2f_sam_s1337

Each validation board is predicted as in validation (src/instance/train.py), sharp and lowres
(the stand-in for a DSLR photo). Its candidate instances and semantic pair are written the way
scripts/a2_dslr.py writes them, with the board's reference instances beside them, to
data/interim/val_pred/<run>/<sharp|lowres>/<board>.npz and <board>_ref.npz. Questions about a
run (which classes are taken for which, what a different rule for the scores would change) can
then be answered on a CPU without predicting again. Source validation boards only.
"""

import argparse
import json
import pathlib
import time

import torch

from scripts.a2_dslr import save
from src.common.splits import val_boards
from src.instance.infer import predict_board
from src.instance.model import load
from src.instance.train import load_boards, lowres

OUT = pathlib.Path("data/interim/val_pred")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    run = parser.parse_args().run
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, saved = load(f"checkpoints/a2/{run}/best.pt", device)
    s = saved["settings"]
    if s["final"]:
        raise SystemExit(f"{run} was trained on the validation boards too")
    held_out = set(val_boards())
    sharp = load_boards("train", lambda b: b in held_out)
    conditions = {
        "sharp": (sharp, 1.0),
        "lowres": (lowres(sharp, s["lowres_factor"]), s["enlarge"]),
    }
    done = {}
    for condition, (boards, enlarge) in conditions.items():
        out = OUT / run / condition
        out.mkdir(parents=True, exist_ok=True)
        for name, image, refs, unit in boards:
            height, width = image.shape[:2]
            if not (out / f"{name}.npz").exists():
                started = time.time()
                pieces, semantic = predict_board(
                    model, image, s["tile"], s["overlap"], scale=enlarge, amp=s["amp"]
                )
                save(out / f"{name}_ref.npz", refs, None)
                save(out / f"{name}.npz", pieces, semantic)
                seconds = time.time() - started
                print(f"{condition} {name}: {len(pieces)} candidates, {seconds:.0f}s", flush=True)
            done.setdefault(condition, {})[name] = [height, width, unit]
    (OUT / run / "done.json").write_text(json.dumps(done, indent=2) + "\n")


if __name__ == "__main__":
    main()
