"""Freeze the final model: its weights and every inference setting, as the two checkpoint files.

    python -m scripts.a2_freeze

The final run named in results/plots/final_choice.json was trained on every train board, so
its inference settings come from the validated run it repeats (the same settings, validation
boards held out), by rules fixed before any run had finished:

- the enlargement of a photo: the planned factor (config.yml: the resolution ratio the DSLR
  set documents) unless another factor scores better by BAND or more; a later freeze starts
  from the factor frozen before it, the one its run was chosen at (scripts/a2_runs.py);
- same-class mask NMS: off unless it scores better by BAND or more at that enlargement;
- the semantic map: the model's own (src/instance/infer.py) unless the map painted from the
  instances scores better by BAND or more under these settings;
- the two thresholds: the best ones under these settings;
- keeping the answer on the board (src/instance/board.py): on once scripts/a2_board.py has
  adopted it, by the rules in docs/notes/assignment2.md; its settings go into the checkpoint.

The score is the one every choice is made by (12 C1 + 16 C2, scripts/a2_runs.py), on the lowres
validation boards, the stand-in for a DSLR photo. Rows the run's eval.json lacks are scored
first (scripts/a2_eval.py). Only source validation numbers are read.

checkpoints/best_instance.ckpt and checkpoints/best_semantic.ckpt are written: one file twice,
since one model answers both questions. It holds the weights, the model's settings, the
inference settings, both thresholds and the class names, so inference needs nothing beside it.
results/plots/freeze.json records the choice and the scores it was made from.
"""

import hashlib
import json
import pathlib
import shutil

import torch

from scripts import a2_board, a2_eval
from scripts.a2_runs import BAND, CHOICE, FROZEN
from src.common.taxonomy import ABBREVS
from src.instance.board import BOARD
from src.instance.infer import MERGE_IOU, MIN_SCORE
from src.instance.model import count_params, load
from src.instance.train import save

ENLARGE = (1.5, 2.0, 3.0, 4.0)
NMS = 0.5
MODEL = ("encoder_layers", "decoder_layers", "num_queries", "mask_stride")
FILES = [pathlib.Path(f"checkpoints/best_{task}.ckpt") for task in ("instance", "semantic")]


def main():
    choice = json.loads(CHOICE.read_text())
    run = choice["chosen"]
    planned = json.loads(pathlib.Path(f"results/plots/{run}/settings.json").read_text())["enlarge"]
    if FROZEN.exists():
        planned = json.loads(FROZEN.read_text())["inference"]["enlarge"]
    factors = sorted({*ENLARGE, planned})
    path = pathlib.Path(f"results/plots/{run}/eval.json")
    rows = json.loads(path.read_text()) if path.exists() else {}
    missing = [e for e in factors if a2_eval.label(e) not in rows]
    if missing:
        rows = a2_eval.score(run, enlarge=missing)
    by_factor = {e: rows[a2_eval.label(e)]["proxy"] for e in factors}
    best = max(by_factor, key=by_factor.get)
    enlarge = best if by_factor[best] - by_factor[planned] >= BAND else planned
    if a2_eval.label(enlarge, nms=NMS) not in rows:
        rows = a2_eval.score(run, enlarge=[enlarge], nms=NMS)
    plain, with_nms = rows[a2_eval.label(enlarge)], rows[a2_eval.label(enlarge, nms=NMS)]
    nms = NMS if with_nms["proxy"] - plain["proxy"] >= BAND else None
    row = with_nms if nms else plain
    if a2_eval.label(enlarge, painted=True, nms=nms) not in rows:
        rows = a2_eval.score(run, enlarge=[enlarge], painted=True, nms=nms)
    painted = rows[a2_eval.label(enlarge, painted=True, nms=nms)]
    paint = painted["proxy"] - row["proxy"] >= BAND

    adoption = a2_board.ADOPTION
    on_board = adoption.exists() and json.loads(adoption.read_text())["adopted"]
    best_pt = f"checkpoints/a2/{choice['final_run']}/best.pt"
    saved = torch.load(best_pt, map_location="cpu", weights_only=True)
    s = saved["settings"]
    frozen = {
        "state_dict": saved["state_dict"],
        "model": {k: s[k] for k in MODEL},
        "inference": {
            "tile": s["tile"],
            "overlap": s["overlap"],
            "merge_iou": MERGE_IOU,
            "min_score": MIN_SCORE,
            "enlarge": enlarge,
            "nms": nms,
            "semantic_from": "instances" if paint else "queries",
            "amp": s["amp"],
            "board": BOARD if on_board else None,
        },
        "thresholds": {
            "instance": row["instance_threshold"],
            "semantic": (painted if paint else row)["semantic_threshold"],
        },
        "classes": ABBREVS,
        "run": choice["final_run"],
        "epoch": saved["epoch"],
    }
    FILES[0].parent.mkdir(exist_ok=True)
    save(frozen, FILES[0])
    shutil.copyfile(FILES[0], FILES[1].with_suffix(".tmp"))
    FILES[1].with_suffix(".tmp").replace(FILES[1])
    model, _ = load(FILES[0], "cpu")  # it loads the way inference will load it
    record = {
        "final_run": choice["final_run"],
        "settings_from": run,
        "band": BAND,
        "lowres_score_by_enlargement": {f"{e:g}": by_factor[e] for e in factors},
        "lowres_score_with_nms": with_nms["proxy"],
        "lowres_score_painted_map": painted["proxy"],
        "inference": frozen["inference"],
        "thresholds": frozen["thresholds"],
        "parameters": count_params(model)[0],
        "values_with_buffers": sum(v.numel() for v in frozen["state_dict"].values()),
        "sha256": hashlib.sha256(FILES[0].read_bytes()).hexdigest(),
    }
    FROZEN.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
