"""The frozen model and the Assignment I baseline on the source test boards, scored exactly as
the frozen checkpoint predicts a photo.

    python -m scripts.a2_report

A final run's own test rows use the settings known when it finished training; the freeze then
chooses the enlargement and the thresholds (scripts/a2_freeze.py). This scores the frozen
checkpoint with those: the sharp boards as they are, the lowres ones (the stand-in for a DSLR
photo) enlarged by the frozen factor, both at the frozen thresholds; and the baseline the same
way at its own threshold. Reported only: nothing reads results/plots/frozen_source_test.json to
make a choice.
"""

import json

import torch

from scripts import a1_baseline
from scripts.a2_freeze import FILES
from scripts.a2_runs import BASELINE, REPORT
from src.common.scoring import Scores
from src.instance.model import load
from src.instance.train import evaluate, load_boards, lowres, report, settings
from src.segmentation import model as baseline_model


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, frozen = load(FILES[0], device)
    f, t = frozen["inference"], frozen["thresholds"]
    sharp = load_boards("test", lambda b: True)
    conditions = {
        "source_test": (sharp, 1.0),
        "source_test_lowres": (lowres(sharp, settings([])[0]["lowres_factor"]), f["enlarge"]),
    }
    old, saved = baseline_model.load(a1_baseline.CHECKPOINT, device)
    rows = {frozen["run"]: {}, BASELINE: {}}
    for name, (boards, enlarge) in conditions.items():
        scores = evaluate(model, boards, f, enlarge, f["semantic_from"] == "instances")[0]
        rows[frozen["run"]][name] = report(scores, (t["instance"], t["semantic"]))[0]
        scores = Scores(boards[0][3])
        for _, image, refs, _ in boards:
            pieces = a1_baseline.predict(old, saved["settings"], image, enlarge)
            scores.add_board(pieces, refs, *image.shape[:2])
        rows[BASELINE][name] = report(scores, (saved["threshold"],) * 2)[0]
        for run in rows:
            print(f"{run} {name}: {rows[run][name]}", flush=True)
    record = {"final_run": frozen["run"], "inference": f, "thresholds": t, "boards": len(sharp)}
    REPORT.write_text(json.dumps(record | {"rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
