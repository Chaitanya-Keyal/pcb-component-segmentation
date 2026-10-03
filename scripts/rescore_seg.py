"""Re-score every validated Exercise 2 run in segmentation_stats.json with the current scoring.

    python -m scripts.rescore_seg            # on the GPU, between trial jobs

The scoring changed while the trials ran (docs/notes/evaluation.md): on 3 Oct macro averages
moved to the classes present and mask P, R and F1 gained IoU 0.6, 0.7 and 0.95; on 4 Oct
S_seg's mask F1 became macro. Each run logged before that is predicted again from its best.pt
on its own validation boards (fixed split or fold) and on test; t* is picked again on
validation under the current S_seg, and test is scored at it. The new t* goes into the row and
into best.pt. AP50 and mAP do not depend on F1 or t*, so they must come out as logged, or the
run is reported and left as it was. The best epoch stays the one chosen when the run trained.
A final run has no validation boards; its t* comes from its folds through the selection rule,
so it is skipped here. Each run also gets its F1(t) plot at the IoU cutoffs.
"""

import json
import pathlib

import torch

from src.common import metrics, plots
from src.common.splits import val_boards
from src.segmentation.model import build
from src.segmentation.train import (
    STATS,
    board_gt,
    by_source,
    evaluate,
    predict_boards,
    summary,
)

KEEP = ("best_epoch", "score_per_epoch", "loss_terms")
NOTE = (
    "re-scored with macro mask F1 over the classes present (4 Oct): t* picked again on "
    "validation; the best epoch was chosen by the S_seg in use when the run trained"
)


def main():
    doc = json.loads(STATS.read_text())
    test_gt = board_gt("test")
    for t in doc["trials"]:
        run = f"{t['config_name']}_s{t['seed']}"
        if not t["val_metrics"].get("held_out", True):
            print(f"{run}: final run, t* from its folds; skipped")
            continue
        saved = torch.load(
            t["checkpoint_name"], map_location="cuda", weights_only=False
        )
        s = saved["settings"]
        model = build(False, s["detections_per_tile"], s["min_score"]).cuda()
        model.load_state_dict(saved["state_dict"])
        out_dir = pathlib.Path("results/segmentation") / run

        val_gt = board_gt("train", set(val_boards(s.get("fold"))))
        val_ev, val_curves = evaluate(val_gt, predict_boards(model, val_gt, s)[0])
        t_star = round(metrics.best_threshold(val_curves), 2)
        test_preds, _ = predict_boards(model, test_gt, s)
        test_ev, test_curves = evaluate(test_gt, test_preds)
        blocks = {
            "val_metrics": summary(metrics.segmentation_scores(val_ev, t_star), t_star),
            "test_metrics": summary(
                metrics.segmentation_scores(test_ev, t_star), t_star
            )
            | {"by_source": by_source(test_gt, test_preds, t_star)},
        }
        drift = {
            f"{k} {m}": round(blocks[k][m] - t[k][m], 4)
            for k in blocks
            for m in ("ap50", "map")
            if abs(blocks[k][m] - t[k][m]) > 1e-3
        }
        if drift:
            print(f"{run}: AP differs from the logged one {drift}; left as it was")
            continue
        for split, curves in (("val", val_curves), ("test", test_curves)):
            plots.f1_by_iou(
                metrics.THRESHOLDS,
                curves,
                t_star,
                out_dir / f"f1_iou_{split}.png",
                f"{run}: {split} mask F1(t) at IoU cutoffs",
            )
        old = t["threshold"]
        t["val_metrics"] = blocks["val_metrics"] | {
            k: t["val_metrics"][k] for k in KEEP if k in t["val_metrics"]
        }
        t["val_metrics"]["rescored"] = NOTE
        t["test_metrics"] = blocks["test_metrics"]
        t["threshold"] = t_star
        saved["threshold"] = t_star
        torch.save(saved, t["checkpoint_name"])
        STATS.write_text(json.dumps(doc, indent=2) + "\n")
        print(
            f"{run}: val S {t['val_metrics']['score']:.4f} at t* {t_star:.2f} "
            f"(was {old:.2f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
