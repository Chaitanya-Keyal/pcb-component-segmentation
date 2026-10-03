"""Re-score every Exercise 2 run in segmentation_stats.json with the current scoring.

    python -m scripts.rescore_seg            # on the GPU, after all trials have finished

On 3 Oct the instructor asked for mask P, R and F1 at IoU 0.6, 0.7 and 0.95 besides 0.5, and
confirmed that classes absent from the evaluated split are left out of macro averages. Runs
logged before that change are predicted again from their best.pt, on their own validation
boards (fixed split or fold; none for a final run) and on test, and scored at their logged
t*. Training records (best epoch, scores per epoch, loss terms) are kept; the metric blocks
are replaced. The S_seg logged during training must come out the same, or the run is
reported and left as it was. Each run also gets its F1(t) plot at the IoU cutoffs.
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

KEEP = ("best_epoch", "score_per_epoch", "loss_terms", "held_out", "note")


def main():
    doc = json.loads(STATS.read_text())
    test_gt = board_gt("test")
    for t in doc["trials"]:
        run = f"{t['config_name']}_s{t['seed']}"
        saved = torch.load(
            t["checkpoint_name"], map_location="cuda", weights_only=False
        )
        s, t_star = saved["settings"], t["threshold"]
        model = build(False, s["detections_per_tile"], s["min_score"]).cuda()
        model.load_state_dict(saved["state_dict"])
        out_dir = pathlib.Path("results/segmentation") / run
        blocks = {}
        splits = {"test_metrics": test_gt}
        if t["val_metrics"].get("held_out", True):
            splits["val_metrics"] = board_gt("train", set(val_boards(s.get("fold"))))
        for key, gt in splits.items():
            preds, _ = predict_boards(model, gt, s)
            ev, curves = evaluate(gt, preds)
            blocks[key] = summary(metrics.segmentation_scores(ev, t_star), t_star)
            if key == "test_metrics":
                blocks[key]["by_source"] = by_source(gt, preds, t_star)
            plots.f1_by_iou(
                metrics.THRESHOLDS,
                curves,
                t_star,
                out_dir / f"f1_iou_{key[:-8]}.png",
                f"{run}: {key[:-8]} mask F1(t) at IoU cutoffs",
            )
        drift = {
            k: round(blocks[k]["score"] - t[k]["score"], 4)
            for k in blocks
            if abs(blocks[k]["score"] - t[k]["score"]) > 1e-3
        }
        if drift:
            print(f"{run}: S differs from the logged one {drift}; left as it was")
            continue
        for k, block in blocks.items():
            t[k] = block | {x: t[k][x] for x in KEEP if x in t[k]}
        STATS.write_text(json.dumps(doc, indent=2) + "\n")
        print(f"{run}: rescored", flush=True)


if __name__ == "__main__":
    main()
