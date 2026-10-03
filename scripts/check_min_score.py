"""Does a lower detection score cutoff help? The baseline checkpoint, validation boards only.

    python -m scripts.check_min_score checkpoints/seg/maskrcnn_v2_s1337/best.pt

min_score drops detections below it in each tile before stitching. 0.05 is torchvision's
default; AP is usually scored with a lower cutoff, so low-scoring hits of rare classes
still count, but more low-scoring pieces also go into stitching. This scores the same
checkpoint at each cutoff, S_seg at its best threshold. No training, and test is not read.
"""

import argparse
import time

import torch

from src.common import metrics
from src.common.splits import val_boards
from src.segmentation.model import build
from src.segmentation.train import board_gt, evaluate, predict_boards

CUTOFFS = (0.05, 0.001)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, map_location="cuda", weights_only=False)
    s = saved["settings"]
    gt = board_gt("train", set(val_boards()))
    for cutoff in CUTOFFS:
        started = time.time()
        model = build(False, s["detections_per_tile"], cutoff).cuda()
        model.load_state_dict(saved["state_dict"])
        preds, _ = predict_boards(model, gt, s)
        ev, curves = evaluate(gt, preds)
        t = metrics.best_threshold(curves)
        r = metrics.segmentation_scores(ev, t)
        print(
            f"min_score {cutoff}: val S {r['score']:.4f} at t* {t:.2f}, "
            f"AP50 {r['ap50']:.4f}, mAP {r['map']:.4f}, mask F1 {r['f1_micro']:.4f}, "
            f"{len(preds)} predictions, {time.time() - started:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
