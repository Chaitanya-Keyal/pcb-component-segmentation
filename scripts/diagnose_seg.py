"""Where does a Model 2 checkpoint lose points: finding parts, or naming them? Validation only.

    python -m scripts.diagnose_seg checkpoints/seg/maskrcnn_v2_s1337/best.pt

Prints the validation S_seg three ways:
    as scored                  the usual number
    every class merged         one class for everything: how well parts are found and outlined
    found parts named right    each prediction overlapping a true part (IoU >= 0.5) takes that
                               part's class: the ceiling if naming were perfect
and per class, of the true parts: the share found at t* (any class, IoU >= 0.5), the share of
those named right, and the most common wrong name. Test is not read.
"""

import argparse
import collections

import numpy as np
import torch
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO

from src.common import metrics
from src.common.splits import val_boards
from src.common.taxonomy import ABBREVS
from src.segmentation.model import build
from src.segmentation.train import board_gt, evaluate, predict_boards


def best_scores(gt, preds):
    ev, curves = evaluate(gt, preds)
    return metrics.segmentation_scores(ev, metrics.best_threshold(curves))


def matches(gt, preds):
    """Per prediction, the true part it overlaps most (index into gt annotations) and the IoU."""
    coco = COCO()
    coco.dataset = gt
    coco.createIndex()
    index = {a["id"]: i for i, a in enumerate(gt["annotations"])}
    best = np.full(len(preds), -1)
    iou = np.zeros(len(preds))
    by_image = collections.defaultdict(list)
    for k, p in enumerate(preds):
        by_image[p["image_id"]].append(k)
    for image_id, ks in by_image.items():
        anns = coco.imgToAnns[image_id]
        if not anns:
            continue
        ious = mask_utils.iou(
            [preds[k]["segmentation"] for k in ks],
            [coco.annToRLE(a) for a in anns],
            [0] * len(anns),
        )
        for row, k in enumerate(ks):
            j = int(np.argmax(ious[row]))
            best[k], iou[k] = index[anns[j]["id"]], ious[row, j]
    return best, iou


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, map_location="cuda", weights_only=False)
    s, t_star = saved["settings"], saved["threshold"]
    model = build(False, s["detections_per_tile"], s["min_score"]).cuda()
    model.load_state_dict(saved["state_dict"])
    gt = board_gt("train", set(val_boards()))
    preds, _ = predict_boards(model, gt, s)
    anns = gt["annotations"]

    merged_gt = dict(
        gt,
        categories=[{"id": 1, "name": "part"}],
        annotations=[dict(a, category_id=1) for a in anns],
    )
    best, iou = matches(gt, preds)
    named = [
        dict(p, category_id=anns[best[k]]["category_id"]) if iou[k] >= 0.5 else p
        for k, p in enumerate(preds)
    ]
    for label, scores in (
        ("as scored", best_scores(gt, preds)),
        (
            "every class merged",
            best_scores(merged_gt, [dict(p, category_id=1) for p in preds]),
        ),
        ("found parts named right", best_scores(gt, named)),
    ):
        print(
            f"{label:24s} S {scores['score']:.4f}  AP50 {scores['ap50']:.4f}  "
            f"mAP {scores['map']:.4f}  mask F1 {scores['f1_macro']:.4f}"
        )

    # Per true part: the most confident prediction at t* that overlaps it by IoU >= 0.5.
    taken = {}
    for k in np.argsort([-p["score"] for p in preds]):
        if preds[k]["score"] >= t_star and iou[k] >= 0.5 and best[k] not in taken:
            taken[best[k]] = preds[k]["category_id"]
    print(
        f"\nper class at t* = {t_star:.2f}: parts, found, named right of found, top wrong name"
    )
    for c, ab in enumerate(ABBREVS, start=1):
        mine = [i for i, a in enumerate(anns) if a["category_id"] == c]
        if not mine:
            continue
        found = [taken[i] for i in mine if i in taken]
        wrong = collections.Counter(ABBREVS[x - 1] for x in found if x != c)
        top = wrong.most_common(1)
        print(
            f"{ab:4s} {len(mine):5d}  found {len(found) / len(mine):5.0%}  "
            f"named right {sum(x == c for x in found) / max(len(found), 1):5.0%}  "
            + (f"often called {top[0][0]} ({top[0][1]})" if top else "")
        )


if __name__ == "__main__":
    main()
