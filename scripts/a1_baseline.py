"""Assignment I's Mask R-CNN, scored the Assignment II way: the required baseline (Q1(c), Q2(a)).

    python -m scripts.a1_baseline

checkpoints/best_segment.ckpt was trained on all 152 official train boards, validation boards
included, so it is scored on the official source test boards only, which neither it nor any
Assignment II run trains on. Same tiling, stitching, reference and Sec. 6 scoring as the new
model (src/instance/train.py), sharp and lowres (the boards turned, shrunk 3x and predicted
enlarged 3x, as the DSLR photos are), at Assignment I's own threshold t* = 0.69 for both
questions. Mask R-CNN has no semantic output, so its semantic map is painted from its
instances. One row goes to each stats file.
"""

import pathlib
import time

import cv2
import torch
import yaml

from src.common import stats
from src.common.scoring import Scores
from src.data.tiles import tile_grid
from src.instance.infer import rescale
from src.instance.train import INSTANCE_STATS, SEMANTIC_STATS, load_boards, lowres, report
from src.segmentation.infer import predict_board
from src.segmentation.model import load

CHECKPOINT = "checkpoints/best_segment.ckpt"
RUN = "a1_maskrcnn_baseline"


def predict(model, s, image, enlarge=1.0):
    """The baseline's instances for a board predicted enlarged, in the board's own pixels."""
    height, width = image.shape[:2]
    if enlarge != 1.0:
        size = (round(width * enlarge), round(height * enlarge))
        image = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
    pieces = predict_board(model, image, s["tile"], s["overlap"], s["merge_iou"])
    if enlarge != 1.0:
        pieces = [q for q in (rescale(p, 1 / enlarge, height, width) for p in pieces) if q]
    return pieces


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, saved = load(CHECKPOINT, device)
    s = saved["settings"]
    t_star = saved["threshold"]
    cfg = yaml.safe_load(pathlib.Path("config.yml").read_text())["instance"]["train"]
    k, enlarge = cfg["lowres_factor"], cfg["enlarge"]
    boards = load_boards("test", lambda b: True)
    results, seconds, tiles, began = {}, 0.0, 0, time.time()
    for name, split, e in (
        ("source_test", boards, 1.0),
        ("source_test_lowres", lowres(boards, k), enlarge),
    ):
        scores = Scores(split[0][3])
        for _, image, refs, _ in split:
            height, width = image.shape[:2]
            started = time.time()
            pieces = predict(model, s, image, e)
            seconds += time.time() - started
            scores.add_board(pieces, refs, height, width)
            tiles += len(tile_grid(round(width * e), round(height * e), s["tile"], s["overlap"]))
        results[name] = report(scores, (t_star, t_star))
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    common = {
        "run_id": RUN,
        "seed": saved["settings"].get("seed", 1337),
        "train_loss": [],
        "val_loss": [],
        "params_total": total,
        "params_inference": total,
        "params_trainable": trainable,
        "runtime": {
            "train_seconds": None,
            "eval_seconds": round(time.time() - began, 1),
            "ms_per_tile": round(1000 * seconds / tiles, 1),
            "train_peak_gpu_gb": None,
            "inference_peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)
            if device == "cuda"
            else None,
            "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        },
        "data_source": {
            "train": "Assignment I: all official train boards of Graph-W and Graph-F",
            "masks": "Graph-F: its own masks; Graph-W: its boxes as masks",
            "selection": "Assignment I's validation and cross-validation",
            "external_data": "none",
            "r_i": 1.0,
        },
        "checkpoint": CHECKPOINT,
        "teacher_version": "none",
        "pseudo_metrics": None,
    }
    note = "trained on every official train board, so scored on the held-out test boards only"
    for path, task, part in ((INSTANCE_STATS, "instance", 1), (SEMANTIC_STATS, "semantic", 2)):
        val_metrics = {
            "note": note,
            "lowres": {
                "boards": "turned by an angle set by their name, on black",
                "shrunk_by": k,
                "predicted_enlarged_by": enlarge,
            },
        }
        for name, r in results.items():
            val_metrics[name] = r[part] | {"summary": r[0]}
        stats.append_trial(
            path,
            task,
            {**common, "task": task, "val_metrics": val_metrics, "threshold": t_star},
            stats.A2_SCHEMA_DOC,
        )
    print(f"{RUN}: {total:,} parameters, {seconds:.0f}s for {len(boards)} boards, twice")
    for name, r in results.items():
        print(f"{name:20s} {r[0]}")


if __name__ == "__main__":
    main()
