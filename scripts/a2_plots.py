"""Assignment II's comparison plots, from the stats files, into results/plots/.

    python -m scripts.a2_plots

Every run also has its own loss and threshold plots in results/plots/<run>/, written when it
finished training (src/instance/train.py). All numbers here are source-domain: validation
boards for the runs that hold them out, the official source test boards for the final model
and the Assignment I baseline, each sharp and lowres (src/instance/train.py).

    ablation_<lowres|sharp>.png           C1, C2 and their parts on source validation, one group
                                          of bars per run
    final_vs_baseline_<lowres|sharp>.png  the final model against Assignment I's Mask R-CNN on
                                          source test
    by_size.png                           instance recall by component size, for those two
    final_threshold_<lowres|sharp>.png    the final model on source test: instance P, R, F1 and
                                          semantic P, R, F1, mIoU over the thresholds
    precision_recall.png                  instance precision against recall over the threshold,
                                          the final model and the baseline on source test
    per_class.png                         the final model's per-class instance F1 and semantic
                                          IoU on source test
    enlarge.png                           lowres validation score against the enlargement at
                                          inference
    dslr_pseudo_reference.png             the final model on the DSLR sample against our teacher
                                          copy (scripts/a2_teacher.py diagnostic): instance P, R,
                                          F1 and semantic P, R, F1, mIoU over the thresholds;
                                          pseudo-reference agreement, not accuracy
    gradcam_<semantic|instance>.png       the Grad-CAM maps of the DSLR sample (results/semantic/,
                                          results/instance/, from the launchers), each cropped to
                                          the boxes of its photo's instances
"""

import json
import pathlib

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.common import plots
from src.common.taxonomy import ABBREVS

OUT = pathlib.Path("results/plots")
BASELINE = "a1_maskrcnn_baseline"
PARTS = {  # label: (stats file, key)
    "C1": ("semantic", "c1"),
    "semantic F1": ("semantic", "f1_macro"),
    "mIoU": ("semantic", "miou"),
    "C2": ("instance", "c2"),
    "instance F1": ("instance", "f1"),
    "AP50": ("instance", "ap50"),
    "mAP": ("instance", "map"),
    "matched Dice": ("instance", "mean_dice_matched"),
}


def rows():
    """{run: {"instance": its val_metrics, "semantic": its val_metrics}}."""
    out = {}
    for task in ("instance", "semantic"):
        for r in json.loads(pathlib.Path(f"{task}_stats.json").read_text())["trials"]:
            out.setdefault(r["run_id"], {})[task] = r["val_metrics"]
    return out


def bars(groups, path, title):
    """groups: {group label: {series label: value}}; one cluster of bars per group."""
    series = list(next(iter(groups.values())))
    fig, ax = plt.subplots(figsize=(max(7, 1.5 * len(groups) + 3), 4))
    width = 0.8 / len(series)
    for k, name in enumerate(series):
        x = np.arange(len(groups)) + (k - (len(series) - 1) / 2) * width
        values = [g[name] for g in groups.values()]
        ax.bar(x, values, width, label=name)
        for xi, v in zip(x, values, strict=True):
            ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(np.arange(len(groups)), list(groups), fontsize=8)
    ax.set(ylim=(0, 1.08), title=title)
    ax.legend(fontsize=7, ncols=len(series), loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def parts(run, split):
    return {label: run[task][split][key] for label, (task, key) in PARTS.items()}


def over_thresholds(run, split, path, title):
    """A run's instance and semantic scores over their thresholds, each chosen one marked."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, task, keys in (
        (axes[0], "instance", {"Precision": "precision", "Recall": "recall", "F1": "f1"}),
        (axes[1], "semantic", {"Precision": "p_macro", "Recall": "r_macro", "F1": "f1_macro"}),
    ):
        part = run[task][split]
        curves = part["curves"]
        for label, key in (keys | ({"mIoU": "miou"} if task == "semantic" else {})).items():
            ax.plot(curves["thresholds"], curves[key], label=label)
        chosen = part["threshold"]
        ax.axvline(chosen, color="gray", linestyle="--", label=f"threshold {chosen:.2f}")
        ax.set(xlabel=f"{task} threshold", title=f"{task}", xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def gradcam_pages():
    """One page per task with every board's Grad-CAM map, cropped to the union of the boxes of
    the board's instances (results/instance/<board>_instances.json), so that the board, not the
    cloth around it, fills the panel."""
    for task in ("semantic", "instance"):
        folder = pathlib.Path(f"results/{task}")
        names = sorted(p.name.removesuffix("_gradcam.png") for p in folder.glob("*_gradcam.png"))
        boxes = pathlib.Path("results/instance")
        if not names or not all((boxes / f"{n}_instances.json").exists() for n in names):
            continue
        cols = 4
        fig, axes = plt.subplots(
            -(-len(names) // cols), cols, figsize=(4 * cols, 3.2 * -(-len(names) // cols))
        )
        for ax, name in zip(axes.flat, names, strict=False):
            picture = plt.imread(folder / f"{name}_gradcam.png")
            doc = json.loads((boxes / f"{name}_instances.json").read_text())
            scale = picture.shape[1] / doc["width"]  # the picture is the photo shrunk
            x0, y0, x1, y1 = doc["width"], doc["height"], 0, 0
            for i in doc["instances"]:
                x, y, w, h = i["bbox"]
                x0, y0, x1, y1 = min(x0, x), min(y0, y), max(x1, x + w), max(y1, y + h)
            pad = 0.03 * max(doc["width"], doc["height"])
            top, left = max(0, round((y0 - pad) * scale)), max(0, round((x0 - pad) * scale))
            ax.imshow(picture[top : round((y1 + pad) * scale), left : round((x1 + pad) * scale)])
            ax.set_title(name, fontsize=10)
        for ax in axes.flat:
            ax.axis("off")
        fig.suptitle(f"Grad-CAM on the DSLR sample, {task} (the layer and targets: summary.json)")
        fig.tight_layout()
        fig.savefig(OUT / f"gradcam_{task}.png", dpi=110)
        plt.close(fig)


def main():
    gradcam_pages()
    runs = rows()
    choice = json.loads((OUT / "final_choice.json").read_text())
    validated = {k: v for k, v in runs.items() if "source_val" in v["instance"]}
    for split, name in (("source_val_lowres", "lowres"), ("source_val", "sharp")):
        bars(
            {k.removesuffix("_s1337"): parts(v, split) for k, v in validated.items()},
            OUT / f"ablation_{name}.png",
            f"Source validation, {name}: one run per group",
        )
    final = f"{choice['chosen'].removesuffix('_s1337')}_final_s1337"
    pair = {"Assignment I Mask R-CNN": runs[BASELINE], "final model": runs[final]}
    for split, name in (("source_test_lowres", "lowres"), ("source_test", "sharp")):
        bars(
            {k: parts(v, split) for k, v in pair.items()},
            OUT / f"final_vs_baseline_{name}.png",
            f"Source test, {name}",
        )
    bars(
        {
            f"{size}, {name}": {
                k: v["instance"][split]["recall_by_size"][size]["recall"] for k, v in pair.items()
            }
            for split, name in (("source_test", "sharp"), ("source_test_lowres", "lowres"))
            for size in ("small", "medium", "large")
        },
        OUT / "by_size.png",
        "Source test: instance recall by component size",
    )
    for split, name in (("source_test_lowres", "lowres"), ("source_test", "sharp")):
        over_thresholds(
            runs[final],
            split,
            OUT / f"final_threshold_{name}.png",
            f"Final model, source test ({name}): scores over the thresholds",
        )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (split, name) in zip(
        axes, (("source_test", "sharp"), ("source_test_lowres", "lowres")), strict=True
    ):
        for label, run in pair.items():
            part = run["instance"][split]
            c = {k: np.array(v) for k, v in part["curves"].items()}
            some = c["recall"] > 0  # thresholds that leave no prediction have no precision
            text = f"{label} (AP50 {part['ap50']:.2f})"
            ax.plot(c["recall"][some], c["precision"][some], label=text)
            at = int(np.argmin(np.abs(c["thresholds"] - part["threshold"])))
            ax.plot(c["recall"][at], c["precision"][at], "o", color="gray")
        ax.set(xlabel="recall", ylabel="precision", title=f"Source test, {name}")
        ax.set(xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(fontsize=8)
    fig.suptitle("Instances at IoU 0.5 over the threshold (dots: the threshold in use)")
    fig.tight_layout()
    fig.savefig(OUT / "precision_recall.png", dpi=150)
    plt.close(fig)
    test = runs[final]
    plots.per_class(
        {
            "instance F1": [
                test["instance"]["source_test_lowres"]["per_class"].get(ab, {}).get("f1", 0)
                for ab in ABBREVS
            ],
            "semantic IoU": [
                test["semantic"]["source_test_lowres"]["per_class"].get(ab, {}).get("iou", 0)
                for ab in ABBREVS
            ],
        },
        OUT / "per_class.png",
        "Final model, source test (lowres), per class",
    )
    dslr = OUT / "teacher" / f"dslr_{final}.json"
    if dslr.exists():
        doc = json.loads(dslr.read_text())
        enlarge = json.loads((OUT / "freeze.json").read_text())["inference"]["enlarge"]
        part = doc[f"teacher_enlarged_{enlarge:g}x"]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        ins, sem = part["instance_curves"], part["semantic_curves"]
        for label, key in (("Precision", "precision"), ("Recall", "recall"), ("F1", "f1")):
            axes[0].plot(ins["thresholds"], ins[key], label=label)
        for label, key in (
            ("Precision", "p_macro"),
            ("Recall", "r_macro"),
            ("F1", "f1_macro"),
            ("mIoU", "miou"),
        ):
            axes[1].plot(sem["thresholds"], sem[key], label=label)
        for ax, task, t in zip(
            axes, ("instance", "semantic"), ("instance", "semantic"), strict=True
        ):
            chosen = doc["thresholds"][t]
            ax.axvline(chosen, color="gray", linestyle="--", label=f"frozen threshold {chosen:.2f}")
            ax.set(xlabel=f"{task} threshold", title=task, xlim=(0, 1), ylim=(0, 1.02))
            ax.legend(fontsize=8)
        fig.suptitle(
            f"DSLR sample ({part['photos']} photos) against our teacher copy: pseudo-reference "
            "agreement, not accuracy"
        )
        fig.tight_layout()
        fig.savefig(OUT / "dslr_pseudo_reference.png", dpi=150)
        plt.close(fig)
    evals = OUT / choice["chosen"] / "eval.json"
    if evals.exists():
        sweep = {
            float(k.split()[-1].rstrip("x")): v["proxy"]
            for k, v in json.loads(evals.read_text()).items()
            if k.startswith("lowres enlarged")
        }
        factors = sorted(sweep)  # eval.json holds them in the order they were scored
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.plot(factors, [sweep[e] for e in factors], marker="o")
        ax.set(
            xlabel="enlargement at inference",
            ylabel="12 C1 + 16 C2",
            title="Lowres source validation against the enlargement",
        )
        fig.tight_layout()
        fig.savefig(OUT / "enlarge.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
