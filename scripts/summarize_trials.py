"""Summarise the trial logs as Markdown tables, one row per configuration.

    python -m scripts.summarize_trials classification

Seeds of one configuration (same config_name) are averaged: mean +- standard deviation.
Cross-validation runs (config_name ending _fold<k>) are grouped as <name>_cv, one row
averaging the folds.
"""

import argparse
import collections
import pathlib
import re

import numpy as np

from src.common import stats

COLUMNS = {
    "classification": ("score", "p_macro", "r_macro", "f1_macro"),
    "segmentation": ("score", "ap50", "map", "f1_macro"),
}


def cell(values):
    if len(values) == 1:
        return f"{values[0]:.3f}"
    return f"{np.mean(values):.3f} +- {np.std(values):.3f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=list(COLUMNS))
    args = parser.parse_args()
    path = pathlib.Path(f"{args.task}_stats.json")

    groups, finals = collections.defaultdict(list), []
    for t in stats.load(path, args.task)["trials"]:
        if t["val_metrics"].get("held_out") is False:  # trained on every training board
            finals.append(t)
        else:
            groups[re.sub(r"_fold\d+$", "_cv", t["config_name"])].append(t)
    names = sorted(groups, key=lambda n: -np.mean([t["val_metrics"]["score"] for t in groups[n]]))
    cols = COLUMNS[args.task]
    print(
        "| config | runs | trainable params | "
        + " | ".join(f"val {c}" for c in cols)
        + " | test score |"
    )
    print("|---|---|---|" + "---|" * (len(cols) + 1))
    for n in names:
        rows = groups[n]
        val = [cell([t["val_metrics"][c] for t in rows]) for c in cols]
        test = cell([t["test_metrics"]["score"] for t in rows])
        print(
            f"| {n} | {len(rows)} | {rows[0]['trainable_params']:,} | "
            + " | ".join(val)
            + f" | {test} |"
        )
    if finals:
        print("\nFinal models, trained on every training board (no held-out validation):\n")
        print("| config | trainable params | " + " | ".join(f"test {c}" for c in cols) + " |")
        print("|---|---|" + "---|" * len(cols))
        for t in finals:
            test = [f"{t['test_metrics'][c]:.3f}" for c in cols]
            print(f"| {t['config_name']} | {t['trainable_params']:,} | " + " | ".join(test) + " |")


if __name__ == "__main__":
    main()
