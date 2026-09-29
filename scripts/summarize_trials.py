"""Summarise the trial logs as Markdown tables, one row per configuration.

    python -m scripts.summarize_trials classification
    python -m scripts.summarize_trials classification --merge kaggle_out/classification_stats.json

Seeds of one configuration (same config_name) are averaged: mean +- standard deviation.
--merge first adds the trials from another log (e.g. a Kaggle run) into this task's log.
"""

import argparse
import collections
import json
import pathlib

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
    parser.add_argument("--merge", type=pathlib.Path, action="append", default=[])
    args = parser.parse_args()
    path = pathlib.Path(f"{args.task}_stats.json")
    for other in args.merge:
        for row in json.loads(other.read_text())["trials"]:
            stats.append_trial(path, args.task, row)

    groups = collections.defaultdict(list)
    for t in stats.load(path, args.task)["trials"]:
        groups[t["config_name"]].append(t)
    names = sorted(
        groups, key=lambda n: -np.mean([t["val_metrics"]["score"] for t in groups[n]])
    )
    cols = COLUMNS[args.task]
    print(
        "| config | seeds | trainable params | "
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


if __name__ == "__main__":
    main()
