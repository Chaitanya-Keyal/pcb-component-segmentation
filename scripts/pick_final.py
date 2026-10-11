"""Choose the final Exercise 1 configuration by rules fixed before the results were seen.

    python -m scripts.pick_final shortlist   # trainer arguments of candidates still lacking folds
    python -m scripts.pick_final final       # trainer arguments of the final run

1. Shortlist: every configuration with all three seeds whose mean validation score on the
   fixed 28-board split is within BAND of the best. BAND is the size of the ranking error the
   fixed split was seen to make (EfficientNet led RegNet by 0.012 there; 5-fold CV tied them),
   so anything inside it could be the best and anything outside has lost clearly. Excluded:
   per-class bias (tuned on the validation boards), cRT (its second stage starts from each
   seed's own checkpoint) and diagnostics.
2. Each candidate is trained on the 5 cross-validation folds (<name>_fold<k>), so it is
   judged on all 152 training boards instead of 28.
3. Final: the candidate with the highest 5-fold mean validation score. The final run trains
   it on every training board, stops at the median of the folds' best epochs and uses the
   mean of their thresholds.

Only validation numbers are read. The candidates, both kinds of means and the choice are
written to results/classification/final_choice.json.
"""

import argparse
import collections
import json
import pathlib
import re
import statistics

import yaml

SEEDS = {1337, 1338, 1339}
BAND = 0.015
EXCLUDED = ("bias", "crt", "graphf_random_split", "_final")
RESULTS = pathlib.Path("results/classification")


def load(stats_path):
    """{config: {seed: trial}} for the fixed split, {config: {fold: trial}} for the folds."""
    split, folds = collections.defaultdict(dict), collections.defaultdict(dict)
    for t in json.loads(pathlib.Path(stats_path).read_text())["trials"]:
        name = t["config_name"]
        if any(x in name for x in EXCLUDED):
            continue
        m = re.fullmatch(r"(.+)_fold(\d+)", name)
        if m:
            folds[m.group(1)][int(m.group(2))] = t
        else:
            split[name][t["seed"]] = t
    return split, folds


def mean_score(trials):
    return statistics.mean(t["val_metrics"]["score"] for t in trials)


def shortlist(split):
    means = {n: mean_score(s.values()) for n, s in split.items() if set(s) >= SEEDS}
    best = max(means.values())
    names = [n for n in means if means[n] >= best - BAND]
    return sorted(names, key=means.get, reverse=True), means


def trainer_args(name, **extra):
    settings = json.loads((RESULTS / f"{name}_s1337" / "settings.json").read_text())
    model = settings.pop("model")
    settings.pop("seed")
    settings.update(extra)

    def value(v):  # YAML text the trainer's --set reads back, e.g. true, null, 0.0005
        return yaml.safe_dump(v, default_flow_style=True).replace("...", "").strip()

    sets = " ".join(f"--set {k}={value(v)}" for k, v in settings.items())
    return f"--model {model} {sets}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("shortlist", "final"))
    parser.add_argument("--stats", default="classification_stats.json")
    args = parser.parse_args()
    split, folds = load(args.stats)
    names, split_means = shortlist(split)

    if args.step == "shortlist":
        for n in names:
            if len(folds[n]) < 5:  # the 128 px EfficientNet already has its folds
                print(f"--name {n} {trainer_args(n)}")
        return

    cv_means = {n: mean_score(folds[n].values()) for n in names if len(folds[n]) == 5}
    winner = max(cv_means, key=cv_means.get)
    runs = list(folds[winner].values())
    stop_epoch = int(statistics.median(t["val_metrics"]["best_epoch"] for t in runs))
    threshold = round(statistics.mean(t["threshold"] for t in runs), 2)
    (RESULTS / "final_choice.json").write_text(
        json.dumps(
            {
                "rule": f"shortlist every configuration within {BAND} of the best 3-seed "
                "mean on the fixed split; pick the highest 5-fold cross-validation mean; "
                "stop at the median best epoch and use the mean t* of the 5 folds",
                "cv_mean": {n: round(m, 4) for n, m in cv_means.items()},
                "fixed_split_mean": {n: round(split_means[n], 4) for n in names},
                "winner": winner,
                "stop_epoch": stop_epoch,
                "threshold": threshold,
            },
            indent=2,
        )
        + "\n"
    )
    extra = {"final": True, "stop_epoch": stop_epoch, "threshold": threshold}
    print(f"--name {winner}_final {trainer_args(winner, fold=None, **extra)}")


if __name__ == "__main__":
    main()
