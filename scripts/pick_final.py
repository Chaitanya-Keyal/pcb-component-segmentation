"""Pick the final Exercise 1 configuration by a rule fixed before the results were seen.

    python -m scripts.pick_final            # prints the trainer arguments for the final run

Rule: among the configurations whose name starts with PREFIX and that have all three
seeds, take the one with the highest mean validation score. The final run uses its
settings, stops at the median of its runs' best epochs, and uses the mean of their
thresholds. Only validation numbers are read. The candidates and the choice are written
to results/classification/final_choice.json.
"""

import argparse
import collections
import json
import pathlib
import statistics

import yaml

PREFIX = "efficientnet_crop128_size_224"
SEEDS = {1337, 1338, 1339}
DIAGNOSTIC = ("graphf_random_split", "_final")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stats", default="classification_stats.json")
    args = parser.parse_args()

    runs = collections.defaultdict(dict)
    for t in json.loads(pathlib.Path(args.stats).read_text())["trials"]:
        name = t["config_name"]
        if name.startswith(PREFIX) and not any(d in name for d in DIAGNOSTIC):
            runs[name][t["seed"]] = t
    means = {
        name: statistics.mean(t["val_metrics"]["score"] for t in seeds.values())
        for name, seeds in runs.items()
        if set(seeds) >= SEEDS
    }
    winner = max(means, key=means.get)
    chosen = [runs[winner][s] for s in sorted(SEEDS)]
    stop_epoch = int(statistics.median(t["val_metrics"]["best_epoch"] for t in chosen))
    threshold = round(statistics.mean(t["threshold"] for t in chosen), 2)

    settings = json.loads(
        (
            pathlib.Path("results/classification") / f"{winner}_s1337" / "settings.json"
        ).read_text()
    )
    model = settings.pop("model")
    settings.pop("seed")
    settings.update(final=True, stop_epoch=stop_epoch, threshold=threshold)
    pathlib.Path("results/classification/final_choice.json").write_text(
        json.dumps(
            {
                "rule": "highest mean validation score over seeds 1337-1339 among "
                f"{PREFIX}* configurations; stop at the median best epoch, "
                "threshold is the mean t*",
                "candidates": {
                    n: round(m, 4)
                    for n, m in sorted(means.items(), key=lambda kv: -kv[1])
                },
                "winner": winner,
                "stop_epoch": stop_epoch,
                "threshold": threshold,
            },
            indent=2,
        )
        + "\n"
    )
    sets = " ".join(
        f"--set {k}={yaml.safe_dump(v, default_flow_style=True).strip().removesuffix('...').strip()}"
        for k, v in settings.items()
    )
    print(f"--model {model} --name {winner}_final {sets}")


if __name__ == "__main__":
    main()
