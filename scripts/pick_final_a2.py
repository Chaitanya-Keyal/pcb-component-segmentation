"""Choose Assignment II's final configuration on source validation; print its final run.

    python -m scripts.pick_final_a2

Candidates are the validated runs in instance_stats.json: the planned model (m2f) and each
single change to it (the stock point-sampled loss, the masks as annotated, stride-2 masks). A
run's score is what its checkpoint was chosen by: the mean over the sharp and lowres validation
boards of 12 C1 + 16 C2, at its best epoch. The highest score wins, except that m2f is kept
unless a change beats it by at least BAND (a smaller gain is inside the noise of one run).

The winner is trained again on every official train board, validation boards included: same
settings, stopped at its best epoch, with its thresholds. This prints that run's trainer
arguments (nothing if it is already logged) and writes the scores and the choice to
results/plots/final_choice.json. Only validation numbers are read.
"""

import json
import pathlib

SEED = 1337
PLANNED = "m2f"
BAND = 0.14  # of 28: half a percent, the band Assignment I used
FINAL = "m2f_final"
SETTINGS = ("match", "loss", "masks", "mask_stride", "amp")


def main():
    rows = json.loads(pathlib.Path("instance_stats.json").read_text())["trials"]
    semantic = json.loads(pathlib.Path("semantic_stats.json").read_text())["trials"]
    scores = {}
    for r in rows:
        per_epoch = r["val_metrics"].get("selection_score_per_epoch")
        if per_epoch and "source_val" in r["val_metrics"]:  # a validated run of ours
            scores[r["run_id"]] = max(v for v in per_epoch if v is not None)
    if not scores:
        raise SystemExit("no validated run is logged yet")
    best = max(scores, key=scores.get)
    planned = f"{PLANNED}_s{SEED}"
    if planned in scores and scores[best] - scores[planned] < BAND:
        best = planned
    row = next(r for r in rows if r["run_id"] == best)
    settings = json.loads(pathlib.Path(f"results/plots/{best}/settings.json").read_text())
    choice = {
        "selection_scores": {k: round(v, 4) for k, v in sorted(scores.items())},
        "band": BAND,
        "chosen": best,
        "stop_epoch": row["val_metrics"]["best_epoch"],
        "instance_threshold": row["threshold"],
        "semantic_threshold": next(r for r in semantic if r["run_id"] == best)["threshold"],
        "settings": {k: settings[k] for k in SETTINGS},
    }
    pathlib.Path("results/plots/final_choice.json").write_text(json.dumps(choice, indent=2) + "\n")
    if any(r["run_id"] == f"{FINAL}_s{SEED}" for r in rows):
        return
    args = [f"--name {FINAL}", "--set final=true"]
    args += [
        f"--set {k}={choice[k]}" for k in ("stop_epoch", "instance_threshold", "semantic_threshold")
    ]
    args += [f"--set {k}={json.dumps(v)}" for k, v in choice["settings"].items()]
    print(" ".join(args))


if __name__ == "__main__":
    main()
