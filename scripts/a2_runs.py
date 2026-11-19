"""Assignment II's training runs, and the rule that picks the final model.

    python -m scripts.a2_runs planned sam    # trainer arguments of that step's run
    python -m scripts.a2_runs points sam
    python -m scripts.a2_runs source sam
    python -m scripts.a2_runs stride2 sam
    python -m scripts.a2_runs final sam

The second argument says which masks exist: sam, or source if SAM's could not be made. A step
prints nothing when it has nothing to run. scripts/slurm/a2_steps.sh asks one step at a time, so
a later step can still be changed here while an earlier one trains.

The planned model and one change at a time (RUNS), each trained once on the fixed split, the
validation boards held out. A run's score is what its checkpoint was chosen by: the mean over
the sharp and lowres validation boards of 12 C1 + 16 C2, at its best epoch.

final: the highest score wins, except that the planned model is kept unless a change beats it
by at least BAND (a smaller gain is inside the noise of one run). The winner is trained again on
every official train board, validation boards included: same settings, stopped at its best
epoch, with its thresholds; the run is named <winner>_final, so a later winner gets its own. The
scores and the choice are written to results/plots/final_choice.json. Only validation numbers
are read.
"""

import json
import pathlib
import sys

SEED = 1337
BAND = 0.14  # of 28: half a percent, the band Assignment I used
RUNS = {  # step: (run name, settings changed from the planned model's)
    "planned": ("m2f_{masks}", {}),
    "points": ("m2f_{masks}_points", {"match": "points", "loss": "points"}),  # the stock loss
    "source": ("m2f_source", {"masks": "source"}),  # masks as annotated
    "stride2": ("m2f_{masks}_stride2", {"mask_stride": 2}),
}
SETTINGS = ("match", "loss", "masks", "mask_stride", "amp", "batch_size")  # the final run keeps


def final(masks):
    """Trainer arguments of the final run, or None if no run is validated yet or the winner's
    final run is already logged."""
    stats = pathlib.Path("instance_stats.json")
    rows = json.loads(stats.read_text())["trials"] if stats.exists() else []
    scores = {}
    for r in rows:
        per_epoch = r["val_metrics"].get("selection_score_per_epoch")
        if per_epoch and "source_val" in r["val_metrics"]:  # a validated run of ours
            scores[r["run_id"]] = max(v for v in per_epoch if v is not None)
    if not scores:
        return None
    best = max(scores, key=scores.get)
    planned = f"{RUNS['planned'][0].format(masks=masks)}_s{SEED}"
    if planned in scores and scores[best] - scores[planned] < BAND:
        best = planned
    row = next(r for r in rows if r["run_id"] == best)
    semantic = json.loads(pathlib.Path("semantic_stats.json").read_text())["trials"]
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
    name = f"{best.removesuffix(f'_s{SEED}')}_final"
    if any(r["run_id"] == f"{name}_s{SEED}" for r in rows):
        return None
    args = [f"--name {name}", "--set final=true"]
    args += [
        f"--set {k}={choice[k]}" for k in ("stop_epoch", "instance_threshold", "semantic_threshold")
    ]
    return " ".join(args + [f"--set {k}={json.dumps(v)}" for k, v in choice["settings"].items()])


def main():
    step, masks = sys.argv[1:]
    if step == "final":
        args = final(masks)
    elif step == "source" and masks == "source":
        args = None  # the planned run already is the one on the masks as annotated
    else:
        name, changes = RUNS[step]
        settings = {"masks": masks} | changes
        args = " ".join(
            [f"--name {name.format(masks=masks)}"] + [f"--set {k}={v}" for k, v in settings.items()]
        )
    if args:
        print(args)


if __name__ == "__main__":
    main()
