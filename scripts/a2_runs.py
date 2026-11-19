"""Assignment II's GPU steps in order, and the rule that picks the final model.

    python -m scripts.a2_runs <i> <masks>     # the command of step i, if it still has work

scripts/slurm/a2_steps.sh asks for steps 1, 2, 3, ... and runs what is printed (as arguments
of `python -u`). A step with nothing left to do prints nothing, so a job submitted again goes
on where the last one stopped. A job asks for each number once, so while one runs, steps may
be added to the list (STEPS) after the step that is running, but none moved or removed before
it: the numbers would shift and a step would be skipped until the next job. <masks> says which
masks exist: sam, or source if SAM's could not be made.

The training runs are the planned model and one change at a time (RUNS), each trained once on
the fixed split, the validation boards held out. A run's score is what its checkpoint was
chosen by: the mean over the sharp and lowres validation boards of 12 C1 + 16 C2, at its best
epoch.

The final model: the highest score wins, except that the planned model is kept unless a change
beats it by at least BAND (a smaller gain is inside the noise of one run). The winner is
trained again on every official train board, validation boards included: same settings,
stopped at its best epoch, with its thresholds; the run is named <winner>_final, so a later
winner gets its own. The scores and the choice are written to results/plots/final_choice.json.
Only validation numbers are read. This is done twice: once the planned model and its ablation
are validated, so that a frozen model exists early (that choice stands until its run is
trained), and again after the last run.

After each final run its inference settings are frozen into the two checkpoint files
(scripts/a2_freeze.py), and it predicts the fixed sample of DSLR photos (scripts/a2_dslr.py).
"""

import json
import pathlib
import sys

SEED = 1337
BAND = 0.14  # of 28: half a percent, the band Assignment I used
RUNS = {  # name: (run name, settings changed from the planned model's)
    "planned": ("m2f_{masks}", {}),
    "points": ("m2f_{masks}_points", {"match": "points", "loss": "points"}),  # the stock loss
    "source": ("m2f_source", {"masks": "source"}),  # masks as annotated
    "stride2": ("m2f_{masks}_stride2", {"mask_stride": 2}),
}
SETTINGS = ("match", "loss", "masks", "mask_stride", "amp", "batch_size")  # the final run keeps
BASELINE = "a1_maskrcnn_baseline"
STEPS = (  # in the order that matters if time runs out
    ("train", "planned"),
    ("train", "points"),
    ("baseline",),
    ("final", True),
    # A run scored again on validation (scripts/a2_eval.py): its arguments, and a row it writes.
    ("evaluate", "planned", "--enlarge 1.5 2 3 4", "lowres enlarged 4x"),
    ("evaluate", "planned", "--painted", "painted map, sharp"),
    ("evaluate", "planned", "--nms 0.5", "NMS 0.5, sharp"),
    ("evaluate", "planned", "--annotated", "annotated masks, sharp"),
    ("freeze",),
    ("dslr",),
    ("train", "source"),
    ("evaluate", "source", "--annotated", "annotated masks, sharp"),
    ("train", "stride2"),
    ("final", False),
    ("freeze",),
    ("dslr",),
)
CHOICE = pathlib.Path("results/plots/final_choice.json")
FROZEN = pathlib.Path("results/plots/freeze.json")  # written by scripts/a2_freeze.py
DSLR = pathlib.Path("data/interim/dslr")  # scripts/a2_dslr.py: <run>/done.json when complete


def trials():
    stats = pathlib.Path("instance_stats.json")
    return json.loads(stats.read_text())["trials"] if stats.exists() else []


def logged(run):
    return any(r["run_id"] == run for r in trials())


def run_id(name, masks):
    return f"{RUNS[name][0].format(masks=masks)}_s{SEED}"


def trainer(args):
    """The trainer's command, with the settings the job's probe found this GPU share can run."""
    kept = pathlib.Path("checkpoints/a2/settings_that_run")
    fallback = kept.read_text().split() if kept.exists() else []
    return " ".join(["-m src.instance.train", *fallback, *args])


def train(name, masks):
    if name == "source" and masks == "source":
        return None  # the planned run already is the one on the masks as annotated
    if logged(run_id(name, masks)):
        return None
    settings = {"masks": masks} | RUNS[name][1]
    args = [f"--name {run_id(name, masks).removesuffix(f'_s{SEED}')}"]
    return trainer(args + [f"--set {k}={v}" for k, v in settings.items()])


def evaluate(name, args, row, masks):
    if masks == "source" and (name == "source" or "--annotated" in args):
        return None  # no such run, and the references already are the masks as annotated
    run = run_id(name, masks)
    done = pathlib.Path(f"results/plots/{run}/eval.json")
    if not logged(run) or (done.exists() and row in json.loads(done.read_text())):
        return None
    return f"-m scripts.a2_eval {run} {args}"


def choose(masks):
    """The final model's choice among the runs validated so far; None if there is none."""
    rows = trials()
    scores = {}
    for r in rows:
        per_epoch = r["val_metrics"].get("selection_score_per_epoch")
        if per_epoch and "source_val" in r["val_metrics"]:  # a validated run of ours
            scores[r["run_id"]] = max(v for v in per_epoch if v is not None)
    if not scores:
        return None
    best = max(scores, key=scores.get)
    planned = run_id("planned", masks)
    if planned in scores and scores[best] - scores[planned] < BAND:
        best = planned
    row = next(r for r in rows if r["run_id"] == best)
    semantic = json.loads(pathlib.Path("semantic_stats.json").read_text())["trials"]
    settings = json.loads(pathlib.Path(f"results/plots/{best}/settings.json").read_text())
    return {
        "selection_scores": {k: round(v, 4) for k, v in sorted(scores.items())},
        "band": BAND,
        "chosen": best,
        "final_run": f"{best.removesuffix(f'_s{SEED}')}_final_s{SEED}",
        "stop_epoch": row["val_metrics"]["best_epoch"],
        "instance_threshold": row["threshold"],
        "semantic_threshold": next(r for r in semantic if r["run_id"] == best)["threshold"],
        "settings": {k: settings[k] for k in SETTINGS},
    }


def final(first, masks):
    if first and CHOICE.exists():
        choice = json.loads(CHOICE.read_text())  # made earlier: that run is finished first
    else:
        choice = choose(masks)
        if choice is None:
            return None
        CHOICE.parent.mkdir(parents=True, exist_ok=True)
        CHOICE.write_text(json.dumps(choice, indent=2) + "\n")
    if logged(choice["final_run"]):
        return None
    args = [f"--name {choice['final_run'].removesuffix(f'_s{SEED}')}", "--set final=true"]
    args += [
        f"--set {k}={choice[k]}" for k in ("stop_epoch", "instance_threshold", "semantic_threshold")
    ]
    return trainer(args + [f"--set {k}={v}" for k, v in choice["settings"].items()])


def freeze():
    """Once the chosen final run is trained, unless it is the one already frozen."""
    if not CHOICE.exists():
        return None
    run = json.loads(CHOICE.read_text())["final_run"]
    if not logged(run) or (FROZEN.exists() and json.loads(FROZEN.read_text())["final_run"] == run):
        return None
    return "-m scripts.a2_freeze"


def dslr():
    """Once a model is frozen, until it and the baseline have predicted the DSLR sample."""
    if not FROZEN.exists():
        return None
    runs = json.loads(FROZEN.read_text())["final_run"], BASELINE
    return None if all((DSLR / r / "done.json").exists() for r in runs) else "-m scripts.a2_dslr"


def command(i, masks):
    """What step i (from 1) still has to run, as arguments of `python -u`; None if nothing."""
    if i > len(STEPS):
        return None
    kind, *rest = STEPS[i - 1]
    if kind == "baseline":
        return None if logged(BASELINE) else "-m scripts.a1_baseline"
    if kind in ("freeze", "dslr"):
        return {"freeze": freeze, "dslr": dslr}[kind]()
    return {"train": train, "evaluate": evaluate, "final": final}[kind](*rest, masks)


if __name__ == "__main__":
    print(command(int(sys.argv[1]), sys.argv[2]) or "", end="")
