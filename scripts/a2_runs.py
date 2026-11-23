"""Assignment II's GPU steps in order, and the rule that picks the final model.

    python -m scripts.a2_runs <i> <masks>     # the command of step i, if it still has work

scripts/slurm/a2_steps.sh asks for steps 1, 2, 3, ... and runs what is printed (as arguments
of `python -u`). A step with nothing left to do prints nothing, so a job submitted again goes
on where the last one stopped. A job asks for each number once, so while one runs, steps may
be added to the list (STEPS) or reordered after the step that is running, but none moved or
removed before it: the numbers would shift and a step would be skipped until the next job.
<masks> says which masks exist: sam, or source if SAM's could not be made.

Every run is trained once on the fixed split, the validation boards held out. A run's score is
what its checkpoint was chosen by: the mean over the sharp and lowres validation boards of
12 C1 + 16 C2, at its best epoch.

The choice: the highest score wins, except that the planned model is kept unless a run beats
it by at least BAND (a smaller gain is inside the noise of one run). It is made twice.
- Once the planned model and its stock-loss ablation (RUNS) are validated, so that a frozen
  model exists early: the winner is trained again on every official train board, validation
  boards included, with the same settings, stopped at its best epoch, with its thresholds
  (<winner>_final). That choice stands until its run is trained.
- Again after the last run. The runs in between (GROW) each change one thing in the best run so
  far, so a change is always tried on the model it would be added to; which run a step grew
  from is fixed when the step first comes up (results/plots/steps.json).
Two runs learn from other labels (PILOT: SAM's mask of every component; a teacher copy's own
instances) and cannot be judged by the annotations they no longer follow. They are judged
against a teacher copy that made none of their labels (scripts/a2_adopt.py; the rule and its
gates are in docs/notes/assignment2.md). A run adopted that way stands as the choice.

Once a model is frozen, runs are compared the way it is used: the lowres boards are then
enlarged by the factor the freeze chose (DEPLOYED rows, scripts/a2_eval.py), not by the planned
one each run's own validation used. A run not scored that way yet is not a candidate.
The scores and each choice are written to results/plots/final_choice.json. Only validation
numbers are read.

After each final run its inference settings are frozen into the two checkpoint files
(scripts/a2_freeze.py), and it predicts the fixed sample of DSLR photos (scripts/a2_dslr.py).
Each validated run's predictions on the validation boards are kept (scripts/a2_valdump.py), so
that runs can be compared board by board, and scored against our own copy of the grading
teacher (scripts/a2_teacher.py), a diagnostic on source data.
"""

import json
import pathlib
import sys

SEED = 1337
BAND = 0.14  # of 28: half a percent, the band Assignment I used
RUNS = {  # name: (run name, settings changed from the planned model's)
    "planned": ("m2f_{masks}", {}),
    "points": ("m2f_{masks}_points", {"match": "points", "loss": "points"}),  # the stock loss
}
RUNS["annotated"] = ("m2f_{masks}_annotated", {"masks": "source"})  # masks as annotated, not SAM's
GROW = {  # name: settings changed in the best run so far; the run is named <that run>_<name>
    "densematch": {"match": "dense"},  # if the stock loss won: its mask loss, our matching
    "stride2": {"mask_stride": 2},
    "longer": {"epochs": 45},  # the planned model was still improving at epoch 30
    "teacher": {"masks": "teacher"},  # labels: a teacher copy's instances (scripts/a2_teacher.py)
    "samall": {"masks": "samall"},  # labels: SAM's mask of every component, unchecked
}
PILOT = ("teacher", "samall")  # label sources judged against the judge, not the annotations
JUDGE = "r640"  # the teacher copy with another recipe; it makes no labels
GATE = 0.662  # C2 with the first copy, sharp validation boards, a copy needs for the pilot
FOLDS = 5  # as in scripts/a2_teacher.py
SETTINGS = ("match", "loss", "masks", "mask_stride", "amp", "batch_size")  # the final run keeps
NOT_CARRIED = ("seed", "final", "stop_epoch", "instance_threshold", "semantic_threshold")
BASELINE = "a1_maskrcnn_baseline"
# scripts/a2_eval.py's arguments and row for the lowres boards at the frozen model's enlargement
DEPLOYED = ("--enlarge {factor}", "lowres enlarged {factor}x")
STEPS = (  # in the order that matters if time runs out
    ("train", "planned"),
    ("train", "points"),
    ("baseline",),
    ("final", True),
    # A run scored again on validation (scripts/a2_eval.py): its arguments, and a row it
    # writes. "base" is the run the first choice made.
    ("evaluate", "base", "--enlarge 1.5 2 3 4", "lowres enlarged 4x"),
    ("evaluate", "base", "--painted", "painted map, sharp"),
    ("evaluate", "base", "--nms 0.5", "NMS 0.5, sharp"),
    ("evaluate", "base", "--annotated", "annotated masks, sharp"),
    ("freeze",),
    ("dslr",),
    ("valdump", "planned"),
    ("valdump", "points"),
    # Our copy of the grading teacher (scripts/a2_teacher.py), and the two runs against it.
    ("teacher", "train", None),
    ("teacher", "predict", None),
    ("teacher", "score", "planned"),
    ("teacher", "score", "points"),
    # From here a model is frozen: every run is also scored at the enlargement it deploys.
    ("evaluate", "planned", *DEPLOYED),
    ("evaluate", "points", *DEPLOYED),
    # The teacher copy on the DSLR sample, kept closed like our own predictions of it. And a
    # second copy (another seed): two copies' agreement is the most a student could reach.
    ("teacher", "dslr", None),
    ("teacher", "train", "s2"),
    ("teacher", "predict", "s2"),
    # The pilot (docs/notes/assignment2.md). Its judge, and gate 1: the judge against copy 1.
    ("teacher", "train", JUDGE),
    ("teacher", "predict", JUDGE),
    ("teacher", "copies", JUDGE),
    ("teacher", "enlargements", None),  # the first copy on coarse boards, by enlargement
    ("labels", "samall"),  # twice: the masks, then the tiles' annotations cut from them
    ("labels", "samall"),
    # The run on SAM's mask of every component first: it needs no further copy.
    ("grow", "samall"),
    ("evaluate", "samall", *DEPLOYED),
    ("valdump", "samall"),
    ("adopt",),
    # The copies that label the training boards; gate 2 after the first of them.
    ("teacher", "train", "g0"),
    ("teacher", "predict", "g0"),
    ("teacher", "copies", "g0"),
    *(("teacher", "train", f"g{k}") for k in range(1, FOLDS)),
    *(("teacher", "label", f"g{k}") for k in range(FOLDS)),
    ("labels", "teacher"),
    ("labels", "teacher"),
    ("grow", "teacher"),
    ("evaluate", "teacher", *DEPLOYED),
    ("valdump", "teacher"),
    ("adopt",),  # again, with both runs
    ("final", False),
    ("freeze",),
    ("dslr",),
    ("report",),  # the frozen model and the baseline on source test, at the frozen settings
    # Runs on the annotations: ablations for the report, and candidates if nothing was adopted.
    ("grow", "densematch"),
    ("evaluate", "densematch", *DEPLOYED),
    ("valdump", "densematch"),
    ("grow", "stride2"),
    ("evaluate", "stride2", *DEPLOYED),
    ("valdump", "stride2"),
    ("adopt",),  # if it grew from an adopted run, it is judged as that run was
    ("train", "annotated"),
    ("evaluate", "annotated", *DEPLOYED),
    ("evaluate", "annotated", "--annotated", "annotated masks, sharp"),
    ("final", False),
    ("freeze",),
    ("dslr",),
    ("report",),
    # Added once every run above had a score: a longer schedule, under the same rule.
    ("grow", "longer"),
    ("evaluate", "longer", *DEPLOYED),
    ("valdump", "longer"),
    ("final", False),
    ("freeze",),
    ("dslr",),
    ("report",),
)
CHOICE = pathlib.Path("results/plots/final_choice.json")
GROWN = pathlib.Path("results/plots/steps.json")  # which run each GROW step became
FROZEN = pathlib.Path("results/plots/freeze.json")  # written by scripts/a2_freeze.py
DSLR = pathlib.Path("data/interim/dslr")  # scripts/a2_dslr.py: <run>/done.json when complete
VAL_PRED = pathlib.Path("data/interim/val_pred")  # scripts/a2_valdump.py, the same way
TEACHER = pathlib.Path("checkpoints/teacher/yolo26l")  # scripts/a2_teacher.py
REPORT = pathlib.Path("results/plots/frozen_source_test.json")  # scripts/a2_report.py
ADOPT = pathlib.Path("results/plots/adoption.json")  # scripts/a2_adopt.py
INTERIM = pathlib.Path("data/interim")


def trials():
    stats = pathlib.Path("instance_stats.json")
    return json.loads(stats.read_text())["trials"] if stats.exists() else []


def logged(run):
    return any(r["run_id"] == run for r in trials())


def run_id(name, masks):
    return f"{RUNS[name][0].format(masks=masks)}_s{SEED}"


def deployed():
    """The enlargement the frozen model predicts a photo at, as text; None before a freeze."""
    if not FROZEN.exists():
        return None
    return f"{json.loads(FROZEN.read_text())['inference']['enlarge']:g}"


def score_of(row):
    """What a validated run is chosen by: the mean of its sharp and lowres scores at its best
    epoch. Once a model is frozen, the lowres one is the run's score with the boards enlarged
    as that model enlarges a photo (None until scripts/a2_eval.py has scored it so)."""
    metrics, factor = row["val_metrics"], deployed()
    if factor is None:
        return max(v for v in metrics["selection_score_per_epoch"] if v is not None)
    path = pathlib.Path(f"results/plots/{row['run_id']}/eval.json")
    low = (json.loads(path.read_text()) if path.exists() else {}).get(
        DEPLOYED[1].format(factor=factor)
    )
    if low is None:
        return None
    sharp = metrics["selection_score_parts"][str(metrics["best_epoch"])]["sharp"]
    return (sharp + low["proxy"]) / 2


def trainer(args):
    """The trainer's command, with the settings the job's probe found this GPU share can run."""
    kept = pathlib.Path("checkpoints/a2/settings_that_run")
    fallback = kept.read_text().split() if kept.exists() else []
    return " ".join(["-m src.instance.train", *fallback, *args])


def settings_of(run):
    """A run's resolved settings (written when it starts); {} if it never started."""
    path = pathlib.Path(f"results/plots/{run}/settings.json")
    return json.loads(path.read_text()) if path.exists() else {}


def differing(settings, masks, skip=()):
    """--set arguments for the masks and for every other setting that differs from the planned
    run's."""
    planned = settings_of(run_id("planned", masks))
    args = [f"--set masks={settings['masks']}"]
    for k, v in settings.items():
        if k != "masks" and k not in NOT_CARRIED and k not in skip and planned.get(k) != v:
            args.append(
                f"--set {k}={v if isinstance(v, str) else json.dumps(v, separators=(',', ':'))}"
            )
    return args


def resolve(name, masks):
    """The run a step's name stands for; None if there is none (yet)."""
    if name in RUNS:
        return run_id(name, masks)
    if name == "base":
        choice = json.loads(CHOICE.read_text()) if CHOICE.exists() else {}
        return choice.get("first", choice.get("chosen"))
    grown = json.loads(GROWN.read_text()) if GROWN.exists() else {}
    return grown.get(name, {}).get("run")


def train(name, masks):
    if logged(run_id(name, masks)) or RUNS[name][1].get("masks") == masks:
        return None  # done, or the planned run already is this one
    settings = {"masks": masks} | RUNS[name][1]
    args = [f"--name {run_id(name, masks).removesuffix(f'_s{SEED}')}"]
    return trainer(args + [f"--set {k}={v}" for k, v in settings.items()])


def grow(name, masks):
    """A run that changes one thing (GROW) in the best validated run so far, the one a choice
    made now would pick. Nothing to run if that run already has the change. A change of labels
    (PILOT) is made to the run chosen on the annotations; any other change, to a run adopted
    against the judge if there is one, and the new run is then judged the same way."""
    grown = json.loads(GROWN.read_text()) if GROWN.exists() else {}
    labels = GROW[name].get("masks")
    if labels in PILOT and not (INTERIM / f"tiles/train/annotations_{labels}.json").exists():
        return None  # its labels are not made (yet, or a gate stopped them)
    if name not in grown:
        choice = choose(masks, adopted=labels not in PILOT)
        if choice is None:
            return None
        base = choice["chosen"]
        if all(settings_of(base).get(k) == v for k, v in GROW[name].items()):
            grown[name] = {"skipped": f"{base} already has it"}
        else:
            run = f"{base.removesuffix(f'_s{SEED}')}_{name}_s{SEED}"
            grown[name] = {"run": run, "grown_from": base}
        GROWN.write_text(json.dumps(grown, indent=2) + "\n")
    step = grown[name]
    if "run" not in step or logged(step["run"]):
        return None
    settings = settings_of(step["grown_from"]) | GROW[name]
    args = [f"--name {step['run'].removesuffix(f'_s{SEED}')}"]
    return trainer(args + differing(settings, masks))


def evaluate(name, args, row, masks):
    if masks == "source" and "--annotated" in args:
        return None  # the references already are the masks as annotated
    run, factor = resolve(name, masks), deployed()
    if run is None or not logged(run) or (factor is None and "{factor}" in args):
        return None
    args, row = args.format(factor=factor), row.format(factor=factor)
    done = pathlib.Path(f"results/plots/{run}/eval.json")
    if done.exists() and row in json.loads(done.read_text()):
        return None
    return f"-m scripts.a2_eval {run} {args}"


def valdump(name, masks):
    run = resolve(name, masks)
    if run is None or not logged(run) or (VAL_PRED / run / "done.json").exists():
        return None
    return f"-m scripts.a2_valdump {run}"


def teacher(what, arg, masks):
    """A copy is trained once and run on the validation boards once (arg: its seed, if it is
    not the first copy). A run (arg) is scored against the first copy once that run's
    validation predictions are kept. The first copy predicts the DSLR sample once a model is
    frozen, at that model's enlargement and at the photo's own size."""
    named = what in ("train", "predict", "copies", "label") and arg
    tag, copy = (f"_{arg}", f" --copy {arg}") if named else ("", "")
    trained = (TEACHER.with_name(TEACHER.name + tag) / "done.json").exists()
    predicted = (VAL_PRED / f"teacher_yolo26l{tag}" / "done.json").exists()
    if named and arg.startswith("g"):  # a fold copy: only once the pilot's gates are passed
        first = arg == "g0" and what != "label"  # the copy gate 2 is measured on
        if not gate(JUDGE) or not (first or gate("g0")):
            return None
    if what == "train":
        return None if trained else "-m scripts.a2_teacher train" + copy
    if what == "predict":
        return "-m scripts.a2_teacher predict" + copy if trained and not predicted else None
    if what == "enlargements":
        done = pathlib.Path("results/plots/teacher/enlargements.json").exists()
        return "-m scripts.a2_teacher enlargements" if predicted and not done else None
    if what == "copies":
        scored = pathlib.Path(f"results/plots/teacher/copies_{arg}.json").exists()
        return "-m scripts.a2_teacher copies" + copy if predicted and not scored else None
    if what == "label":
        done = (INTERIM / "teacher_labels" / f"{arg}.json").exists()
        return "-m scripts.a2_teacher label" + copy if trained and not done else None
    if what == "dslr":
        sizes = (deployed(), "1")
        done = all((DSLR / f"teacher_yolo26l_x{e}" / "done.json").exists() for e in sizes)
        return "-m scripts.a2_teacher dslr" if trained and FROZEN.exists() and not done else None
    run = resolve(arg, masks)
    if not predicted or run is None or not (VAL_PRED / run / "done.json").exists():
        return None
    scored = pathlib.Path(f"results/plots/teacher/{run}.json").exists()
    return None if scored else f"-m scripts.a2_teacher score {run}"


def gate(tag):
    """Whether a teacher copy agrees with the first one enough for the pilot to go on."""
    path = pathlib.Path(f"results/plots/teacher/copies_{tag}.json")
    return path.exists() and json.loads(path.read_text())["sharp_c2_mean"] >= GATE


def labels(name):
    """The pilot's label files, made on the GPU node: SAM's mask of every component, or the
    fold copies' instances; then the training tiles' annotations cut from them."""
    if (INTERIM / f"tiles/train/annotations_{name}.json").exists():
        return None
    if (INTERIM / f"combined_train_{name}.json").exists():
        return f"-m scripts.build_tiles --masks {name}"
    if name == "samall":
        return "-m scripts.sam_masks --all"
    labelled = all((INTERIM / "teacher_labels" / f"g{k}.json").exists() for k in range(FOLDS))
    return "-m scripts.a2_teacher labels" if labelled else None


def pilot(run):
    return settings_of(run).get("masks") in PILOT


def adopt(masks):
    """Once the judge has predicted: judge the pilot's validated runs that are not judged yet."""
    if not (VAL_PRED / f"teacher_yolo26l_{JUDGE}" / "done.json").exists():
        return None
    ready = [
        r["run_id"]
        for r in trials()
        if pilot(r["run_id"])
        and "source_val" in r["val_metrics"]
        and (VAL_PRED / r["run_id"] / "done.json").exists()
        and score_of(r) is not None
    ]
    judged = json.loads(ADOPT.read_text())["runs"] if ADOPT.exists() else {}
    return f"-m scripts.a2_adopt {masks}" if set(ready) - set(judged) else None


def choose(masks, adopted=True):
    """The final model's choice among the runs validated so far; None if there is none.
    adopted=False: the choice on the annotations alone, which the pilot's runs are judged
    against."""
    rows = trials()
    scores = {}
    for r in rows:
        per_epoch = r["val_metrics"].get("selection_score_per_epoch")
        validated = per_epoch and "source_val" in r["val_metrics"]  # a validated run of ours
        if validated and not pilot(r["run_id"]):
            scores[r["run_id"]] = score_of(r)
    scores = {k: v for k, v in scores.items() if v is not None}
    if not scores:
        return None
    best = max(scores, key=scores.get)
    planned = run_id("planned", masks)
    if planned in scores and scores[best] - scores[planned] < BAND:
        best = planned
    won = json.loads(ADOPT.read_text())["adopted"] if adopted and ADOPT.exists() else None
    best = won or best  # a run adopted against the judge stands
    row = next(r for r in rows if r["run_id"] == best)
    semantic = json.loads(pathlib.Path("semantic_stats.json").read_text())["trials"]
    settings = json.loads(pathlib.Path(f"results/plots/{best}/settings.json").read_text())
    return {
        "selection_scores": {k: round(v, 4) for k, v in sorted(scores.items())},
        "lowres_enlarged": deployed() or "as planned",
        "adopted_against_the_judge": won,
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
        # A grown run may differ from the planned one in any setting: the final run keeps all.
        choice["more"] = differing(settings_of(choice["chosen"]), masks, skip=SETTINGS)[1:]
        before = json.loads(CHOICE.read_text()) if CHOICE.exists() else choice
        choice["first"] = before.get("first", before["chosen"])  # the first choice's run
        CHOICE.parent.mkdir(parents=True, exist_ok=True)
        CHOICE.write_text(json.dumps(choice, indent=2) + "\n")
    if logged(choice["final_run"]):
        return None
    args = [f"--name {choice['final_run'].removesuffix(f'_s{SEED}')}", "--set final=true"]
    args += [
        f"--set {k}={choice[k]}" for k in ("stop_epoch", "instance_threshold", "semantic_threshold")
    ]
    args += [f"--set {k}={v}" for k, v in choice["settings"].items()]
    return trainer(args + choice.get("more", []))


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


def report():
    """Once a model is frozen, unless that model's rows are already there."""
    if not FROZEN.exists():
        return None
    run = json.loads(FROZEN.read_text())["final_run"]
    done = REPORT.exists() and json.loads(REPORT.read_text())["final_run"] == run
    return None if done else "-m scripts.a2_report"


def command(i, masks):
    """What step i (from 1) still has to run, as arguments of `python -u`; None if nothing."""
    if i > len(STEPS):
        return None
    kind, *rest = STEPS[i - 1]
    if kind == "baseline":
        return None if logged(BASELINE) else "-m scripts.a1_baseline"
    if kind in ("freeze", "dslr", "report"):
        return {"freeze": freeze, "dslr": dslr, "report": report}[kind]()
    if kind == "labels":
        return labels(*rest)
    kinds = {"train": train, "grow": grow, "evaluate": evaluate, "valdump": valdump}
    kinds |= {"final": final, "teacher": teacher, "adopt": adopt}
    return kinds[kind](*rest, masks)


if __name__ == "__main__":
    print(command(int(sys.argv[1]), sys.argv[2]) or "", end="")
