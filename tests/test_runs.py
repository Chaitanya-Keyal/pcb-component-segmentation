"""The GPU job's step list (scripts/a2_runs.py): what each step runs, and when nothing is left.

python -m pytest tests
"""

import json
import pathlib

from scripts import a2_runs

SCORES = {"m2f_sam": 14.2, "m2f_sam_points": 13.9, "m2f_source": 14.0, "m2f_sam_stride2": 14.9}
FINAL = (
    "-m src.instance.train --name {} --set final=true --set stop_epoch=25"
    " --set instance_threshold=0.4 --set semantic_threshold=0.3 --set match={} --set loss={}"
    " --set masks={} --set mask_stride={} --set amp=True --set batch_size=8"
)


def fake(command, scores):
    """Leave the files the command's real run would."""
    words = command.split()
    if "src.instance.train" in command or "a1_baseline" in command:
        name = words[words.index("--name") + 1] if "--name" in words else None
        run = f"{name}_s1337" if name else a2_runs.BASELINE
        for task, threshold in (("instance", 0.4), ("semantic", 0.3)):
            path = pathlib.Path(f"{task}_stats.json")
            doc = json.loads(path.read_text()) if path.exists() else {"trials": []}
            metrics = {"best_epoch": 25}
            if name in scores:  # a validated run
                metrics |= {"selection_score_per_epoch": [None, scores[name]], "source_val": {}}
            doc["trials"].append({"run_id": run, "val_metrics": metrics, "threshold": threshold})
            path.write_text(json.dumps(doc))
        settings = {"match": "dense", "loss": "dense", "mask_stride": 4, "amp": True}
        settings |= {"batch_size": 8} | dict(w.split("=") for w in words if "=" in w)
        out = pathlib.Path(f"results/plots/{run}")
        out.mkdir(parents=True, exist_ok=True)
        (out / "settings.json").write_text(json.dumps(settings))
    elif "a2_eval" in command:
        row = next(s[3] for s in a2_runs.STEPS if s[2:3] == (" ".join(words[3:]),))
        path = pathlib.Path(f"results/plots/{words[2]}/eval.json")
        done = json.loads(path.read_text()) if path.exists() else {}
        path.write_text(json.dumps(done | {row: {}}))
    elif "a2_freeze" in command:
        run = json.loads(a2_runs.CHOICE.read_text())["final_run"]
        a2_runs.FROZEN.write_text(json.dumps({"final_run": run}))
    else:
        assert command == "-m scripts.a2_dslr"
        for run in (json.loads(a2_runs.FROZEN.read_text())["final_run"], a2_runs.BASELINE):
            (a2_runs.DSLR / run).mkdir(parents=True, exist_ok=True)
            (a2_runs.DSLR / run / "done.json").write_text("{}")


def walk(masks, scores, steps=None):
    """The commands the steps give, each run before the next step is asked."""
    ran = []
    for i in steps or range(1, len(a2_runs.STEPS) + 3):
        command = a2_runs.command(i, masks)
        if command:
            ran.append(command)
            fake(command, scores)
    return ran


def test_every_step_in_order_and_then_nothing_is_left(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert walk("sam", SCORES) == [
        "-m src.instance.train --name m2f_sam --set masks=sam",
        "-m src.instance.train --name m2f_sam_points --set masks=sam --set match=points"
        " --set loss=points",
        "-m scripts.a1_baseline",
        FINAL.format("m2f_sam_final", "dense", "dense", "sam", 4),
        "-m scripts.a2_eval m2f_sam_s1337 --enlarge 1.5 2 3 4",
        "-m scripts.a2_eval m2f_sam_s1337 --painted",
        "-m scripts.a2_eval m2f_sam_s1337 --nms 0.5",
        "-m scripts.a2_eval m2f_sam_s1337 --annotated",
        "-m scripts.a2_freeze",
        "-m scripts.a2_dslr",
        "-m src.instance.train --name m2f_source --set masks=source",
        "-m scripts.a2_eval m2f_source_s1337 --annotated",
        "-m src.instance.train --name m2f_sam_stride2 --set masks=sam --set mask_stride=2",
        FINAL.format("m2f_sam_stride2_final", "dense", "dense", "sam", 2),  # it won by 0.7
        "-m scripts.a2_freeze",
        "-m scripts.a2_dslr",
    ]
    assert walk("sam", SCORES) == []
    choice = json.loads(a2_runs.CHOICE.read_text())
    assert choice["chosen"] == "m2f_sam_stride2_s1337" and choice["selection_scores"] == {
        f"{name}_s1337": score for name, score in SCORES.items()
    }


def test_the_planned_model_is_kept_unless_beaten_by_the_band(tmp_path, monkeypatch):
    for points, winner in ((14.2 + a2_runs.BAND - 0.01, "m2f_sam"), (14.35, "m2f_sam_points")):
        folder = tmp_path / winner
        folder.mkdir()
        monkeypatch.chdir(folder)
        ran = walk("sam", {"m2f_sam": 14.2, "m2f_sam_points": points}, steps=range(1, 5))
        assert ran[-1].split()[3] == f"{winner}_final"


def test_the_first_choice_stands_until_its_run_is_trained(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    walk("sam", SCORES, steps=(1, 2, 3))
    first = a2_runs.command(4, "sam")  # the final run starts, and the job is cut short
    fake("-m src.instance.train --name m2f_sam_stride2 --set masks=sam --set mask_stride=2", SCORES)
    assert first == FINAL.format("m2f_sam_final", "dense", "dense", "sam", 4)
    assert a2_runs.command(4, "sam") == first
    again = a2_runs.command(14, "sam")  # the choice after the last run looks at every run
    assert again == FINAL.format("m2f_sam_stride2_final", "dense", "dense", "sam", 2)


def test_without_sam_masks_the_planned_run_is_the_one_on_the_masks_as_annotated(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    scores = {"m2f_source": 14.0, "m2f_source_points": 13.0, "m2f_source_stride2": 13.5}
    assert walk("source", scores) == [
        "-m src.instance.train --name m2f_source --set masks=source",
        "-m src.instance.train --name m2f_source_points --set masks=source --set match=points"
        " --set loss=points",
        "-m scripts.a1_baseline",
        FINAL.format("m2f_source_final", "dense", "dense", "source", 4),
        "-m scripts.a2_eval m2f_source_s1337 --enlarge 1.5 2 3 4",
        "-m scripts.a2_eval m2f_source_s1337 --painted",
        "-m scripts.a2_eval m2f_source_s1337 --nms 0.5",
        "-m scripts.a2_freeze",
        "-m scripts.a2_dslr",
        "-m src.instance.train --name m2f_source_stride2 --set masks=source --set mask_stride=2",
    ]


def test_training_runs_take_the_settings_the_probe_found(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    kept = pathlib.Path("checkpoints/a2/settings_that_run")
    kept.parent.mkdir(parents=True)
    kept.write_text("\n")
    assert a2_runs.command(1, "sam") == "-m src.instance.train --name m2f_sam --set masks=sam"
    kept.write_text("--set amp=false --set batch_size=4\n")
    assert a2_runs.command(1, "sam") == (
        "-m src.instance.train --set amp=false --set batch_size=4 --name m2f_sam --set masks=sam"
    )
