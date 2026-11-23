"""The GPU job's step list (scripts/a2_runs.py): what each step runs, and when nothing is left.

python -m pytest tests
"""

import json
import pathlib

import yaml

from scripts import a2_runs

TRAIN = "-m src.instance.train --name "
FINAL = (
    TRAIN + "{} --set final=true --set stop_epoch=25 --set instance_threshold=0.4"
    " --set semantic_threshold=0.3 --set match={} --set loss={} --set masks={}"
    " --set mask_stride={} --set amp=True --set batch_size=8"
)
TEACHER = ["-m scripts.a2_teacher train", "-m scripts.a2_teacher predict"]
TEACHER += [f"-m scripts.a2_teacher score m2f_sam{p}_s1337" for p in ("", "_points")]
MORE = ["-m scripts.a2_teacher dslr"]  # the first copy on the DSLR sample; a second copy
MORE += [f"-m scripts.a2_teacher {what} --seed 2" for what in ("train", "predict")]
DEFAULTS = {"match": "dense", "loss": "dense", "mask_stride": 4, "amp": True, "batch_size": 8}
DEFAULTS |= {"num_queries": 100, "scale_range": [0.5, 2.0], "nms": None, "final": False}


def fake(command, scores):
    """Leave the files the command's real run would. scores: a validated run's score, by name;
    "<name>@<factor>" is its lowres score at that enlargement where it differs."""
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
                metrics["selection_score_parts"] = {
                    "25": dict.fromkeys(("sharp", "lowres"), scores[name])
                }
            doc["trials"].append({"run_id": run, "val_metrics": metrics, "threshold": threshold})
            path.write_text(json.dumps(doc))
        given = (w.split("=", 1) for w in words if "=" in w)
        settings = DEFAULTS | {k: yaml.safe_load(v) for k, v in given}
        out = pathlib.Path(f"results/plots/{run}")
        out.mkdir(parents=True, exist_ok=True)
        (out / "settings.json").write_text(json.dumps({"seed": 1337, **settings}))
    elif "a2_eval" in command:
        name = words[2].removesuffix("_s1337")
        if words[3] == "--enlarge":
            rows = {
                f"lowres enlarged {e}x": {"proxy": scores.get(f"{name}@{e}", scores[name])}
                for e in words[4:]
            }
        else:
            rows = {next(s[3] for s in a2_runs.STEPS if s[2:3] == (" ".join(words[3:]),)): {}}
        path = pathlib.Path(f"results/plots/{words[2]}/eval.json")
        done = json.loads(path.read_text()) if path.exists() else {}
        path.write_text(json.dumps(done | rows))
    elif "a2_freeze" in command:
        run = json.loads(a2_runs.CHOICE.read_text())["final_run"]
        a2_runs.FROZEN.write_text(json.dumps({"final_run": run, "inference": {"enlarge": 4.0}}))
    elif "a2_report" in command:
        run = json.loads(a2_runs.FROZEN.read_text())["final_run"]
        a2_runs.REPORT.write_text(json.dumps({"final_run": run}))
    elif "a2_valdump" in command:
        (a2_runs.VAL_PRED / words[2]).mkdir(parents=True)
        (a2_runs.VAL_PRED / words[2] / "done.json").write_text("{}")
    elif "a2_teacher" in command:
        tag = f"_s{words[-1]}" if "--seed" in words else ""
        made = {"train": [a2_runs.TEACHER.with_name(a2_runs.TEACHER.name + tag)]}
        made["predict"] = [a2_runs.VAL_PRED / f"teacher_yolo26l{tag}"]
        made["dslr"] = [a2_runs.DSLR / f"teacher_yolo26l_x{e}" for e in ("4", "1")]
        for folder in made.get(words[2], [pathlib.Path("results/plots/teacher")]):
            folder.mkdir(parents=True, exist_ok=True)
            (folder / ("done.json" if words[2] in made else f"{words[3]}.json")).write_text("{}")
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


def test_when_the_planned_model_wins_later_runs_grow_from_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    scores = {"m2f_sam": 14.2, "m2f_sam_points": 13.9, "m2f_sam_stride2": 14.9}
    scores["m2f_sam_stride2_annotated"] = 14.0
    assert walk("sam", scores) == [
        TRAIN + "m2f_sam --set masks=sam",
        TRAIN + "m2f_sam_points --set masks=sam --set match=points --set loss=points",
        "-m scripts.a1_baseline",
        FINAL.format("m2f_sam_final", "dense", "dense", "sam", 4),
        "-m scripts.a2_eval m2f_sam_s1337 --enlarge 1.5 2 3 4",
        "-m scripts.a2_eval m2f_sam_s1337 --painted",
        "-m scripts.a2_eval m2f_sam_s1337 --nms 0.5",
        "-m scripts.a2_eval m2f_sam_s1337 --annotated",
        "-m scripts.a2_freeze",
        "-m scripts.a2_dslr",
        "-m scripts.a2_valdump m2f_sam_s1337",
        "-m scripts.a2_valdump m2f_sam_points_s1337",
        *TEACHER,
        "-m scripts.a2_eval m2f_sam_points_s1337 --enlarge 4",  # the planned run already has it
        *MORE,
        # densematch: nothing, the planned model already matches on every pixel
        TRAIN + "m2f_sam_stride2 --set masks=sam --set mask_stride=2",
        "-m scripts.a2_eval m2f_sam_stride2_s1337 --enlarge 4",
        "-m scripts.a2_valdump m2f_sam_stride2_s1337",
        TRAIN + "m2f_sam_stride2_annotated --set masks=source --set mask_stride=2",  # on the best
        "-m scripts.a2_eval m2f_sam_stride2_annotated_s1337 --enlarge 4",
        "-m scripts.a2_eval m2f_sam_stride2_annotated_s1337 --annotated",
        FINAL.format("m2f_sam_stride2_final", "dense", "dense", "sam", 2),  # it won by 0.7
        "-m scripts.a2_freeze",
        "-m scripts.a2_dslr",
        "-m scripts.a2_report",
    ]
    assert walk("sam", scores) == []
    assert json.loads(a2_runs.CHOICE.read_text())["chosen"] == "m2f_sam_stride2_s1337"
    assert "skipped" in json.loads(a2_runs.GROWN.read_text())["densematch"]


def test_when_the_stock_loss_wins_later_runs_grow_from_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    scores = {"m2f_sam": 14.2, "m2f_sam_points": 14.5, "m2f_sam_points_densematch": 14.6}
    grown = "m2f_sam_points_densematch"
    scores |= {f"{grown}_stride2": 14.4, f"{grown}_annotated": 14.0}
    ran = walk("sam", scores)
    assert ran[3] == FINAL.format("m2f_sam_points_final", "points", "points", "sam", 4)
    assert ran[4] == "-m scripts.a2_eval m2f_sam_points_s1337 --enlarge 1.5 2 3 4"
    assert (
        ran[10:]
        == [
            "-m scripts.a2_valdump m2f_sam_s1337",
            "-m scripts.a2_valdump m2f_sam_points_s1337",
            *TEACHER,
            "-m scripts.a2_eval m2f_sam_s1337 --enlarge 4",  # the stock-loss run already has it
            *MORE,
            TRAIN + "m2f_sam_points_densematch --set masks=sam --set loss=points",
            "-m scripts.a2_eval m2f_sam_points_densematch_s1337 --enlarge 4",
            "-m scripts.a2_valdump m2f_sam_points_densematch_s1337",
            # densematch is ahead of the stock loss by less than the band: runs still grow from it
            TRAIN + "m2f_sam_points_densematch_stride2 --set masks=sam --set loss=points"
            " --set mask_stride=2",
            "-m scripts.a2_eval m2f_sam_points_densematch_stride2_s1337 --enlarge 4",
            "-m scripts.a2_valdump m2f_sam_points_densematch_stride2_s1337",
            TRAIN + "m2f_sam_points_densematch_annotated --set masks=source --set loss=points",
            "-m scripts.a2_eval m2f_sam_points_densematch_annotated_s1337 --enlarge 4",
            "-m scripts.a2_eval m2f_sam_points_densematch_annotated_s1337 --annotated",
            FINAL.format("m2f_sam_points_densematch_final", "dense", "points", "sam", 4),
            "-m scripts.a2_freeze",
            "-m scripts.a2_dslr",
            "-m scripts.a2_report",
        ]
    )
    assert walk("sam", scores) == []


def test_the_planned_model_is_kept_unless_beaten_by_the_band(tmp_path, monkeypatch):
    for points, winner in ((14.2 + a2_runs.BAND - 0.01, "m2f_sam"), (14.35, "m2f_sam_points")):
        folder = tmp_path / winner
        folder.mkdir()
        monkeypatch.chdir(folder)
        ran = walk("sam", {"m2f_sam": 14.2, "m2f_sam_points": points}, steps=range(1, 5))
        assert ran[-1].split()[3] == f"{winner}_final"


def test_after_a_freeze_runs_are_compared_at_the_enlargement_it_deploys(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # Stride 2 is ahead where each run validated itself (lowres enlarged 3x), not at the 4x the
    # frozen model uses: there the planned run scores (14.2 + 14.4) / 2, stride 2 (14.6 + 14.0) / 2.
    scores = {"m2f_sam": 14.2, "m2f_sam_points": 13.9, "m2f_sam_stride2": 14.6}
    scores |= {"m2f_sam@4": 14.4, "m2f_sam_stride2@4": 14.0, "m2f_sam_annotated": 13.0}
    ran = walk("sam", scores)
    assert TRAIN + "m2f_sam_annotated --set masks=source" in ran  # grown from the planned run
    assert sum("final=true" in c for c in ran) == 1  # and no second final run
    choice = a2_runs.choose("sam")
    assert choice["chosen"] == "m2f_sam_s1337" and choice["lowres_enlarged"] == "4"
    assert choice["selection_scores"]["m2f_sam_stride2_s1337"] == 14.3
    # a run not scored at that enlargement yet is not a candidate
    fake(TRAIN + "m2f_sam_late --set masks=sam", {"m2f_sam_late": 20.0})
    assert a2_runs.choose("sam")["chosen"] == "m2f_sam_s1337"


def test_the_first_choice_stands_until_its_run_is_trained(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    scores = {"m2f_sam": 14.2, "m2f_sam_points": 13.9, "m2f_sam_stride2": 14.9}
    walk("sam", scores, steps=(1, 2, 3))
    first = a2_runs.command(4, "sam")  # the final run starts, and the job is cut short
    fake(TRAIN + "m2f_sam_stride2 --set masks=sam --set mask_stride=2", scores)
    assert first == FINAL.format("m2f_sam_final", "dense", "dense", "sam", 4)
    assert a2_runs.command(4, "sam") == first
    last = a2_runs.STEPS.index(("final", False)) + 1  # the choice after the last run
    again = a2_runs.command(last, "sam")
    assert again == FINAL.format("m2f_sam_stride2_final", "dense", "dense", "sam", 2)
    assert a2_runs.command(4, "sam") == again  # and that one is then finished first


def test_a_final_run_keeps_every_setting_of_its_winner(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(a2_runs.GROW, "stride2", {"num_queries": 200, "scale_range": [0.4, 2.5]})
    scores = {"m2f_sam": 14.2, "m2f_sam_points": 13.9, "m2f_sam_stride2": 14.9}
    scores["m2f_sam_stride2_annotated"] = 14.0
    ran = walk("sam", scores)
    grown = TRAIN + "m2f_sam_stride2 --set masks=sam --set num_queries=200"
    assert grown + " --set scale_range=[0.4,2.5]" in ran
    final = FINAL.format("m2f_sam_stride2_final", "dense", "dense", "sam", 4)
    assert final + " --set num_queries=200 --set scale_range=[0.4,2.5]" in ran


def test_without_sam_masks_the_planned_run_is_the_one_on_the_masks_as_annotated(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    scores = {"m2f_source": 14.0, "m2f_source_points": 13.0, "m2f_source_stride2": 13.5}
    assert walk("source", scores) == [
        TRAIN + "m2f_source --set masks=source",
        TRAIN + "m2f_source_points --set masks=source --set match=points --set loss=points",
        "-m scripts.a1_baseline",
        FINAL.format("m2f_source_final", "dense", "dense", "source", 4),
        "-m scripts.a2_eval m2f_source_s1337 --enlarge 1.5 2 3 4",
        "-m scripts.a2_eval m2f_source_s1337 --painted",
        "-m scripts.a2_eval m2f_source_s1337 --nms 0.5",
        "-m scripts.a2_freeze",
        "-m scripts.a2_dslr",
        "-m scripts.a2_valdump m2f_source_s1337",
        "-m scripts.a2_valdump m2f_source_points_s1337",
        *(t.replace("_sam_", "_source_") for t in TEACHER),
        "-m scripts.a2_eval m2f_source_points_s1337 --enlarge 4",
        *(m.replace("_sam_", "_source_") for m in MORE),
        TRAIN + "m2f_source_stride2 --set masks=source --set mask_stride=2",
        "-m scripts.a2_eval m2f_source_stride2_s1337 --enlarge 4",
        "-m scripts.a2_valdump m2f_source_stride2_s1337",
        "-m scripts.a2_report",  # the first frozen model stays: its rows
    ]


def test_training_runs_take_the_settings_the_probe_found(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    kept = pathlib.Path("checkpoints/a2/settings_that_run")
    kept.parent.mkdir(parents=True)
    kept.write_text("\n")
    assert a2_runs.command(1, "sam") == TRAIN + "m2f_sam --set masks=sam"
    kept.write_text("--set amp=false --set batch_size=4\n")
    assert a2_runs.command(1, "sam") == (
        "-m src.instance.train --set amp=false --set batch_size=4 --name m2f_sam --set masks=sam"
    )
