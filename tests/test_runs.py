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
T = "-m scripts.a2_teacher "
TEACHER = [T + "train", T + "predict"]
TEACHER += [T + f"score m2f_sam{p}_s1337" for p in ("", "_points")]
MORE = [T + "dslr", T + "train --copy s2", T + "predict --copy s2"]
JUDGE = [T + f"{what} --copy r640" for what in ("train", "predict", "copies")]
JUDGE += [T + "enlargements"]  # and the first copy on coarse boards, by enlargement
SAMALL = ["-m scripts.sam_masks --all", "-m scripts.build_tiles --masks samall"]
FOLD0 = [T + f"{what} --copy g0" for what in ("train", "predict", "copies")]
FOLDS = [T + f"train --copy g{k}" for k in range(1, 5)]
FOLDS += [T + f"label --copy g{k}" for k in range(5)]
FOLDS += [T + "labels", "-m scripts.build_tiles --masks teacher"]
DEFAULTS = {"match": "dense", "loss": "dense", "mask_stride": 4, "amp": True, "batch_size": 8}
DEFAULTS |= {"num_queries": 100, "scale_range": [0.5, 2.0], "nms": None, "final": False}
ADOPT = "-m scripts.a2_adopt sam"
INTERIM = a2_runs.INTERIM
SCORES = {"m2f_sam": 14.2, "m2f_sam_points": 13.9, "m2f_sam_stride2": 14.9}
SCORES |= {"m2f_sam_teacher": 13.0, "m2f_sam_samall": 14.1, "m2f_sam_annotated": 14.0}
SCORES |= {"m2f_sam_stride2_longer": 14.5, "m2f_sam_longer": 14.0, "m2f_sam_teacher_longer": 13.0}
SCORES |= {"m2f_sam_teacher_stride2_longer": 13.0}


def grown(run, change):
    """The steps of a run grown by one change: trained, scored at 4x, its predictions kept."""
    steps = [TRAIN + f"{run} {change}", f"-m scripts.a2_eval {run}_s1337 --enlarge 4"]
    return [*steps, f"-m scripts.a2_valdump {run}_s1337"]


def fake(command, scores):
    """Leave the files the command's real run would. scores: a validated run's score, by name;
    "<name>@<factor>" its lowres score at that enlargement where it differs; "gate <copy>" a
    copy's agreement with the first (default: passes); "adopted" the run the judge prefers."""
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
                parts = dict.fromkeys(("sharp", "lowres"), scores[name])
                metrics["selection_score_parts"] = {"25": parts}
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
    elif "a2_adopt" in command:
        runs = [r["run_id"] for r in a2_runs.trials() if a2_runs.pilot(r["run_id"])]
        won = scores.get("adopted") if scores.get("adopted") in runs else None
        record = {"runs": {r: {} for r in runs}, "adopted": won}
        a2_runs.ADOPT.write_text(json.dumps(record))
    elif "sam_masks" in command or command == T + "labels":
        name = "samall" if "sam_masks" in command else "teacher"
        INTERIM.mkdir(parents=True, exist_ok=True)
        (INTERIM / f"combined_train_{name}.json").write_text("{}")
    elif "build_tiles" in command:
        (INTERIM / "tiles/train").mkdir(parents=True, exist_ok=True)
        (INTERIM / f"tiles/train/annotations_{words[-1]}.json").write_text("{}")
    elif "a2_teacher" in command:
        tag = words[words.index("--copy") + 1] if "--copy" in words else ""
        suffix = f"_{tag}" if tag else ""
        files = {"train": a2_runs.TEACHER.with_name(a2_runs.TEACHER.name + suffix) / "done.json"}
        files["predict"] = a2_runs.VAL_PRED / f"teacher_yolo26l{suffix}" / "done.json"
        files["copies"] = pathlib.Path(f"results/plots/teacher/copies_{tag}.json")
        files["label"] = INTERIM / "teacher_labels" / f"{tag}.json"
        files["score"] = pathlib.Path(f"results/plots/teacher/{words[-1]}.json")
        files["enlargements"] = pathlib.Path("results/plots/teacher/enlargements.json")
        made = [files[words[2]]] if words[2] in files else []
        if words[2] == "dslr":
            made = [a2_runs.DSLR / f"teacher_yolo26l_x{e}" / "done.json" for e in ("4", "1")]
        for path in made:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"sharp_c2_mean": scores.get(f"gate {tag}", 0.7)}))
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


def test_the_whole_list_when_the_planned_model_wins_and_nothing_is_adopted(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert walk("sam", SCORES) == [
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
        *JUDGE,
        *SAMALL,
        *grown("m2f_sam_samall", "--set masks=samall"),
        ADOPT,
        *FOLD0,
        *FOLDS,
        *grown("m2f_sam_teacher", "--set masks=teacher"),
        ADOPT,  # again, with both runs
        "-m scripts.a2_report",  # nothing adopted: the frozen model's rows
        # densematch: nothing, the planned model already matches on every pixel
        *grown("m2f_sam_stride2", "--set masks=sam --set mask_stride=2"),
        TRAIN + "m2f_sam_annotated --set masks=source",
        "-m scripts.a2_eval m2f_sam_annotated_s1337 --enlarge 4",
        "-m scripts.a2_eval m2f_sam_annotated_s1337 --annotated",
        FINAL.format("m2f_sam_stride2_final", "dense", "dense", "sam", 2),  # it won by 0.7
        "-m scripts.a2_freeze",
        "-m scripts.a2_dslr",
        "-m scripts.a2_report",
        # a longer schedule grows from it; ahead by less than the band, so nothing changes
        *grown("m2f_sam_stride2_longer", "--set masks=sam --set mask_stride=2 --set epochs=45"),
    ]
    assert walk("sam", SCORES) == []
    choice = json.loads(a2_runs.CHOICE.read_text())
    assert choice["chosen"] == "m2f_sam_stride2_s1337" and not choice["adopted_against_the_judge"]
    assert "skipped" in json.loads(a2_runs.GROWN.read_text())["densematch"]


def test_a_run_adopted_against_the_judge_becomes_the_final_model_and_stands(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    scores = SCORES | {"m2f_sam_teacher_stride2": 13.0, "adopted": "m2f_sam_teacher_s1337"}
    ran = walk("sam", scores)
    at = ran.index(ADOPT, ran.index(TRAIN + "m2f_sam_teacher --set masks=teacher"))
    assert ran[at + 1 : at + 5] == [
        FINAL.format("m2f_sam_teacher_final", "dense", "dense", "teacher", 4),
        "-m scripts.a2_freeze",
        "-m scripts.a2_dslr",
        "-m scripts.a2_report",
    ]
    # stride 2 then grows from the adopted run and is judged as it was: not adopted here
    grown = TRAIN + "m2f_sam_teacher_stride2 --set masks=teacher --set mask_stride=2"
    assert grown in ran
    assert ran[ran.index(grown) + 3] == ADOPT
    assert sum("final=true" in c for c in ran) == 2
    assert a2_runs.choose("sam")["chosen"] == "m2f_sam_teacher_s1337"
    assert a2_runs.choose("sam", adopted=False)["chosen"] == "m2f_sam_s1337"


def test_a_run_grown_from_an_adopted_one_can_replace_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    scores = SCORES | {"m2f_sam_teacher_stride2": 13.0}
    adopted = {"adopted": "m2f_sam_teacher_s1337"}
    ran = walk(
        "sam", scores | adopted, steps=range(1, a2_runs.STEPS.index(("grow", "stride2")) + 4)
    )
    assert ran[-1] == "-m scripts.a2_valdump m2f_sam_teacher_stride2_s1337"
    walk("sam", scores | {"adopted": "m2f_sam_teacher_stride2_s1337"})
    final = FINAL.format("m2f_sam_teacher_stride2_final", "dense", "dense", "teacher", 2)
    assert a2_runs.choose("sam")["final_run"] == "m2f_sam_teacher_stride2_final_s1337"
    assert a2_runs.command(a2_runs.STEPS.index(("final", False)) + 1, "sam") in (None, final)


def test_the_pilot_stops_at_a_gate_that_is_not_passed(tmp_path, monkeypatch):
    for gate, kept in (("gate r640", []), ("gate g0", FOLD0)):
        folder = tmp_path / gate
        folder.mkdir()
        monkeypatch.chdir(folder)
        ran = walk("sam", SCORES | {gate: a2_runs.GATE - 0.01})
        a, b = ran.index(JUDGE[-1]), ran.index("-m scripts.a2_report")
        # the other run goes on; no (more) fold copies, no labels of theirs, no run on them
        samall = grown("m2f_sam_samall", "--set masks=samall")
        assert ran[a + 1 : b] == [*SAMALL, *samall, ADOPT, *kept]


def test_when_the_stock_loss_wins_later_runs_grow_from_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    scores = {"m2f_sam": 14.2, "m2f_sam_points": 14.5, "m2f_sam_points_densematch": 14.6}
    base = "m2f_sam_points_densematch"
    scores |= {f"{base}_stride2": 14.4, "m2f_sam_annotated": 14.0}
    scores |= {"m2f_sam_points_teacher": 13.0, "m2f_sam_points_samall": 14.0}
    scores |= {"m2f_sam_points_densematch_longer": 14.0}
    ran = walk("sam", scores)
    assert ran[3] == FINAL.format("m2f_sam_points_final", "points", "points", "sam", 4)
    assert ran[4] == "-m scripts.a2_eval m2f_sam_points_s1337 --enlarge 1.5 2 3 4"
    stock = "--set match=points --set loss=points"
    assert TRAIN + f"m2f_sam_points_teacher --set masks=teacher {stock}" in ran
    assert ran[len(ran) - ran[::-1].index(ADOPT) :] == [
        "-m scripts.a2_report",
        *grown(base, "--set masks=sam --set loss=points"),
        # densematch is ahead of the stock loss by less than the band: runs still grow from it
        *grown(f"{base}_stride2", "--set masks=sam --set loss=points --set mask_stride=2"),
        TRAIN + "m2f_sam_annotated --set masks=source",
        "-m scripts.a2_eval m2f_sam_annotated_s1337 --enlarge 4",
        "-m scripts.a2_eval m2f_sam_annotated_s1337 --annotated",
        FINAL.format(f"{base}_final", "dense", "points", "sam", 4),
        "-m scripts.a2_freeze",
        "-m scripts.a2_dslr",
        "-m scripts.a2_report",
        *grown(f"{base}_longer", "--set masks=sam --set loss=points --set epochs=45"),
    ]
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
    scores = SCORES | {"m2f_sam_stride2": 14.6, "m2f_sam@4": 14.4, "m2f_sam_stride2@4": 14.0}
    ran = walk("sam", scores | {"m2f_sam_annotated": 13.0})
    assert sum("final=true" in c for c in ran) == 1  # no second final run
    choice = a2_runs.choose("sam")
    assert choice["chosen"] == "m2f_sam_s1337" and choice["lowres_enlarged"] == "4"
    assert choice["selection_scores"]["m2f_sam_stride2_s1337"] == 14.3
    assert "m2f_sam_teacher_s1337" not in choice["selection_scores"]  # not ranked this way
    # a run not scored at that enlargement yet is not a candidate
    fake(TRAIN + "m2f_sam_late --set masks=sam", {"m2f_sam_late": 20.0})
    assert a2_runs.choose("sam")["chosen"] == "m2f_sam_s1337"


def test_the_first_choice_stands_until_its_run_is_trained(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    walk("sam", SCORES, steps=(1, 2, 3))
    first = a2_runs.command(4, "sam")  # the final run starts, and the job is cut short
    fake(TRAIN + "m2f_sam_stride2 --set masks=sam --set mask_stride=2", SCORES)
    assert first == FINAL.format("m2f_sam_final", "dense", "dense", "sam", 4)
    assert a2_runs.command(4, "sam") == first
    last = a2_runs.STEPS.index(("final", False)) + 1  # a later choice
    again = a2_runs.command(last, "sam")
    assert again == FINAL.format("m2f_sam_stride2_final", "dense", "dense", "sam", 2)
    assert a2_runs.command(4, "sam") == again  # and that one is then finished first


def test_a_final_run_keeps_every_setting_of_its_winner(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(a2_runs.GROW, "stride2", {"num_queries": 200, "scale_range": [0.4, 2.5]})
    ran = walk("sam", SCORES)
    changed = TRAIN + "m2f_sam_stride2 --set masks=sam --set num_queries=200"
    assert changed + " --set scale_range=[0.4,2.5]" in ran
    final = FINAL.format("m2f_sam_stride2_final", "dense", "dense", "sam", 4)
    assert final + " --set num_queries=200 --set scale_range=[0.4,2.5]" in ran


def test_without_sam_masks_the_planned_run_is_the_one_on_the_masks_as_annotated(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    scores = {"m2f_source": 14.0, "m2f_source_points": 13.0, "m2f_source_stride2": 13.5}
    scores |= {"m2f_source_teacher": 13.0, "m2f_source_samall": 13.0, "m2f_source_longer": 13.0}
    ran = walk("source", scores)
    assert "-m scripts.a2_eval m2f_source_s1337 --annotated" not in ran
    assert not any("m2f_source_annotated" in c for c in ran)  # the planned run is that run
    assert ran[-8:] == [
        ADOPT.replace("sam", "source"),
        "-m scripts.a2_report",
        *grown("m2f_source_stride2", "--set masks=source --set mask_stride=2"),
        *grown("m2f_source_longer", "--set masks=source --set epochs=45"),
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


def test_a_longer_schedule_that_wins_is_trained_again_with_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    scores = SCORES | {"m2f_sam_stride2": 14.0, "m2f_sam_longer": 14.5}
    ran = walk("sam", scores)
    final = FINAL.format("m2f_sam_longer_final", "dense", "dense", "sam", 4) + " --set epochs=45"
    assert ran[-4:] == [final, "-m scripts.a2_freeze", "-m scripts.a2_dslr", "-m scripts.a2_report"]
