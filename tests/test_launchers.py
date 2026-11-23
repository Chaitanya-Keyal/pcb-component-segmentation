"""The two launchers: what they hand to their Python file, read back from a stand-in python."""

import os
import pathlib
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def launched(tmp_path, task, *args):
    fake = tmp_path / "python"
    fake.write_text('#!/bin/sh\n[ "$1" = -V ] && exec echo Python\nprintf "%s\\n" "$@"\n')
    fake.chmod(0o755)
    run = subprocess.run(
        ["bash", str(ROOT / f"run_{task}.sh"), *args],
        env=os.environ | {"CSF425_PYTHON": str(fake)},
        capture_output=True,
        text=True,
        check=True,
    )
    lines = run.stdout.splitlines()
    return lines[lines.index(str(ROOT / f"inference_{task}.py")) + 1 :]


def defaults(task):
    paths = (ROOT / "samples", ROOT / f"checkpoints/best_{task}.ckpt", ROOT / f"results/{task}")
    return ["--input", str(paths[0]), "--checkpoint", str(paths[1]), "--out", str(paths[2])]


@pytest.mark.parametrize("task", ["semantic", "instance"])
def test_with_nothing_given_a_launcher_runs_on_the_samples(tmp_path, task):
    assert launched(tmp_path, task) == defaults(task)
    assert launched(tmp_path, task, "--device", "cpu") == [*defaults(task), "--device", "cpu"]


@pytest.mark.parametrize("task", ["semantic", "instance"])
# the PDF writes the flag with an en dash
@pytest.mark.parametrize("flag", ["-gradcam", "--gradcam", chr(0x2013) + "gradcam"])
def test_paths_and_gradcam_reach_the_python_file(tmp_path, task, flag):
    given = launched(tmp_path, task, "photos", "model.ckpt", "out", flag, "--device", "cpu")
    assert given == [
        *("--input", "photos", "--checkpoint", "model.ckpt", "--out", "out"),
        *("--gradcam", "--device", "cpu"),
    ]
    assert launched(tmp_path, task, flag, "photos")[:2] == ["--input", "photos"]
    assert launched(tmp_path, task, "", "", "out")[-2:] == ["--out", "out"]
