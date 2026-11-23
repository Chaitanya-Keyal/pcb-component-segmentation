"""The standalone inference code (scripts/build_inference.py) against src/: same predictions.

python -m pytest tests
"""

import pathlib

import numpy as np
import pytest
import torch

from scripts.build_inference import core
from src.instance import infer, model
from src.semantic.infer import semantic_map

SETTINGS = {"encoder_layers": 6, "decoder_layers": 7, "num_queries": 100, "mask_stride": 4}


def standalone():
    """The assembled code, run as its own module: nothing of src/ is in reach."""
    text = core()
    assert "src." not in text.replace("# From src/", "")
    names = {}
    exec(compile(text, "standalone", "exec"), names)
    return names


def test_it_predicts_what_src_predicts(tmp_path):
    torch.manual_seed(0)
    net = model.build(SETTINGS, pretrained=False)
    frozen = {"state_dict": net.state_dict(), "model": SETTINGS}
    torch.save(frozen, tmp_path / "frozen.ckpt")
    alone = standalone()
    theirs, saved = alone["load"](tmp_path / "frozen.ckpt", "cpu")
    ours, _ = model.load(tmp_path / "frozen.ckpt", "cpu")
    assert saved["model"] == SETTINGS

    image = np.random.default_rng(0).integers(0, 256, (300, 420, 3), dtype=np.uint8)
    # an untrained model is sure of nothing: every query with a mask counts as a candidate
    args = {"tile": 256, "overlap": 64, "scale": 1.5, "nms": 0.5, "min_score": 0.0}
    a, (a_class, a_score) = alone["predict_board"](theirs, image, **args)
    b, (b_class, b_score) = infer.predict_board(ours, image, **args)
    assert len(a) == len(b) > 0
    for p, q in zip(a, b, strict=True):
        assert (p.x, p.y, p.label, p.score, p.origin) == (q.x, q.y, q.label, q.score, q.origin)
        assert np.array_equal(p.mask, q.mask)
    assert np.array_equal(a_class, b_class) and np.array_equal(a_score, b_score)
    assert np.array_equal(
        alone["semantic_map"](a_class, a_score, 0.3), semantic_map(b_class, b_score, 0.3)
    )
    assert alone["ABBREVS"][:3] == ["R", "C", "U"] and alone["NUM_CLASSES"] == 25


def test_a_module_setting_a_library_attribute_is_still_copied_from(tmp_path):
    from scripts.build_inference import take

    module = tmp_path / "m.py"
    module.write_text(
        "import PIL.Image\n\nPIL.Image.MAX_IMAGE_PIXELS = None\nA = 1\n\n\ndef f():\n    return A\n"
    )
    assert take(module, ("A", "f")) == ["A = 1", "def f():\n    return A"]


def test_the_two_scripts_in_the_repository_are_what_the_build_writes():
    from scripts.build_inference import TASKS, standalone

    for task in TASKS:
        assert pathlib.Path(f"inference_{task}.py").read_text() == standalone(task), (
            f"inference_{task}.py is out of date: python -m scripts.build_inference"
        )


@pytest.mark.parametrize("task", ["semantic", "instance"])
def test_each_script_runs_alone_and_writes_every_file(tmp_path, task):
    import json
    import shutil
    import subprocess
    import sys

    import cv2

    from src.instance.board import BOARD
    from tests.test_board import dslr_like

    torch.manual_seed(0)
    net = model.build(SETTINGS, pretrained=False)
    inference = {"tile": 128, "overlap": 32, "merge_iou": 0.5, "min_score": 0.0, "enlarge": 1.5}
    inference |= {"nms": None, "semantic_from": "queries", "amp": False, "board": BOARD}
    frozen = {"state_dict": net.state_dict(), "model": SETTINGS, "inference": inference}
    frozen["thresholds"] = {"instance": 0.0, "semantic": 0.0}
    torch.save(frozen, tmp_path / "best.ckpt")
    (tmp_path / "photos").mkdir()
    cv2.imwrite(str(tmp_path / "photos" / "board.jpg"), dslr_like((120, 80, 160, 110), (480, 320)))
    shutil.copy(f"inference_{task}.py", tmp_path)  # alone: src/ is not importable from there
    args = ["--input", "photos", "--checkpoint", "best.ckpt", "--out", "out", "--gradcam"]
    run = subprocess.run(
        [sys.executable, f"inference_{task}.py", *args, "--device", "cpu"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr[-2000:]
    names = {"board_rgb.png", "board_overlay.png", "board_black_masks.png", "board_gradcam.png"}
    names |= {"summary.json", "run_manifest.json"}
    names |= {"board_instances.json"} if task == "instance" else set()
    assert {p.name for p in (tmp_path / "out").iterdir()} == names
    manifest = json.loads((tmp_path / "out" / "run_manifest.json").read_text())
    assert manifest["boards"][0]["board_share"] and len(manifest["checkpoint_sha256"]) == 64
    canvas = cv2.imread(str(tmp_path / "out" / "board_black_masks.png"))
    assert canvas.shape[:2] == (320, 480)
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["board"]["gradcam"]["layer"].endswith("mask_projection")
