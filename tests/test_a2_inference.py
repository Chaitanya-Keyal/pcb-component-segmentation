"""What the inference scripts do with a frozen checkpoint (src/common/inference.py).

python -m pytest tests
"""

import importlib
import json
import sys
import types

import cv2
import numpy as np
import pytest
import torch

from src.segmentation.stitch import Piece

CALLED = {  # what src/common/inference.py takes from the rendering and Grad-CAM code
    "src.common.render": ("instance_canvas", "run_manifest", "save_board", "semantic_canvas"),
    "src.common.gradcam": (
        "grad_cam",
        "heatmap_overlay",
        "instance_score",
        "normalize",
        "semantic_score",
    ),
}
for module, names in CALLED.items():  # stand-ins until that code exists; tests replace them
    try:
        importlib.import_module(module)
    except ModuleNotFoundError:
        sys.modules[module] = types.SimpleNamespace(**dict.fromkeys(names))

from src.common import inference  # noqa: E402
from src.instance import model  # noqa: E402

SETTINGS = {"encoder_layers": 6, "decoder_layers": 7, "num_queries": 100, "mask_stride": 4}
INFERENCE = {"tile": 128, "overlap": 32, "merge_iou": 0.5, "min_score": 0.0, "enlarge": 1.5}
INFERENCE |= {"nms": None, "semantic_from": "queries", "amp": False}


def blob(x, y, w, h, label, score, origin=None):
    return Piece(x, y, np.ones((h, w), bool), label, score, None, origin)


def test_photos_are_found_once_and_named_apart(tmp_path):
    names = ("a/pcb3/rec1.jpg", "a/pcb3/rec1-mask.png", "a/pcb4/rec1.jpg", "a/pcb4/rec1-annot.txt")
    for name in (*names, "b/x.png"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"")
    photos = inference.find_photos([tmp_path / "a", tmp_path / "b/x.png", tmp_path / "b/x.png"])
    assert [p.name for p in photos] == ["rec1.jpg", "rec1.jpg", "x.png"]
    assert inference.board_ids(photos) == ["pcb3_rec1", "pcb4_rec1", "x"]
    with pytest.raises(SystemExit):
        inference.find_photos([tmp_path / "missing.jpg"])


def test_instances_are_the_pieces_at_the_threshold_numbered_by_score():
    pieces = [blob(0, 0, 4, 3, 1, 0.9), blob(5, 5, 2, 2, 2, 0.5), blob(9, 1, 3, 6, 4, 0.95)]
    kept, instances = inference.instances_of(pieces, 0.8)
    assert [p.score for p in kept] == [0.95, 0.9]
    assert [(i["id"], i["class_id"], i["box"]) for i in instances] == [
        (1, 4, [9, 1, 3, 6]),
        (2, 1, [0, 0, 4, 3]),
    ]
    assert instances[0]["mask"].shape == (6, 3)


def test_the_semantic_map_keeps_a_class_where_its_score_passes_the_threshold():
    classes = np.array([[3, 3], [5, 7]], np.uint8)
    scores = np.array([[255, 100], [128, 0]], np.uint8)
    frozen = {"thresholds": {"semantic": 0.5}, "inference": {"semantic_from": "queries"}}
    labels, confidence = inference.semantic_of([], (classes, scores), frozen)
    assert labels.tolist() == [[3, 0], [5, 0]]
    assert confidence[0, 0] == 1.0
    frozen["inference"]["semantic_from"] = "instances"
    pieces = [blob(0, 0, 2, 1, 6, 0.7), blob(1, 0, 1, 2, 9, 0.9), blob(0, 1, 1, 1, 2, 0.3)]
    labels, confidence = inference.semantic_of(pieces, (classes, scores), frozen)
    assert labels.tolist() == [[6, 9], [0, 9]]


def test_the_legend_lists_the_classes_most_first():
    labels = np.array([[1, 1, 1, 0], [2, 0, 0, 0]], np.uint8)
    scores = np.full(labels.shape, 0.5)
    classes = inference.classes_of(labels, scores, None)
    assert list(classes) == [1, 2] and classes[1] == (3, 0.5)
    rows = inference.legend(classes, labels.size, None)
    assert rows[0] == (1, "R  Resistor  37.50% of the photo (mean score 0.50)")
    instances = [{"class_id": 2, "score": 0.9}, {"class_id": 2, "score": 0.7}]
    instances += [{"class_id": 1, "score": 0.8}]
    classes = inference.classes_of(labels, scores, instances)
    assert classes == {2: (2, pytest.approx(0.8)), 1: (1, 0.8)}
    assert inference.legend(classes, labels.size, instances)[0][1].startswith("C  Capacitor  2 ")


@pytest.fixture
def frozen(tmp_path):
    torch.manual_seed(0)
    net = model.build(SETTINGS, pretrained=False)
    saved = {"state_dict": net.state_dict(), "model": SETTINGS, "inference": INFERENCE}
    saved["thresholds"] = {"instance": 0.0, "semantic": 0.0}
    torch.save(saved, tmp_path / "frozen.ckpt")
    return tmp_path / "frozen.ckpt"


@pytest.fixture
def stand_ins(monkeypatch):
    """Rendering and Grad-CAM replaced by records of how they are called."""
    calls = {"save_board": [], "grad_cam": [], "manifest": []}

    def grad_cam(net, layer, pixel_values, score_fn):
        calls["grad_cam"].append((layer, tuple(pixel_values.shape), score_fn))
        return np.ones(pixel_values.shape[-2:], np.float32)

    def save_board(out, board_id, image, canvas, rows, gradcam=None, instances=None):
        calls["save_board"].append((board_id, image.shape, canvas.shape, rows, gradcam, instances))

    def run_manifest(boards, checkpoint, threshold, command, started, finished):
        calls["manifest"].append((boards, threshold, command))
        return {"boards": boards}

    stand = {
        "grad_cam": grad_cam,
        "normalize": lambda cam: cam / cam.max() if cam.max() > 0 else cam,
        "semantic_score": lambda c, region=None: ("semantic", c),
        "instance_score": lambda q, c: ("instance", q, c),
        "heatmap_overlay": lambda image, cam: image.copy(),
        "semantic_canvas": lambda labels: np.zeros((*labels.shape, 3), np.uint8),
        "instance_canvas": lambda h, w, instances: np.zeros((h, w, 3), np.uint8),
        "save_board": save_board,
        "run_manifest": run_manifest,
    }
    for name, f in stand.items():
        monkeypatch.setattr(inference, name, f)
    return calls


@pytest.mark.parametrize("task", ["semantic", "instance"])
def test_a_run_writes_every_board_through_the_renderer(tmp_path, frozen, stand_ins, task):
    photo = tmp_path / "pcb3" / "rec1.jpg"
    photo.parent.mkdir()
    image = np.random.default_rng(0).integers(0, 256, (150, 220, 3), dtype=np.uint8)
    cv2.imwrite(str(photo), image)
    out = tmp_path / "out"
    inference.run(task, [photo], frozen, out, gradcam=True, command="inference.py")
    [(board_id, shape, canvas, rows, gradcam, instances)] = stand_ins["save_board"]
    assert board_id == "rec1" and shape == canvas == gradcam.shape == image.shape
    assert rows and all(isinstance(c, int) and isinstance(text, str) for c, text in rows)
    assert (instances is None) == (task == "semantic")
    if task == "instance":
        assert [i["id"] for i in instances] == list(range(1, len(instances) + 1))
        # the five highest-scored instances, each on the tile and with the query it came from
        explained = [score_fn for _, _, score_fn in stand_ins["grad_cam"]]
        assert len(explained) == inference.INSTANCES
        assert all(f[0] == "instance" for f in explained)
    else:
        # one class, several tiles
        assert len({f.class_id for _, _, f in stand_ins["grad_cam"]}) == 1
    assert all(shape == (1, 3, 128, 128) for _, shape, _ in stand_ins["grad_cam"])
    [(boards, threshold, command)] = stand_ins["manifest"]
    assert (boards[0]["board_id"], boards[0]["height"], boards[0]["width"]) == ("rec1", 150, 220)
    assert threshold == 0.0 and command == "inference.py"
    summary = json.loads((out / "summary.json").read_text())
    assert list(summary) == ["rec1"] and summary["rec1"]["classes"]
    record = summary["rec1"]["gradcam"]  # what the map explains: layer, score, target
    assert record["layer"] == inference.LAYER and record["score"]
    if task == "instance":
        assert [i["id"] for i in record["instances"]] == list(range(1, inference.INSTANCES + 1))
        assert all({"class", "score", "tile", "query"} <= set(i) for i in record["instances"])
    else:
        assert len(record["class"]) == 1
    assert (out / "run_manifest.json").exists()


def test_grad_cam_maps_come_back_to_the_photo_in_0_to_1(frozen, stand_ins):
    net, saved = model.load(frozen, "cpu")
    image = np.zeros((150, 220, 3), np.uint8)
    labels = np.zeros((150, 220), np.uint8)
    labels[10:20, 30:40] = 7  # only the first tile of the enlarged photo shows it
    cam, targets = inference.explain(net, image, labels, [], saved, "layer", "semantic")
    assert targets == [7] and cam.shape == labels.shape and cam.max() == 1.0 and cam.min() >= 0
    assert len(stand_ins["grad_cam"]) == 1
    cam, targets = inference.explain(net, image, np.zeros_like(labels), [], saved, "x", "semantic")
    assert targets == [] and not cam.any()


def test_a_checkpoint_with_the_board_step_keeps_only_what_is_on_the_board(tmp_path, stand_ins):
    from src.instance.board import BOARD, board_region
    from tests.test_board import dslr_like

    torch.manual_seed(0)
    net = model.build(SETTINGS, pretrained=False)
    saved = {"state_dict": net.state_dict(), "model": SETTINGS}
    saved |= {
        "inference": INFERENCE | {"board": BOARD},
        "thresholds": {"instance": 0.0, "semantic": 0.0},
    }
    torch.save(saved, tmp_path / "frozen.ckpt")
    photo = tmp_path / "photo.jpg"
    cv2.imwrite(str(photo), dslr_like(board=(160, 120, 220, 150), size=(640, 427)))
    inference.run("instance", [photo], tmp_path / "frozen.ckpt", tmp_path / "out")
    [(boards, _, _)] = stand_ins["manifest"]
    assert 0 < boards[0]["board_share"] < 0.5
    [(_, _, _, _, _, instances)] = stand_ins["save_board"]
    region = board_region(cv2.cvtColor(cv2.imread(str(photo)), cv2.COLOR_BGR2RGB))
    for i in instances:
        x, y, w, h = i["box"]
        assert region[y : y + h, x : x + w][i["mask"]].mean() >= 0.5


def test_an_instance_box_is_its_mask_extent():
    mask = np.zeros((10, 12), bool)
    mask[2:7, 3:9] = True
    _, [instance] = inference.instances_of([Piece(40, 50, mask, 3, 0.9, None)], 0.5)
    assert instance["box"] == [43, 52, 6, 5] and instance["mask"].all()
