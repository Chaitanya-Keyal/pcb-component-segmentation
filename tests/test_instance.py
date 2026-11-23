"""Assignment II's model, loss, data and scoring.

python -m pytest tests
"""

import json
import pathlib

import cv2
import numpy as np
import pytest
import torch
import yaml
from transformers import Mask2FormerConfig
from transformers.models.mask2former.modeling_mask2former import Mask2FormerLoss

from scripts.a2_compare import compare, parts, score
from scripts.sam_masks import same_object
from src.common.scoring import SIZES, Scores
from src.data.tiles import BoardMask
from src.instance.data import IDENTITY, place_mask, placement
from src.instance.infer import mask_nms, rescale
from src.instance.loss import Criterion
from src.instance.model import batchnorms, build, count_params
from src.instance.train import lowres, shrink_piece
from src.segmentation.stitch import Piece
from src.semantic.infer import painted_map, semantic_map

WEIGHTS = {"loss_cross_entropy": 2.0, "loss_mask": 5.0, "loss_dice": 5.0}


def batch(seed=0, classes=25, queries=20, size=32):
    """Four decoder layers' outputs and targets for three tiles, one of them empty."""
    g = torch.Generator().manual_seed(seed)
    layers = [
        (
            torch.randn(3, queries, classes + 1, generator=g),
            torch.randn(3, queries, size, size, generator=g),
        )
        for _ in range(4)
    ]
    targets = []
    for n in (5, 0, 3):
        masks = torch.zeros(n, 128, 128)
        for i in range(n):
            x, y = torch.randint(0, 100, (2,), generator=g)
            masks[i, y : y + 4 + 3 * i, x : x + 6 + 2 * i] = 1
        targets.append({"labels": torch.randint(0, classes, (n,), generator=g), "masks": masks})
    return layers, targets


def test_points_mode_is_huggingface_loss():
    layers, targets = batch()
    hf = Mask2FormerLoss(Mask2FormerConfig(num_labels=25, train_num_points=500), WEIGHTS)
    aux = [{"class_queries_logits": c, "masks_queries_logits": m} for c, m in layers[1:]]
    torch.manual_seed(1)
    terms = hf(
        layers[0][1],
        layers[0][0],
        [t["masks"] for t in targets],
        [t["labels"] for t in targets],
        aux,
    )
    torch.manual_seed(1)
    total, ours = Criterion(25, "points", "points", points=500)(layers, targets)
    assert set(terms) == set(ours)
    for k, v in terms.items():
        assert torch.allclose(v, ours[k], atol=1e-6), k
    expected = sum(WEIGHTS[k.rstrip("_0123456789")] * v for k, v in terms.items())
    assert torch.allclose(total, expected, atol=1e-5)


def test_dense_mode_handles_empty_tiles():
    layers, targets = batch()
    logits = layers[0][1].clone().requires_grad_()
    total, _ = Criterion(25)([(layers[0][0], logits)], targets)
    total.backward()
    assert torch.isfinite(total) and torch.isfinite(logits.grad).all()
    empty = [{"labels": torch.zeros(0, dtype=torch.int64), "masks": torch.zeros(0, 128, 128)}] * 3
    total, _ = Criterion(25)([(layers[0][0], logits)], empty)
    total.backward()
    assert torch.isfinite(total)


def test_masks_keep_their_area():
    mask = np.zeros((1024, 1024), np.uint8)
    mask[401:411, 301:309] = 1  # a 10 x 8 px part at odd offsets
    x, y, patch = place_mask(mask, [301, 401, 8, 10], IDENTITY)
    full = np.zeros((512, 512), np.float32)
    full[y : y + patch.shape[0], x : x + patch.shape[1]] = patch
    assert np.allclose(full, mask.reshape(512, 2, 512, 2).mean(axis=(1, 3)))


def test_masks_move_with_the_image():
    """Zoomed, turned and mirrored at random, a mask lands where the same pixels of the image
    do."""
    rng = np.random.default_rng(0)
    np.random.seed(0)
    for trial in range(40):
        mask = np.zeros((1024, 1024), np.uint8)
        w, h = (int(v) for v in rng.integers(20, 200, 2))
        x, y = int(rng.integers(0, 1024 - w)), int(rng.integers(0, 1024 - h))
        mask[y : y + h, x : x + w] = 1
        zoom = float(np.exp(rng.uniform(np.log(0.5), np.log(2))))
        angle = float(rng.uniform(0, 360)) if trial % 2 else 90.0 * (trial % 4)
        size = 768 if trial % 5 else 1024  # the training frame, or a whole tile
        shrink, warp, to_frame = placement(zoom, angle, trial % 3 == 0, size)
        image = np.repeat((mask * 255)[..., None], 3, 2)
        if shrink < 1:
            side = round(1024 * shrink)
            image = cv2.resize(image, (side, side), interpolation=cv2.INTER_AREA)
        frame = cv2.warpAffine(image, warp, (size, size), flags=cv2.INTER_LINEAR)[..., 0] / 255
        want = frame.reshape(size // 2, 2, size // 2, 2).mean(axis=(1, 3))
        got = np.zeros((size // 2, size // 2))
        placed = place_mask(mask, [x, y, w, h], to_frame, size)
        if placed is not None:
            px, py, patch = placed
            got[py : py + patch.shape[0], px : px + patch.shape[1]] = patch
        if want.sum() > 50:
            assert np.minimum(want, got).sum() / np.maximum(want, got).sum() > 0.9


def test_lowres_boards_are_turned_with_their_references():
    image = np.zeros((90, 150, 3), np.uint8)
    image[30:60, 60:120] = 255  # one bright part: the image and its reference must stay together
    part = blob(60, 30, 60, 30, 4)
    for name in ("a", "board", "pcb_7"):  # three angles
        ((_, small, refs, unit),) = lowres([(name, image, [part], 1)], 3)
        assert unit == 9
        assert len(refs) == 1 and refs[0].label == 4
        r = refs[0]
        placed = np.zeros(small.shape[:2], bool)
        placed[r.y : r.y + r.mask.shape[0], r.x : r.x + r.mask.shape[1]] = r.mask
        bright = small[..., 0] >= 128
        assert (placed & bright).sum() / (placed | bright).sum() > 0.85
        assert abs(int(placed.sum()) - 200) <= 30  # 60 x 30 px, 9 times fewer


def blob(x, y, w, h, label, score=1.0):
    return Piece(x, y, np.ones((h, w), bool), label, score, None)


def test_scores_known_cases():
    refs = [
        blob(10, 10, 20, 10, 1),
        blob(50, 50, 30, 30, 2),
        blob(200, 100, 8, 6, 1),
        blob(300, 200, 60, 40, 5),
    ]
    s = Scores()
    s.add_board([Piece(r.x, r.y, r.mask, r.label, 0.9, None) for r in refs], refs, 300, 400)
    summary = s.summary()
    assert summary["c1"] == pytest.approx(1) and summary["c2"] == pytest.approx(1)
    preds = [
        blob(10, 10, 20, 10, 2, 0.8),  # wrong class
        blob(50, 56, 30, 30, 2, 0.7),  # shifted: IoU 720 / 1080
        blob(300, 200, 60, 40, 5, 0.95),  # exact
        blob(100, 250, 10, 10, 3, 0.3),  # nothing there
    ]
    s = Scores()
    s.add_board(preds, refs, 300, 400)
    f1 = dict(zip(np.round(s.instance()["thresholds"], 2), s.instance()["f1"], strict=True))
    assert f1[0.1] == pytest.approx(0.5)  # 2 hits, 4 predictions, 4 references
    assert f1[0.5] == pytest.approx(4 / 7)  # the 0.3 one dropped
    assert f1[0.75] == pytest.approx(2 / 6)  # only the 0.8 (wrong) and 0.95 (hit) left
    assert s.summary()["mean_iou_matched"] == pytest.approx((1 + 720 / 1080) / 2)
    by_size = dict(zip(SIZES, s.instance()["recall_by_size"][0], strict=True))  # at 0.10
    assert by_size == {"small": 1 / 3, "medium": 1.0, "large": 0.0}  # no large reference


def test_semantic_map_keeps_a_class_where_its_score_passes():
    pieces = [blob(0, 0, 10, 10, 1, 0.9), blob(5, 0, 10, 10, 2, 0.6), blob(30, 30, 5, 5, 3, 0.2)]
    sem = painted_map(pieces, 0.5, 40, 40)
    assert (sem[:10, :10] == 1).all() and (sem[:10, 10:15] == 2).all()
    assert sem[30:35, 30:35].sum() == 0  # below the threshold: background
    classes = np.array([[3, 3], [7, 7]], np.uint8)
    scores = np.array([[255, 89], [90, 0]], np.uint8)  # 0.35 x 255 = 89.25
    assert semantic_map(classes, scores, 0.35).tolist() == [[3, 0], [7, 0]]


def test_scores_use_the_semantic_pair_as_the_map_does():
    refs = [blob(0, 0, 20, 20, 3)]
    classes = np.full((40, 40), 3, np.uint8)
    scores = np.zeros((40, 40), np.uint8)
    scores[:20, :10] = 200  # half the part, confidently
    scores[20:, :] = 60  # the wrong place, weakly
    s = Scores()
    s.add_board([], refs, 40, 40, semantic=(classes, scores))
    sem = s.semantic()
    low, high = list(sem["thresholds"]).index(0.2), list(sem["thresholds"]).index(0.5)
    assert sem["iou"][high][2] == pytest.approx(200 / 400)  # class 3: half of it found
    assert sem["iou"][low][2] == pytest.approx(200 / (400 + 800))  # plus 800 false pixels


def test_lowres_references_and_predictions():
    part = blob(31, 61, 12, 6, 1)  # at odd offsets
    small = shrink_piece(part, 3, 100, 100)
    canvas = np.zeros((300, 300), np.float32)
    canvas[61:67, 31:43] = 1
    expected = canvas.reshape(100, 3, 100, 3).mean((1, 3)) >= 0.5
    got = np.zeros((100, 100), bool)
    got[small.y : small.y + small.mask.shape[0], small.x : small.x + small.mask.shape[1]] = (
        small.mask
    )
    assert np.array_equal(got, expected)
    assert shrink_piece(blob(0, 0, 1, 1, 1), 3, 100, 100) is None  # too small to keep a pixel
    back = rescale(blob(90, 180, 36, 18, 1, 0.5), 1 / 3, 100, 100)  # predicted at 3x
    assert (back.x, back.y, back.mask.shape) == (30, 60, (6, 12)) and back.mask.all()


def test_mask_nms_drops_the_lower_scored_of_a_class():
    a, twin = blob(10, 10, 20, 20, 1, 0.9), blob(12, 10, 20, 20, 1, 0.6)  # IoU 0.82
    other_class, apart = blob(12, 10, 20, 20, 2, 0.5), blob(60, 60, 20, 20, 1, 0.4)
    kept = mask_nms([twin, apart, other_class, a], 0.5)
    assert kept == [a, other_class, apart]


def test_board_by_board_scores_add_up_to_the_scores_of_all_boards():
    rng = np.random.default_rng(3)
    total, boards = Scores(), []
    for _ in range(4):
        refs = [
            blob(*rng.integers(5, 150, 2), *rng.integers(8, 30, 2), int(c))
            for c in rng.integers(1, 6, 25)
        ]
        preds = [
            blob(r.x + int(rng.integers(-3, 4)), r.y, *r.mask.shape[::-1], r.label, float(s))
            for r, s in zip(refs, rng.random(25), strict=True)
        ]
        preds += [blob(*rng.integers(5, 150, 2), 12, 12, 1, float(s)) for s in rng.random(6)]
        total.add_board(preds, refs, 200, 200)
        boards.append(parts(preds, refs, 200, 200))
    summary = total.summary()
    _, c1, c2 = score(boards)
    assert c1 == pytest.approx(summary["c1"], abs=1e-4)
    assert c2 == pytest.approx(summary["c2"], abs=1e-4)
    same = compare({"sharp": boards}, {"sharp": boards}, resamples=20)
    assert same["difference"] == 0 and same["interval_95"] == [0, 0]
    assert same["first"] == pytest.approx(12 * summary["c1"] + 16 * summary["c2"], abs=2e-3)


def test_sam_mask_must_be_the_same_object():
    human = BoardMask({}, 0, 0, np.ones((10, 20), bool), 200)  # two touching parts as one
    larger = BoardMask({}, 0, 0, np.ones((10, 12), bool), 0)  # SAM outlines the larger part
    whole = BoardMask({}, 0, 1, np.ones((9, 20), bool), 0)  # SAM outlines both, a little tighter
    assert same_object(larger, human) == (False, pytest.approx(0.6))
    assert same_object(whole, human) == (True, pytest.approx(0.9))


def test_model_size_is_under_the_full_efficiency_line():
    m = yaml.safe_load(pathlib.Path("config.yml").read_text())["instance"]["model"]
    model = build(m, pretrained=False)
    total, trainable = count_params(model)
    assert total == 18_504_278  # every weight runs at inference: P_i
    assert total < 19.5e6
    assert total - trainable == 2 * sum(b.num_features for b in batchnorms(model))


def test_tile_annotations_are_cut_from_the_named_label_file(tmp_path, monkeypatch):
    from scripts import build_tiles
    from src.common.masks import crop_to_rle

    monkeypatch.setattr(build_tiles, "OUT", tmp_path / "tiles")
    monkeypatch.setattr(build_tiles, "INTERIM", tmp_path)
    (tmp_path / "tiles/train").mkdir(parents=True)
    part = np.ones((10, 15), bool)
    ann = {"id": 1, "image_id": 7, "category_id": 3, "bbox": [5, 5, 15, 10], "area": 150}
    ann |= {"iscrowd": 0, "has_true_mask": True, "segmentation": crop_to_rle(part, 5, 5, 40, 40)}
    boards = [{"id": 7, "board": "b1", "height": 40, "width": 40}, {"id": 8, "board": "b2"}]
    labels = {"images": boards, "annotations": [ann]}
    (tmp_path / "combined_train_teacher.json").write_text(json.dumps(labels))
    tiles = [{"id": k, "board": b, "x0": 0, "y0": 0} for k, b in ((1, "b1"), (2, "b2"))]
    doc = {"categories": [], "images": tiles, "annotations": []}
    (tmp_path / "tiles/train/annotations.json").write_text(json.dumps(doc))
    build_tiles.mask_tiles("teacher", 32, 4, np.zeros((32, 32), np.uint8, order="F"))
    out = json.loads((tmp_path / "tiles/train/annotations_teacher.json").read_text())
    assert [(a["image_id"], a["category_id"]) for a in out["annotations"]] == [(1, 3)]
    assert len(out["images"]) == 2  # a board the teacher found nothing on keeps its tiles


def test_a_labelling_copy_has_seen_no_photo_of_a_board_it_labels(tmp_path, monkeypatch):
    from scripts import a2_teacher
    from scripts.make_val_split import physical_board

    # Graph-F: several photos of each side of a board; Graph-W: a top and repeat bottoms
    names = [
        f"pcb_{n}{side}_cc_{k}" for n in range(1, 9) for side in "fb" for k in range(n % 4 + 1)
    ]
    images = [{"board": b, "source": "Graph-F"} for b in names]
    kits = [f"Kit{n}_{side}" for n in range(7) for side in ("Top", "Bottom1", "Bottom2")]
    images += [{"board": b, "source": "Graph-W"} for b in kits]
    (tmp_path / "combined_train.json").write_text(json.dumps({"images": images}))
    monkeypatch.setattr(a2_teacher.sam_masks, "INTERIM", tmp_path)
    monkeypatch.setattr(a2_teacher, "val_boards", lambda: kits[:3])
    groups = a2_teacher.folds()
    source = {im["board"]: im["source"] for im in images}
    physical = [{physical_board(source[b], b) for b in g} for g in groups]
    assert not any(physical[i] & physical[j] for i in range(len(groups)) for j in range(i))
    assert sorted(b for g in groups for b in g) == sorted(set(source) - set(kits[:3]))
    assert max(map(len, groups)) - min(map(len, groups)) <= 8  # at most one large board apart
    assert a2_teacher.folds() == groups  # the same groups every time


def test_the_dslr_diagnostic_scores_the_frozen_run_against_the_teacher_copy(tmp_path, monkeypatch):
    from scripts import a2_dslr, a2_runs, a2_teacher
    from scripts.a2_dslr import save
    from src.instance.board import BOARD

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(a2_dslr, "PHOTOS", tmp_path / "dslr")
    frozen = {"final_run": "run_s1337", "inference": {"enlarge": 4.0, "board": BOARD}}
    frozen["thresholds"] = {"instance": 0.5, "semantic": 0.5}
    a2_runs.FROZEN.parent.mkdir(parents=True)
    a2_runs.FROZEN.write_text(json.dumps(frozen))
    ours = [blob(10, 10, 20, 10, 1, 0.9), blob(50, 50, 30, 30, 2, 0.8), blob(5, 70, 9, 9, 3, 0.3)]
    ours.append(blob(100, 60, 12, 12, 1, 0.95))  # off the board: matches nothing
    copy = [blob(11, 10, 20, 10, 1, 0.7), blob(50, 50, 30, 30, 4, 0.9), blob(80, 5, 9, 9, 3, 0.1)]
    copy.append(blob(100, 80, 15, 15, 2, 0.8))  # off the board: the board mask drops it
    classes = np.zeros((100, 120), np.uint8)
    classes[10:20, 10:30] = 1
    classes[90:100, 100:110] = 2  # painted off the board
    pair = (classes, (classes > 0).astype(np.uint8) * 255)
    for name, pieces, semantic in (
        ("run_s1337_board", ours, pair),  # the board step is frozen on: its own folder
        ("teacher_yolo26l_x4", copy, None),
        ("teacher_yolo26l_x1", copy[:1], None),
        ("a1_maskrcnn_baseline_board", ours[:1], None),  # the baseline, scored alongside
    ):
        (a2_runs.DSLR / name).mkdir(parents=True)
        save(a2_runs.DSLR / name / "pcb1_rec1.npz", pieces, semantic)
    photos = {"pcb1_rec1": {"file": "part_1/pcb1/rec1.jpg", "height": 100, "width": 120}}
    for folder in ("run_s1337_board", "a1_maskrcnn_baseline_board"):
        (a2_runs.DSLR / folder / "done.json").write_text(json.dumps({"photos": photos}))
    board = np.zeros((100, 120), np.uint8)
    board[:, :95] = 255
    (tmp_path / "dslr/part_1/pcb1").mkdir(parents=True)
    cv2.imwrite(str(tmp_path / "dslr/part_1/pcb1/rec1-mask.png"), board)
    trials = [{"run_id": "run_s1337", "pseudo_metrics": None}]
    trials.append({"run_id": "a1_maskrcnn_baseline", "threshold": 0.5})
    (tmp_path / "instance_stats.json").write_text(json.dumps({"trials": trials}))
    a2_teacher.diagnostic("run_s1337")
    out = json.loads((tmp_path / "results/plots/teacher/dslr_run_s1337.json").read_text())
    four = out["teacher_enlarged_4x"]
    at = four["at_the_frozen_thresholds"]
    # at 0.5 we keep three instances; the copy has two on the board (0.1 is under its
    # confidence, the one off the board is dropped): one match
    assert (round(at["precision_inst"], 4), at["recall_inst"]) == (0.3333, 0.5)
    assert four["reference_instances_off_the_board_dropped"] == 1
    assert four["per_class"]["R"] == {
        "reference": 1,
        "predicted": 2,
        "matched": 1,
        "precision": 0.5,
        "recall": 1.0,
    }
    assert len(four["instance_curves"]["f1"]) == len(four["instance_curves"]["thresholds"])
    assert out["teacher_enlarged_1x"]["at_the_frozen_thresholds"]["recall_inst"] == 1.0
    off = out["off_the_board"]["ours"]  # against the board mask, at the frozen thresholds
    assert (off["instances"], off["instances_off"]) == (3, 1)
    assert (off["pixels"], off["pixels_off"]) == (300, 100)
    assert off["by_class"]["R"] == {
        "instances": 2,
        "instances_off": 1,
        "pixels": 200,
        "pixels_off": 0,
    }
    assert off["photos"]["pcb1_rec1"]["largest_instance_share_of_photo"] == round(900 / 12000, 4)
    assert out["off_the_board"]["baseline"]["instances"] == 1
    assert "pixels" not in out["off_the_board"]["baseline"]["photos"]["pcb1_rec1"]
    base = out["baseline_against_the_same_reference"]
    # its one instance at 0.9 matches one of the two references on the board
    assert base["threshold"] == 0.5
    assert (
        base["at_the_frozen_thresholds"]["precision_inst"],
        base["at_the_frozen_thresholds"]["recall_inst"],
    ) == (1.0, 0.5)
    row = json.loads((tmp_path / "instance_stats.json").read_text())["trials"][0]
    assert (
        row["pseudo_metrics"]["c2"] == at["c2"]
        and "not accuracy" in row["pseudo_metrics"]["reference"]
    )
    with pytest.raises(SystemExit):
        a2_teacher.diagnostic("another_s1337")
