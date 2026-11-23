"""Tests for board rendering, instance JSON and run manifest (Issue #40)."""

import json

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

from src.common.render import (
    PALETTE_RGB,
    add_legend,
    instance_canvas,
    instances_json,
    overlay,
    run_manifest,
    save_board,
    semantic_canvas,
)
from src.common.taxonomy import ID_TO_HEX, NUM_CLASSES, hex_to_rgb


def test_semantic_canvas_black_where_no_component():
    # 0 and 255 stay black, only 1-25 are colored
    semantic = np.array([[0, 255, 0], [255, 0, 255]], dtype=np.uint8)
    canvas = semantic_canvas(semantic)
    assert canvas.shape == (2, 3, 3)
    assert not canvas.any()


def test_semantic_canvas_exact_palette_and_round_trip():
    rng = np.random.default_rng(42)
    # Map with background (0), ignore (255), and all classes 1..25
    semantic = rng.integers(0, NUM_CLASSES + 1, (100, 100), dtype=np.uint8)
    semantic[semantic == 0] = 0
    semantic[10:20, 10:20] = 255  # explicitly test ignore_id 255

    canvas = semantic_canvas(semantic)
    assert canvas.shape == (100, 100, 3)

    # Every non-black pixel must be an exact palette colour
    allowed_colors = set(PALETTE_RGB.values())
    non_black = canvas[(canvas != 0).any(axis=-1)]
    for pixel in non_black:
        assert tuple(pixel) in allowed_colors

    # Mapping colours back gives the input label map (0 and 255 both read as 0)
    color_to_cid = {rgb: cid for cid, rgb in PALETTE_RGB.items()}
    recovered = np.zeros(semantic.shape, dtype=np.uint8)
    for y in range(canvas.shape[0]):
        for x in range(canvas.shape[1]):
            rgb = tuple(canvas[y, x])
            if rgb != (0, 0, 0):
                recovered[y, x] = color_to_cid[rgb]

    expected = semantic.copy()
    expected[expected == 255] = 0
    assert np.array_equal(recovered, expected)


def test_instance_canvas_colors_and_black_background():
    height, width = 60, 60
    # Two instances of different classes
    inst1 = {
        "id": 1,
        "class_id": 1,
        "score": 0.9,
        "box": [5, 5, 15, 15],
        "mask": np.ones((15, 15), dtype=bool),
    }
    inst2 = {
        "id": 2,
        "class_id": 2,
        "score": 0.8,
        "box": [30, 30, 20, 20],
        "mask": np.ones((20, 20), dtype=bool),
    }

    canvas = instance_canvas(height, width, [inst1, inst2])
    assert canvas.shape == (height, width, 3)

    # Background must be strictly black
    assert not canvas[0:5, :].any()
    assert not canvas[:, 0:5].any()
    assert not canvas[55:, :].any()

    # Allowed colours: exact palette colours or their 0.6x outline shades
    allowed = set()
    for cid in (1, 2):
        col = hex_to_rgb(ID_TO_HEX[cid])
        out_col = (round(0.6 * col[0]), round(0.6 * col[1]), round(0.6 * col[2]))
        allowed.add(col)
        allowed.add(out_col)

    non_black = canvas[(canvas != 0).any(axis=-1)]
    for pixel in non_black:
        assert tuple(pixel) in allowed


def test_instance_canvas_overlapping_instances_higher_score_keeps_pixel():
    height, width = 50, 50
    # inst1 has higher score (0.95), class 1 (Red)
    # inst2 has lower score (0.70), class 2 (Blue)
    # They overlap in region [15:25, 15:25]
    inst1 = {
        "id": 1,
        "class_id": 1,
        "score": 0.95,
        "box": [10, 10, 15, 15],
        "mask": np.ones((15, 15), dtype=bool),
    }
    inst2 = {
        "id": 2,
        "class_id": 2,
        "score": 0.70,
        "box": [15, 15, 15, 15],
        "mask": np.ones((15, 15), dtype=bool),
    }

    # Pass in reverse order to ensure score sorting is respected
    canvas = instance_canvas(height, width, [inst2, inst1])

    c1 = hex_to_rgb(ID_TO_HEX[1])
    c1_out = (round(0.6 * c1[0]), round(0.6 * c1[1]), round(0.6 * c1[2]))
    c2 = hex_to_rgb(ID_TO_HEX[2])
    c2_out = (round(0.6 * c2[0]), round(0.6 * c2[1]), round(0.6 * c2[2]))

    # In the overlap region [15:25, 15:25], all non-black pixels must belong to inst1
    overlap_crop = canvas[15:25, 15:25]
    for pixel in overlap_crop.reshape(-1, 3):
        assert tuple(pixel) in (c1, c1_out)
        assert tuple(pixel) not in (c2, c2_out)

    # In inst2's non-overlapping region [25:30, 25:30], pixels belong to inst2
    inst2_only = canvas[25:30, 25:30]
    for pixel in inst2_only.reshape(-1, 3):
        assert tuple(pixel) in (c2, c2_out)


def test_overlay_blending():
    image = np.full((20, 20, 3), 100, dtype=np.uint8)
    canvas = np.zeros((20, 20, 3), dtype=np.uint8)
    canvas[5:10, 5:10] = [200, 50, 0]

    out = overlay(image, canvas, alpha=0.5)
    assert out.shape == (20, 20, 3)
    # Outside canvas: image unchanged
    assert np.array_equal(out[0:5, :], image[0:5, :])
    # Inside canvas: blended
    expected_blend = np.round(0.5 * 200 + 0.5 * 100)
    assert np.isclose(out[7, 7, 0], expected_blend, atol=1)


def test_add_legend():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    rows = [(1, "R  Resistor  5 (mean score 0.90)"), (2, "C  Capacitor  10 (mean score 0.85)")]
    with_legend = add_legend(image, rows)
    assert with_legend.shape[0] == 100
    assert with_legend.shape[1] > 100
    # Left part is original image
    assert np.array_equal(with_legend[:, :100], image)
    # Right panel is white background
    panel = with_legend[:, 100:]
    # Top right corner should be white
    assert np.array_equal(panel[0, -1], [255, 255, 255])


def test_instances_json_round_trip():
    height, width = 120, 150
    m1 = np.zeros((10, 20), dtype=bool)
    m1[2:8, 4:16] = True

    m2 = np.zeros((15, 12), dtype=bool)
    m2[1:14, 2:10] = True

    instances = [
        {"id": 1, "class_id": 1, "score": 0.9321, "box": [10, 20, 20, 10], "mask": m1},
        {"id": 2, "class_id": 2, "score": 0.8415, "box": [50, 60, 12, 15], "mask": m2},
    ]

    doc = instances_json("test_board", instances, height, width)
    assert doc["board_id"] == "test_board"
    assert doc["height"] == height and doc["width"] == width
    assert doc["num_instances"] == 2
    assert doc["class_counts"] == {"R": 1, "C": 1}
    assert len(doc["instances"]) == 2

    for inst, rec in zip(instances, doc["instances"], strict=True):
        assert rec["instance_id"] == inst["id"]
        assert rec["class_id"] == inst["class_id"]
        assert rec["score"] == round(inst["score"], 4)
        assert rec["area"] == int(np.sum(inst["mask"]))

        # Decode RLE and verify it recovers full-board mask exactly in place
        rle = rec["mask"]
        decoded = mask_utils.decode(
            dict(
                rle,
                counts=rle["counts"].encode("ascii")
                if isinstance(rle["counts"], str)
                else rle["counts"],
            )
        ).astype(bool)
        assert decoded.shape == (height, width)

        expected = np.zeros((height, width), dtype=bool)
        bx, by = inst["box"][0], inst["box"][1]
        bh, bw = inst["mask"].shape
        expected[by : by + bh, bx : bx + bw] = inst["mask"]
        assert np.array_equal(decoded, expected)


def test_save_board_file_names_and_sizes(tmp_path):
    board_id = "test_pcb_01"
    # Large image exceeding max_side 2048 to test shrinking
    height, width = 2500, 3000
    image = np.full((height, width, 3), 120, dtype=np.uint8)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[100:200, 100:200] = hex_to_rgb(ID_TO_HEX[1])
    rows = [(1, "R  Resistor  1 (mean score 0.95)")]
    gradcam = np.full((height, width, 3), 80, dtype=np.uint8)
    instances = [
        {
            "id": 1,
            "class_id": 1,
            "score": 0.95,
            "box": [100, 100, 100, 100],
            "mask": np.ones((100, 100), dtype=bool),
        }
    ]

    save_board(
        tmp_path,
        board_id,
        image,
        canvas,
        rows,
        gradcam=gradcam,
        instances=instances,
        max_side=2048,
    )

    rgb_p = tmp_path / f"{board_id}_rgb.png"
    overlay_p = tmp_path / f"{board_id}_overlay.png"
    black_p = tmp_path / f"{board_id}_black_masks.png"
    gradcam_p = tmp_path / f"{board_id}_gradcam.png"
    json_p = tmp_path / f"{board_id}_instances.json"

    assert rgb_p.exists()
    assert overlay_p.exists()
    assert black_p.exists()
    assert gradcam_p.exists()
    assert json_p.exists()

    # The black canvas is never shrunk: exactly the photo's full size
    with Image.open(black_p) as im:
        assert im.size == (width, height)  # PIL size is (W, H)

    # _rgb and _gradcam have longest side <= max_side
    for p in (rgb_p, gradcam_p):
        with Image.open(p) as im:
            assert max(im.size) <= 2048

    # _overlay has the photo shrunk to max_side plus the side legend panel
    with Image.open(overlay_p) as im:
        assert im.size[1] <= 2048
        assert im.size[0] <= 2048 + 500

    # Instances JSON is valid
    doc = json.loads(json_p.read_text())
    assert doc["board_id"] == board_id
    assert doc["height"] == height and doc["width"] == width


def test_run_manifest(tmp_path):
    ckpt_file = tmp_path / "dummy.ckpt"
    ckpt_file.write_bytes(b"model checkpoint bytes")

    boards = [{"board_id": "b1", "file": "b1.png", "height": 100, "width": 100}]
    manifest = run_manifest(
        boards,
        str(ckpt_file),
        0.5,
        ["inference_instance.py", "--input", "photos"],
        "2026-11-22T20:00:00",
        "2026-11-22T20:05:00",
    )

    assert manifest["boards"] == boards
    assert manifest["checkpoint"] == str(ckpt_file)
    assert len(manifest["checkpoint_sha256"]) == 64
    assert manifest["threshold"] == 0.5
    assert manifest["command"] == "inference_instance.py --input photos"
    assert manifest["started"] == "2026-11-22T20:00:00"
    assert manifest["finished"] == "2026-11-22T20:05:00"
    for k in ("python", "torch", "torchvision", "timm", "transformers", "numpy", "opencv"):
        assert k in manifest["versions"]
