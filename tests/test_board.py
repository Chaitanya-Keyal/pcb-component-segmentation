"""Keeping the answer on the board: the region found in a photo (src/instance/board.py) and what
prediction keeps with it (src/instance/infer.py)."""

import json

import cv2
import numpy as np
import torch

from src.instance import infer
from src.instance.board import board_region


def dslr_like(board=(400, 300, 560, 380), size=(1600, 1067), seed=0):
    """A photo the way the DSLR set shows a board: dark speckled cloth, a light strip and a rail
    along the left side, and a board (x, y, w, h) dense with parts and traces both ways."""
    rng = np.random.default_rng(seed)
    w, h = size
    image = np.clip(rng.normal(22, 6, (h, w, 3)), 0, 255).astype(np.uint8)
    for _ in range(w * h // 20000):  # lint
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        cv2.circle(image, (x, y), int(rng.integers(1, 3)), (150, 150, 150), -1)
    image[:, : w // 10] = 200  # the light strip
    image[:, w // 10 : w // 10 + 12] = 120  # the rail, two long edges
    x, y, bw, bh = board
    image[y : y + bh, x : x + bw] = (40, 120, 60)
    for _ in range(bw * bh // 400):
        px, py = x + int(rng.integers(0, bw - 20)), y + int(rng.integers(0, bh - 12))
        cv2.rectangle(
            image,
            (px, py),
            (px + int(rng.integers(6, 20)), py + int(rng.integers(4, 12))),
            (230, 220, 200),
            -1,
        )
    for _ in range(bw * bh // 2000):  # traces, on the board
        px, py = x + int(rng.integers(0, bw)), y + int(rng.integers(0, bh))
        to_x = int(np.clip(px + rng.integers(-60, 60), x, x + bw - 1))
        to_y = int(np.clip(py + rng.integers(-60, 60), y, y + bh - 1))
        cv2.line(image, (px, py), (to_x, py), (90, 170, 100), 1)
        cv2.line(image, (px, py), (px, to_y), (90, 170, 100), 1)
    return image


def test_the_region_holds_the_board_and_little_else():
    x, y, bw, bh = board = (400, 300, 560, 380)
    region = board_region(dslr_like(board))
    assert region is not None and region.shape == (1067, 1600)
    assert region[y : y + bh, x : x + bw].all()  # all of the board
    assert region.mean() < 2 * bw * bh / region.size  # not much more
    assert not region[:, :172].any()  # neither the strip nor the rail


def test_a_board_that_fills_the_photo_or_a_photo_without_one_is_left_alone():
    assert board_region(dslr_like(board=(0, 0, 1600, 1067))) is None
    cloth = dslr_like(board=(0, 0, 0, 0))
    assert board_region(cloth) is None


def squares(model, tiles, min_score=infer.MIN_SCORE, amp=True):
    """A stand-in for the model: every bright square in a tile is an instance of class 1."""
    out = []
    for t in tiles.permute(0, 2, 3, 1).numpy():
        bright = (t.min(axis=-1) > 200).astype(np.uint8)
        count, labels = cv2.connectedComponents(bright)
        found = [(1, 0.9, labels == i, i) for i in range(1, count)]
        sem = (bright, bright * 230)
        out.append((found, sem))
    return out


def test_prediction_keeps_what_is_on_the_board_and_skips_far_tiles(monkeypatch):
    monkeypatch.setattr(infer, "predict_tiles", squares)
    image = np.zeros((600, 900, 3), np.uint8)
    board = np.zeros((600, 900), bool)
    board[200:400, 300:600] = True
    for x, y in ((320, 220), (450, 300), (580, 380), (20, 20), (850, 550), (620, 250)):
        image[y : y + 12, x : x + 12] = 255  # the last three lie off the board
    seen = []
    real = infer.cut_tile

    def counted(img, x0, y0, tile):
        seen.append((x0, y0))
        return real(img, x0, y0, tile)

    monkeypatch.setattr(infer, "cut_tile", counted)
    args = {"tile": 128, "overlap": 32, "scale": 2.0, "model": torch.nn.Linear(1, 1)}
    every, semantic = infer.predict_board(image=image, **args)
    predicted_all = len(seen)
    seen.clear()
    kept, kept_semantic = infer.predict_board(image=image, board=board, **args)
    assert len(seen) < predicted_all  # tiles far from the board were skipped
    after, after_semantic = infer.keep_on_board(every, semantic, board)

    def key(p):
        return p.x, p.y, p.mask.shape, p.mask.tobytes(), p.label, p.score

    assert sorted(map(key, kept)) == sorted(map(key, after))
    assert all(np.array_equal(a, b) for a, b in zip(kept_semantic, after_semantic, strict=True))
    assert len(every) == 6 and len(kept) == 3
    assert all(board[p.y + p.mask.shape[0] // 2, p.x + p.mask.shape[1] // 2] for p in kept)
    assert not kept_semantic[0][~board].any() and kept_semantic[0][board].any()


def test_the_board_folders_derived_from_unfiltered_predictions(tmp_path, monkeypatch):
    from scripts import a2_dslr
    from src.instance.board import BOARD
    from src.segmentation.stitch import Piece

    monkeypatch.setattr(a2_dslr, "DSLR", tmp_path / "dslr")
    monkeypatch.setattr(a2_dslr, "PHOTOS", tmp_path / "photos")
    checkpoint = tmp_path / "frozen.ckpt"
    torch.save({"inference": {"board": BOARD}}, checkpoint)
    monkeypatch.setattr(a2_dslr, "FROZEN_MODEL", str(checkpoint))
    photo = tmp_path / "photos" / "part_1" / "pcb1" / "rec1.jpg"
    photo.parent.mkdir(parents=True)
    cv2.imwrite(str(photo), dslr_like((400, 300, 560, 380), (1600, 1067)))
    on, off = np.ones((20, 30), bool), np.ones((20, 30), bool)
    pieces = [Piece(500, 400, on, 1, 0.9, None), Piece(1400, 900, off, 2, 0.9, None)]
    classes = np.ones((1067, 1600), np.uint8)
    meta = {"file": "part_1/pcb1/rec1.jpg", "height": 1067, "width": 1600}
    for name, semantic in (("run", (classes, classes * 200)), (a2_dslr.BASELINE, None)):
        (tmp_path / "dslr" / name).mkdir(parents=True)
        a2_dslr.save(tmp_path / "dslr" / name / "pcb1_rec1.npz", pieces, semantic)
        (tmp_path / "dslr" / name / "done.json").write_text(
            json.dumps({"photos": {"pcb1_rec1": meta}})
        )
    a2_dslr.board_from("run")
    kept, semantic = a2_dslr.read(tmp_path / "dslr" / "run_board" / "pcb1_rec1.npz")
    assert [(p.x, p.y) for p in kept] == [(500, 400)]  # the one on the board
    assert semantic[0][300:680, 400:960].all() and not semantic[0][1000:, 1500:].any()
    base, none = a2_dslr.read(tmp_path / "dslr" / f"{a2_dslr.BASELINE}_board" / "pcb1_rec1.npz")
    assert [(p.x, p.y) for p in base] == [(500, 400)] and none is None
