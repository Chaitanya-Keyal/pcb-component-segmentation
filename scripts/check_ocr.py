"""Could reading the printed designators name the parts? Validation boards only.

    PYTHONPATH=$HOME/ocr-pkgs python -m scripts.check_ocr

docTR is not a project dependency: it was installed into a folder of its own
(`pip install --target $HOME/ocr-pkgs python-doctr`), its weights fetched from docTR's GitHub
releases into ~/.cache/doctr/models, and both were removed once OCR was not built.

Most parts have their reference designator printed beside them (R144, C26, FB4), and the
classes largely follow its letters. A pretrained OCR model (docTR: db_mobilenet_v3_large to
find text, crnn_mobilenet_v3_small to read it) reads every validation board tile by tile, in
the four right-angle rotations, since board text is often printed sideways. Words that look
like designators (letters, then digits) are kept with their position on the board.

Each true part takes the nearest such word within REACH times its larger side of its centre.
Per class this prints the share of parts with a designator nearby, and of those the share
whose letters give the right class; the look-alike classes are what OCR would fix. Results go
to results/segmentation/ocr_check.json. No training, and test is not read.
"""

import collections
import json
import pathlib
import re

import numpy as np
import torch
import yaml
from doctr.models import ocr_predictor

from src.common.splits import val_boards
from src.common.taxonomy import ABBREVS
from src.common.viz import load_image
from src.data.tiles import cut_tile, tile_grid
from src.segmentation.train import IMAGES, board_gt

TILING = yaml.safe_load(pathlib.Path("config.yml").read_text())["segmentation"]["tiling"]
TILE, OVERLAP = TILING["tile"], TILING["overlap"]  # the model's own tiling
REACH = 1.5
MIN_CONFIDENCE = 0.5
DESIGNATOR = re.compile(r"^([A-Z]{1,3})(\d{1,4})[A-Z]?$")
LOOK_ALIKES = ("IC", "U", "FB", "C", "F", "R", "L", "D", "CR", "T", "RA", "RN")
OUT = pathlib.Path("results/segmentation/ocr_check.json")


def read_board(predictor, image):
    """[(class id or None, letters, x, y)] for the designator-like words on a board."""
    height, width = image.shape[:2]
    words = []
    for x0, y0 in tile_grid(width, height, TILE, OVERLAP):
        tile = cut_tile(image, x0, y0, TILE)
        turns = [np.ascontiguousarray(np.rot90(tile, k)) for k in range(4)]
        for k, page in enumerate(predictor(turns).pages):
            for word in (w for b in page.blocks for line in b.lines for w in line.words):
                match = DESIGNATOR.match(word.value.upper())
                if not match or word.confidence < MIN_CONFIDENCE:
                    continue
                (xa, ya), (xb, yb) = word.geometry
                x, y = (xa + xb) / 2 * TILE, (ya + yb) / 2 * TILE
                for _ in range(k):  # back to the unrotated tile
                    x, y = TILE - y, x
                letters = match.group(1)
                cid = ABBREVS.index(letters) + 1 if letters in ABBREVS else None
                words.append((cid, letters, x0 + x, y0 + y))
    return words


def main():
    predictor = ocr_predictor(
        det_arch="db_mobilenet_v3_large",
        reco_arch="crnn_mobilenet_v3_small",
        pretrained=True,
    )
    if torch.cuda.is_available():
        predictor = predictor.cuda()
    params = sum(p.numel() for p in predictor.parameters())
    gt = board_gt("train", set(val_boards()))
    counts = collections.defaultdict(collections.Counter)
    for im in gt["images"]:
        words = read_board(predictor, load_image(IMAGES / im["file_name"]))
        anns = [a for a in gt["annotations"] if a["image_id"] == im["id"]]
        print(
            f"{im['board']}: {len(anns)} parts, {len(words)} designator-like words",
            flush=True,
        )
        pos = np.array([(x, y) for _, _, x, y in words]).reshape(-1, 2)
        for a in anns:
            ab = ABBREVS[a["category_id"] - 1]
            counts[ab]["parts"] += 1
            if not words:
                continue
            x, y, w, h = a["bbox"]
            dist = np.hypot(pos[:, 0] - (x + w / 2), pos[:, 1] - (y + h / 2))
            j = int(dist.argmin())
            if dist[j] > REACH * max(w, h):
                continue
            counts[ab]["near"] += 1
            if words[j][0] == a["category_id"]:
                counts[ab]["right"] += 1

    def row(c):
        near = c["near"] / max(c["parts"], 1)
        right = c["right"] / max(c["near"], 1)
        return {
            "parts": c["parts"],
            "designator_near": round(near, 3),
            "right_letters": round(right, 3),
        }

    report = {ab: row(counts[ab]) for ab in ABBREVS if counts[ab]["parts"]}
    total = sum(counts.values(), collections.Counter())
    alike = sum((counts[ab] for ab in LOOK_ALIKES), collections.Counter())
    summary = {
        "ocr_parameters": params,
        "all_parts": row(total),
        "look_alike_parts": row(alike),
        "per_class": report,
        "reach": REACH,
        "min_confidence": MIN_CONFIDENCE,
    }
    OUT.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"OCR parameters {params:,}")
    for name, r in (
        ("all parts", summary["all_parts"]),
        ("look-alikes", summary["look_alike_parts"]),
    ):
        print(
            f"{name}: {r['parts']} parts, designator near {r['designator_near']:.0%}, "
            f"right letters of those {r['right_letters']:.0%}"
        )
    for ab, r in report.items():
        near, right = r["designator_near"], r["right_letters"]
        print(f"  {ab:4s} {r['parts']:5d}  near {near:5.0%}  right {right:5.0%}")


if __name__ == "__main__":
    main()
