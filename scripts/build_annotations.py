#!/usr/bin/env python3
"""Build canonical COCO instance annotations for both GraphPCB sources.

    uv run python scripts/build_annotations.py --raw data/raw/graphpcb --out data/interim

Writes one COCO file per (source, split) plus a combined file per split.  Class ids are
the canonical 1..25.  Every annotation carries ``has_true_mask``: True for Graph-F
(real pixel masks) and False for Graph-W (rectangle derived from the VOC box), so the
segmentation trainer can withhold mask supervision on box-derived rows.

Masks are stored as COCO polygons (compact, standard) taken from the component contour.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import statistics
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.common.taxonomy import ID_TO_ABBREV, TAXONOMY  # noqa: E402
from src.data.instances import (  # noqa: E402
    board_size,
    graph_f_instances,
    graph_f_unknown_colors,
    graph_w_instances,
    iter_masks,
    iter_xmls,
)

MIN_POLY_POINTS = 3


def mask_to_polygons(mask: np.ndarray, x0: int, y0: int) -> list[list[float]]:
    """Contour polygons of a bbox-cropped bool mask, offset into board coordinates."""
    m = np.ascontiguousarray(mask.astype(np.uint8))
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in contours:
        if len(c) < MIN_POLY_POINTS:
            continue
        pts = c.reshape(-1, 2).astype(np.float32)
        pts[:, 0] += x0
        pts[:, 1] += y0
        polys.append([round(float(v), 1) for v in pts.reshape(-1)])
    return polys


def rect_polygon(x: int, y: int, w: int, h: int) -> list[list[float]]:
    return [[float(x), float(y), float(x + w), float(y), float(x + w), float(y + h), float(x), float(y + h)]]


def coco_skeleton() -> dict:
    return {
        "info": {
            "description": "GraphPCB unified to the canonical 25-class taxonomy",
            "source_repo": "CSF425_2026_04",
        },
        "licenses": [{"id": 1, "name": "MIT (GraphPCB Kaggle release)"}],
        "categories": [
            {"id": cid, "name": ab, "supercategory": nm} for cid, ab, nm, _ in TAXONOMY
        ],
        "images": [],
        "annotations": [],
    }


def load_split_maps(splits_path: pathlib.Path) -> tuple[dict, dict]:
    doc = json.loads(splits_path.read_text())["splits"]
    gw, gf = {}, {}
    for split in ("train", "test"):
        for g in doc["Graph-W"][split]["graphs"]:
            gw[g["board"]] = split
        for g in doc["Graph-F"][split]["graphs"]:
            gf[f"{g['board']}_cc_{g['cc']}"] = split
    return gw, gf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/graphpcb", type=pathlib.Path)
    ap.add_argument("--out", default="data/interim", type=pathlib.Path)
    ap.add_argument("--splits", default="data/official_splits.json", type=pathlib.Path)
    ap.add_argument("--min-area", type=int, default=16)
    ap.add_argument("--report-merges", action="store_true",
                    help="flag instances far above their class's median area (possible CC merges)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    gw_split, gf_split = load_split_maps(a.splits)
    docs = collections.defaultdict(coco_skeleton)     # (source, split) -> coco
    img_id = ann_id = 0
    areas = collections.defaultdict(list)             # class_id -> [area]
    counts = collections.defaultdict(collections.Counter)  # (source,split) -> class counter
    ignored_total: collections.Counter = collections.Counter()
    unknown_colors: dict[str, set] = {}
    missing_split: list[str] = []

    t0 = time.time()

    # ---- Graph-W -------------------------------------------------------------------
    for xml in iter_xmls(a.raw):
        board = xml.stem
        split = gw_split.get(board)
        if split is None:
            missing_split.append(f"Graph-W/{board}")
            continue
        W, H = board_size(xml)
        instances, ignored = graph_w_instances(xml)
        ignored_total.update(ignored)
        img_id += 1
        docs[("Graph-W", split)]["images"].append(
            {"id": img_id, "file_name": f"Graph-W/image_dir/{board}.jpg",
             "width": W, "height": H, "source": "Graph-W", "board": board}
        )
        for ins in instances:
            x, y, w, h = ins.bbox
            ann_id += 1
            docs[("Graph-W", split)]["annotations"].append(
                {"id": ann_id, "image_id": img_id, "category_id": ins.class_id,
                 "bbox": [x, y, w, h], "area": ins.area, "iscrowd": 0,
                 "segmentation": rect_polygon(x, y, w, h), "has_true_mask": False}
            )
            counts[("Graph-W", split)][ins.class_id] += 1
            areas[ins.class_id].append(ins.area)

    # ---- Graph-F -------------------------------------------------------------------
    masks = list(iter_masks(a.raw))
    for k, mp in enumerate(masks, 1):
        stem = mp.stem.removesuffix("_mask")
        split = gf_split.get(stem)
        if split is None:
            missing_split.append(f"Graph-F/{stem}")
            continue
        unk = graph_f_unknown_colors(mp)
        if unk:
            unknown_colors[stem] = unk
        W, H = board_size(mp)
        instances = graph_f_instances(mp, min_area=a.min_area)
        img_id += 1
        docs[("Graph-F", split)]["images"].append(
            {"id": img_id, "file_name": f"Graph-F/image_dir/{stem}_image.png",
             "width": W, "height": H, "source": "Graph-F", "board": stem}
        )
        for ins in instances:
            x, y, w, h = ins.bbox
            polys = mask_to_polygons(ins.rect_mask, x, y)
            if not polys:
                continue
            ann_id += 1
            docs[("Graph-F", split)]["annotations"].append(
                {"id": ann_id, "image_id": img_id, "category_id": ins.class_id,
                 "bbox": [x, y, w, h], "area": ins.area, "iscrowd": 0,
                 "segmentation": polys, "has_true_mask": True}
            )
            counts[("Graph-F", split)][ins.class_id] += 1
            areas[ins.class_id].append(ins.area)
        print(f"  [{k:3d}/{len(masks)}] {stem:24s} {len(instances):5d} instances", file=sys.stderr)

    # ---- write ---------------------------------------------------------------------
    for (source, split), doc in docs.items():
        p = a.out / f"{source.lower().replace('-', '_')}_{split}.json"
        p.write_text(json.dumps(doc))
        print(f"wrote {p}  images={len(doc['images'])} anns={len(doc['annotations'])}")

    for split in ("train", "test"):
        merged = coco_skeleton()
        for source in ("Graph-W", "Graph-F"):
            d = docs.get((source, split))
            if d:
                merged["images"] += d["images"]
                merged["annotations"] += d["annotations"]
        p = a.out / f"combined_{split}.json"
        p.write_text(json.dumps(merged))
        print(f"wrote {p}  images={len(merged['images'])} anns={len(merged['annotations'])}")

    # ---- report --------------------------------------------------------------------
    print(f"\nbuilt in {time.time()-t0:.0f}s", file=sys.stderr)
    if missing_split:
        print(f"!! boards with no official split ({len(missing_split)}): {missing_split[:5]}")
    if unknown_colors:
        print(f"!! masks with unmapped colours: {unknown_colors}")
    print(f"\nGraph-W ignored objects: {sum(ignored_total.values())} -> {dict(ignored_total.most_common())}")

    print(f"\n{'id':>2s} {'cls':4s} {'GW-tr':>6s} {'GW-te':>6s} {'GF-tr':>6s} {'GF-te':>6s} {'TOTAL':>7s}")
    tot = collections.Counter()
    for cid, ab, _, _ in TAXONOMY:
        row = [counts[("Graph-W", "train")][cid], counts[("Graph-W", "test")][cid],
               counts[("Graph-F", "train")][cid], counts[("Graph-F", "test")][cid]]
        tot[cid] = sum(row)
        print(f"{cid:2d} {ab:4s} {row[0]:6d} {row[1]:6d} {row[2]:6d} {row[3]:6d} {sum(row):7d}")
    print(f"{'':2s} {'ALL':4s} "
          f"{sum(counts[('Graph-W','train')].values()):6d} {sum(counts[('Graph-W','test')].values()):6d} "
          f"{sum(counts[('Graph-F','train')].values()):6d} {sum(counts[('Graph-F','test')].values()):6d} "
          f"{sum(tot.values()):7d}")

    stats = {"per_class_total": {ID_TO_ABBREV[c]: n for c, n in sorted(tot.items())},
             "per_source_split": {f"{s}|{sp}": {ID_TO_ABBREV[c]: n for c, n in sorted(v.items())}
                                  for (s, sp), v in counts.items()},
             "graph_w_ignored": dict(ignored_total)}

    if a.report_merges:
        merges = {}
        for cid, vals in sorted(areas.items()):
            if len(vals) < 20:
                continue
            med = statistics.median(vals)
            big = sum(1 for v in vals if v > 5 * med)
            merges[ID_TO_ABBREV[cid]] = {"n": len(vals), "median_area": med,
                                         "gt_5x_median": big, "pct": round(100 * big / len(vals), 1)}
        stats["possible_cc_merges_heuristic"] = merges
        print("\npossible connected-component merges (area > 5x class median — HEURISTIC):")
        for ab, m in sorted(merges.items(), key=lambda kv: -kv[1]["pct"])[:10]:
            print(f"  {ab:4s} {m['gt_5x_median']:5d}/{m['n']:6d}  ({m['pct']:4.1f}%)  median area {m['median_area']:.0f}px")

    (a.out / "annotation_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"\nwrote {a.out/'annotation_stats.json'}")


if __name__ == "__main__":
    main()
