"""Build COCO instance annotations for both GraphPCB sources.

    python -m scripts.build_annotations --raw data/raw/graphpcb --out data/interim

Writes one COCO file per (source, split) plus a combined file per split, using
canonical class ids 1-25. Each annotation carries has_true_mask: True for
Graph-F, which has real pixel masks, and False for Graph-W, whose mask is the
box rectangle. The segmentation trainer uses that flag to withhold mask loss.

Masks are stored as COCO polygons taken from the component contour.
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

from src.common.taxonomy import ID_TO_ABBREV, TAXONOMY
from src.data.instances import (
    board_size,
    graph_f_instances,
    graph_f_unknown_colors,
    graph_w_instances,
    iter_masks,
    iter_xmls,
)

MIN_POLYGON_POINTS = 3


def mask_to_polygons(mask: np.ndarray, x0: int, y0: int) -> list[list[float]]:
    """Contour polygons of a bbox-cropped mask, offset into board coordinates."""
    contours, _ = cv2.findContours(
        np.ascontiguousarray(mask.astype(np.uint8)),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    polygons = []
    for contour in contours:
        if len(contour) < MIN_POLYGON_POINTS:
            continue
        points = contour.reshape(-1, 2).astype(np.float32)
        points[:, 0] += x0
        points[:, 1] += y0
        polygons.append([round(float(v), 1) for v in points.reshape(-1)])
    return polygons


def rect_polygon(x: int, y: int, w: int, h: int) -> list[list[float]]:
    return [
        [
            float(x),
            float(y),
            float(x + w),
            float(y),
            float(x + w),
            float(y + h),
            float(x),
            float(y + h),
        ]
    ]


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
    """Board name to split, for each dataset."""
    doc = json.loads(splits_path.read_text())["splits"]
    graph_w, graph_f = {}, {}
    for split in ("train", "test"):
        for g in doc["Graph-W"][split]["graphs"]:
            graph_w[g["board"]] = split
        for g in doc["Graph-F"][split]["graphs"]:
            graph_f[f"{g['board']}_cc_{g['cc']}"] = split
    return graph_w, graph_f


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/raw/graphpcb", type=pathlib.Path)
    parser.add_argument("--out", default="data/interim", type=pathlib.Path)
    parser.add_argument(
        "--splits", default="data/official_splits.json", type=pathlib.Path
    )
    parser.add_argument("--min-area", type=int, default=16)
    parser.add_argument(
        "--report-merges",
        action="store_true",
        help="flag instances far above their class median area, as possible merges",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    gw_split, gf_split = load_split_maps(args.splits)
    docs = collections.defaultdict(coco_skeleton)
    counts = collections.defaultdict(collections.Counter)
    areas = collections.defaultdict(list)
    ignored_total: collections.Counter = collections.Counter()
    unknown_colors: dict[str, set] = {}
    missing_split: list[str] = []
    image_id = annotation_id = 0
    started = time.time()

    for xml in iter_xmls(args.raw):
        board = xml.stem
        split = gw_split.get(board)
        if split is None:
            missing_split.append(f"Graph-W/{board}")
            continue
        width, height = board_size(xml)
        instances, ignored = graph_w_instances(xml)
        ignored_total.update(ignored)

        image_id += 1
        docs[("Graph-W", split)]["images"].append(
            {
                "id": image_id,
                "file_name": f"Graph-W/image_dir/{board}.jpg",
                "width": width,
                "height": height,
                "source": "Graph-W",
                "board": board,
            }
        )
        for instance in instances:
            x, y, w, h = instance.bbox
            annotation_id += 1
            docs[("Graph-W", split)]["annotations"].append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": instance.class_id,
                    "bbox": [x, y, w, h],
                    "area": instance.area,
                    "iscrowd": 0,
                    "segmentation": rect_polygon(x, y, w, h),
                    "has_true_mask": False,
                }
            )
            counts[("Graph-W", split)][instance.class_id] += 1
            areas[instance.class_id].append(instance.area)

    masks = list(iter_masks(args.raw))
    for i, mask_path in enumerate(masks, 1):
        board = mask_path.stem.removesuffix("_mask")
        split = gf_split.get(board)
        if split is None:
            missing_split.append(f"Graph-F/{board}")
            continue
        unknown = graph_f_unknown_colors(mask_path)
        if unknown:
            unknown_colors[board] = unknown
        width, height = board_size(mask_path)
        instances = graph_f_instances(mask_path, min_area=args.min_area)

        image_id += 1
        docs[("Graph-F", split)]["images"].append(
            {
                "id": image_id,
                "file_name": f"Graph-F/image_dir/{board}_image.png",
                "width": width,
                "height": height,
                "source": "Graph-F",
                "board": board,
            }
        )
        for instance in instances:
            x, y, w, h = instance.bbox
            polygons = mask_to_polygons(instance.rect_mask, x, y)
            if not polygons:
                continue
            annotation_id += 1
            docs[("Graph-F", split)]["annotations"].append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": instance.class_id,
                    "bbox": [x, y, w, h],
                    "area": instance.area,
                    "iscrowd": 0,
                    "segmentation": polygons,
                    "has_true_mask": True,
                }
            )
            counts[("Graph-F", split)][instance.class_id] += 1
            areas[instance.class_id].append(instance.area)
        print(
            f"  [{i:3d}/{len(masks)}] {board:24s} {len(instances):5d} instances",
            file=sys.stderr,
        )

    for (source, split), doc in docs.items():
        path = args.out / f"{source.lower().replace('-', '_')}_{split}.json"
        path.write_text(json.dumps(doc))
        print(
            f"wrote {path}  images={len(doc['images'])} anns={len(doc['annotations'])}"
        )

    for split in ("train", "test"):
        merged = coco_skeleton()
        for source in ("Graph-W", "Graph-F"):
            doc = docs.get((source, split))
            if doc:
                merged["images"] += doc["images"]
                merged["annotations"] += doc["annotations"]
        path = args.out / f"combined_{split}.json"
        path.write_text(json.dumps(merged))
        print(
            f"wrote {path}  images={len(merged['images'])} anns={len(merged['annotations'])}"
        )

    print(f"\nbuilt in {time.time() - started:.0f}s", file=sys.stderr)
    if missing_split:
        print(
            f"WARNING boards with no official split ({len(missing_split)}): {missing_split[:5]}"
        )
    if unknown_colors:
        print(f"WARNING masks with unmapped colors: {unknown_colors}")
    n_ignored = sum(ignored_total.values())
    print(f"\nGraph-W ignored objects: {n_ignored} {dict(ignored_total.most_common())}")

    columns = [(s, sp) for s in ("Graph-W", "Graph-F") for sp in ("train", "test")]
    print("\nid cls   GW-tr  GW-te  GF-tr  GF-te   TOTAL")
    totals: collections.Counter = collections.Counter()
    for cid, ab, _, _ in TAXONOMY:
        row = [counts[c][cid] for c in columns]
        totals[cid] = sum(row)
        print(
            f"{cid:2d} {ab:4s}" + "".join(f" {n:6d}" for n in row) + f" {sum(row):7d}"
        )
    row = [sum(counts[c].values()) for c in columns]
    print("   ALL " + "".join(f" {n:6d}" for n in row) + f" {sum(totals.values()):7d}")

    stats = {
        "per_class_total": {ID_TO_ABBREV[c]: n for c, n in sorted(totals.items())},
        "per_source_split": {
            f"{s}|{sp}": {ID_TO_ABBREV[c]: n for c, n in sorted(v.items())}
            for (s, sp), v in counts.items()
        },
        "graph_w_ignored": dict(ignored_total),
    }

    if args.report_merges:
        merges = {}
        for cid, values in sorted(areas.items()):
            if len(values) < 20:
                continue
            median = statistics.median(values)
            big = sum(1 for v in values if v > 5 * median)
            merges[ID_TO_ABBREV[cid]] = {
                "n": len(values),
                "median_area": median,
                "gt_5x_median": big,
                "pct": round(100 * big / len(values), 1),
            }
        stats["possible_cc_merges_heuristic"] = merges
        print("\npossible connected-component merges, area above 5x the class median:")
        for ab, m in sorted(merges.items(), key=lambda kv: -kv[1]["pct"])[:10]:
            print(
                f"  {ab:4s} {m['gt_5x_median']:5d}/{m['n']:6d}  ({m['pct']:4.1f}%)  "
                f"median area {m['median_area']:.0f}px"
            )

    (args.out / "annotation_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"\nwrote {args.out / 'annotation_stats.json'}")


if __name__ == "__main__":
    main()
