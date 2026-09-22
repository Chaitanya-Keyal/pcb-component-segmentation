#!/usr/bin/env python3
"""Enumerate the raw label vocabulary of each GraphPCB source.

    python scripts/enumerate_source_labels.py --raw data/raw/graphpcb --out docs/evidence

Graph-W's vocabulary is a set of type strings taken from VOC object names.
Graph-F's is a set of RGB colors, since its masks encode class by color.
Writes source_labels_graph_w.json and source_labels_graph_f.json.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys
import xml.etree.ElementTree as ET

from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.data.instances import split_object_name  # noqa: E402

Image.MAX_IMAGE_PIXELS = None


def scan_graph_w(root: pathlib.Path) -> dict:
    xmls = sorted((root / "GraphPCB" / "Graph-W" / "mask_dir").glob("*.xml"))
    types: collections.Counter = collections.Counter()
    raw_names: collections.Counter = collections.Counter()
    boards_per_type: dict[str, set] = collections.defaultdict(set)
    segmented: collections.Counter = collections.Counter()
    sizes: dict[str, tuple[int, int]] = {}
    n_objects = 0

    for path in xmls:
        root_el = ET.parse(path).getroot()
        board = path.stem
        size = root_el.find("size")
        sizes[board] = (int(size.findtext("width")), int(size.findtext("height")))
        segmented[root_el.findtext("segmented", "?")] += 1
        for obj in root_el.iter("object"):
            name = obj.findtext("name", "")
            raw_names[name] += 1
            type_name, _ = split_object_name(name)
            types[type_name] += 1
            boards_per_type[type_name].add(board)
            n_objects += 1

    return {
        "source": "Graph-W (WACV 2019 PCB), PASCAL VOC XML, boxes only",
        "n_boards": len(xmls),
        "n_objects": n_objects,
        "segmented_flag_counts": dict(segmented),
        "image_sizes": {"min": min(sizes.values()), "max": max(sizes.values())},
        "n_distinct_types": len(types),
        "types": [
            {"type": t, "instances": c, "boards": len(boards_per_type[t])}
            for t, c in types.most_common()
        ],
        "n_distinct_raw_names": len(raw_names),
    }


def scan_graph_f(root: pathlib.Path) -> dict:
    masks = sorted((root / "GraphPCB" / "Graph-F" / "mask_dir").glob("*_mask.png"))
    pixels: collections.Counter = collections.Counter()
    boards_per_color: dict[tuple, set] = collections.defaultdict(set)
    sizes: dict[str, tuple[int, int]] = {}

    for i, path in enumerate(masks, 1):
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            sizes[path.stem] = rgb.size
            for count, color in rgb.getcolors(1 << 24) or []:
                pixels[color] += count
                boards_per_color[color].add(path.stem)
        print(f"  [{i:3d}/{len(masks)}] {path.name}  colors so far: {len(pixels)}", file=sys.stderr)

    return {
        "source": "Graph-F (FPIC-component), color-coded semantic masks, no instance ids",
        "n_boards": len(masks),
        "image_sizes": {"min": min(sizes.values()), "max": max(sizes.values())},
        "n_distinct_colors": len(pixels),
        "colors": [
            {
                "rgb": list(color),
                "hex": "#%02X%02X%02X" % color,
                "pixels": n,
                "boards": len(boards_per_color[color]),
            }
            for color, n in pixels.most_common()
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/raw/graphpcb", type=pathlib.Path)
    parser.add_argument("--out", default="docs/evidence", type=pathlib.Path)
    parser.add_argument("--skip-masks", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    print("Graph-W", file=sys.stderr)
    w = scan_graph_w(args.raw)
    (args.out / "source_labels_graph_w.json").write_text(json.dumps(w, indent=2) + "\n")
    print(f"  {w['n_objects']} objects, {w['n_distinct_types']} types", file=sys.stderr)

    if not args.skip_masks:
        print("Graph-F", file=sys.stderr)
        f = scan_graph_f(args.raw)
        (args.out / "source_labels_graph_f.json").write_text(json.dumps(f, indent=2) + "\n")
        print(f"  {f['n_distinct_colors']} colors", file=sys.stderr)


if __name__ == "__main__":
    main()
