#!/usr/bin/env python3
"""Enumerate the raw label vocabulary of every GraphPCB source, so the canonical
mapping in src/common/source_maps.py can be written from evidence rather than guessed.

Graph-W ships PASCAL-VOC XML with <bndbox> only (<segmented>0</segmented>), and object
names of the form "<type> <designator>", e.g. "resistor R10", '"emi filter" EM5'.
Graph-F ships colour-coded SEMANTIC mask PNGs - one RGB colour per class, no instance
ids - so its vocabulary is a set of colours, not strings.

    python scripts/enumerate_source_labels.py --raw data/raw/graphpcb --out docs/evidence

Writes docs/evidence/source_labels_graph_{w,f}.json.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import sys
import xml.etree.ElementTree as ET

from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # boards are ~7600x4400; the decompression-bomb guard is not useful here

# "resistor R10" -> type "resistor"; '"emi filter" EM5' -> type "emi filter'
_NAME_RE = re.compile(r'^\s*(?:"(?P<quoted>[^"]+)"|(?P<bare>\S+))\s*(?P<rest>.*?)\s*$')


def split_object_name(name: str) -> tuple[str, str]:
    """Split a Graph-W object name into (component type, designator)."""
    m = _NAME_RE.match(name)
    if not m:
        return name.strip(), ""
    return (m.group("quoted") or m.group("bare")), m.group("rest")


def scan_graph_w(root: pathlib.Path) -> dict:
    xmls = sorted((root / "GraphPCB" / "Graph-W" / "mask_dir").glob("*.xml"))
    types: collections.Counter = collections.Counter()
    boards_per_type: dict[str, set] = collections.defaultdict(set)
    raw_names: collections.Counter = collections.Counter()
    sizes, segmented_flags, n_objects = {}, collections.Counter(), 0

    for x in xmls:
        tree = ET.parse(x)
        r = tree.getroot()
        board = x.stem
        sz = r.find("size")
        sizes[board] = (int(sz.findtext("width")), int(sz.findtext("height")))
        segmented_flags[r.findtext("segmented", "?")] += 1
        for obj in r.iter("object"):
            nm = obj.findtext("name", "")
            raw_names[nm] += 1
            t, _ = split_object_name(nm)
            types[t] += 1
            boards_per_type[t].add(board)
            n_objects += 1

    return {
        "source": "Graph-W (WACV 2019 PCB), PASCAL-VOC XML, boxes only",
        "n_boards": len(xmls),
        "n_objects": n_objects,
        "segmented_flag_counts": dict(segmented_flags),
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
    px: collections.Counter = collections.Counter()
    boards_per_color: dict[tuple, set] = collections.defaultdict(set)
    sizes = {}

    for i, m in enumerate(masks, 1):
        im = Image.open(m)
        if im.mode != "RGB":
            im = im.convert("RGB")
        sizes[m.stem] = im.size
        for count, color in im.getcolors(1 << 24) or []:
            px[color] += count
            boards_per_color[color].add(m.stem)
        print(f"  [{i:3d}/{len(masks)}] {m.name}  {im.size}  colors so far: {len(px)}",
              file=sys.stderr)
        im.close()

    return {
        "source": "Graph-F (FPIC-component), colour-coded SEMANTIC mask PNGs, no instance ids",
        "n_boards": len(masks),
        "image_sizes": {"min": min(sizes.values()), "max": max(sizes.values())},
        "n_distinct_colors": len(px),
        "colors": [
            {
                "rgb": list(c),
                "hex": "#%02X%02X%02X" % c,
                "pixels": n,
                "boards": len(boards_per_color[c]),
            }
            for c, n in px.most_common()
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/graphpcb", type=pathlib.Path)
    ap.add_argument("--out", default="docs/evidence", type=pathlib.Path)
    ap.add_argument("--skip-masks", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    print("== Graph-W ==", file=sys.stderr)
    w = scan_graph_w(a.raw)
    (a.out / "source_labels_graph_w.json").write_text(json.dumps(w, indent=2) + "\n")
    print(f"   {w['n_objects']} objects, {w['n_distinct_types']} distinct types", file=sys.stderr)

    if not a.skip_masks:
        print("== Graph-F ==", file=sys.stderr)
        f = scan_graph_f(a.raw)
        (a.out / "source_labels_graph_f.json").write_text(json.dumps(f, indent=2) + "\n")
        print(f"   {f['n_distinct_colors']} distinct colours", file=sys.stderr)


if __name__ == "__main__":
    main()
