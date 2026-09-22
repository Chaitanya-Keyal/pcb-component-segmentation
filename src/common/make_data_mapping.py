"""Regenerate data_mapping.json from the canonical taxonomy + the recorded source maps.

Run:  python -m src.common.make_data_mapping      (from the repo root)

The canonical 25-class block is generated from src/common/taxonomy.py so it can never
drift.  The per-source label maps live in src/common/source_maps.py and are filled in
once the raw GraphPCB/FPIC/WACV label vocabularies have been enumerated from the data.
"""

from __future__ import annotations

import json
import pathlib

from src.common import source_maps
from src.common.taxonomy import IGNORE_ID, TAXONOMY

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def build() -> dict:
    return {
        "schema_version": 1,
        "assignment": "CS F425 Deep Learning - Project Assignment I",
        "group_id": "04",
        "description": (
            "Canonical 25-class PCB component taxonomy and the mapping from every raw "
            "source label to it. Source labels with no canonical counterpart are mapped "
            "to ignore/void and excluded from training targets and from all metrics."
        ),
        "ignore_id": IGNORE_ID,
        "num_classes": len(TAXONOMY),
        "classes": [
            {"id": cid, "abbrev": ab, "name": nm, "color": hx}
            for cid, ab, nm, hx in TAXONOMY
        ],
        "sources": source_maps.SOURCES,
        "label_maps": source_maps.LABEL_MAPS,
        "graph_w_designator_overrides": {
            f"{t}|{pre}": cid
            for (t, pre), cid in source_maps.GRAPH_W_DESIGNATOR_OVERRIDES.items()
        },
        "graph_w_notes": source_maps.GRAPH_W_NOTES,
        "graph_f_background_color": source_maps.GRAPH_F_BACKGROUND,
        "unmapped_policy": source_maps.UNMAPPED_POLICY,
        "external_data": source_maps.EXTERNAL_DATA,
    }


def main() -> None:
    out = REPO_ROOT / "data_mapping.json"
    out.write_text(json.dumps(build(), indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
