"""Regenerate data_mapping.json from the taxonomy and the source maps.

    python -m src.common.make_data_mapping

The 25-class block comes from src/common/taxonomy.py, so the file cannot drift
from the code. The per-source label maps come from src/common/source_maps.py.
"""

import json
import pathlib

from src.common import source_maps
from src.common.taxonomy import BACKGROUND_ID, IGNORE_ID, TAXONOMY

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def build() -> dict:
    return {
        "schema_version": 2,
        "assignment": "CS F425 Deep Learning, Project Assignments I and II",
        "group_id": "04",
        "description": (
            "Canonical 25-class PCB component taxonomy and the mapping from every raw "
            "source label onto it. Source labels with no canonical counterpart map to "
            "ignore/void and are excluded from training targets and from all metrics."
        ),
        "background_id": BACKGROUND_ID,
        "ignore_id": IGNORE_ID,
        "num_classes": len(TAXONOMY),
        "classes": [
            {"id": cid, "abbrev": ab, "name": nm, "color": hx} for cid, ab, nm, hx in TAXONOMY
        ],
        "sources": source_maps.SOURCES,
        "label_maps": source_maps.LABEL_MAPS,
        "graph_w_designator_overrides": {
            f"{t}|{pre}": cid for (t, pre), cid in source_maps.GRAPH_W_DESIGNATOR_OVERRIDES.items()
        },
        "graph_w_notes": source_maps.GRAPH_W_NOTES,
        "legacy_class_pairs": source_maps.LEGACY_CLASS_PAIRS,
        "pseudo_reference_schema": source_maps.PSEUDO_REFERENCE_SCHEMA,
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
