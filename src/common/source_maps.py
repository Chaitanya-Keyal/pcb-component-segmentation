"""Raw-source label vocabularies and their mapping onto the canonical 25 classes.

Both maps below are derived from evidence, not guessed; regenerate the evidence with
``python scripts/enumerate_source_labels.py`` (writes docs/source_labels_graph_*.json).

Graph-F  (FPIC-component)
    Ships colour-coded SEMANTIC mask PNGs - one RGB colour per class, black background,
    no instance ids.  The 25 non-background colours observed across all 162 masks are an
    EXACT set match for the FPIC-component palette published by dataset-ninja, and the
    FPIC abbreviations are identical to the assignment's 25.  The mapping is therefore a
    verified bijection with no judgement calls.  Instances are recovered per class colour
    by connected components (see src/segmentation/).

Graph-W  (WACV 2019 PCB)
    Ships PASCAL-VOC XML with <bndbox> only and <segmented>0</segmented> - there are NO
    masks for Graph-W.  Object names are "<type> <designator>", e.g. "resistor R10",
    '"emi filter" EM5'.  The type alone is ambiguous for several classes, so the mapping
    is two-level: an exact (type, designator-prefix) override where the designator
    disambiguates, falling back to a type-level default.  Every judgement call is
    recorded in GRAPH_W_NOTES and surfaced in README.md.
"""

from __future__ import annotations

from typing import Dict, Tuple

from src.common.taxonomy import ABBREV_TO_ID, IGNORE_ID

SOURCES = {
    "graphpcb": {
        "name": "GraphPCB",
        "role": "Official train/test partition for Graph-W and Graph-F.",
        "code": "https://github.com/BlueSkyLT/GraphPCB",
        "images_and_masks": "https://www.kaggle.com/datasets/irislan/graphpcb",
        "license": "MIT (per Kaggle dataset metadata)",
        "note": (
            "The GitHub repo ships only the *.pt graph tensors. The source images and "
            "annotations are in the Kaggle release. The official partition is recoverable "
            "from the .pt filenames and is frozen in data/official_splits.json."
        ),
    },
    "wacv2019_pcb": {
        "name": "WACV 2019 PCB dataset",
        "role": "Background/source data behind Graph-W.",
        "url": "https://sites.google.com/view/chiawen-kuo/home/pcb-component-detection",
        "annotation_format": "PASCAL VOC XML, axis-aligned boxes only, segmented=0",
        "observed": "47 boards, 18201 objects, 33 distinct types, sizes 560x701 .. 5985x3990",
    },
    "fpic_component": {
        "name": "FPIC-component",
        "role": "Canonical label taxonomy; source behind Graph-F.",
        "url": "https://datasetninja.com/fpic-component",
        "palette_source": "https://github.com/dataset-ninja/fpic-component (stats/classes_treemap.json)",
        "annotation_format": "colour-coded semantic mask PNG, 25 classes + black background",
        "observed": "162 boards, 25 non-background colours, sizes 2266x3210 .. 8291x4968",
    },
}

# --------------------------------------------------------------------------------------
# Graph-F: source mask colour -> canonical class id.  Verified bijection.
# --------------------------------------------------------------------------------------
GRAPH_F_COLOR_TO_ABBREV: Dict[str, str] = {
    "#8F2323": "BTN", "#FFFF00": "C",   "#DCB9ED": "CR",  "#8F6A23": "CRA",
    "#6AFF00": "D",   "#737373": "F",   "#23628F": "FB",  "#B9D7ED": "IC",
    "#FF7F00": "J",   "#FFFAC8": "JP",  "#BFFF00": "L",   "#F58230": "LED",
    "#B9EDE0": "M",   "#E7E9B9": "P",   "#AA00FF": "Q",   "#AAFFC3": "QA",
    "#FF0000": "R",   "#0095FF": "RA",  "#0040FF": "RN",  "#DCBEFF": "S",
    "#6B238F": "SW",  "#4F8F23": "T",   "#EDB9B9": "TP",  "#00EAFF": "U",
    "#CCCCCC": "V",
}
GRAPH_F_BACKGROUND = "#000000"

GRAPH_F_COLOR_TO_ID: Dict[str, int] = {
    hx: ABBREV_TO_ID[ab] for hx, ab in GRAPH_F_COLOR_TO_ABBREV.items()
}

# --------------------------------------------------------------------------------------
# Graph-W: type-level defaults.  IGNORE_ID = not a component in the canonical taxonomy.
# --------------------------------------------------------------------------------------
_I = IGNORE_ID
GRAPH_W_TYPE_TO_ID: Dict[str, int] = {
    # --- unambiguous components ------------------------------------------------------
    "resistor":               ABBREV_TO_ID["R"],
    "capacitor":              ABBREV_TO_ID["C"],
    "electrolytic capacitor": ABBREV_TO_ID["C"],
    "inductor":               ABBREV_TO_ID["L"],
    "diode":                  ABBREV_TO_ID["D"],
    "zener diode":            ABBREV_TO_ID["D"],
    "diode zener array":      ABBREV_TO_ID["D"],
    "transistor":             ABBREV_TO_ID["Q"],
    "led":                    ABBREV_TO_ID["LED"],
    "test point":             ABBREV_TO_ID["TP"],
    "resistor network":       ABBREV_TO_ID["RN"],
    "button":                 ABBREV_TO_ID["BTN"],
    "fuse":                   ABBREV_TO_ID["F"],
    "transformer":            ABBREV_TO_ID["T"],
    "ferrite bead":           ABBREV_TO_ID["FB"],
    "resistor jumper":        ABBREV_TO_ID["JP"],
    "capacitor jumper":       ABBREV_TO_ID["JP"],
    # --- ambiguous: refined by designator below --------------------------------------
    "ic":                     ABBREV_TO_ID["U"],   # U:221 IC:82 -> default U
    "switch":                 ABBREV_TO_ID["SW"],  # SW:48 S:2   -> default SW
    "connector":              ABBREV_TO_ID["J"],   # J:231 P:101 JP:45
    "jumper":                 ABBREV_TO_ID["JP"],  # JP:26 J:30 P:14
    # --- deliberately ignored: no canonical counterpart ------------------------------
    "text":           _I,  # 9190 objects - silkscreen text, not a component
    "component text": _I,
    "pads":           _I,  # bare footprint, no component mounted
    "pins":           _I,
    "unknown":        _I,
    "clock":          _I,  # crystal/oscillator (Y/X/XT) - no canonical class
    "emi filter":     _I,  # FIL/EM - not a ferrite bead; no canonical class
    "potentiometer":  _I,
    "display":        _I,
    "heatsink":       _I,  # mechanical, not an electrical component
    "battery":        _I,
    "buzzer":         _I,
}

# (type, UPPERCASE designator prefix) -> class id.  Applied before the type default.
GRAPH_W_DESIGNATOR_OVERRIDES: Dict[Tuple[str, str], int] = {
    ("ic", "IC"):        ABBREV_TO_ID["IC"],
    ("ic", "U"):         ABBREV_TO_ID["U"],
    ("ic", "FPGA"):      ABBREV_TO_ID["U"],
    ("switch", "S"):     ABBREV_TO_ID["S"],
    ("switch", "SW"):    ABBREV_TO_ID["SW"],
    ("switch", "DSW"):   ABBREV_TO_ID["SW"],
    ("switch", "DIP"):   ABBREV_TO_ID["SW"],
    ("connector", "J"):  ABBREV_TO_ID["J"],
    ("connector", "CN"): ABBREV_TO_ID["J"],
    ("connector", "X"):  ABBREV_TO_ID["J"],
    ("connector", "P"):  ABBREV_TO_ID["P"],
    ("connector", "JP"): ABBREV_TO_ID["JP"],
    ("connector", "TP"): ABBREV_TO_ID["TP"],
    ("jumper", "JP"):    ABBREV_TO_ID["JP"],
    ("jumper", "J"):     ABBREV_TO_ID["JP"],
    ("jumper", "P"):     ABBREV_TO_ID["P"],
}

GRAPH_W_NOTES = {
    "no_masks": (
        "Graph-W has segmented=0 on all 47 boards and carries <bndbox> only. It supplies "
        "boxes for Exercise 1. It cannot supply ground-truth instance masks for Exercise 2 "
        "- see README.md for how Exercise 2 handles this."
    ),
    "ic_vs_u": (
        "The taxonomy lists both U (id 3) and IC (id 11) as 'Integrated Circuit'. Graph-W's "
        "generic type 'ic' is split by designator (U*/FPGA* -> U, IC* -> IC); the 65 objects "
        "with an unparseable designator fall back to U, the majority class (221 vs 82)."
    ),
    "sw_vs_s": (
        "The taxonomy lists both SW (id 18) and S (id 23) as 'Switch'. Split by designator; "
        "SW is the fallback (48 vs 2)."
    ),
    "connector_split": (
        "Graph-W's single type 'connector' spans three canonical classes - J (Connector), "
        "P (Plug) and JP (Jumper Link) - which the designator distinguishes (J:231, P:101, "
        "JP:45). Mapping all of them to J would corrupt three classes at once."
    ),
    "ignored_types": (
        "text (9190), component text (995), pads (332), pins (317) and unknown (281) are "
        "annotations of silkscreen, bare footprints and unlabelled regions, not components; "
        "they are void, not a 26th class. clock, emi filter, potentiometer, display, "
        "heatsink, battery and buzzer are real components with no canonical counterpart and "
        "are also void rather than force-fitted into a neighbouring class."
    ),
    "coverage": (
        "Classes reachable from Graph-W: R C U Q J L D RN TP IC P JP BTN FB SW T F LED S. "
        "Classes reachable only from Graph-F: RA CR M CRA V QA. The tail of the taxonomy "
        "therefore depends almost entirely on Graph-F."
    ),
}

LABEL_MAPS: Dict[str, Dict[str, int]] = {
    "fpic_component": GRAPH_F_COLOR_TO_ID,
    "wacv2019_pcb": GRAPH_W_TYPE_TO_ID,
}

UNMAPPED_POLICY = {
    "behaviour": "raise",
    "rationale": (
        "A source label that is not present in LABEL_MAPS is a bug, not a data point. "
        "Loaders raise so that a silent relabelling can never reach a reported metric. "
        "Deliberate exclusions are recorded explicitly as ignore_id."
    ),
}

EXTERNAL_DATA = {
    "used": False,
    "data_ratio_r": 1.0,
    "note": (
        "r_i = N_distinct_train_data_used / N_official_train. No crowd-sourced or "
        "external image-label pairs are used, so r_i = 1.0 and A_i = 1.0. On-the-fly "
        "augmentation does not increase r_i. If external data is ever added, every "
        "item must be logged here with source URL, license, original label, mapped "
        "class, and train-only membership."
    ),
    "items": [],
}


def map_graph_w(type_name: str, designator: str = "") -> int:
    """Map a Graph-W object to a canonical class id (or IGNORE_ID)."""
    import re

    if type_name not in GRAPH_W_TYPE_TO_ID:
        raise KeyError(f"unmapped Graph-W type: {type_name!r}")
    m = re.match(r"^([A-Za-z]+)", designator.strip().strip('"'))
    if m:
        key = (type_name, m.group(1).upper())
        if key in GRAPH_W_DESIGNATOR_OVERRIDES:
            return GRAPH_W_DESIGNATOR_OVERRIDES[key]
    return GRAPH_W_TYPE_TO_ID[type_name]


def map_graph_f(hex_color: str) -> int:
    """Map a Graph-F mask colour to a canonical class id (or IGNORE_ID for background)."""
    hx = hex_color.upper()
    if hx == GRAPH_F_BACKGROUND:
        return IGNORE_ID
    if hx not in GRAPH_F_COLOR_TO_ID:
        raise KeyError(f"unmapped Graph-F mask colour: {hx}")
    return GRAPH_F_COLOR_TO_ID[hx]
