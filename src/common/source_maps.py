"""Raw source label vocabularies and their mapping onto the canonical 25 classes.

Both maps come from the data. Regenerate the underlying evidence with
scripts/enumerate_source_labels.py.

Graph-F ships color-coded semantic masks, one RGB color per class. The 25
non-background colors observed across all 162 masks match the FPIC-component
palette exactly, and FPIC's abbreviations match the assignment's, so the map is
a bijection. Instances come from per-color connected components.

Graph-W ships PASCAL VOC XML with boxes only (segmented=0) and no masks. Object
names are "<type> <designator>", e.g. "resistor R10". The type alone is
ambiguous for several classes, so the map is two-level: a (type, designator
prefix) override where the designator disambiguates, falling back to a
type-level default. The judgement calls are listed in GRAPH_W_NOTES.
"""

import re

from src.common.taxonomy import ABBREV_TO_ID, IGNORE_ID

SOURCES = {
    "graphpcb": {
        "name": "GraphPCB",
        "role": "Official train/test partition for Graph-W and Graph-F.",
        "code": "https://github.com/BlueSkyLT/GraphPCB",
        "images_and_masks": "https://www.kaggle.com/datasets/irislan/graphpcb",
        "license": "MIT, per the Kaggle dataset metadata",
        "note": (
            "The GitHub repo has only the *.pt graph tensors. Images and annotations "
            "are in the Kaggle release. The official partition is recoverable from the "
            ".pt filenames and is frozen in data/official_splits.json."
        ),
    },
    "wacv2019_pcb": {
        "name": "WACV 2019 PCB dataset",
        "role": "Source data behind Graph-W.",
        "url": "https://sites.google.com/view/chiawen-kuo/home/pcb-component-detection",
        "annotation_format": "PASCAL VOC XML, axis-aligned boxes only, segmented=0",
        "observed": "47 boards, 18201 objects, 33 types, sizes 560x701 to 5985x3990",
    },
    "fpic_component": {
        "name": "FPIC-component",
        "role": "Canonical label taxonomy; source behind Graph-F.",
        "url": "https://datasetninja.com/fpic-component",
        "palette_source": (
            "https://github.com/dataset-ninja/fpic-component, stats/classes_treemap.json"
        ),
        "annotation_format": "color-coded semantic mask PNG, 25 classes plus black background",
        "observed": "162 boards, 25 non-background colors, sizes 2266x3210 to 8291x4968",
    },
    "pcb_dslr": {
        "name": "PCB DSLR dataset",
        "role": (
            "Assignment II's target domain: inference only. None of its labels (whole-board "
            "masks, IC boxes, IC text) and no teacher output is used for training, thresholds "
            "or the choice of checkpoint."
        ),
        "url": "https://zenodo.org/records/3886553",
        "paper": (
            "C. Pramerdorfer and M. Kampel, A Dataset for Computer-Vision-Based PCB Analysis, "
            "MVA 2015, doi:10.1109/MVA.2015.7153209"
        ),
        "license": "CC BY 4.0, per the Zenodo record; non-commercial research use",
        "observed": "748 photos of 165 boards, 4928x3280, about 220 ppi",
        "classes": "predicted with the same 25 ids; no dataset-to-class mapping is needed",
    },
}

# Graph-F mask color to canonical class id.
# fmt: off
GRAPH_F_COLOR_TO_ABBREV: dict[str, str] = {
    "#8F2323": "BTN", "#FFFF00": "C",   "#DCB9ED": "CR",  "#8F6A23": "CRA",
    "#6AFF00": "D",   "#737373": "F",   "#23628F": "FB",  "#B9D7ED": "IC",
    "#FF7F00": "J",   "#FFFAC8": "JP",  "#BFFF00": "L",   "#F58230": "LED",
    "#B9EDE0": "M",   "#E7E9B9": "P",   "#AA00FF": "Q",   "#AAFFC3": "QA",
    "#FF0000": "R",   "#0095FF": "RA",  "#0040FF": "RN",  "#DCBEFF": "S",
    "#6B238F": "SW",  "#4F8F23": "T",   "#EDB9B9": "TP",  "#00EAFF": "U",
    "#CCCCCC": "V",
}
# fmt: on
GRAPH_F_BACKGROUND = "#000000"

GRAPH_F_COLOR_TO_ID: dict[str, int] = {
    hx: ABBREV_TO_ID[ab] for hx, ab in GRAPH_F_COLOR_TO_ABBREV.items()
}

_I = IGNORE_ID

# Graph-W type to canonical class id. IGNORE_ID means the type has no canonical class.
# fmt: off
GRAPH_W_TYPE_TO_ID: dict[str, int] = {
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

    # Ambiguous; the designator overrides below refine these.
    "ic":                     ABBREV_TO_ID["U"],   # U:221, IC:82
    "switch":                 ABBREV_TO_ID["SW"],  # SW:48, S:2
    "connector":              ABBREV_TO_ID["J"],   # J:231, P:101, JP:45
    "jumper":                 ABBREV_TO_ID["JP"],  # JP:26, J:30, P:14

    # Markings and bare footprints, not components.
    "text":           _I,
    "component text": _I,
    "pads":           _I,
    "pins":           _I,
    "unknown":        _I,

    # Real components with no class in the 25-class taxonomy.
    "clock":          _I,
    "emi filter":     _I,
    "potentiometer":  _I,
    "display":        _I,
    "heatsink":       _I,
    "battery":        _I,
    "buzzer":         _I,
}
# fmt: on

# (type, uppercase designator prefix) -> class id. Checked before the type default.
# fmt: off
GRAPH_W_DESIGNATOR_OVERRIDES: dict[tuple[str, str], int] = {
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
# fmt: on

GRAPH_W_NOTES = {
    "no_masks": (
        "All 47 Graph-W boards have segmented=0 and carry boxes only. Graph-W supplies "
        "boxes for Exercise 1 but cannot supply ground-truth masks for Exercise 2."
    ),
    "ic_vs_u": (
        "The taxonomy has both U (3) and IC (11) as 'Integrated Circuit'. Graph-W's "
        "generic 'ic' is split by designator: U* and FPGA* to U, IC* to IC. The 65 "
        "objects with an unparseable designator fall back to U, the majority (221 vs 82)."
    ),
    "sw_vs_s": (
        "The taxonomy has both SW (18) and S (23) as 'Switch'. Split by designator, with "
        "SW as the fallback (48 vs 2)."
    ),
    "connector_split": (
        "Graph-W's 'connector' covers three canonical classes, J, P and JP, which the "
        "designator distinguishes (J:231, P:101, JP:45). Mapping them all to J would "
        "corrupt three classes."
    ),
    "ignored_types": (
        "text (9190), component text (995), pads (332), pins (317) and unknown (281) "
        "annotate silkscreen, bare footprints and unlabelled regions, so they are void. "
        "clock, emi filter, potentiometer, display, heatsink, battery and buzzer are "
        "components with no canonical class and are also void."
    ),
    "coverage": (
        "Reachable from Graph-W: R C U Q J L D RN TP IC P JP BTN FB SW T F LED S. "
        "Only from Graph-F: RA CR M CRA V QA."
    ),
}

LABEL_MAPS: dict[str, dict[str, int]] = {
    "fpic_component": GRAPH_F_COLOR_TO_ID,
    "wacv2019_pcb": GRAPH_W_TYPE_TO_ID,
}

# The two pairs of ids that share a name (Assignment II, Sec. 2).
LEGACY_CLASS_PAIRS = {
    "U_vs_IC": (
        "U (3) and IC (11) are both 'Integrated Circuit' and stay separate ids. Graph-F "
        "colors them differently (#00EAFF and #B9D7ED), so its annotators decide. Graph-W's "
        "generic 'ic' is split by designator: U* and FPGA* to U, IC* to IC, unparseable to U."
    ),
    "SW_vs_S": (
        "SW (18) and S (23) are both 'Switch' and stay separate ids. Graph-F colors them "
        "differently (#6B238F and #DCBEFF). Graph-W's 'switch' is split by designator: S* to "
        "S, anything else to SW."
    ),
    "at_prediction": (
        "The models predict all 25 ids and never merge a pair. A component they cannot name "
        "with confidence is left as background (0) instead of being forced into a class."
    ),
}

# What a prediction file holds: the record of the teacher's scoring reference (Assignment II,
# Sec. 3, T4), so the two compare field by field.
PSEUDO_REFERENCE_SCHEMA = {
    "version": "1.0",
    "instances_file": "<board_id>_instances.json, one per photo",
    "instance_record": {
        "instance_id": "unique within the photo, from 1",
        "class_id": "1 to 25",
        "score": "confidence in [0, 1]",
        "bbox": "[x, y, width, height] in the photo's pixels",
        "mask": "COCO RLE at the photo's size",
    },
    "semantic_file": (
        "<board_id>_black_masks.png: at the photo's size, each pixel the color of its class "
        "on black"
    ),
    "background_id": 0,
    "ignore_id": 255,
    "teacher_version": "none: no teacher masks were released, and none are used",
}

UNMAPPED_POLICY = {
    "behaviour": "raise",
    "rationale": (
        "Loaders raise on a label absent from LABEL_MAPS so it cannot be relabelled "
        "without anyone noticing. Exclusions are recorded explicitly as ignore_id."
    ),
}

EXTERNAL_DATA = {
    "used": False,
    "data_ratio_r": 1.0,
    "note": (
        "r_i = N_distinct_train_data_used / N_official_train. No external image-label "
        "pairs are used, so r_i = 1.0 and A_i = 1.0. On-the-fly augmentation does not "
        "increase r_i, and neither do Assignment II's SAM masks, which redraw the masks of "
        "the same source images. Any external data added later must be logged here with "
        "source URL, license, original label, mapped class and train-only membership."
    ),
    "items": [],
}

_DESIGNATOR_PREFIX = re.compile(r"^([A-Za-z]+)")


def map_graph_w(type_name: str, designator: str = "") -> int:
    """Map a Graph-W object to a class id, or IGNORE_ID."""
    if type_name not in GRAPH_W_TYPE_TO_ID:
        raise KeyError(f"unmapped Graph-W type: {type_name!r}")
    m = _DESIGNATOR_PREFIX.match(designator.strip().strip('"'))
    if m:
        override = GRAPH_W_DESIGNATOR_OVERRIDES.get((type_name, m.group(1).upper()))
        if override is not None:
            return override
    return GRAPH_W_TYPE_TO_ID[type_name]
