"""Canonical 25-class PCB component taxonomy.

Class ids, names, abbreviations and overlay colors. Ids are 1-25 as printed in
the assignment; model logits are 0-indexed, so convert with to_model_index()
and to_class_id().
"""

from __future__ import annotations

from typing import Dict, List, Tuple

# (class_id, abbreviation, name, hex color), from the assignment table.
TAXONOMY: List[Tuple[int, str, str, str]] = [
    (1,  "R",   "Resistor",              "#E53935"),
    (2,  "C",   "Capacitor",             "#1E88E5"),
    (3,  "U",   "Integrated Circuit",    "#00ACC1"),
    (4,  "Q",   "Discrete Transistor",   "#8E24AA"),
    (5,  "J",   "Connector",             "#FB8C00"),
    (6,  "L",   "Inductor",              "#43A047"),
    (7,  "RA",  "Resistor Coil",         "#6D4C41"),
    (8,  "D",   "Diode",                 "#D81B60"),
    (9,  "RN",  "Resistor Network",      "#3949AB"),
    (10, "TP",  "Test Point",            "#C0CA33"),
    (11, "IC",  "Integrated Circuit",    "#00897B"),
    (12, "P",   "Plug",                  "#FFB300"),
    (13, "CR",  "Thyristor",             "#5E35B1"),
    (14, "M",   "Motor",                 "#039BE5"),
    (15, "BTN", "Button",                "#757575"),
    (16, "FB",  "Ferrite Bead",          "#FDD835"),
    (17, "CRA", "CRA",                   "#212121"),
    (18, "SW",  "Switch",                "#7E57C2"),
    (19, "T",   "Transformer",           "#F4511E"),
    (20, "F",   "Fuse",                  "#2E7D32"),
    (21, "V",   "Vacuum Tube",           "#283593"),
    (22, "LED", "Light Emitting Diode",  "#7CB342"),
    (23, "S",   "Switch",                "#546E7A"),
    (24, "QA",  "QA",                    "#C2185B"),
    (25, "JP",  "Jumper Link",           "#F9A825"),
]

NUM_CLASSES: int = len(TAXONOMY)

CLASS_IDS: List[int] = [row[0] for row in TAXONOMY]
ABBREVS: List[str] = [row[1] for row in TAXONOMY]
NAMES: List[str] = [row[2] for row in TAXONOMY]
COLORS_HEX: List[str] = [row[3] for row in TAXONOMY]

# Names are not unique (3/11 are both "Integrated Circuit", 18/23 both "Switch"),
# so abbreviations are what we key and label on.
DISPLAY: List[str] = [f"{ab} ({nm})" if ab != nm else ab for _, ab, nm, _ in TAXONOMY]

ID_TO_ABBREV: Dict[int, str] = {cid: ab for cid, ab, _, _ in TAXONOMY}
ABBREV_TO_ID: Dict[str, int] = {ab: cid for cid, ab, _, _ in TAXONOMY}
ID_TO_HEX: Dict[int, str] = {cid: hx for cid, _, _, hx in TAXONOMY}

assert len(ABBREV_TO_ID) == NUM_CLASSES, "abbreviations must be unique"
assert len(set(COLORS_HEX)) == NUM_CLASSES, "palette colors must be unique"
assert CLASS_IDS == list(range(1, NUM_CLASSES + 1)), "class ids must be 1..25 in order"

IGNORE_ID: int = 255


def to_model_index(class_id: int) -> int:
    """Convert a 1..25 class id to a 0..24 logit index."""
    return class_id - 1


def to_class_id(model_index: int) -> int:
    """Convert a 0..24 logit index to a 1..25 class id."""
    return model_index + 1


def hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def rgb_palette(normalized: bool = False):
    """Palette in class-id order, so index 0 is class 1."""
    rgb = [hex_to_rgb(h) for h in COLORS_HEX]
    if normalized:
        return [(r / 255.0, g / 255.0, b / 255.0) for r, g, b in rgb]
    return rgb


def color_for(class_id: int, normalized: bool = False):
    r, g, b = hex_to_rgb(ID_TO_HEX[class_id])
    return (r / 255.0, g / 255.0, b / 255.0) if normalized else (r, g, b)


if __name__ == "__main__":
    for cid, ab, nm, hx in TAXONOMY:
        print(f"{cid:2d}  {ab:4s}  {nm:22s}  {hx}  rgb{hex_to_rgb(hx)}")
