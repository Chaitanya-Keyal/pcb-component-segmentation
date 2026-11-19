"""Canonical 25-class PCB component taxonomy.

Class ids, names, abbreviations and overlay colors. Ids are 1-25 as printed in
the assignment; model outputs are 0-indexed, so index i is class i + 1.
"""

# (class_id, abbreviation, name, hex color), from the assignment table.
# fmt: off
TAXONOMY = [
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
# fmt: on

NUM_CLASSES = len(TAXONOMY)
BACKGROUND_ID = 0  # not a class: no component, or one the model will not name
IGNORE_ID = 255

ABBREVS = [row[1] for row in TAXONOMY]
NAMES = [row[2] for row in TAXONOMY]
COLORS_HEX = [row[3] for row in TAXONOMY]

# Names are not unique (3/11 are both "Integrated Circuit", 18/23 both "Switch"),
# so abbreviations are what we key and label on.
ID_TO_ABBREV = {cid: ab for cid, ab, _, _ in TAXONOMY}
ABBREV_TO_ID = {ab: cid for cid, ab, _, _ in TAXONOMY}
ID_TO_HEX = {cid: hx for cid, _, _, hx in TAXONOMY}

assert [row[0] for row in TAXONOMY] == list(range(1, NUM_CLASSES + 1)), "ids must be 1..25 in order"
assert len(ABBREV_TO_ID) == NUM_CLASSES, "abbreviations must be unique"
assert len(set(COLORS_HEX)) == NUM_CLASSES, "palette colors must be unique"


def hex_to_rgb(hex_color):
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


if __name__ == "__main__":
    for cid, ab, nm, hx in TAXONOMY:
        print(f"{cid:2d}  {ab:4s}  {nm:22s}  {hx}  rgb{hex_to_rgb(hx)}")
