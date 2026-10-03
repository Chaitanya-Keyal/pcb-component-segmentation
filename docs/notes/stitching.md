# Stitching: from tile predictions back to whole boards

## In short

The model sees one 1024 px tile at a time, but grading is per board. Each tile's predictions
become pieces placed on the board; two pieces from different tiles are the same component when
their masks agree (IoU >= 0.5) inside the strip their tiles share, and joined pieces become one
instance (union of masks, class and score of the most confident piece). Fed the ground-truth
tiles, the stitcher rebuilds the board ground truth almost exactly (AP50 0.9996), which is how
it was checked before any model existed.

## Why it is needed first

The model (Mask R-CNN first, see models.md) looks at one 1024 px tile at a time and predicts, for
each component it finds: a box, a class, a confidence score and a pixel mask. Boards are several
thousand pixels wide, so each board is cut into overlapping tiles (preprocessing.md), and the
per-tile predictions have to be joined back into one set per board before scoring, because
grading is per board. That joining is **stitching**. It is built and checked first, before any
model exists, because a stitching mistake would quietly lower every number after it.

## What goes wrong without it

Tiles overlap by 256 px, so:

- A small component in an overlap strip is seen whole by two (or four) tiles. Without stitching
  it would be predicted twice, and the second copy counts as a false positive.
- A component cut by a tile border is a fragment in one tile and, if it is under 256 px across,
  whole in the neighbour.
- A component bigger than 256 px can be cut in every tile that sees it. 70 test components are
  wider than a whole tile, so they are only ever seen in pieces. These are mostly connectors (J),
  ICs (U, IC) and plugs (P), and macro averaging makes those classes count as much as resistors.

Scored as they are, the ground-truth tiles themselves only reach AP50 0.58 against the board
ground truth. That is what an otherwise perfect model would score without stitching.

## The rule

Each tile prediction becomes a **piece**: its mask cropped to its extent, its position on the
board, its class and score, and the tile it came from.

Two pieces from different tiles are the same component when their masks agree inside the area
their two tiles share: **IoU >= 0.5 inside the shared strip**. (IoU, intersection over union:
the overlap of two masks divided by their combined area; 1 is identical, 0 is disjoint.)

- A small component seen whole by both tiles: identical inside the strip, IoU about 1, joined.
- A big component cut into a fragment in each tile: both fragments cover the same part of the
  component inside the strip, so they agree there even though they differ everywhere else. Joined.
- Two different components next to each other: they do not overlap, IoU 0, kept apart.

Joining is transitive (a **union-find**: if A joins B and B joins C, all three are one), so a
component spanning three or four tiles comes back as one. The joined instance's mask is the union
of its pieces' masks; its class and score are those of the most confident piece.

The rule ignores class when joining. If two tiles disagree about what a big connector is, keeping
the pieces apart would leave two half-connectors, both wrong.

## Checking it without a model

`python -m scripts.check_stitching` treats the ground-truth tile masks as predictions, stitches
them, and scores them against the board ground truth. The tile cuts are exactly where a model's
would be, so a correct stitcher gets close to 1.0:

| Local subset, train | AP50 | mAP | Pieces |
|---|---|---|---|
| Tiles as they are | 0.58 | 0.57 | 13,914 |
| Stitched | 0.9996 | 0.9996 | 6,180 (true count 6,181) |

Graph-F comes back exactly (1.0000). The one miss is a pair of overlapping same-class Graph-W
boxes that got joined. (S_seg here used the first scoring, mask F1 averaged over all 25 classes,
so it stayed below 1 on subsets lacking some classes; absent classes are now left out.)

## A bug the check found: polygons vs RLE

The first run gave Graph-F mAP 0.95 even though AP50 was 1.0: every component was found, but the
outlines disagreed slightly at the strict IoU cutoffs. The board ground truth stored each mask as
a **polygon** traced through pixel centres, and COCO fills such a polygon about half a pixel
smaller all round than the pixels it was traced from, while the tiles (built with OpenCV) kept the
exact pixels. Against their own true masks, small components scored IoU 0.89 on average, so even
a perfect model would have lost mAP. Masks are now stored as **RLE**, which is exact, and Graph-F
stitches back to exactly 1.0.
