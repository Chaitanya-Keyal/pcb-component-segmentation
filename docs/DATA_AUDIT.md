# Data audit

Every claim here is reproducible. `python scripts/enumerate_source_labels.py` writes
`docs/evidence/source_labels_graph_w.json` and `docs/evidence/source_labels_graph_f.json`,
and `python scripts/build_annotations.py` produces the instance counts.

## Where the data is

The GraphPCB GitHub repo has only `*.pt` graph tensors for its own node-classification
baselines, and no images. The images and annotations are in the Kaggle release
`irislan/graphpcb` (MIT), 6.15 GB in total:

| Part | Files | Size | Used |
|---|---:|---:|---|
| `Graph-F/image_dir` (PNG) | 162 | 5.74 GB | yes |
| `Graph-W/image_dir` (JPG) | 47 | 188 MB | yes |
| `Graph-F/mask_dir` (PNG) | 162 | 29.5 MB | yes |
| `Graph-W/mask_dir` (XML) | 47 | 4.3 MB | yes |
| `*/graphs/*.pt` | 211 | 188 MB | no, graph tensors are irrelevant to both exercises |

## The two sources are annotated differently

| | Graph-W | Graph-F |
|---|---|---|
| Origin | WACV 2019 PCB | FPIC-component |
| Images | JPG, 560x701 to 5985x3990 | PNG, 2266x3210 to 8291x4968 |
| Annotation | PASCAL VOC XML, `<bndbox>` | color-coded PNG |
| `segmented` flag | 0 on all 47 boards | not applicable |
| Instance masks | none | none, the masks are semantic |
| Label carrier | `"<type> <designator>"` string | RGB color |
| Boards | 47 (37 train, 10 test) | 162 graphs over 77 boards (115 train, 47 test) |

`mask_dir` is misleading for Graph-W: it holds VOC XML with boxes only.

Graph-F masks are semantic rather than instance-level. They have a black background and
one flat color per class, so two touching components of the same class form a single
blob. Instances have to be recovered with per-color connected components.

## Graph-F label mapping

The 25 non-background colors observed across all 162 masks are an exact set match for the
FPIC-component palette published by `dataset-ninja/fpic-component` in
`stats/classes_treemap.json`, and FPIC's abbreviations are identical to the assignment's
25. The mapping is therefore a bijection with no judgement calls.

Two cross-checks: `#00EAFF`, the color with the largest area, maps to U, and `#FF7F00`
maps to J. Both are consistent with the example mask on page 2 of the assignment PDF,
which is itself a Graph-F mask.

The full table is in `data_mapping.json` under `label_maps.fpic_component`.

## Graph-W label mapping

18,201 objects across 33 types, of which 61.7% are void. `text` alone accounts for 9,190
objects of silkscreen, joined by `component text`, `pads`, `pins` and `unknown`. These
annotate markings and bare footprints rather than components, so they map to
`ignore_id: 255` instead of becoming a 26th class. `clock`, `emi filter`,
`potentiometer`, `display`, `heatsink`, `battery` and `buzzer` are real components with no
counterpart in the 25 classes, so they are also void rather than forced into a
neighbouring class.

The type alone is ambiguous, so the map is two-level: `(type, designator prefix)` with a
type-level fallback. The designator matters, because Graph-W's single `connector` type
covers three canonical classes (J:231, P:101, JP:45) and collapsing it to J would corrupt
all three. Similarly `ic` splits into U:221 and IC:82, and `switch` into SW:48 and S:2,
and the taxonomy genuinely contains both members of each pair.

### Validation

GraphPCB's README publishes Graph-W totals computed by its own pipeline. Our mapping
reproduces all three exactly:

| GraphPCB README | Our mapping | |
|---|---|---|
| IC = 386 | U (304) + IC (82) = 386 | match |
| Discrete Transistor = 84 | Q = 84 | match |
| Diode = 77 | diode (69) + zener (5) + zener array (3) = 77 | match |

## Instance recovery

`scripts/build_annotations.py` unifies both sources into COCO instance annotations on the
canonical 25 classes. Graph-F instances come from per-color connected components on the
semantic masks. Graph-W instances are boxes whose mask is the box rectangle, flagged
`has_true_mask: false`.

### The recovery validates exactly

GraphPCB publishes per-split instance counts from its own pipeline. Ours reproduce them
exactly, on both splits and on every class it breaks out:

| | GraphPCB README | Ours |
|---|---|---|
| Graph-F train, all instances | 20399 + 1059 + 768 + 421 = 22647 | 22647 |
| Graph-F test, all instances | 3499 + 227 + 52 + 40 = 3818 | 3818 |
| Graph-F train, "IC" (class 0) | 1059 | U 788 + IC 271 = 1059 |
| Graph-F train, "Discrete Transformer" | 768 | Q = 768 |
| Graph-F train, "Diode" | 421 | D = 421 |

Matching to the instance across 26k objects means our connected-component recovery agrees
with how the dataset authors derived components from these masks. Together with the
Graph-W box validation above, both sources are confirmed end to end.

This does not prove there are no merges relative to the original FPIC instance
annotations, since two touching same-class components still merge. It does mean we match
the official definition of an instance for this dataset, which is what grading compares
against.

## Instance totals: 33,445

| id | cls | GW train | GW test | GF train | GF test | total |
|---:|---|---:|---:|---:|---:|---:|
| 1 | R | 1480 | 631 | 9113 | 1402 | 12626 |
| 2 | C | 1983 | 795 | 7802 | 1785 | 12365 |
| 3 | U | 197 | 107 | 788 | 198 | 1290 |
| 4 | Q | 43 | 41 | 768 | 52 | 904 |
| 5 | J | 381 | 88 | 632 | 67 | 1168 |
| 6 | L | 47 | 22 | 637 | 70 | 776 |
| 7 | RA | 0 | 0 | 433 | 5 | 438 |
| 8 | D | 53 | 24 | 421 | 40 | 538 |
| 9 | RN | 53 | 21 | 339 | 35 | 448 |
| 10 | TP | 203 | 95 | 272 | 1 | 571 |
| 11 | IC | 50 | 32 | 271 | 29 | 382 |
| 12 | P | 88 | 27 | 250 | 10 | 375 |
| 13 | CR | 0 | 0 | 224 | 31 | 255 |
| 14 | M | 0 | 0 | 14 | 65 | 79 |
| 15 | BTN | 69 | 16 | 72 | 0 | 157 |
| 16 | FB | 22 | 8 | 101 | 3 | 134 |
| 17 | CRA | 0 | 0 | 54 | 0 | 54 |
| 18 | SW | 44 | 12 | 49 | 2 | 107 |
| 19 | T | 0 | 1 | 49 | 6 | 56 |
| 20 | F | 2 | 5 | 56 | 13 | 76 |
| 21 | V | 0 | 0 | 41 | 0 | 41 |
| 22 | LED | 158 | 56 | 44 | 1 | 259 |
| 23 | S | 2 | 0 | 36 | 3 | 41 |
| 24 | QA | 0 | 0 | 37 | 0 | 37 |
| 25 | JP | 99 | 25 | 144 | 0 | 268 |
| | ALL | 4974 | 2006 | 22647 | 3818 | 33445 |

## Three classes have no instances in the official test split

CRA (54 train), V (41 train) and QA (37 train) never appear in test. Two more are close
to absent: S has 3 test instances, and TP has 1 in Graph-F.

This is a property of the official partition, not of our pipeline, so every group hits
it. It matters because macro-F1 averages over all 25 classes:

- A class with no test ground truth has undefined precision and recall. Under the usual
  `zero_division=0` convention it contributes 0, so three unavoidable zeros cap macro-F1
  at 22/25 = 0.88 before any modelling.
- Predicting one of those classes on a test image can only produce false positives, which
  lowers precision for nothing.

Our policy is to report the assignment's metric as specified, plus a diagnostic:

1. Primary, and what we report: macro over all 25 classes with `zero_division=0`, exactly
   as the assignment defines S_cls and S_seg. Relative grading normalises by the best
   group and every group carries the same three zeros, so this stays fair and comparable.
2. Secondary, diagnostic only: macro over the 22 classes present in test, clearly
   labelled, so the ablation table shows real progress rather than a constant offset.

No test labels were consulted to derive this. Class presence in the official split is
public dataset structure, and no threshold, checkpoint or hyper-parameter is selected
using it. t* is still chosen on validation alone.

## Consequences for the plan

1. Graph-W cannot supply ground-truth instance masks for Exercise 2, since it is box-only
   by construction. See `box_only_supervision` in `config.yml`.
2. Graph-F carries the tail of the taxonomy. Six classes (RA, CR, M, CRA, V, QA) have no
   instances in Graph-W, and T has exactly one, in the test split. Macro-F1 averages over
   25 classes, so these classes decide the score and only Graph-F can train them.
3. Imbalance spans about three orders of magnitude, from C at 12,365 instances to QA at
   37.
4. Instance recovery from semantic masks is a core preprocessing step, and its quality
   caps what Exercise 2 can reach.
5. Boards up to 8291x4968 make tiling mandatory for Exercise 2.

## Scoring Graph-W test boards

Graph-W's only ground truth is its boxes, so on its 10 test boards a mask prediction is
compared against the box rectangle, and a well-outlined component loses a little for not being
rectangular. The assignment requires the entire test split and forbids modifying test
annotations, so:

1. The reported numbers use the entire test split exactly as annotated, rectangles included.
2. A per-source breakdown (Graph-F only, Graph-W only) is reported alongside, clearly labelled,
   so the loss is visible and explained.

Every group faces the same ground truth, so relative grading is unaffected.

