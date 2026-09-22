# Data audit — GraphPCB (Stage 1)

Evidence for every claim here is regenerable: `python scripts/enumerate_source_labels.py`
writes `docs/evidence/source_labels_graph_w.json` and `docs/evidence/source_labels_graph_f.json`.

## Where the data is

The GraphPCB **GitHub** repo ships only `*.pt` graph tensors for its own node-classification
baselines — no images. The **images and annotations** are in the Kaggle release
`irislan/graphpcb` (MIT), 6.15 GB total:

| Part | Files | Size | Used |
|---|---:|---:|---|
| `Graph-F/image_dir` (PNG) | 162 | 5.74 GB | yes |
| `Graph-W/image_dir` (JPG) | 47 | 188 MB | yes |
| `Graph-F/mask_dir` (PNG) | 162 | 29.5 MB | yes |
| `Graph-W/mask_dir` (**XML**) | 47 | 4.3 MB | yes |
| `*/graphs/*.pt` | 211 | 188 MB | **no** — graph tensors, irrelevant to both exercises |

## The two sources are annotated completely differently

| | Graph-W | Graph-F |
|---|---|---|
| Origin | WACV 2019 PCB | FPIC-component |
| Images | JPG, 560×701 … 5985×3990 | PNG, 2266×3210 … 8291×4968 |
| Annotation | PASCAL-VOC XML, `<bndbox>` | colour-coded PNG |
| `segmented` flag | `0` on all 47 boards | — |
| **Instance masks** | **none** | **none — masks are *semantic*** |
| Label carrier | `"<type> <designator>"` string | RGB colour |
| Boards | 47 (37 train / 10 test) | 162 graphs, 77 boards (115/47) |

`mask_dir` is a misnomer for Graph-W: it holds VOC XML with boxes only.

Graph-F masks are **semantic**, not instance: black background plus one flat colour per
class, so two touching components of the same class form one blob. Instances must be
recovered by per-colour connected components.

## Graph-F label mapping — verified bijection, no judgement calls

The 25 non-background colours observed across all 162 masks are an **exact set match** for
the FPIC-component palette published by `dataset-ninja/fpic-component`
(`stats/classes_treemap.json`), and FPIC's abbreviations are **identical** to the
assignment's 25. Cross-checks: `#00EAFF` (largest area) = U, `#FF7F00` = J — consistent
with the example mask on page 2 of the assignment PDF, which is itself a Graph-F mask.

Full table: `data_mapping.json → label_maps.fpic_component`.

## Graph-W label mapping — 33 types, judgement recorded

18,201 objects across 33 types. **61.7% are void** — `text` alone is 9,190 objects
(silkscreen), plus `component text`, `pads`, `pins`, `unknown`. These are annotations of
markings and bare footprints, not components, so they map to `ignore_id: 255` rather than
becoming a 26th class. `clock`, `emi filter`, `potentiometer`, `display`, `heatsink`,
`battery` and `buzzer` are real components with no canonical counterpart and are also void
rather than force-fitted into a neighbouring class.

Type alone is ambiguous, so the map is two-level — `(type, designator-prefix)` with a
type-level fallback. The designator matters: Graph-W's single type `connector` spans
**three** canonical classes (J:231, P:101, JP:45); collapsing it to J would corrupt three
classes at once. Likewise `ic` splits U:221 / IC:82, and `switch` splits SW:48 / S:2 —
the taxonomy genuinely contains both members of each pair.

### Independent validation

GraphPCB's README publishes Graph-W totals computed from its own pipeline. Our mapping
reproduces all three exactly:

| GraphPCB README | Our mapping | |
|---|---|---|
| IC = 386 | U (304) + IC (82) = **386** | ✅ |
| Discrete Transistor = 84 | Q = **84** | ✅ |
| Diode = 77 | diode (69) + zener (5) + zener array (3) = **77** | ✅ |

## Graph-W class distribution over the official split

6,980 usable instances (of 18,201 objects).

| id | cls | train | test | | id | cls | train | test |
|---:|---|---:|---:|---|---:|---|---:|---:|
| 1 | R | 1480 | 631 | | 14 | M | 0 | 0 |
| 2 | C | 1983 | 795 | | 15 | BTN | 69 | 16 |
| 3 | U | 197 | 107 | | 16 | FB | 22 | 8 |
| 4 | Q | 43 | 41 | | 17 | CRA | 0 | 0 |
| 5 | J | 381 | 88 | | 18 | SW | 44 | 12 |
| 6 | L | 47 | 22 | | 19 | T | 0 | **1** |
| 7 | RA | 0 | 0 | | 20 | F | 2 | 5 |
| 8 | D | 53 | 24 | | 21 | V | 0 | 0 |
| 9 | RN | 53 | 21 | | 22 | LED | 158 | 56 |
| 10 | TP | 203 | 95 | | 23 | S | 2 | 0 |
| 11 | IC | 50 | 32 | | 24 | QA | 0 | 0 |
| 12 | P | 88 | 27 | | 25 | JP | 99 | 25 |
| 13 | CR | 0 | 0 | | | **TOTAL** | **4974** | **2006** |

## Consequences for the plan

1. **Graph-W cannot supply ground-truth instance masks for Exercise 2.** It is box-only by
   construction. Exercise 2 must either train on Graph-F masks alone, or use box-derived
   rectangular masks for Graph-W — documented, not silently faked.
2. **Graph-F carries the tail of the taxonomy.** Six classes (RA, CR, M, CRA, V, QA) have
   *zero* instances in Graph-W, and T has exactly one — which sits in the **test** split.
   Macro-F1 is an average over 25 classes, so these classes decide the score, and only
   Graph-F can train them.
3. **Imbalance spans ~3 orders of magnitude** within Graph-W alone (C=2778 vs T=1).
4. **Instance recovery from semantic masks is a core preprocessing step**, not an
   afterthought — and its quality caps Exercise 2's ceiling.
5. Boards up to 8291×4968 confirm tiling is mandatory for Exercise 2.

---

# Stage 2 — instance recovery (added after preprocessing)

`scripts/build_annotations.py` unifies both sources into COCO instance annotations on the
canonical 25 classes. Graph-F instances come from per-colour connected components on the
semantic masks; Graph-W instances are boxes with a rectangle as the mask, flagged
`has_true_mask: false`.

## The recovery is validated exactly

GraphPCB's README publishes per-split instance counts from its own pipeline. Ours
reproduce them **exactly**, on both splits and on every class it reports:

| | GraphPCB README | ours |
|---|---|---|
| Graph-F train, all instances | 20399 + 1059 + 768 + 421 = **22647** | **22647** |
| Graph-F test, all instances | 3499 + 227 + 52 + 40 = **3818** | **3818** |
| Graph-F train, "IC" (class 0) | 1059 | U 788 + IC 271 = **1059** |
| Graph-F train, "Discrete Transformer" | 768 | Q = **768** |
| Graph-F train, "Diode" | 421 | D = **421** |

Matching to the instance on 26k objects means our connected-component recovery agrees with
how the dataset authors themselves derived components from these masks. Combined with the
Graph-W box validation (IC 386 / Q 84 / D 77), both sources are now confirmed end to end.

This does **not** prove zero merges against the original FPIC instance annotations — two
touching same-class components still merge — but it does mean we match the official
definition of an instance for this dataset, which is what grading compares against.

## Instance totals: 33,445

| id | cls | GW-tr | GW-te | GF-tr | GF-te | total |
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
| | **ALL** | **4974** | **2006** | **22647** | **3818** | **33445** |

## ⚠ Three classes have zero instances in the official test split

**CRA (54 train), V (41 train) and QA (37 train) never appear in test.** Two more are
almost absent: S has 3 test instances and TP has 1 in Graph-F.

This is a property of the official partition, not of our pipeline, so every group hits it.
It matters because macro-F1 averages over all 25 classes:

- A class with no test ground truth has undefined precision and recall. Under the usual
  `zero_division=0` convention it contributes **0**, so three unavoidable zeros cap
  macro-F1 at **22/25 = 0.88** before any modelling.
- Worse, *predicting* one of those classes on a test image can only produce false
  positives, which lowers precision for nothing.

**Our policy** — report the assignment's metric as specified, plus a diagnostic:

1. **Primary (reported):** macro over all 25 classes, `zero_division=0`, exactly as the
   assignment defines `S_cls` and `S_seg`. Relative grading normalises by the best group,
   and every group carries the same three zeros, so this is fair and comparable.
2. **Secondary (diagnostic only):** macro over the 22 classes present in test, clearly
   labelled, so the ablation table shows real model progress rather than a constant −12%.

Test labels were **not** consulted to derive this. Class presence in the official split is
public dataset structure, and no threshold, checkpoint or hyper-parameter is selected using
it — `t*` is still chosen on validation alone.
