# CSF425_2026_04 — PCB Component Classification & Instance Segmentation

**BITS Pilani, Hyderabad Campus · CS F425 Deep Learning · Semester I, AY 2026–27**
Project Assignment I — Classification 12 + Instance Segmentation 15 + Submission 3 = 30 marks
Instructor In-Charge: Prof. Sk Aziz Ali

> Work in progress. Sections marked _TBD_ are filled as the corresponding stage lands.

**Group 04** — Keyal Chaitanya (2023B4A70727H) · Kejriwal Yash (2023B4A70770H) ·
Pratap Punya (2023B3A70280H) · Dasireddy Sai Shrijhari Reddy (2023B4A70574H) ·
Badrinarayanan S P (2023B3A70756H) · Anumula Srihitha Sowgandhi (2023B3A70578H)

---

## 1. Layout

Nine files sit at the root because the assignment names them exactly (Sec. 7) and a grader
looks for them there — marked **M**.

```
├── README.md                   M   ├── src/
├── config.yml                  M   │   ├── common/      taxonomy, palette, stats, label maps
├── data_mapping.json           M   │   ├── data/        instance recovery from raw sources
├── classification_stats.json   M   │   ├── classification/
├── segmentation_stats.json     M   │   └── segmentation/
├── inference_classification.py M   ├── scripts/         data fetch, annotation build
├── inference_segmentation.py   M   ├── checkpoints/ M   best_classification.ckpt, best_segment.ckpt
├── run_classification.sh       M   ├── results/     M   classification/*.png, segmentation/*.png
├── run_segmentation.sh         M   ├── data/            official_splits.json (+ untracked raw/, interim/)
├── pyproject.toml                  └── docs/            DATA_AUDIT.md, PLAN.md, evidence/
└── uv.lock
```

## 2. Environment

```bash
uv sync                  # data prep, evaluation, plotting, inference
uv sync --extra torch    # + PyTorch (CPU wheels, ~200 MB)
uv sync --group data     # + kaggle CLI, for scripts/fetch_data.sh
```

`pyproject.toml` declares dependencies; `uv.lock` pins exact versions per platform.
**PyTorch is pinned to the CPU index on purpose** — the default PyPI wheels bundle CUDA and
pull ~6 GB of `nvidia-*` packages that nothing here needs locally, since training runs on
Kaggle and the HPC, whose images already ship a CUDA build. On a GPU machine:

```bash
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

_TBD: resolved versions and per-run hardware, before submission._

## 3. Canonical 25-class taxonomy

The single source of truth in code is `src/common/taxonomy.py`; the machine-readable form is
`data_mapping.json`. Every script imports the palette from there, so plots, overlays and JSON
cannot drift apart.

| ID | Abbr | Class | Colour | ID | Abbr | Class | Colour |
|---:|---|---|---|---:|---|---|---|
| 1 | R | Resistor | `#E53935` | 2 | C | Capacitor | `#1E88E5` |
| 3 | U | Integrated Circuit | `#00ACC1` | 4 | Q | Discrete Transistor | `#8E24AA` |
| 5 | J | Connector | `#FB8C00` | 6 | L | Inductor | `#43A047` |
| 7 | RA | Resistor Coil | `#6D4C41` | 8 | D | Diode | `#D81B60` |
| 9 | RN | Resistor Network | `#3949AB` | 10 | TP | Test Point | `#C0CA33` |
| 11 | IC | Integrated Circuit | `#00897B` | 12 | P | Plug | `#FFB300` |
| 13 | CR | Thyristor | `#5E35B1` | 14 | M | Motor | `#039BE5` |
| 15 | BTN | Button | `#757575` | 16 | FB | Ferrite Bead | `#FDD835` |
| 17 | CRA | CRA | `#212121` | 18 | SW | Switch | `#7E57C2` |
| 19 | T | Transformer | `#F4511E` | 20 | F | Fuse | `#2E7D32` |
| 21 | V | Vacuum Tube | `#283593` | 22 | LED | Light Emitting Diode | `#7CB342` |
| 23 | S | Switch | `#546E7A` | 24 | QA | QA | `#C2185B` |
| 25 | JP | Jumper Link | `#F9A825` | | | | |

Two names repeat, exactly as printed in the assignment: **U** (3) and **IC** (11) are both
"Integrated Circuit"; **SW** (18) and **S** (23) are both "Switch". Since full names are not
unique, the **abbreviation** is what we key on and render. Class ids are 1..25 as in the
assignment; model logits are 0-indexed, converted via `to_model_index` / `to_class_id`.

## 4. Data and label mapping

| Dataset | Train | Test | Annotation |
|---|---:|---:|---|
| Graph-W (from WACV 2019 PCB) | 37 | 10 | VOC XML, **boxes only** |
| Graph-F (from FPIC-component) | 115 | 47 | colour-coded **semantic** masks |

The GraphPCB GitHub repo ships only `*.pt` graph tensors; images and annotations are in the
Kaggle release. `./scripts/fetch_data.sh` pulls both.

- **Graph-F** — its 25 non-background mask colours are an exact set match for the
  FPIC-component palette, and FPIC's abbreviations are identical to the assignment's 25, so
  the mapping is a verified bijection. Instances are recovered by per-colour connected
  components.
- **Graph-W** — 18,201 objects over 33 types, **61.7% void** (`text` alone is 9,190 —
  silkscreen, not a component). Mapping is two-level, `(type, designator-prefix)` with a type
  fallback, because `connector` spans J/P/JP, `ic` spans U/IC and `switch` spans SW/S.
- Loaders **raise** on a label absent from the map; a silent relabelling must never reach a
  reported metric.

Both mappings validate exactly against GraphPCB's own published counts. **33,445 instances**
total. Full evidence, the per-class distribution, and three findings that shape the project —
Graph-W has no masks; six classes exist only in Graph-F; CRA/V/QA have **zero test
instances** — are in [`docs/DATA_AUDIT.md`](docs/DATA_AUDIT.md).

```bash
python -m src.common.make_data_mapping     # regenerate data_mapping.json
python scripts/build_annotations.py        # raw sources -> COCO instance annotations
```

### Splits and the no-leakage rule

`data/official_splits.json` freezes the official partition, recovered from the `.pt`
filenames and verified **board-disjoint**. Validation is carved from the **official train**
split only, at **board level** (`val_fraction`, `val_seed` frozen in `config.yml`). Test
annotations are never used for model selection, threshold tuning, pseudo-labelling or
cleanup; `t*` is selected on validation and frozen before test is read.

No external images are used: `r_i = 1.0`, so `A_i = 1.0`.

## 5. Exercise 1 — Classification

_TBD._ Per trial: macro P/R/F1 plus per-class values, `P(t)`/`R(t)`/`F1(t)` over `t ∈ [0,1]`,
train/val loss, confusion matrix, total and trainable parameter counts.
`S_cls = 0.20·P_macro + 0.20·R_macro + 0.60·F1_macro`.

## 6. Exercise 2 — Instance segmentation

_TBD._ Per trial: AP50, mAP@[0.50:0.95], mask F1, class-wise AP and F1, PR behaviour and
`F1(t)`, loss terms, parameter counts.
`S_seg = 0.20·AP50 + 0.50·mAP@[.50:.95] + 0.30·F1_mask`.

Graph-W has no ground-truth masks, so its annotations carry `has_true_mask: false` and a
box-derived rectangle. The default `box_only_supervision: both_mask_loss_gated` trains
detection and classification on both sources but applies the **mask loss only to Graph-F**,
so Graph-W teaches localisation without teaching the mask head that components are
rectangles. `both_naive` and `graph_f_only` are kept as ablations.

## 7. Trial log schema

`classification_stats.json` and `segmentation_stats.json` share one frozen key schema,
enforced by `src/common/stats.py` — a row missing a key, or carrying one outside the schema,
is rejected rather than written:

`config_name`, `seed`, `epochs`, `total_params`, `trainable_params`, `train_loss`,
`val_loss`, `val_metrics`, `test_metrics`, `threshold`, `data_ratio`, `runtime`,
`checkpoint_name`.

`trainable_params` of the best model is the `P_i` feeding
`E_i = clip(1 + 0.05·[log₁₀(P_med) − log₁₀(P_i)], 0.90, 1.10)`.

## 8. Reproduction

```bash
uv sync --extra torch --group data
./scripts/fetch_data.sh                    # 1. data
python -m src.common.make_data_mapping     # 2. label map
python scripts/build_annotations.py        # 3. COCO annotations
#                                            4. training, 5. evaluation — TBD
./run_classification.sh                    # 6. standalone inference, Ex. 1
./run_segmentation.sh                      #    standalone inference, Ex. 2
```

Seeds are set and reported; multi-seed runs report mean ± standard deviation.

## 9. Citations

- **GraphPCB** — <https://github.com/BlueSkyLT/GraphPCB>, images/masks via
  <https://www.kaggle.com/datasets/irislan/graphpcb> (MIT). Official partitions.
- **WACV 2019 PCB** — <https://sites.google.com/view/chiawen-kuo/home/pcb-component-detection>.
  Source behind Graph-W.
- **FPIC-component** — <https://datasetninja.com/fpic-component>; palette via
  <https://github.com/dataset-ninja/fpic-component>. Canonical taxonomy, source behind Graph-F.
- **PcbSegClassNet** — Makwana et al., reference point for the parameter-efficient target.

_TBD: pretrained weights and adapted third-party code, before submission._

## 10. Submission checklist (Sec. 8 — all-or-nothing)

- [x] Private repo named exactly `CSF425_2026_04`, required folders present
- [x] No private SSH key or dataset dump tracked (`.gitignore` blocks `csisdl_*`, `data/raw/`, archives)
- [ ] `best_classification.ckpt` and `best_segment.ckpt` exist and are readable
- [ ] Both inference shell scripts run from a clean environment
- [ ] Plots/overlays use the required colours; JSON valid and consistent across ablations
- [ ] README has full reproduction instructions, versions, parameter counts
- [ ] External data, pretrained weights and third-party code cited
- [ ] Archive is exactly `CSF425_2026_04_Assignment-I.zip`, no key, no dataset
- [ ] **One** email, subject exactly `[CSF425_2026_04_Assignment-I]`, one attachment

Plan and open risks: [`docs/PLAN.md`](docs/PLAN.md).
