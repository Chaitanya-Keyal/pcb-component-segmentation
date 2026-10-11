# The data

## In short

GraphPCB combines two datasets labelled differently: Graph-W (47 boards, boxes only) and Graph-F
(162 boards, color masks per class, split into instances by connected components). Both were
mapped onto the assignment's 25 classes, and our counts match the authors' exactly. Classes are
very imbalanced (12,626 resistors, 37 QA), three classes have no test instances, and Graph-W can
teach where and what a component is but not its outline. Everything is stored as COCO JSON
with exact RLE masks.

## Where the data came from

- GraphPCB's GitHub repo only has graph files (.pt). The actual images and annotations are in
  the Kaggle release, about 6 GB.
- Two datasets: **Graph-W** (47 boards, from WACV 2019) and **Graph-F** (162 boards, from FPIC).

## They are annotated completely differently

- **Graph-W**: XML files (PASCAL VOC format) with **boxes only**. No masks at all.
- **Graph-F**: color-coded PNG masks where each class is one flat color.

## Semantic mask vs instance mask

A Graph-F mask paints every resistor the same red. Two resistors that touch become one red blob.
That is a **semantic** mask. We need **instance** masks (each resistor separate), so we recover
them with **connected components**: every separate blob of one color becomes one instance.
Weakness: two touching components of the same class merge into one.

## Label mapping

Both datasets use their own label names. Everything had to be mapped to the assignment's 25
classes.

- Graph-F: its 25 mask colors matched the FPIC palette exactly, a clean one-to-one mapping.
- Graph-W: 33 label types. 61.7% were not components at all (silkscreen text, bare pads), so they
  were marked **ignore/void** rather than invented into a 26th class. Some types were ambiguous
  ("connector" could be J, P or JP), so the designator (J5, P3, JP1) was used to decide.

## Validation of the mapping

Our counts matched the dataset authors' published counts exactly (e.g. 22,647 Graph-F train
instances). That is strong evidence the mapping and instance recovery are correct.

## Findings that shape everything

- Graph-W has no masks, so it cannot teach mask outlines.
- Six classes exist only in Graph-F.
- **Class imbalance**: resistors 12,626 instances, QA only 37.
- CRA, V and QA have **zero** test instances. The instructor confirmed they are left out of the
  macro averages (evaluation.md).

## COCO format and mask supervision

### COCO format

The standard JSON format for "where are the objects in this image". Three lists that link by id:

- `categories`: the 25 classes
- `images`: one entry per board (filename, width, height)
- `annotations`: one entry per object, with `image_id`, `category_id`, `bbox` [x, y, w, h],
  `segmentation` (the mask) and `area`

The mask can be written two ways. A **polygon** is an outline, a list of corner points. **RLE**
(run-length encoding) reads the mask column by column and stores the lengths of alternating
runs of background and object pixels, so "0 0 0 1 1 0" becomes "3 2 1". RLE is exact; a polygon
traced through pixel centres comes out about half a pixel smaller when COCO fills it, which
cost small components up to 10% IoU against their own true mask. So Graph-F masks are stored
as RLE, and Graph-W boxes as 4-corner polygons (a box is drawn exactly either way).

We converted both datasets into it so every later step reads one format, and because
`pycocotools` computes AP and mAP directly from it.

### has_true_mask

Our own extra field. False for Graph-W (its "mask" is just the box rectangle), True for Graph-F.
Lets training use Graph-W boxes without teaching the model that components are rectangles.

### Mask loss gating

A segmentation model has several losses: one for the class, one for the box, one for the mask.
For Graph-W objects the default keeps the class and box losses but switches off the mask loss,
because the "mask" is fake. Graph-F objects train all three. (The final Model 2 uses Graph-W's
rectangles as masks instead, `both_naive`: segmentation_trials.md.)
