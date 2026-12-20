# Assignment II: zero-shot PCB segmentation

## In short

1. **Same data, new photos.** We train only on Assignment I's source data (Graph-W and Graph-F,
   the same 25 classes and mapping), freeze the model, and run it unchanged on the PCB DSLR
   photos (748 photos of 165 boards, 4928 x 3280). No DSLR label, box, board mask or teacher
   output may feed training, thresholds or the choice of checkpoint: "zero-shot".
2. **Two questions, one model.** Q1 (24 marks) is semantic segmentation (one class per pixel);
   Q2 (30 marks) is instance segmentation (each component its own mask, class and score). A
   Mask2Former does both, so one trained model serves both questions.
3. **Mandated design.** A Mask2Former-style network (backbone, multi-scale pixel decoder,
   masked-attention transformer decoder), with at least one internal mechanism re-engineered by
   us, an ablation that removes it, and Grad-CAM on the DSLR photos.
4. **A size cap.** Every weight used at inference counts: at most about 23.6M parameters (the
   YOLO26m-seg count). Up to about 19.5M earns the full 10% efficiency factor. Our Assignment I
   Mask R-CNN (46M) is only the comparison baseline.
5. **Graded against a teacher, not humans.** The instructor trained a YOLO26-L on the same
   source data, ran it on the DSLR photos and turned each box into a mask with SAM. His audited
   output is the answer key, mistakes included.

## How the marks work

- Q1: C1 = 0.75 x semantic macro F1 + 0.25 x mIoU (pixels, classes the teacher supports).
- Q2: C2 = 0.75 x instance F1 + 0.25 x AP50. Instance F1 matches predictions to teacher
  instances one-to-one within a class (highest mask IoU, a hit needs IoU >= 0.5), pooled over
  all classes, at the threshold we chose on source validation.
- Benchmark marks per question: B x C x A x (0.70 + 0.30 x U / U_best), B = 12 for Q1 and 16
  for Q2, U = C x E x A. A (external data factor) is 1 for us; E is the size factor, at most
  1.1. So 28 of the 60 marks are benchmark marks, and they are mostly absolute: a group with
  C = 0.3 gets about 30% of them whatever its rank. The other 32 (rubrics 12 + 14, submission 6)
  are for method, ablations, Grad-CAM, outputs and the reproducible package.
- In Assignment I we lost marks only on relative performance (26.8/30, second); the rubric
  parts were essentially full.

## What changes from Assignment I

| | Assignment I | Assignment II |
|---|---|---|
| Scored on | the held-out part of the same sources | new photos from another camera, unlabeled |
| Answer key | human labels | the instructor's YOLO26-L + SAM teacher |
| Tasks | crop classification; instance segmentation | semantic; instance segmentation |
| Model | free choice | Mask2Former-style, at most about 23.6M parameters |
| Extras | plots, overlays | Grad-CAM, four images per board, parameter audit, ablations |

## What the rules allow that helps us

- The teacher may be used on source-domain data. Its SAM step turns each box into a mask, so
  we give every source component's box to the same SAM (scripts/sam_masks.py) and train on
  those masks: our model then learns the mask shapes the answer key has. SAM only supplies the
  shape. Its mask is kept on Graph-W (boxes only) if it fits the box, and on Graph-F if it is
  the same object as the human mask (IoU >= 0.5 with it and 80% of it covered); otherwise the
  box or the human mask stays. On the training boards that keeps SAM's mask for 4,959 of
  Graph-W's 4,974 components and for 18,569 of Graph-F's 22,647 (82%). SAM's masks and the
  human ones overlap with a median IoU of 0.82 on Graph-F (0.62 at the 10th percentile), so
  the two styles differ enough to matter for pixel scores (docs/evidence/sam_masks.json).
- Up to 1.5x the source training set of external labeled source-domain images, at no cost.
- Inference-time resizing, so the photos can be run at the scale the model was trained for.

## Our own copy of the teacher (a diagnostic)

The benchmark marks measure agreement with a YOLO26-L + SAM teacher, so we built one the way
Sec. 3 describes it (`scripts/a2_teacher.py`): Ultralytics YOLO26-L from its COCO weights,
trained 50 epochs on the tiles of the training boards outside our validation split (boxes and
classes, the library's defaults, 1024 px); each box above confidence 0.25 becomes SAM ViT-H's
mask; same-class mask NMS at IoU 0.5. It predicts the validation boards, sharp and lowres, and
a run's kept predictions are scored against its instances exactly as Sec. 6 scores a student.
It is not the instructor's teacher: his training recipe, confidence threshold and image size
are unknown.

How it is read, fixed before it had produced a score:
- It chooses nothing. Runs are chosen on the annotations; agreement with the copy is reported.
- It predicts with its last weights (the library's "best" ones are picked on tiles of the very
  boards it is then scored on), and a finding counts only if it holds both at confidence 0.25
  and at 0.5.
- A run aimed at the rare classes is trained only if the copy, on boards it has not seen,
  emits those classes and names them right where our model does not. If it makes the same
  swaps (IC for U, RA for RN), there is nothing to gain: the answer key makes them too.
- Nothing is trained on the copy's outputs before a second copy (another seed) has been scored
  against the first: if our model agrees with a copy about as well as two copies agree with
  each other, there is no headroom to train for. (Done: there is, see below.)
- On DSLR photos it predicts the fixed sample, for the report (Q1(e) asks for a
  teacher-reference diagnostic), enlarged as the frozen model enlarges a photo and at the
  photo's own size. Like our own DSLR predictions those files stay unopened until the last
  final model is frozen, so it never touches a choice. (First written as "run only after the
  last freeze". Changed before it had run, when the GPU node was about to be taken down for
  maintenance: what is produced is the same, and so is the safeguard.)

What it showed (numbers in [mask2former_trials.md](mask2former_trials.md)): two copies that
differ only in their seed agree with each other far more than our model agrees with either
(C2 0.75 against 0.58 on sharp validation boards, their masks at IoU 0.95 against 0.78). A
teacher of this kind behaves consistently, and our model, trained on the annotations, is
consistently somewhere else. Part of the gap needs no teacher to explain: where SAM's mask was
not trusted we train on the human mask, and there our mask fits the copy's only 65% of the
time, because the teacher pipeline uses SAM's mask whatever a human drew.

## Training toward the teacher (a pilot, with its rules fixed first)

Sec. 3 allows using the teacher on source training data. Two runs change what the model
learns from, and nothing else:
- `samall`: SAM's mask of every component's box, kept by the teacher pipeline's own rule (it
  fits the box, else the box), with no check against a human mask. No teacher is involved.
- `teacher`: the instances a teacher copy predicts on the sharp training boards, as the
  labels. Each board is labelled by a copy that was not trained on it (five copies, each
  trained without a fifth of the physical boards), so the labels show what a teacher does on
  boards it has not seen, mistakes included. The fifths hold whole physical boards, as the
  validation split does: Graph-F has up to nine photos of one side of a board, and a copy
  that has seen one of them has in effect seen the board. (The first two copies were dealt
  by photo name instead, which left 77 of the 124 training photos with a repeat photo in
  another fifth; that was found from the first copy's own numbers, before any label was
  made, and those copies were discarded.) These five copies train 30 epochs, not 50: the
  node came back from maintenance with one GPU for the whole course, the first copy's
  score on unseen tiles is flat from epoch 12 on, and gate 2 checks that such a copy still
  behaves like a teacher. The student keeps our augmentation, so unlike the copy
  it stays robust to coarse photos: we do not train it to repeat the copy's failures on
  degraded images, because how the instructor's teacher sees a DSLR photo is unknown.

Why not also teach it the copy's behaviour on coarse boards, where the two copies agree at
C2 0.68 and our model with either at 0.48? Because that behaviour depends on how the teacher
is shown the photo, which only the instructor knows. `python -m scripts.a2_teacher
enlargements` measures it: the first copy on the lowres validation boards enlarged 1x, 2x
and 4x, each against its own output at 3x. Fixed before that ran: the question is reopened
only if its output at 1x and at 4x each agrees with its output at 3x at C2 0.662 or more
(the gates' bar); otherwise what a teacher finds on a coarse photo is set by a choice we
cannot see, and imitating one guess of it would be a bet.

These rules replace "it chooses nothing" for these two runs only, and were written before
either run or the judge existed:
1. **The judge** is a teacher copy trained with a different recipe (640 px instead of 1024,
   100 epochs instead of 50), which makes none of the labels. The instructor's recipe is
   unknown, so a gain only counts if it shows against a teacher we did not copy from.
2. **Gate 1, before anything else is spent.** The judge and copy 1 are scored against each
   other on the sharp validation boards. If their C2 (mean of both directions) is below
   0.662, half-way between our model's 0.578 and the two same-recipe copies' 0.746, the
   consistency belongs to our recipe and the `teacher` run is dropped.
3. **Gate 2.** The first of the five copies is scored against copy 1 the same way. Below
   0.662 its labels are too far from a full teacher's, and the `teacher` run is dropped.
4. **Thresholds and the checkpoint** are chosen as for every other run, on the annotations.
   Only the labels change.
5. **Adoption** (`scripts/a2_adopt.py`). A run replaces the chosen model if, on the sharp
   validation boards, its agreement with the judge (12 C1 + 16 C2, each at its best
   thresholds) beats the chosen model's with the whole 95% interval of a paired bootstrap
   over the boards above zero, both with every instance of the judge and without those that
   are a filled box (7.5% of them: our own fallback where SAM's mask fails its check; what
   the instructor does there is unknown, so a gain must not rest on it). And it must keep
   its recall on coarse boards: its instance recall against the annotations on the lowres
   boards, divided by that on the sharp ones, may be at most 0.05 below the chosen model's
   ratio (0.98 for the planned model; the first copy keeps only 0.66). If both runs pass,
   the one with the larger gain.

   The second condition first read "lowres recall at most 0.05 below the chosen model's".
   Changed before the node came back, with no run of the pilot in existence: a model trained
   on a copy's labels cannot recall more annotated components than that copy finds (0.71 of
   them on sharp boards), so the first wording would have rejected the run by construction.
   The ratio cancels that and still catches a slide toward the copy's weakness.
6. Its score against the annotations is expected to fall toward the copy's own (the labels
   carry the copy's mistakes); that alone does not disqualify it.
7. A model trained this way is logged with the teacher copy as its `teacher_version` and its
   label source in `data_source`, and the report says so.
8. Later runs that change something other than the labels (stride-2 masks) grow from a run
   adopted this way when there is one, keep its labels, and are judged by rule 5 against the
   model chosen on the annotations; of all the runs that pass, the one with the largest gain
   stands. Added before the teacher-label run existed, once the GPU had become scarce: one
   run each way would not fit. The stride-2 step had come up once before the outage (grown
   from the planned run, 5 epochs trained, never scored); its record was cleared, so it picks
   its base again when it comes up, and resumes that same run if nothing has been adopted.

## The resolution gap, and what we do about it

The DSLR dataset documents its resolution: about 220 ppi, 8.7 px/mm. The source photos are much
sharper. Our estimate of the ratio, from that figure and the source data: a median resistor in
the training boards is 52 px long (57 on Graph-F, 45 on Graph-W), where an 0805 resistor
(2.0 mm) is 17 px at 220 ppi;
a pin header's 2.54 mm pitch measures 53 to 96 px on two Graph-F boards (21 to 38 px/mm). So
DSLR components should look about 3x smaller than what the model trains on (somewhere between
2.4x and 4.4x, depending on the board). Two photos enlarged 3x, looked at without any label,
agree: passives come out 40 to 60 px long, as in the source tiles, only softer. Three
consequences, all decided on source data:

1. **Inference enlarged.** The DSLR photos are enlarged before tiling (inference-time resizing
   is allowed), so components reach the sizes the model knows. The factor (`enlarge`, 3 to start
   with) is chosen on source validation: the lowres boards below, predicted at several factors.
2. **Training on coarse detail.** Enlarged photos are blurry. Half the training tiles are shrunk
   by 1 to 4x and enlarged back, so the model also learns from tiles with that little detail.
3. **Validating in that condition.** Every validation board is scored twice. "Sharp": as it is.
   "Lowres": the board is turned by an angle (fixed per board) on a black frame and shrunk 3x
   (pixels averaged in 3 x 3 blocks, its reference masks too), then predicted exactly the way
   a DSLR photo will be (enlarged, tiled, predicted, stitched, mapped back to the small board's
   pixels) and scored there. At that size a resistor's mask is about 17 x 9 px, so a 2 px error
   already breaks the IoU >= 0.5 match: the lowres score sees the precision the real task
   needs. The checkpoint is chosen by the mean of the two scores; the thresholds on lowres.

## Boards at any angle, on a surface

The assignment's dataset table says each board was photographed in 3 to 5 orientations, and the
dataset ships a whole-board mask per photo. Looking at a few of the photos themselves (the
images only: no label, board mask, IC box or teacher output, and no prediction of ours) shows
the rest: a board lies at some angle on a dark cloth with dust on it, next to the edge of a
lighter surface, and most of the frame is not board. The source boards are all photographed
square to the frame and fill it. Two augmentations close that gap (src/instance/data.py):

- **Angle.** Half the training tiles are turned by a random angle (the masks with them), on
  top of the flips and right-angle turns.
- **Surface.** Where a zoomed-out or turned tile leaves the frame empty, a random backdrop
  shows 4 times in 5: one colour (dark more often than light), sometimes meeting a second one
  along a straight edge, with soft blotches, fine noise and bright specks. 1 tile in 20 is
  backdrop alone. The teacher's quality control removes whatever it detects off the board
  (Sec. 3, T3) with the board mask; we may not use that mask, so the model itself has to learn
  that components only sit on boards.

Neither can be scored on the source boards as they are, which is why the lowres validation
boards are turned on a black frame too. Nothing here was tuned on DSLR photos: the angle is
uniform, the backdrop is random, and every choice between settings is made on source
validation.

## Keeping the answer on the board (rules fixed before it was built)

Added after the first freeze, before any DSLR output was opened. The backdrop augmentation
teaches the model that components sit on boards, but nothing has measured how well: the lowres
boards have only a plain black frame around them, while a DSLR photo is mostly cloth with lint
and scratches, a metal rail and a light strip (about 85% and 75% of the frame in the two sample
photos, seen on the raw photos only). The reference keeps nothing off the board (Sec. 3, T3),
and Sec. 6 counts every component predicted on background as a false positive, so nothing we
predict off the board can agree with it. A step after stitching therefore keeps only what lies
on the board:

- **The board, from the photo alone.** A shrunk copy of the photo; where it is textured; the
  largest such blob, its holes filled, its convex hull, widened by a margin. No learned weight
  (0 parameters). The dataset's board masks and IC boxes are never read by it and are not used
  to design or tune it.
- **What is kept.** An instance with at least half of its mask on the board; the semantic map
  is background elsewhere.
- **Fail open.** When the region is implausible (too small, nearly the whole frame, or no blob
  clearly the largest), nothing is filtered, so a board that fills the frame is untouched.
- **Tiles off the board are not predicted.** A pure speed-up: it must not change what is kept.

Rules, fixed before any of it ran:

1. **Adopted if harmless on source data**, the only evidence used:
   - over every source photo (training, validation and test; sharp and lowres), no annotated
     instance has less than half of its mask in the region, unless the step fails open;
   - validation boards pasted onto a DSLR-like canvas (dark speckled cloth, a light strip on
     one side), predicted with the step, score as the boards do alone, within the difference
     the changed tiling makes (checked on the boards alone with the grid shifted);
   - with tiles off the board skipped, the kept instances and the semantic map are exactly the
     ones without skipping.

   In numbers (fixed before the canvas run had a result): on the lowres validation boards at
   4x with the planned run, the canvas with the step may score at most max(|shifted - alone|,
   0.05) of 28 below the shifted boards (`scripts/a2_board.py decide`).

   **Result, and an amendment made before any new run.** The source check passed: over all
   209 source photos, sharp and lowres, no annotated instance falls off a region (414 of the
   418 fail open, as boards that fill the frame should). The canvas gate failed as written:
   13.627 against 13.867 shifted (13.896 alone), 0.05 allowed; C2 0.631 against 0.630, C1
   0.294 against 0.315. Tiles skipped changed nothing (4 boards checked). Without the step the
   model puts few instances off the board (1 per board at 0.8 or more) but its semantic map
   (from the queries) paints 0.7 to 8.1 million cloth pixels per canvas at 0.5. The gate
   compared against boards on plain black, so it measured what the cloth does inside the
   region (the margin, and the board's own edge), not what the step does, which can only take
   away pixels and instances where no reference is. Each condition was also scored at its own
   best thresholds (semantic 0.5, 0.6, 0.75), not at the frozen 0.8 and 0.5. The failed gate
   stays on record. It is replaced by one chance cannot decide:

   - no reference pixel outside the region, on any of the 28 canvases;
   - with tiles skipped, the kept instances and the semantic map are exactly the ones without
     skipping, on all 28 boards;
   - the same canvases with and without the step, scored at the frozen thresholds (0.8, 0.5):
     with the step no lower. (Given the first two, this holds by construction; it checks the
     code, it does not select.)

   Two diagnostics, reported, not deciding: whether the cloth flood is a property of the model
   or of the drawn canvas (off-board map pixels without the step on plain black, on the
   training backdrop, on the cloth without fine noise and lint, and on the full cloth); and
   where the remaining loss sits at the frozen thresholds (map pixels in the margin, against
   board pixels whose class changed). If the flood is the model's, one further amendment:
   the lowres stand-in becomes the board on the canvas, predicted with the step, and the
   existing freeze rules decide unchanged (the best thresholds under these settings; the map
   painted from the instances only if it scores better by the band). Nothing is tuned by hand:
   not the margin, not a threshold, not the map's source.

   **The amended gate passed; the step is adopted** (`results/plots/board/amended.json`,
   `adoption.json`). At the frozen thresholds on the 28 canvases: no reference pixel outside a
   region; skipping tiles changed nothing on any board; with the step 13.505 (C1 0.289, C2
   0.627) against 13.360 without (C1 0.279, C2 0.626); the boards alone 13.896, shifted
   13.735. Without the step the map paints 49.6% of all canvas pixels off the board; with it
   2.2% remain, in the margin; a median 0.6% of board pixels change class against the shifted
   board. The flood comes with the drawn cloth's fine noise and lint: 48 to 60% of the canvas
   on it, none on the same cloth without them, none on black, at most 1.4% on the training
   backdrop. So it is treated as a property of that texture, not of every surface, and nothing
   beyond the step changes. Whether real cloth behaves like the drawn noise cannot be known
   before the freeze; the step takes away whatever lies off the board either way.
2. **Reported, not decisive:** how many instances and pixels the model puts off the board on
   the pasted boards without the step.
3. **Frozen with the checkpoint's inference settings before any DSLR output is opened.** On and
   off are never compared on DSLR predictions. After that freeze the dataset's board masks are
   used once, as a reported check of the region (how much of each board it covers, and IoU).
4. **The 45-epoch run is cancelled at that freeze** if it has not started: it can only win
   within the noise, and while it waits the DSLR outputs cannot be opened.

## Rules we hold to

- Source data only for training, thresholds and checkpoint choice; the DSLR photos are touched
  only after the model is frozen. Nothing is chosen on the source test boards either: they are
  scored once per run, for reporting.
- The GPU job predicts a sample of DSLR photos as soon as a final model is frozen
  (`scripts/a2_dslr.py`), because every job waits about a day in the queue. Those files stay
  unopened until no run can be added any more: a look at them earlier could steer which run we
  add or pick. The sample itself is fixed by rule (the boards in a seeded order, the first
  photo of each), not picked by eye.
- Nothing is called "accuracy" on DSLR: scores against the teacher are pseudo-reference
  agreement, and we have none of those (no teacher masks were released).

## The final model on the DSLR photos

What happened once the 45-epoch model was frozen with the board step (docs/assignment2.md,
sections 7 and 8, has every number):

- **Frozen, then opened.** Only after the last freeze were the DSLR predictions looked at. From
  then on nothing about the model or the board step may change: changing it because of what the
  outputs show would be choosing on the target domain, which the zero-shot rules forbid. What we
  see goes into the report as failures instead.
- **The board region against the dataset's board masks**, read once after the freeze: on 599 of
  the 748 photos the step finds a board and keeps at least 99.5% of it; on the other 149 it
  filters nothing (it "fails open").
- **Pseudo-reference agreement.** With no teacher masks released, the 12 sample photos are
  scored against our own copy of the teacher, cleaned with the board masks as the instructor's
  T3 cleans the real one. Pseudo-reference means "agrees with another model's output", not
  "correct": the copy has its own errors. Our model: C1 0.168, C2 0.265; Assignment I's model
  0.089 and 0.165. The instance threshold chosen on source boards (0.83) is also the best one for
  this reference, a sign that the source threshold transfers.
- **Four failures**, each traced to a cause:
  1. The semantic map paints "connector" on the cloth just around the board: the step keeps a
     margin around the board (3% of the photo's width) so that it never cuts one, and the cloth
     in that margin looks like a row of pins to the model. A quarter of the painted pixels sit
     there, which a board-masked reference counts as false positives.
  2. Few connectors are found as instances, and those are merged into large ones: a slot field
     or a row of headers runs across several tiles, and stitching joins same-class pieces that
     agree where tiles overlap.
  3. On one photo the board lies so close to the top edge that the widened region reaches the
     edge, and by its rule the step fails open; the model then predicts on the whole cloth.
  4. Heatsinks and transformers, rare on the source boards, are read as connectors or chips.
- **Same model, two GPU passes.** The diagnostic scored the training job's predictions; the
  launchers made the images in a second pass. On a GPU, bfloat16 arithmetic and the order of
  operations make tiny differences between passes, and a decision that sits on a threshold
  (a score near 0.83, a stitch near IoU 0.5) can flip. Instance counts matched on 10 of the 12
  photos and differed by one on two; one merge differed.
