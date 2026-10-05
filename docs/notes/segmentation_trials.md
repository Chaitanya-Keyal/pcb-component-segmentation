# Exercise 2: improving on the baseline, and choosing the final model

## In short

The baseline (validation S_seg 0.283) misses rare classes, and it was still improving when
training ended. Six changes were tried, each on its own: the two other ways to use Graph-W, two
fixes for rare classes, training at varied scales, and twice the epochs. The ones that beat the
baseline were combined, the two best candidates got 5-fold cross-validation, and two more rounds
tuned the winner (learning rate, stronger versions of its changes), all by one rule fixed
beforehand (`scripts/pick_final_seg.py`).

**Final model**: Graph-W's boxes used as masks + rare-class sampling + scale jitter ±25% + a
36-epoch schedule, retrained on every training board. 5-fold CV S_seg **0.308**; on the fixed
split 0.341 against the baseline's 0.283. Reading the printed designators (OCR) was checked and
not built. Choices come from what Model 1 taught us and from the detection literature; test is
only reported.

## What the baseline says

Validation S_seg 0.276 (test 0.171) for the first run, under the first scoring; the re-run the
trials compare against scores 0.283 under the final scoring. Two things stand out:

- **Rare classes score near zero.** Macro averaging gives every class the same weight, so RA, TP,
  FB, CR, M, F and the like pull the score down as much as R and C push it up.
- **It was still improving** at epoch 10 (0.221, 0.256, 0.259, 0.271, 0.276, then 0.272 at 12).

And two things it rules out:

- **Small parts are not the problem.** R and C are the small ones (median short side 25 and
  29 px) and already score F1 0.89 and 0.82; the weak classes are 48 to 150 px (TP, D, IC, P).
  So upscaling the tiles (4x compute for 2x resolution) would not target them.
- **Mask outlines are not the problem.** mAP (strict IoU) over AP50 (loose IoU) is 0.69 for us,
  against about 0.62 for Mask R-CNN on COCO (35.7 / 58.0 with ResNet-101-FPN in the Mask R-CNN
  paper), so our masks are relatively tight. What is low is AP50
  itself: finding rare parts and naming them right.

## What Model 1 taught us, carried over

| Model 1 lesson | Here |
|---|---|
| Weighting the loss by class beat resampling classes (natural 0.445, square-root 0.441, equal 0.428; class-weighted loss won) | both are tried: repeat-factor sampling (the detection standard) and a class-weighted loss |
| The 28-board split misranked close candidates; 5-fold CV reversed its top two | the two best candidates are decided by 5-fold CV, on the same folds |
| The final model trains on every board, at the folds' median best epoch and mean t* | same |
| t* from validation only, test only reported | same |
| A model 7x bigger gained little after the efficiency term | no bigger backbone |
| Mistakes were board-wide (IC vs U is the board's labelling convention) | no board vote |

## The six changes

| Name | Change | Why |
|---|---|---|
| `graphf` | Graph-W left out of training | required ablation of box-only supervision |
| `naive` | Graph-W rectangles used as masks | required ablation of box-only supervision |
| `rfs` | repeat-factor sampling, t = 0.1 | rare classes; the best-supported fix in detection |
| `cw` | class-weighted class loss, n^-0.5 | rare classes; what won in Model 1 |
| `jitter` | each training tile resized to 768 to 1280 px | boards are photographed at different scales |
| `24ep` | 24 epochs instead of 12 | still improving at 12 |

### Repeat-factor sampling (rfs)

From LVIS (Gupta et al., 2019), the long-tailed detection benchmark, where it is the standard
baseline fix and raises rare-class AP several-fold over plain sampling. A
tile holds dozens of parts, so imbalance is handled per tile: tiles with rare classes are drawn
more often.

For each class c, f_c is the fraction of training tiles it appears on, and its repeat factor is
r_c = max(1, sqrt(t / f_c)): classes on at least a fraction t of tiles get 1, rarer ones more
(a class 4x rarer than t gets 2x). A tile's weight is the largest r_c of its classes; empty
tiles get 1. Each epoch draws as many tiles as before, so it costs the same and only the mix
changes. t = 0.1, fixed once: LVIS's 0.001 suits 1,203 classes, and with our 25 almost none
would fall below it. 0.1 boosts the classes on under a tenth of the tiles (V, CR, M, QA, F, T,
CRA, S, RA, FB, RN) by up to about 6x.

It did not help Model 1 there (square-root balancing is the same idea for single-part crops),
but detection has a reason classification does not: a rare part also has to be found among
background, and the proposal network learns that from tiles that contain it.

### Class-weighted loss (cw)

Model 1's winner, moved into Mask R-CNN's box head: each class's cross-entropy is scaled by
n_c^-0.5, n_c being its number of training instances (`src/segmentation/model.py`, a tested
drop-in for torchvision's `fastrcnn_loss`). One difference: Mask R-CNN also has a background
class, about three quarters of what the head classifies. The part weights are scaled to average
1 over the training instances and background stays 1, so parts as a whole weigh as much against
background as before and only their mix changes. (Model 1 has no background, so its weights
average 1 over the classes instead.)

### Scale jitter (jitter)

Each training tile is resized by a random factor of 0.75, 0.875, 1.125 or 1.25, or kept at
1024 px, with its masks and boxes. It is about 2.3x slower per epoch, since a batch is padded to
its largest tile. Mask R-CNN does this itself on the GPU when given a list of
sizes; it evaluates at the last one, which is 1024, so validation, test and inference are
unchanged. A component then shows up at several sizes, which should help on boards photographed
closer or farther than the training ones. The usual range in the literature is wider (0.1 to
2.0), but it needs long schedules, and PCB photos vary less in scale than street scenes.

### Score cutoff, checked before the trials

Detections under `min_score` are dropped in every tile before stitching. torchvision's default is
0.05; AP is usually scored with a lower cutoff, so that low-scoring hits of rare classes still
count. `scripts/check_min_score.py` scored the baseline checkpoint on the validation boards at
both, without training:

| min_score | val S_seg | AP50 | mAP | mask F1 | predictions |
|---|---|---|---|---|---|
| **0.05** (kept) | **0.2756** | 0.325 | 0.224 | 0.328 | 9,580 |
| 0.001 | 0.2625 | 0.314 | 0.211 | 0.313 | 36,612 |

The lower cutoff loses: the extra 27,000 low-scoring pieces get joined into real components during
stitching and spoil their outlines. So 0.05 stays.

## Where the baseline loses points: finding or naming

(Scored with the first, macro mask F1. The conclusions do not depend on it.)

`scripts/diagnose_seg.py` scores the baseline's validation predictions three ways:

| | S_seg | AP50 | mAP | mask F1 |
|---|---|---|---|---|
| as scored | 0.276 | 0.325 | 0.224 | 0.328 |
| every class merged into one | | 0.832 | 0.560 | |
| each found part given its true class | 0.611 | 0.746 | 0.526 | 0.663 |

With classes merged, AP50 is 0.83: the model finds most parts and outlines them well. Given the
right names, S would more than double. So most of the lost score is **naming**, and it is the
look-alike pairs (validation, of the parts found at t*):

| Class | found | named right | mostly called |
|---|---|---|---|
| IC | 91% | 24% | U |
| FB | 83% | 0% | C |
| F | 80% | 0% | R |
| T | 89% | 12% | U |
| D | 76% | 23% | CR |
| CR | 56% | 7% | D |
| L | 69% | 47% | R |

A few classes are mostly **not found**: TP 4%, P 17%, JP 33%, J 48%, RA 21%.

Re-labelling detections with Model 1's classifier was considered, but Model 1 is no better on
exactly these classes (validation recall from true boxes: IC 0.06, FB 0.17, F 0.00, T 0.22,
D 0.30, CR 0.37, L 0.46, RA 0.00). The pairs look alike as parts: a ferrite bead and a
capacitor share a package, an IC and a U are the same kind of chip and the letter follows the
board's labelling convention. Rare classes being swallowed by a common look-alike (FB as C, F
and L as R) is what Model 1's class-weighted loss addressed, which is why `cw` is a candidate.

`scripts/compare_seg.py` draws ground truth beside the predictions on two validation boards
(`results/segmentation/compare/`). They show the same: common parts right and tightly outlined,
a heatsink and a display (both unlabelled) called connectors, capacitors in dense arrays called
resistors, and large parts with soft edges, since every mask is predicted on a 28 x 28 grid and
stretched over its box.

## The rule

`scripts/pick_final_seg.py`:

1. **Screen**: each change is trained once (seed 1337) on the fixed 28-board split.
2. **Combine**: every change that beat the baseline by at least 0.005, at most one per group
   (the better of `graphf`/`naive`, and of `rfs`/`cw`), trained together once.
3. **Cross-validate**: the 2 best of steps 1 and 2 are trained on the 5 folds. One fold costs
   about as much as a whole run, so only the close call gets it.
4. **Choose**: the highest 5-fold mean among every configuration with all 5 folds (the 2 above,
   and any combination cross-validated earlier, so no trained run goes unused) wins, except
   that a candidate with fewer changes within 0.005 of it is preferred: a gain that small is
   inside the noise.
5. **Round 2**: settings around that winner, each trained once on the fixed split: learning
   rate halved (0.0025) and doubled (0.01), and a stronger version of each change it has
   (36 epochs for 24, sampling threshold 0.2 for 0.1, class-weight power 0.75 for 0.5, jitter
   +-50% for +-25%). The best gets the 5 folds if it beats the winner by 0.005 on the fixed
   split, and replaces it only if its 5-fold mean is higher by 0.005 too. Round 1 fixes the
   recipe; round 2 tunes it, using GPU time that would otherwise sit unused until 11 Oct.
6. **Round 3, the last**: every round-2 setting that beat the winner by 0.005 on the fixed split,
   together (only the best learning rate), and, if doubling the learning rate was among them,
   the same with it doubled again (0.02): learning rate kept improving with each doubling. The
   better of the two gets the 5 folds if it beats the configuration in front by 0.005 there,
   and replaces it only if its 5-fold mean is higher by 0.005 too. Every adoption needs that
   gain twice, the second time on all 152 boards, and there is no round 4: picking among
   many runs on the same boards would otherwise start to fit those boards by luck.
7. **One more candidate after round 3**: the configuration in front plus brightness and contrast
   jitter (±20% per tile, as Model 1 uses), since Graph-F's colour-processed photos are its
   weak half (`scripts/slurm/seg_colour.sh`). Same two-step rule: 0.005 better on the fixed
   split for the 5 folds, and 0.005 better on their mean to replace it.
8. **Final model**: the winner trained on all 152 training boards (18% more data than with the
   validation boards held out), stopping at the median of its folds' best epochs, with t* the
   mean of their thresholds (`--set final=true --set stop_epoch=... --set threshold=...`).

A run that fails (for example a learning rate that diverges) is reported in the job log and
skipped; the rule treats it as not qualifying. The scores and the choice are written to
`results/segmentation/final_choice.json`. Each fold's
mean and standard deviation are reported, as the assignment asks when several runs are made.

## One job, and why the tiles are copied first

`scripts/slurm/seg_trials.sh` runs the steps in order. Runs already logged are skipped and an
interrupted run resumes from its last epoch, so submitting the same script again continues where
a job stopped. The GPU limit is 12 hours per job and all of it takes about 20 to 35 hours, so the
same script is queued two more times, each starting when the previous one ends. A finished run deletes its resume file
(`last.pt`, twice the size of `best.pt`) to save space.

The HPC's shared filesystem reads one large file quickly (about 86 MB/s) but each small file
slowly (about 0.15 s each), and training reads thousands of 400 KB tiles: one check job managed 3
tiles a second when training needs about 30. So the tiles are packed once into
`data/interim/tiles_train.tar` (2 GB), and every job unpacks it to the compute node's own disk
in under a minute and trains from there (`scripts/slurm/stage_tiles.sh`).

## What the trials found

Every table is in docs/experiments.md (Exercise 2, 3 to 7). What they say:

- **Graph-W's boxes are worth using, as rectangles.** Leaving Graph-W out costs 0.074. Using its
  rectangles as masks beats skipping their mask loss (+0.013, mostly in mAP): Graph-W's
  validation and test parts are rectangles too, so learning rectangles for that style matches
  how they are scored.
- **Rare classes: sampling beat weighting the loss** (+0.011 against +0.007), the reverse of
  Model 1. The detection-specific reason above fits: a rare part also has to be found, and the
  proposal network only learns that from tiles that contain it.
- **Longer training was the biggest single lever**: 12 to 24 epochs +0.014, 24 to 36 another
  +0.020 on the fixed split (+0.018 on CV). The 36-epoch curves flatten by epoch 20 to 28, so
  more would not help.
- **Learning rate**: half was worse (-0.016), double better at 24 epochs (+0.012), but neither
  doubling nor doubling twice added anything on top of 36 epochs. A likely reading: at 24 epochs a
  larger step mostly gets further in the time available, which the longer schedule already does.
  The same check then helped Model 1 (classification_trials.md, "Learning rate, checked last").
- **Scale jitter** was small alone (+0.004) but +0.006 on CV inside the combination; ±50% was
  no better and took 3x as long. Brightness and contrast jitter did not help (-0.016).

Final model, 5-fold CV: S_seg 0.308 ± 0.051, AP50 0.342, mAP 0.257, mask F1 0.370. On test,
scored once: 0.225 (the baseline 0.182); Graph-W boards 0.325, Graph-F 0.197. Mask F1 holds up as
the IoU cutoff tightens to 0.7 (0.280 at 0.5, 0.262 at 0.7) and collapses at 0.95 (0.021): every
mask is predicted on a 28 x 28 grid and stretched over its box, so pixel-exact outlines of large
parts are out of reach.

## Reading the printed designators (OCR): checked, not built

Most parts have their reference designator printed beside them (R144, C26, FB4), and its letters
largely follow the class. Since most of the lost score is naming look-alikes (above), reading
those letters could fix names the image alone gets wrong. The instructor allowed it as an
optional, lightweight post-processor.

**How OCR works here.** docTR, a pretrained OCR library, runs two small models. The first
(db_mobilenet_v3_large, "differentiable binarization") predicts, for every pixel, how likely it
is to be text, and turns the likely regions into word boxes. The second (crnn_mobilenet_v3_small)
reads each word box: a CNN turns the crop into a sequence of feature columns, a recurrent layer
reads them left to right, and each column votes for a character (CTC decoding merges repeats and
blanks). Together 6.3M parameters. Board text is often printed sideways, so each tile is read in
all four right-angle turns.

**The check** (`scripts/check_ocr.py`, validation boards only, no training): keep words shaped
like designators (1 to 3 letters, then digits), give each true part the nearest one within 1.5x
its larger side, and count how often there is one and how often its letters give the right class.

- A designator is found near 39% of parts (93% of ICs, but 30% of resistors: small parts on
  dense boards often have no legible label close by).
- Where one is found, its letters give the right class 53% of the time.
- For the pairs the model confuses most, the letters rarely help: IC 14% (chips are usually
  printed U), F 0%, T 12%. Only FB (60%), D (57%) and CR (38%) look usable.

Not built. Trusting OCR for just FB, D and CR, three classes picked on these same 28 boards, would
be tuning on them, and a rough upper estimate of the gain (+0.005 to +0.01) is at the edge of the
0.005 noise band, for 6.3M more parameters and a second model at inference.

## Considered but not run

- **Upscaling tiles 2x**: the small classes are already the strong ones (above).
- **Higher-resolution masks** (a bigger mask head, PointRend): our masks are not the weak point
  (above), and PointRend's gains on COCO are about 1 AP, for a lot of code.
- **Copy-paste augmentation** (pasting parts onto other tiles): sizeable gains on LVIS, but from
  training runs hundreds of epochs long, and a lot of code; Graph-W parts have no masks to paste.
- **Seesaw or equalization losses**: more elaborate cousins of the class-weighted loss, with
  smaller measured gains than sampling.
- **Anchor shapes** for long parts (connectors): the default boxes already cover 48 to 500 px.
- **YOLO26-seg**: a second model family; its training loop cannot skip the mask loss for Graph-W.

No published instance-segmentation results exist on GraphPCB to compare with: its paper is a
graph-network benchmark, and FPIC (where the 25 classes come from) reports no models.
