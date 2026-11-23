# Study notes

The concepts behind each part of the project, written as we built it. Not part of the
submission: the final zip leaves docs/notes/ out. The run-by-run record, with every number, is
docs/experiments.md.

## Shared

- [assignment.md](assignment.md): the two tasks, the grading metrics, how marks are computed,
  and how the submission works
- [data.md](data.md): where the data comes from, its formats, the label mapping, and its quirks
- [preprocessing.md](preprocessing.md): validation split, crops, tiles, and the data checks
- [models.md](models.md): deep learning basics, CNNs, Mask R-CNN, pretraining, model choice
- [evaluation.md](evaluation.md): how the scores are computed, and how the scoring code was checked
- [hpc.md](hpc.md): the cluster, its rules, Slurm, CUDA and checkpoints

## Exercise 1: classification

- [classification.md](classification.md): how the classifier is trained, and what its inference
  script must rebuild
- [classification_trials.md](classification_trials.md): everything tried to improve it, and how
  the final model was chosen

## Exercise 2: instance segmentation

- [stitching.md](stitching.md): joining tile predictions back into whole boards
- [segmentation.md](segmentation.md): how Mask R-CNN is trained, and what its inference script
  must rebuild
- [segmentation_trials.md](segmentation_trials.md): everything tried to improve it, and how the
  final model is chosen

## Assignment II: zero-shot segmentation

- [assignment2.md](assignment2.md): the task, how it is graded against the teacher, what the
  rules allow, and what changes from Assignment I
- [mask2former.md](mask2former.md): the model, matching and loss, our dense-mask change, data,
  training, and how the checkpoint and thresholds are chosen
- [mask2former_trials.md](mask2former_trials.md): every run and what it showed, the ablation,
  the frozen inference settings, and what our copy of the teacher says
- [gradcam.md](gradcam.md): what Grad-CAM computes, the layer and scores we explain, stitching
  maps over tiles, and why the gradient graph starts at the layer

Both exercises' files follow the same order, and every file opens with an In short: the model
in code, loss, optimizer, imbalance, augmentation, mixed precision, choosing the checkpoint and
t*, running a trial, and the inference script; then, in the trials file, each idea in turn and
the rule that picked the final model.
