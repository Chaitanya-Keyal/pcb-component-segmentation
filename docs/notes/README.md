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
- [hpc.md](hpc.md): the cluster, its rules, Slurm, CUDA, checkpoints, and Kaggle

## Exercise 1: classification

- [classification.md](classification.md): how the classifier is trained, and what its inference
  script must rebuild
- [classification_trials.md](classification_trials.md): everything tried to improve it, and how
  the final model was chosen

## Exercise 2: instance segmentation

- [segmentation.md](segmentation.md): from tile predictions back to whole boards
