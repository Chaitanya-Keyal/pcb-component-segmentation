"""The semantic map (Question 1) from the shared model.

The model's semantic pair (src/instance/infer.py: per pixel, the best class and its score) becomes
the map by a threshold chosen on source validation: a pixel keeps its class where the score
passes it and is background (0) elsewhere. Background also stands for "unknown": the model never
names a 26th class, and a region it is unsure of is left unlabeled.

painted_map is the other way to build the map, from the instances. The Assignment I Mask R-CNN
baseline, which has no semantic output, is scored and drawn with it, and scripts/a2_freeze.py
chooses between the two for the new model on source validation.
"""

import numpy as np

from src.common.scoring import paint


def semantic_map(classes, scores, threshold):
    """H x W uint8: 0 background, 1-25 the class. scores are in [0, 1] x 255."""
    return np.where(scores >= threshold * 255, classes, 0).astype(np.uint8)


def painted_map(pieces, threshold, height, width):
    """The map painted from the instances scoring at least threshold: where two overlap, the
    higher-scored one keeps the pixel."""
    return paint([p for p in pieces if p.score >= threshold], height, width)[0]
