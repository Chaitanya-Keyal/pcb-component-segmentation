"""The semantic map (Question 1) from the shared model's instances: each pixel takes the class of
the highest-scoring instance covering it whose score passes the semantic threshold, and 0
(background) where none does. One model therefore serves both questions; only the threshold is
chosen separately, on source validation (src/common/scoring.py)."""

from src.common.scoring import paint


def semantic_map(pieces, threshold, height, width):
    """H x W uint8: 0 background, 1-25 the class."""
    classes, scores = paint([p for p in pieces if p.score >= threshold], height, width)
    classes[scores < threshold] = 0
    return classes
