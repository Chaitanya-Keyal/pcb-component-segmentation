"""Which official train boards are held out for validation, shared by both exercises."""

import json
import pathlib


def val_boards(fold=None):
    """The validation boards: data/val_split.json, or cross-validation fold `fold` of
    data/cv_folds.json."""
    if fold is None:
        sources = json.loads(pathlib.Path("data/val_split.json").read_text())["sources"]
        return [b for s in sources.values() for b in s["val_boards"]]
    return json.loads(pathlib.Path("data/cv_folds.json").read_text())["folds"][fold]
