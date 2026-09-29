"""Split the official train boards into K folds for cross-validation, by physical board.

    python -m scripts.make_cv_folds

One validation split of about 35 boards is a noisy judge between close configurations:
many rare classes have 1 to 30 crops in it. Training K times, each time holding out a
different fold, and averaging the K validation scores gives a steadier comparison. Test
boards are never involved.

Each source's physical boards (front and back together, as in make_val_split) go, largest
first, to the fold with the fewest of that source's components so far, so folds come out
about equal. Writes data/cv_folds.json.
"""

import collections
import json
import pathlib

from scripts.make_val_split import SOURCES, physical_board
from src.common.taxonomy import ID_TO_ABBREV

K = 5


def main():
    folds = [[] for _ in range(K)]
    counts = [collections.Counter() for _ in range(K)]
    for source, path in SOURCES.items():
        coco = json.loads(pathlib.Path(path).read_text())
        board_of = {im["id"]: im["board"] for im in coco["images"]}
        groups = collections.defaultdict(collections.Counter)
        members = collections.defaultdict(set)
        for ann in coco["annotations"]:
            board = board_of[ann["image_id"]]
            g = physical_board(source, board)
            groups[g][ann["category_id"]] += 1
            members[g].add(board)
        load = [0] * K
        for g in sorted(groups, key=lambda g: (-sum(groups[g].values()), g)):
            k = load.index(min(load))
            load[k] += sum(groups[g].values())
            folds[k] += sorted(members[g])
            counts[k] += groups[g]
    out = {"k": K, "folds": [sorted(f) for f in folds]}
    pathlib.Path("data/cv_folds.json").write_text(json.dumps(out, indent=2) + "\n")
    for k in range(K):
        rare = {ID_TO_ABBREV[c]: n for c, n in sorted(counts[k].items()) if n < 30}
        print(
            f"fold {k}: {len(folds[k])} boards, {sum(counts[k].values())} components, "
            f"classes under 30: {rare}"
        )


if __name__ == "__main__":
    main()
