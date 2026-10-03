"""Re-average every Exercise 1 row over the classes present, the instructor's rule (3 Oct).

    python -m scripts.rescore_cls

Rows were first logged with P, R and F1 averaged over all 25 classes, absent ones counting
as 0. The instructor confirmed that classes absent from the evaluated split are left out.
Each row keeps its per-class values, so its macro P, R, F1 and S_cls are recomputed from
them, over the classes with support, and n_classes is added. On one split the old average
is the new one times (classes present / 25), so every best epoch and t* stays the same; the
cross-validation ranking of the candidates was checked and is unchanged too.
"""

import json
import pathlib
import statistics

STATS = pathlib.Path("classification_stats.json")


def rescore(m):
    present = [c for c in m["per_class"].values() if c["support"] > 0]
    mean = {
        k: statistics.mean(c[k] for c in present) for k in ("precision", "recall", "f1")
    }
    m.update(
        p_macro=round(mean["precision"], 4),
        r_macro=round(mean["recall"], 4),
        f1_macro=round(mean["f1"], 4),
        n_classes=len(present),
        score=round(
            0.2 * mean["precision"] + 0.2 * mean["recall"] + 0.6 * mean["f1"], 4
        ),
    )
    m.pop("f1_macro_present", None)


def main():
    doc = json.loads(STATS.read_text())
    for t in doc["trials"]:
        for split in ("val_metrics", "test_metrics"):
            if "per_class" in t[split]:
                rescore(t[split])
    STATS.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"rescored {len(doc['trials'])} rows")


if __name__ == "__main__":
    main()
