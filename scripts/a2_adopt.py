"""Whether a run trained toward the teacher replaces the chosen model.

    python -m scripts.a2_adopt <masks>

The pilot's runs (scripts/a2_runs.py: PILOT) learn from other labels than the annotations, so
the annotations cannot rank them. Each is compared with the model chosen on the annotations by
its agreement with the judge, a teacher copy trained with another recipe that made none of the
labels (scripts/a2_teacher.py), by the rule fixed in docs/notes/assignment2.md before any of
these runs existed:

- agreement: 12 C1 + 16 C2 against the judge's instances on the sharp validation boards, each
  run at its best thresholds (scripts/a2_compare.py);
- the run must be ahead with the whole 95% interval of a paired bootstrap over the boards
  above zero, and again when the judge's filled-box instances are left out of the reference
  (they come from our own fallback where SAM's mask fails; the instructor's is unknown);
- and it must keep its recall on coarse boards: its instance recall against the annotations
  on the lowres boards divided by that on the sharp ones (its own validation, one threshold)
  may be at most FLOOR below the chosen model's ratio;
- if several runs pass, the one with the largest gain is adopted.

results/plots/adoption.json keeps every comparison and the outcome, which scripts/a2_runs.py
reads. Source validation boards only, kept predictions only: this runs on a CPU.
"""

import json
import sys

from scripts import a2_compare, a2_runs

FLOOR = 0.05


def kept_recall(row):
    """How much of its recall on sharp boards a run keeps on lowres ones (the annotations, its
    own validation, one threshold)."""
    metrics = row["val_metrics"]
    return metrics["source_val_lowres"]["recall"] / max(metrics["source_val"]["recall"], 1e-9)


def main(masks):
    judge = f"teacher_yolo26l_{a2_runs.JUDGE}"
    rows = {r["run_id"]: r for r in a2_runs.trials()}
    base = a2_runs.choose(masks, adopted=False)["chosen"]
    record = {"judge": judge, "base": base, "floor": FLOOR, "runs": {}, "adopted": None}
    for run, row in rows.items():
        if not a2_runs.pilot(run) or "source_val" not in row["val_metrics"]:
            continue
        if not (a2_runs.VAL_PRED / run / "done.json").exists() or a2_runs.score_of(row) is None:
            continue  # not kept, or not scored at the frozen enlargement, yet
        result = {}
        for name, masks_only in (("every_instance", False), ("without_filled_boxes", True)):
            ours, theirs = (a2_compare.load(r, judge, ("sharp",), masks_only) for r in (run, base))
            result[name] = a2_compare.compare(ours, theirs)
        kept = kept_recall(row), kept_recall(rows[base])
        result["recall_kept_on_lowres_run_and_base"] = [round(k, 4) for k in kept]
        ahead = all(
            result[k]["interval_95"][0] > 0 for k in ("every_instance", "without_filled_boxes")
        )
        result["passes"] = ahead and kept[0] >= kept[1] - FLOOR
        result["difference"] = result["every_instance"]["difference"]
        record["runs"][run] = result
        print(f"{run} against {base}: {result}", flush=True)
    passed = {k: v["difference"] for k, v in record["runs"].items() if v["passes"]}
    record["adopted"] = max(passed, key=passed.get) if passed else None
    a2_runs.ADOPT.write_text(json.dumps(record, indent=2) + "\n")
    print(f"adopted: {record['adopted']}")


if __name__ == "__main__":
    main(sys.argv[1])
