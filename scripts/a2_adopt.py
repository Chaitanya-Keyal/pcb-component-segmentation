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
  above zero;
- and its instance recall against the annotations on the lowres boards, enlarged as the frozen
  model enlarges a photo, may be at most FLOOR below the chosen model's;
- if several runs pass, the one with the largest gain is adopted.

results/plots/adoption.json keeps every comparison and the outcome, which scripts/a2_runs.py
reads. Source validation boards only, kept predictions only: this runs on a CPU.
"""

import json
import pathlib
import sys

from scripts import a2_compare, a2_runs

FLOOR = 0.05


def lowres_recall(run):
    """Instance recall against the annotations, lowres boards at the frozen enlargement."""
    rows = json.loads(pathlib.Path(f"results/plots/{run}/eval.json").read_text())
    return rows[a2_runs.DEPLOYED[1].format(factor=a2_runs.deployed())]["recall_inst"]


def main(masks):
    judge = f"teacher_yolo26l_{a2_runs.JUDGE}"
    base = a2_runs.choose(masks, adopted=False)["chosen"]
    against = {base: a2_compare.load(base, judge, ("sharp",))}
    record = {"judge": judge, "base": base, "floor": FLOOR, "runs": {}, "adopted": None}
    for row in a2_runs.trials():
        run = row["run_id"]
        if not a2_runs.pilot(run) or "source_val" not in row["val_metrics"]:
            continue
        if not (a2_runs.VAL_PRED / run / "done.json").exists() or a2_runs.score_of(row) is None:
            continue  # not kept, or not scored at the frozen enlargement, yet
        result = a2_compare.compare(a2_compare.load(run, judge, ("sharp",)), against[base])
        recall = lowres_recall(run), lowres_recall(base)
        result["lowres_recall_run_and_base"] = [round(r, 4) for r in recall]
        result["passes"] = result["interval_95"][0] > 0 and recall[0] >= recall[1] - FLOOR
        record["runs"][run] = result
        print(f"{run} against {base}: {result}", flush=True)
    passed = {k: v["difference"] for k, v in record["runs"].items() if v["passes"]}
    record["adopted"] = max(passed, key=passed.get) if passed else None
    a2_runs.ADOPT.write_text(json.dumps(record, indent=2) + "\n")
    print(f"adopted: {record['adopted']}")


if __name__ == "__main__":
    main(sys.argv[1])
