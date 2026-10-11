#!/usr/bin/env bash
# One more Exercise 2 candidate after round 3: the final configuration plus brightness and
# contrast jitter (colour_jitter), under the same two-step rule as the rounds:
#   mkdir -p logs && sbatch scripts/slurm/seg_colour.sh
# It gets the 5 folds only if it beats the configuration in front on the fixed split by 0.005,
# and replaces it only if its 5-fold mean is higher by 0.005 too; then it is trained on every
# board, stopping at its folds' median best epoch with their mean t*. Runs already logged are
# skipped, so submitting it again continues where it stopped.
#SBATCH --job-name=seg_colour
#SBATCH --partition=gpu_rtx_pro_6000_6_csis_hyd
#SBATCH --qos=gpu_csis_course
#SBATCH --gres=mps:50
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/slurm/stage_tiles.sh
py=.venv/bin/python
front=maskrcnn_v2_naive_rfs_jitter_24ep_36ep
name=${front}_colour
sets="--set box_only_supervision=both_naive --set repeat_threshold=0.1 --set scale_jitter=0.25 --set epochs=36 --set colour_jitter=true"

decide() {
    $py - "$1" "$front" "$name" <<'PY'
import statistics, sys

from scripts.pick_final_seg import BAND, FOLDS, cv_mean, load, score

step, front, name = sys.argv[1:]
split, folds = load("segmentation_stats.json")
if step == "cv":
    a, b = score(split[name]), score(split[front])
    print(f"fixed split: {name} {a:.4f}, {front} {b:.4f}", file=sys.stderr)
    print("yes" if a >= b + BAND else "")
else:
    runs = list(folds[name].values())
    a, b = (cv_mean(folds, n) if folds[n] else float("nan") for n in (name, front))
    print(f"5-fold CV: {name} {a:.4f}, {front} {b:.4f}", file=sys.stderr)
    if len(runs) == FOLDS and a >= b + BAND:
        stop = int(statistics.median(t["val_metrics"]["best_epoch"] for t in runs))
        thr = round(statistics.mean(t["threshold"] for t in runs), 2)
        print(f"--set final=true --set stop_epoch={stop} --set threshold={thr}")
PY
}

# shellcheck disable=SC2086  # sets is several trainer arguments
$py -u -m src.segmentation.train --name "$name" --seed 1337 $sets </dev/null
if [ -z "$(decide cv)" ]; then echo "== colour jitter not better on the fixed split: stop"; exit 0; fi
for k in 0 1 2 3 4; do
    # shellcheck disable=SC2086
    $py -u -m src.segmentation.train --name "$name" --seed 1337 $sets --set "fold=$k" </dev/null
done
final=$(decide final)
if [ -z "$final" ]; then echo "== not adopted: the final model stays"; exit 0; fi
echo "== adopted: $final"
# shellcheck disable=SC2086
$py -u -m src.segmentation.train --name "${name}_final" --seed 1337 $sets $final </dev/null
