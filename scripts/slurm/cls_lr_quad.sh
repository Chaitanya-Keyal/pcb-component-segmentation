#!/usr/bin/env bash
# Model 1 learning-rate check, last step: 4x the learning rate (0.002), 3 seeds on the fixed
# split. It gets the 5 folds only if its 3-seed mean is at least that of 2x (0.001), and it
# replaces the configuration in front (2x if that was adopted, else the original) only if its
# 5-fold mean is higher by 0.005; then it is trained on every board.
#   mkdir -p logs && sbatch --dependency=afterany:<cls_lr_cv_final job> scripts/slurm/cls_lr_quad.sh
#SBATCH --job-name=cls_lr_quad
#SBATCH --partition=gpu_rtx_pro_6000_6_csis_hyd
#SBATCH --qos=gpu_csis_course
#SBATCH --gres=mps:50
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
base=efficientnet_crop128_size_224_weighted_loss
name=${base}_lrquad
args="--model efficientnet_b0 --set crop_size=128 --set use_size=true --set input_size=224 --set class_balance=0 --set class_weight=0.5 --set lr=0.002"
for seed in 1337 1338 1339; do
    .venv/bin/python -u -m src.classification.train --name "$name" --seed "$seed" $args </dev/null
done
step() {
    .venv/bin/python - "$1" <<'PY'
import json, statistics, sys
rows = json.load(open("classification_stats.json"))["trials"]
base = "efficientnet_crop128_size_224_weighted_loss"
def seeds(n):
    return [t["val_metrics"]["score"] for t in rows if t["config_name"] == n]
def folds(n):
    return [t for t in rows if t["config_name"] in {f"{n}_fold{k}" for k in range(5)}]
def cv(n):
    return statistics.mean(t["val_metrics"]["score"] for t in folds(n))
front = base + "_lrdouble" if any(t["config_name"] == base + "_lrdouble_final" for t in rows) else base
quad = base + "_lrquad"
if sys.argv[1] == "cv":
    m4, m2 = statistics.mean(seeds(quad)), statistics.mean(seeds(base + "_lrdouble"))
    print(f"3-seed mean: lr 0.002 {m4:.4f}, lr 0.001 {m2:.4f}", file=sys.stderr)
    print("yes" if m4 >= m2 else "")
else:
    print(f"CV mean: lr 0.002 {cv(quad):.4f}, {front} {cv(front):.4f}", file=sys.stderr)
    if len(folds(quad)) == 5 and cv(quad) >= cv(front) + 0.005:
        runs = folds(quad)
        stop = int(statistics.median(t["val_metrics"]["best_epoch"] for t in runs))
        thr = round(statistics.mean(t["threshold"] for t in runs), 2)
        print(f"--set final=true --set stop_epoch={stop} --set threshold={thr}")
PY
}
if [ -z "$(step cv)" ]; then echo "== lr 0.002 not better than 0.001 on the fixed split: stop"; exit 0; fi
for k in 0 1 2 3 4; do
    .venv/bin/python -u -m src.classification.train --name "$name" --seed 1337 $args --set "fold=$k" </dev/null
done
final=$(step final)
if [ -n "$final" ]; then
    echo "== adopted: $final"
    .venv/bin/python -u -m src.classification.train --name "${name}_final" --seed 1337 $args $final </dev/null
else
    echo "== not adopted"
fi
