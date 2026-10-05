#!/usr/bin/env bash
# Model 1 learning-rate check, stage 2: the doubled learning rate (0.001) on the 5 folds; it
# replaces the current final configuration only if its 5-fold mean beats the current one's by
# 0.005; then it is trained on every board, stopping at its folds' median best epoch, with
# their mean t*.
#   mkdir -p logs && sbatch --dependency=afterany:<cls_lr_check job> scripts/slurm/cls_lr_cv_final.sh
#SBATCH --job-name=cls_lr_cv_final
#SBATCH --partition=gpu_rtx_pro_6000_6_csis_hyd
#SBATCH --qos=gpu_csis_course
#SBATCH --gres=mps:50
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
name=efficientnet_crop128_size_224_weighted_loss_lrdouble
args="--model efficientnet_b0 --set crop_size=128 --set use_size=true --set input_size=224 --set class_balance=0 --set class_weight=0.5 --set lr=0.001"
for k in 0 1 2 3 4; do
    .venv/bin/python -u -m src.classification.train --name "$name" --seed 1337 $args --set "fold=$k" </dev/null
done
final=$(.venv/bin/python - <<'PY'
import json, statistics
rows = json.load(open("classification_stats.json"))["trials"]
def folds(n):
    return [t for t in rows if t["config_name"] in {f"{n}_fold{k}" for k in range(5)}]
new = folds("efficientnet_crop128_size_224_weighted_loss_lrdouble")
cur = folds("efficientnet_crop128_size_224_weighted_loss")
m_new = statistics.mean(t["val_metrics"]["score"] for t in new)
m_cur = statistics.mean(t["val_metrics"]["score"] for t in cur)
import sys
print(f"CV mean: lr 0.001 {m_new:.4f}, current {m_cur:.4f}", file=sys.stderr)
if len(new) == 5 and m_new >= m_cur + 0.005:
    stop = int(statistics.median(t["val_metrics"]["best_epoch"] for t in new))
    thr = round(statistics.mean(t["threshold"] for t in new), 2)
    print(f"--set final=true --set stop_epoch={stop} --set threshold={thr}")
PY
)
if [ -n "$final" ]; then
    echo "== adopted: $final"
    .venv/bin/python -u -m src.classification.train --name "${name}_final" --seed 1337 $args $final </dev/null
else
    echo "== not adopted: the current final model stays"
fi
