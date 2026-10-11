#!/usr/bin/env bash
# Both standalone inference scripts on the official test split, on the GPU. They must
# reproduce the final models' logged test scores, and they write the test images to the
# top of results/classification/ and results/segmentation/:
#   mkdir -p logs && sbatch scripts/slurm/inference_check.sh
#SBATCH --job-name=inference_check
#SBATCH --partition=gpu_rtx_pro_6000_6_csis_hyd
#SBATCH --qos=gpu_csis_course
#SBATCH --gres=mps:50
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export CSF425_PYTHON=.venv/bin/python
time ./run_classification.sh
time ./run_segmentation.sh
.venv/bin/python - <<'PY'
import json

finals = {
    "classification": "efficientnet_crop128_size_224_weighted_loss_lrdouble_final",
    "segmentation": "maskrcnn_v2_naive_rfs_jitter_24ep_36ep_final",
}
keys = {
    "classification": ("score", "p_macro", "r_macro", "f1_macro", "accuracy"),
    "segmentation": ("score", "ap50", "map", "f1_macro", "f1_micro"),
}
for task, run in finals.items():
    rows = {t["config_name"]: t for t in json.load(open(f"{task}_stats.json"))["trials"]}
    logged = rows[run]["test_metrics"]
    now = json.load(open(f"results/{task}/metrics.json"))
    for k in keys[task]:
        print(f"{task:14s} {k:9s} logged {logged[k]:.4f}  inference {now[k]:.4f}")
PY
