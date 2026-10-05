#!/usr/bin/env bash
# Model 1 learning-rate check, stage 1: the final configuration (EfficientNet-B0, 128 px crops
# at 224 px, box size input, class-weighted loss) at half and double its learning rate, 3 seeds
# each on the fixed 28-board split:
#   mkdir -p logs && sbatch scripts/slurm/cls_lr_check.sh
# Then cls_lr_cv_final.sh and cls_lr_quad.sh, each after the previous one ends.
#SBATCH --job-name=cls_lr_check
#SBATCH --partition=gpu_rtx_pro_6000_6_csis_hyd
#SBATCH --qos=gpu_csis_course
#SBATCH --gres=mps:50
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
for lr in half:0.00025 double:0.001; do
    for seed in 1337 1338 1339; do
        .venv/bin/python -u -m src.classification.train --model efficientnet_b0 \
            --name "efficientnet_crop128_size_224_weighted_loss_lr${lr%%:*}" --seed "$seed" \
            --set crop_size=128 --set use_size=true --set input_size=224 \
            --set class_balance=0 --set class_weight=0.5 --set "lr=${lr#*:}" </dev/null
    done
done
