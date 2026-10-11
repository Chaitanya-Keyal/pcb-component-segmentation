#!/usr/bin/env bash
# One Exercise 2 trial on the course GPU partition. Arguments go to the trainer:
#   mkdir -p logs && sbatch scripts/slurm/train_seg.sh --name maskrcnn_v2
# A job that stops early resumes from its last epoch when submitted again with the same arguments.
#SBATCH --job-name=seg
#SBATCH --partition=gpu_rtx_pro_6000_6_csis_hyd
#SBATCH --qos=gpu_csis_course
#SBATCH --gres=mps:50
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/slurm/stage_tiles.sh
.venv/bin/python -u -m src.segmentation.train "$@"
