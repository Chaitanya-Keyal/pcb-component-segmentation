#!/usr/bin/env bash
# One Exercise 1 trial on the course GPU partition. Arguments go to the trainer:
#   mkdir -p logs && sbatch scripts/slurm/train_cls.sh --model efficientnet_b0
# A job that stops early resumes from its last epoch when submitted again with the same arguments.
#SBATCH --job-name=cls
#SBATCH --partition=gpu_rtx_pro_6000_6_csis_hyd
#SBATCH --qos=gpu_csis_course
#SBATCH --gres=mps:50
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
.venv/bin/python -u -m src.classification.train "$@"
