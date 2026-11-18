#!/usr/bin/env bash
# Download the DSLR target set and the pretrained weights on a compute node, since the cluster
# does not allow large downloads on the login node. The DSLR set goes to scratch (home has no
# room) and data/raw/pcb_dslr links to it:
#   mkdir -p logs && sbatch scripts/slurm/fetch_data.sh
#SBATCH --job-name=fetch_data
#SBATCH --partition=gpu_rtx_pro_6000_6_csis_hyd
#SBATCH --qos=gpu_csis_course
#SBATCH --gres=mps:10
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
./scripts/fetch_weights.sh
./scripts/fetch_dslr.sh "/scratch/$USER/pcb_dslr"
ln -sfn "/scratch/$USER/pcb_dslr" data/raw/pcb_dslr
du -sh "/scratch/$USER/pcb_dslr" "${TORCH_HOME:-$HOME/.cache/torch}/hub/checkpoints"
