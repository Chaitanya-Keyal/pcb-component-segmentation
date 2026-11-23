#!/usr/bin/env bash
# Sec. 7's DSLR outputs with the frozen model: both launchers, with Grad-CAM, on the fixed sample
# of DSLR photos (scripts/a2_dslr.py), into results/semantic/ and results/instance/.
#   mkdir -p logs && sbatch scripts/slurm/a2_outputs.sh
#SBATCH --job-name=a2_outputs
#SBATCH --partition=gpu_rtx_pro_6000_6_csis_hyd
#SBATCH --qos=gpu_csis_course
#SBATCH --gres=mps:50
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ ! -d data/raw/pcb_dslr/part_1 ]; then  # scratch may have been cleared since the last job
    ./scripts/fetch_dslr.sh "/scratch/$USER/pcb_dslr"
    ln -sfn "/scratch/$USER/pcb_dslr" data/raw/pcb_dslr
fi
sample=data/interim/dslr_sample  # links named <board>/<photo>: board ids pcb3_rec1, ...
rm -rf "$sample"
.venv/bin/python -m scripts.a2_dslr --link "$sample"
time ./run_semantic.sh "$sample" "" results/semantic -gradcam
time ./run_instance.sh "$sample" "" results/instance -gradcam
