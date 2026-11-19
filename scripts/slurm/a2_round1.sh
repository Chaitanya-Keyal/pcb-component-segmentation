#!/usr/bin/env bash
# Assignment II's first GPU job: SAM masks for the source boards, then the training runs, in one
# job, since every job waits in the queue separately. The steps are in a2_steps.sh, read when
# the job starts.
#   mkdir -p logs && sbatch scripts/slurm/a2_round1.sh
# Runs already logged in instance_stats.json are skipped and a stopped run resumes from its last
# epoch, so submitting it again continues a job that hit its time limit.
#SBATCH --job-name=a2_round1
#SBATCH --partition=gpu_rtx_pro_6000_6_csis_hyd
#SBATCH --qos=gpu_csis_course
#SBATCH --gres=mps:50
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
bash scripts/slurm/a2_steps.sh
