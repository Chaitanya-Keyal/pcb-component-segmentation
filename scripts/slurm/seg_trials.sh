#!/usr/bin/env bash
# The Exercise 2 trials and the final model, chosen by the rule in scripts/pick_final_seg.py:
#   mkdir -p logs && sbatch scripts/slurm/seg_trials.sh               # every step
#   sbatch scripts/slurm/seg_trials.sh screen combine cv              # only these steps
# Runs already in segmentation_stats.json are skipped and a stopped run resumes from its last
# epoch, so submitting it again continues a job that hit its time limit. A run that fails is
# reported and skipped, and the rule treats it as not qualifying, so one bad run (say, a
# learning rate that diverges) does not stop the rest.
#SBATCH --job-name=seg_trials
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
steps="${*:-screen combine cv round2 round2cv round3 round3cv final}"
for step in $steps; do
    runs=$($py -m scripts.pick_final_seg "$step")
    while read -r args; do
        [ -n "$args" ] || continue
        echo "== $args"
        # shellcheck disable=SC2086  # args is several trainer arguments
        $py -u -m src.segmentation.train $args </dev/null || echo "== failed: $args"
    done <<<"$runs"
done
