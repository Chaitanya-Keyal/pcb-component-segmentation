#!/usr/bin/env bash
# The steps of scripts/slurm/a2_round1.sh. A failed step is reported and the rest still run;
# without SAM masks, training falls back to the masks as annotated.
# shellcheck disable=SC2086  # $try and $cmd hold several arguments
set -uo pipefail
py=.venv/bin/python
step() {
    echo "== $(date +%H:%M:%S) $*"
    "$@" </dev/null || { echo "== failed: $*"; return 1; }
}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# The DSLR set is only needed for inference: it downloads alongside the rest.
(./scripts/fetch_dslr.sh "/scratch/$USER/pcb_dslr" && ln -sfn "/scratch/$USER/pcb_dslr" data/raw/pcb_dslr) \
    >logs/fetch_dslr_"$SLURM_JOB_ID".out 2>&1 &
fetch=$!
fetched() { # waits for the download; true if it worked
    [ -n "${fetch_status:-}" ] || { wait $fetch; fetch_status=$?; }
    return $fetch_status
}

# A slot costs about a day in the queue. So the first time the probe, a training run or the
# step list fails, the job keeps its slot for up to 30 minutes: once the cause is fixed,
# `touch logs/retry` starts this file again as it then is (finished steps are skipped, a run
# cut short resumes). Without that the job goes on with the steps that are left.
rm -f logs/retry
hold() {
    [ -n "${held:-}" ] && return
    held=1
    echo "== $(date +%H:%M:%S) holding the slot for 30 minutes: touch logs/retry to start again"
    for _ in $(seq 90); do
        if [ -f logs/retry ]; then
            fetched
            exec bash scripts/slurm/a2_steps.sh
        fi
        sleep 20
    done
    echo "== $(date +%H:%M:%S) no retry"
}

if [ ! -f data/interim/tiles/train/annotations_sam.json ]; then
    step "$py" -u -m scripts.sam_masks
    step "$py" -u -m scripts.build_tiles --sam
fi
source scripts/slurm/stage_tiles.sh
masks=source
if [ -f data/interim/tiles/train/annotations_sam.json ]; then
    cp data/interim/tiles/train/annotations_sam.json "$TILES/"
    masks=sam
fi
# A few timed steps of everything first, to find settings this GPU share can run: bfloat16 and
# 8 tiles per step as planned, else float32, else 4 tiles per step. The first that works is
# kept for every run, in later jobs too, so the runs stay comparable. A probe that hangs is
# stopped after 30 minutes and counts as failed.
kept=checkpoints/a2/settings_that_run
mkdir -p checkpoints/a2
if [ ! -f $kept ]; then
    for try in "" "--set amp=false" "--set batch_size=4" "--set amp=false --set batch_size=4"; do
        echo "== $(date +%H:%M:%S) probe $try"
        if timeout 30m "$py" -u -m src.instance.train --probe --set masks=$masks $try </dev/null; then
            echo "$try" >$kept
            break
        fi
    done
fi
if [ ! -f $kept ]; then
    echo "== failed: no probe passed"
    hold
    fetched
    exit 1
fi
echo "== settings for every run: masks=$masks $(cat $kept)"

# The steps themselves come from scripts/a2_runs.py, one at a time: it prints the command of
# step i if that step still has work to do. So the list and its order can change while an
# earlier step runs, and a job submitted again goes on where the last one stopped.
for i in $(seq 40); do
    cmd=$("$py" -m scripts.a2_runs $i $masks) || {
        echo "== failed: scripts.a2_runs $i $masks"
        hold
        continue
    }
    case "$cmd" in
    "") ;;
    *src.instance.train*) step "$py" -u $cmd || hold ;;
    *dslr*) fetched && step "$py" -u $cmd ;; # reads the DSLR photos: they must be complete
    *) step "$py" -u $cmd ;;
    esac
done

fetched && echo "== DSLR set fetched" || echo "== failed: DSLR fetch (logs/fetch_dslr_$SLURM_JOB_ID.out)"
