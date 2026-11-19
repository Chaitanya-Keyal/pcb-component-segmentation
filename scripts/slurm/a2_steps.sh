#!/usr/bin/env bash
# The steps of scripts/slurm/a2_round1.sh. A failed step is reported and the rest still run;
# without SAM masks, training falls back to the masks as annotated.
# shellcheck disable=SC2086  # $try, $fallback and $args hold several trainer arguments
set -uo pipefail
py=.venv/bin/python
step() {
    echo "== $(date +%H:%M:%S) $*"
    "$@" </dev/null || echo "== failed: $*"
}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# The DSLR set is only needed for inference: it downloads alongside the rest.
(./scripts/fetch_dslr.sh "/scratch/$USER/pcb_dslr" && ln -sfn "/scratch/$USER/pcb_dslr" data/raw/pcb_dslr) \
    >logs/fetch_dslr_"$SLURM_JOB_ID".out 2>&1 &
fetch=$!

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
    wait $fetch
    exit 1
fi
fallback=$(cat $kept)
echo "== settings for every run: masks=$masks $fallback"

# The runs, in the order that matters if time runs out (scripts/a2_runs.py): the planned
# model, its ablation with the stock loss, the Assignment I baseline, the masks as annotated,
# the final model (the best so far, on every train board), the planned model scored again on
# validation (scripts/a2_eval.py: the enlargement for the DSLR photos, the semantic map painted
# from instances, same-class mask NMS, and both mask runs against the masks as annotated),
# stride-2 masks, and a final for those if they win.
planned=m2f_${masks}_s1337
for run in planned points baseline source final evals stride2 final; do
    case $run in
    baseline)
        grep -q '"a1_maskrcnn_baseline"' instance_stats.json 2>/dev/null ||
            step "$py" -u -m scripts.a1_baseline
        ;;
    evals)
        [ -f results/plots/$planned/eval.json ] && continue
        step "$py" -u -m scripts.a2_eval $planned --enlarge 1.5 2 3 4
        step "$py" -u -m scripts.a2_eval $planned --painted
        step "$py" -u -m scripts.a2_eval $planned --nms 0.5
        [ $masks = sam ] && for r in $planned m2f_source_s1337; do
            step "$py" -u -m scripts.a2_eval $r --annotated
        done
        ;;
    *)
        args=$("$py" -m scripts.a2_runs $run $masks) || continue
        [ -n "$args" ] && step "$py" -u -m src.instance.train $fallback $args
        ;;
    esac
done

wait $fetch && echo "== DSLR set fetched" || echo "== failed: DSLR fetch (logs/fetch_dslr_$SLURM_JOB_ID.out)"
