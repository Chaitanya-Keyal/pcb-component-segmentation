#!/usr/bin/env bash
# The steps of scripts/slurm/a2_round1.sh. A failed step is reported and the rest still run;
# without SAM masks, training falls back to the masks as annotated.
# shellcheck disable=SC2086  # $precision and $args hold several trainer arguments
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
# A few timed steps of everything first. If bfloat16 fails on this GPU, the runs use float32.
precision=
if ! "$py" -u -m src.instance.train --probe --set masks=$masks </dev/null; then
    echo "== the probe failed with bfloat16; trying float32"
    precision="--set amp=false"
    step "$py" -u -m src.instance.train --probe --set masks=$masks $precision
fi

# The runs, in the order that matters if time runs out: the planned model, its ablation with
# the stock loss, the Assignment I baseline, the masks as annotated, the final model (the best
# so far, on every train board), stride-2 masks, and a final for those if they win
# (scripts/a2_runs.py).
for run in planned points baseline source final stride2 final; do
    if [ $run = baseline ]; then
        grep -q '"a1_maskrcnn_baseline"' instance_stats.json 2>/dev/null ||
            step "$py" -u -m scripts.a1_baseline
        continue
    fi
    args=$("$py" -m scripts.a2_runs $run $masks) || continue
    [ -n "$args" ] && step "$py" -u -m src.instance.train $precision $args
done

wait $fetch && echo "== DSLR set fetched" || echo "== failed: DSLR fetch (logs/fetch_dslr_$SLURM_JOB_ID.out)"
