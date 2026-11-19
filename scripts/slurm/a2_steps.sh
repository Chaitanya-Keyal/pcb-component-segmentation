#!/usr/bin/env bash
# The steps of scripts/slurm/a2_round1.sh. A failed step is reported and the rest still run;
# without SAM masks, training falls back to the masks as annotated.
# shellcheck disable=SC2086  # $precision and $final hold several trainer arguments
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
train() { step "$py" -u -m src.instance.train --set masks=$masks $precision "$@"; }

# A few timed steps of everything first. If bfloat16 fails on this GPU, the runs use float32.
precision=
if ! "$py" -u -m src.instance.train --probe --set masks=$masks </dev/null; then
    echo "== the probe failed with bfloat16; trying float32"
    precision="--set amp=false"
    train --probe
fi
train --name m2f
train --name m2f_points --set match=points --set loss=points
grep -q '"a1_maskrcnn_baseline"' instance_stats.json 2>/dev/null || step "$py" -u -m scripts.a1_baseline
[ $masks = sam ] && train --name m2f_source_masks --set masks=source
train --name m2f_stride2 --set mask_stride=2

# The final model: the best of the runs above on source validation, retrained on every
# official train board (scripts/pick_final_a2.py).
final=$("$py" -m scripts.pick_final_a2) && [ -n "$final" ] && train $final

wait $fetch && echo "== DSLR set fetched" || echo "== failed: DSLR fetch (logs/fetch_dslr_$SLURM_JOB_ID.out)"
