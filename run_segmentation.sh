#!/usr/bin/env bash
# Standalone inference for Exercise 2. Runs exactly one Python file.
#
#   ./run_segmentation.sh [images_dir] [annotations_json] [out_dir]
#
# Paths default to the layout in README.md; override them positionally or through
# the CSF425_* environment variables.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${CSF425_PYTHON:-python3}"

IMAGES="${1:-${CSF425_TEST_IMAGES:-$HERE/data/raw/graphpcb/images/test}}"
ANNOTATIONS="${2:-${CSF425_TEST_ANNOTATIONS:-$HERE/data/interim/segmentation_test.json}}"
OUT="${3:-$HERE/results/segmentation}"
CKPT="${CSF425_SEG_CKPT:-$HERE/checkpoints/best_segment.ckpt}"
DEVICE="${CSF425_DEVICE:-cuda}"

echo "python      : $("$PYTHON" -V 2>&1)"
echo "checkpoint  : $CKPT"
echo "images      : $IMAGES"
echo "annotations : $ANNOTATIONS"
echo "out         : $OUT"

exec "$PYTHON" "$HERE/inference_segmentation.py" \
    --checkpoint "$CKPT" \
    --images "$IMAGES" \
    --annotations "$ANNOTATIONS" \
    --out "$OUT" \
    --device "$DEVICE"
