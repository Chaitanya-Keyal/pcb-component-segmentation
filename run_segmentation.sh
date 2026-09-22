#!/usr/bin/env bash
# CS F425 Deep Learning - Project Assignment I | Group 04
# Standalone inference for Exercise 2. Invokes exactly one standalone Python file.
#
#   ./run_segmentation.sh <images_dir> <annotations_json> [out_dir]
#
# Defaults assume the layout documented in README.md. Override the paths on the
# command line or via the CSF425_* environment variables.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${CSF425_PYTHON:-python3}"

IMAGES="${1:-${CSF425_TEST_IMAGES:-$HERE/data/raw/graphpcb/images/test}}"
ANNOTATIONS="${2:-${CSF425_TEST_ANNOTATIONS:-$HERE/data/interim/test_segmentation.json}}"
OUT="${3:-$HERE/results/segmentation}"
CKPT="${CSF425_SEG_CKPT:-$HERE/checkpoints/best_segment.ckpt}"
DEVICE="${CSF425_DEVICE:-cuda}"

echo "[run_segmentation] python      : $("$PYTHON" -V 2>&1)"
echo "[run_segmentation] checkpoint  : $CKPT"
echo "[run_segmentation] images      : $IMAGES"
echo "[run_segmentation] annotations : $ANNOTATIONS"
echo "[run_segmentation] out         : $OUT"

exec "$PYTHON" "$HERE/inference_segmentation.py" \
    --checkpoint "$CKPT" \
    --images "$IMAGES" \
    --annotations "$ANNOTATIONS" \
    --out "$OUT" \
    --device "$DEVICE"
