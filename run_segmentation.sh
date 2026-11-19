#!/usr/bin/env bash
# Standalone inference for Exercise 2. Runs exactly one Python file.
#
#   ./run_segmentation.sh [images_root] [annotations_json] [out_dir] [options]
#
# With no arguments it runs on the official test split. Options after the three paths go
# to inference_segmentation.py, e.g. --threshold 0.5, --classes R,C,U, --no-eval, --device cpu.
# Give 'none' as annotations_json to predict every image in images_root without scoring.
#
# Paths default to the layout in docs/assignment1.md; override them positionally or through
# the CSF425_* environment variables.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Options alone (no paths) keep the default paths.
case "${1:-}" in --*) set -- "" "" "" "$@" ;; esac
# The project environment (uv sync) if there is one, else python3 from PATH.
if [ -x "$HERE/.venv/bin/python" ]; then DEFAULT_PYTHON="$HERE/.venv/bin/python"; else DEFAULT_PYTHON=python3; fi
PYTHON="${CSF425_PYTHON:-$DEFAULT_PYTHON}"

IMAGES="${1:-${CSF425_TEST_IMAGES:-$HERE/data/raw/graphpcb/GraphPCB}}"
ANNOTATIONS="${2:-${CSF425_TEST_ANNOTATIONS:-$HERE/data/interim/combined_test.json}}"
OUT="${3:-$HERE/results/segmentation}"
CKPT="${CSF425_SEG_CKPT:-$HERE/checkpoints/best_segment.ckpt}"
DEVICE="${CSF425_DEVICE:-cuda}"

shift $(( $# < 3 ? $# : 3 ))

echo "python      : $("$PYTHON" -V 2>&1)"
echo "checkpoint  : $CKPT"
echo "images      : $IMAGES"
echo "annotations : $ANNOTATIONS"
echo "out         : $OUT"

args=(--checkpoint "$CKPT" --images "$IMAGES" --out "$OUT" --device "$DEVICE")
if [ "$ANNOTATIONS" != none ]; then args+=(--annotations "$ANNOTATIONS"); fi
exec "$PYTHON" "$HERE/inference_segmentation.py" "${args[@]}" "$@"
