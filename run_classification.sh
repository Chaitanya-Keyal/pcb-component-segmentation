#!/usr/bin/env bash
# Standalone inference for Exercise 1. Runs exactly one Python file.
#
#   ./run_classification.sh [images_root] [annotations_json] [out_dir] [options]
#
# With no arguments it runs on the official test split. Options after the three paths go
# to inference_classification.py, e.g. --threshold 0.5, --classes R,C,U, --no-eval, --device cpu.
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
OUT="${3:-$HERE/results/classification}"
CKPT="${CSF425_CLS_CKPT:-$HERE/checkpoints/best_classification.ckpt}"
DEVICE="${CSF425_DEVICE:-cuda}"

shift $(( $# < 3 ? $# : 3 ))

echo "python      : $("$PYTHON" -V 2>&1)"
echo "checkpoint  : $CKPT"
echo "images      : $IMAGES"
echo "annotations : $ANNOTATIONS"
echo "out         : $OUT"

exec "$PYTHON" "$HERE/inference_classification.py" \
    --checkpoint "$CKPT" \
    --images "$IMAGES" \
    --annotations "$ANNOTATIONS" \
    --out "$OUT" \
    --device "$DEVICE" "$@"
