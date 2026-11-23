#!/usr/bin/env bash
# Question 2: the frozen model's instance segmentation of PCB photos. Runs exactly one Python
# file, inference_instance.py, which imports nothing from src/.
#
#   ./run_instance.sh [photos] [checkpoint] [out_dir] [-gradcam] [options]
#
# With no arguments it runs on the sample photos in samples/ with checkpoints/best_instance.ckpt
# and writes to results/instance/. photos is a photo or a folder of photos (the whole DSLR set:
# data/raw/pcb_dslr); give "" to keep a default. -gradcam also writes each board's Grad-CAM map.
# Options go to inference_instance.py, e.g. --device cpu or --layer <module name>.
set -euo pipefail

TASK=instance
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The project environment (uv sync) if there is one, else python3 from PATH.
if [ -x "$HERE/.venv/bin/python" ]; then DEFAULT_PYTHON="$HERE/.venv/bin/python"; else DEFAULT_PYTHON=python3; fi
PYTHON="${CSF425_PYTHON:-$DEFAULT_PYTHON}"

paths=() options=() gradcam=()
for arg in "$@"; do
  case "$arg" in
    # also the PDF's spelling, with an en dash
    -gradcam | --gradcam | $'\xe2\x80\x93gradcam') gradcam=(--gradcam) ;;
    -*) options+=("$arg") ;;
    *) if [ ${#options[@]} -eq 0 ] && [ ${#paths[@]} -lt 3 ]; then paths+=("$arg"); else options+=("$arg"); fi ;;
  esac
done
PHOTOS="${paths[0]:-$HERE/samples}"
CKPT="${paths[1]:-$HERE/checkpoints/best_$TASK.ckpt}"
OUT="${paths[2]:-$HERE/results/$TASK}"

echo "python     : $("$PYTHON" -V 2>&1)"
echo "photos     : $PHOTOS"
echo "checkpoint : $CKPT"
echo "out        : $OUT"
exec "$PYTHON" "$HERE/inference_$TASK.py" --input "$PHOTOS" --checkpoint "$CKPT" --out "$OUT" \
  ${gradcam[@]+"${gradcam[@]}"} ${options[@]+"${options[@]}"}
