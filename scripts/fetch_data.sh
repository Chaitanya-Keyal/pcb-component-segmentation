#!/usr/bin/env bash
# Fetch the GraphPCB release into data/raw (untracked).
#
# The GitHub repo has only the *.pt graph tensors used by GraphPCB's own
# node-classification baselines. The images and annotations that Exercises 1 and 2
# need are in the Kaggle release, so this pulls both.
#
# The Kaggle step needs an API token at ~/.kaggle/ (Kaggle > Settings > API).
#
#   ./scripts/fetch_data.sh [--graphs-only]
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW="$HERE/data/raw"
mkdir -p "$RAW"

echo "==> GraphPCB graph tensors and reference code (GitHub)"
if [[ -d "$RAW/GraphPCB/.git" ]]; then
    git -C "$RAW/GraphPCB" pull --ff-only
else
    git clone --depth 1 https://github.com/BlueSkyLT/GraphPCB.git "$RAW/GraphPCB"
fi

if [[ "${1:-}" == "--graphs-only" ]]; then
    echo "==> done"
    exit 0
fi

echo "==> GraphPCB images and masks (Kaggle: irislan/graphpcb, about 6 GB)"
if ! command -v kaggle >/dev/null 2>&1; then
    echo "ERROR: the kaggle CLI is not installed. Run: uv sync --group data" >&2
    exit 1
fi
mkdir -p "$RAW/graphpcb"
kaggle datasets download -d irislan/graphpcb -p "$RAW/graphpcb" --unzip

echo "==> raw data ready under $RAW"
du -sh "$RAW"/* 2>/dev/null || true
