#!/usr/bin/env bash
# Fetch the GraphPCB release into data/raw/ (untracked).
#
# The GitHub repo (BlueSkyLT/GraphPCB) ships only the *.pt graph tensors used for node
# classification. The source IMAGES AND MASKS - which is what Exercises 1 and 2 need -
# are in the Kaggle release. This script pulls both.
#
# Prerequisite for the Kaggle part: a Kaggle API token at ~/.kaggle/kaggle.json
#   (Kaggle -> Settings -> API -> Create New Token), then: chmod 600 ~/.kaggle/kaggle.json
#
#   ./scripts/fetch_data.sh [--graphs-only]
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW="$HERE/data/raw"
mkdir -p "$RAW"

echo "==> [1/2] GraphPCB graph tensors + reference code (GitHub)"
if [[ -d "$RAW/GraphPCB/.git" ]]; then
    git -C "$RAW/GraphPCB" pull --ff-only
else
    git clone --depth 1 https://github.com/BlueSkyLT/GraphPCB.git "$RAW/GraphPCB"
fi

if [[ "${1:-}" == "--graphs-only" ]]; then
    echo "==> done (graphs only)"
    exit 0
fi

echo "==> [2/2] GraphPCB images + masks (Kaggle: irislan/graphpcb)"
if ! command -v kaggle >/dev/null 2>&1; then
    echo "ERROR: the 'kaggle' CLI is not installed.  pip install kaggle" >&2
    exit 1
fi
if [[ ! -f "${KAGGLE_CONFIG_DIR:-$HOME/.kaggle}/kaggle.json" ]]; then
    echo "ERROR: no Kaggle API token found. See the header of this script." >&2
    exit 1
fi
mkdir -p "$RAW/graphpcb"
kaggle datasets download -d irislan/graphpcb -p "$RAW/graphpcb" --unzip

echo "==> raw data ready under $RAW"
du -sh "$RAW"/* 2>/dev/null || true
