#!/usr/bin/env bash
# Download the GraphPCB images and annotations (Kaggle: irislan/graphpcb, about 6 GB)
# into data/raw/graphpcb. Needs a Kaggle API token, in ~/.kaggle/ or KAGGLE_API_TOKEN.
#
#   uv sync --group data && uv run ./scripts/fetch_data.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw/graphpcb
kaggle datasets download -d irislan/graphpcb -p data/raw/graphpcb --unzip
