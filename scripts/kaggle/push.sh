#!/usr/bin/env bash
# Run scripts/kaggle/jobs.txt on your own Kaggle account's GPU (T4). Uploads the committed code
# (git archive of HEAD) as a private dataset, then starts the kernel. Needs the kaggle CLI with
# your own token.
#   ./scripts/kaggle/push.sh <kaggle-username>
#   kaggle kernels status <kaggle-username>/csf425-g04-cls
#   kaggle kernels output <kaggle-username>/csf425-g04-cls -p kaggle_out
set -euo pipefail
user=$1
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
mkdir "$tmp/code" "$tmp/kernel"

git archive --format=tar.gz -o "$tmp/code/repo.tar.gz" HEAD
cat > "$tmp/code/dataset-metadata.json" <<JSON
{"title": "csf425-g04-code", "id": "$user/csf425-g04-code", "licenses": [{"name": "other"}]}
JSON
kaggle datasets version -p "$tmp/code" -m "$(git rev-parse --short HEAD)" -q ||
  kaggle datasets create -p "$tmp/code" -q
until kaggle datasets status "$user/csf425-g04-code" | grep -qi ready; do sleep 10; done

cp scripts/kaggle/kernel.py "$tmp/kernel/"
cat > "$tmp/kernel/kernel-metadata.json" <<JSON
{
  "id": "$user/csf425-g04-cls",
  "title": "csf425-g04-cls",
  "code_file": "kernel.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": true,
  "machine_shape": "NvidiaTeslaT4",
  "dataset_sources": ["irislan/graphpcb", "$user/csf425-g04-code"]
}
JSON
kaggle kernels push -p "$tmp/kernel"
