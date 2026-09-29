#!/usr/bin/env bash
# Download the ImageNet weights of the three pretrained Exercise 1 models (about 191 MB) into
# torch's cache, where torchvision finds them without going online. GPU nodes may have no
# internet, so on the HPC run this once on the login node.
set -euo pipefail
dir="${TORCH_HOME:-$HOME/.cache/torch}/hub/checkpoints"
mkdir -p "$dir"
for f in mobilenet_v3_small-047dcff4.pth regnet_y_400mf-e6988f5f.pth efficientnet_b0_rwightman-7f5810bc.pth efficientnet_b2_rwightman-c35c1473.pth convnext_tiny-983f1562.pth; do
  [ -f "$dir/$f" ] || curl -fsSL -o "$dir/$f" "https://download.pytorch.org/models/$f"
done
