#!/usr/bin/env bash
# Download the pretrained weights (about 370 MB): ImageNet for the Exercise 1 models, COCO for
# Exercise 2's Mask R-CNN v2. They go into torch's cache, where torchvision finds them without
# going online. GPU nodes may have no internet, so on the HPC run this once on the login node.
set -euo pipefail
dir="${TORCH_HOME:-$HOME/.cache/torch}/hub/checkpoints"
mkdir -p "$dir"
files=(
  mobilenet_v3_small-047dcff4.pth
  regnet_y_400mf-e6988f5f.pth
  efficientnet_b0_rwightman-7f5810bc.pth
  efficientnet_b2_rwightman-c35c1473.pth
  convnext_tiny-983f1562.pth
  maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth
)
for f in "${files[@]}"; do
  [ -f "$dir/$f" ] || curl -fsSL -o "$dir/$f" "https://download.pytorch.org/models/$f"
done
