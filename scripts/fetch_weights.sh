#!/usr/bin/env bash
# Download the pretrained weights into torch's cache, where the code finds them without going
# online:
# - Assignment I (about 370 MB, torchvision): ImageNet weights for the Exercise 1 models and the
#   COCO Mask R-CNN v2.
# - Assignment II (about 2.9 GB): SAM ViT-H, the COCO Mask2Former (Swin-T) whose decoder seeds
#   ours, two small ImageNet backbones from timm, and YOLO26-L (COCO) for our copy of the
#   grading teacher (scripts/a2_teacher.py; YOLO26-N is what its library tests mixed precision
#   with).
# On the HPC this runs inside scripts/slurm/fetch_data.sh, since the cluster does not allow large
# downloads on the login node.
set -euo pipefail
dir="${TORCH_HOME:-$HOME/.cache/torch}/hub/checkpoints"
mkdir -p "$dir"
tv=https://download.pytorch.org/models
hf=https://huggingface.co
weights=(
  "mobilenet_v3_small-047dcff4.pth $tv/mobilenet_v3_small-047dcff4.pth"
  "regnet_y_400mf-e6988f5f.pth $tv/regnet_y_400mf-e6988f5f.pth"
  "efficientnet_b0_rwightman-7f5810bc.pth $tv/efficientnet_b0_rwightman-7f5810bc.pth"
  "efficientnet_b2_rwightman-c35c1473.pth $tv/efficientnet_b2_rwightman-c35c1473.pth"
  "convnext_tiny-983f1562.pth $tv/convnext_tiny-983f1562.pth"
  "maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth $tv/maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth"
  "sam_vit_h_4b8939.pth https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
  "mask2former_swin_tiny_coco_instance.safetensors $hf/facebook/mask2former-swin-tiny-coco-instance/resolve/main/model.safetensors"
  "efficientnet_b0.ra_in1k.safetensors $hf/timm/efficientnet_b0.ra_in1k/resolve/main/model.safetensors"
  "convnext_atto.d2_in1k.safetensors $hf/timm/convnext_atto.d2_in1k/resolve/main/model.safetensors"
  "yolo26l.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26l.pt"
  "yolo26n.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt"
)
for w in "${weights[@]}"; do
  read -r name url <<<"$w"
  if [ ! -f "$dir/$name" ]; then
    curl -fsSL --retry 5 -o "$dir/$name.part" "$url"
    mv "$dir/$name.part" "$dir/$name"
  fi
done
