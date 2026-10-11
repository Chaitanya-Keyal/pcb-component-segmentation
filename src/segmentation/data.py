"""Training tiles as Mask R-CNN inputs: an image and a target of boxes, labels and masks.

box_only_supervision (config.yml) decides what Graph-W's box-only instances contribute:
    both_mask_loss_gated  box and class, with the mask marked UNKNOWN (see model.py)
    both_naive            box and class, with the box rectangle used as the mask
    graph_f_only          nothing: Graph-W tiles are left out
With repeat_threshold, tiles holding rare classes are drawn more often (repeat_factors); with
class_weight, rare classes weigh more in the class loss instead (class_weight).
"""

import collections
import json
import math
import pathlib

import torch
from torchvision.io import decode_image

from src.common.masks import decode
from src.common.taxonomy import NUM_CLASSES
from src.segmentation.model import UNKNOWN

MODES = ("both_mask_loss_gated", "both_naive", "graph_f_only")


class Tiles(torch.utils.data.Dataset):
    def __init__(self, root, keep, mode, augment=False, colour=False):
        """keep(board name) says which boards' tiles to use. augment: flips and turns;
        colour: also brightness and contrast."""
        if mode not in MODES:
            raise ValueError(f"box_only_supervision must be one of {MODES}")
        self.root, self.mode, self.augment = pathlib.Path(root), mode, augment
        self.colour = colour
        doc = json.loads((self.root / "annotations.json").read_text())
        self.tiles = [
            im
            for im in doc["images"]
            if keep(im["board"])
            and (mode != "graph_f_only" or im["source"] == "Graph-F")
        ]
        self.anns = {im["id"]: [] for im in self.tiles}
        for a in doc["annotations"]:
            if a["image_id"] in self.anns:
                self.anns[a["image_id"]].append(a)

    def __len__(self):
        return len(self.tiles)

    def class_weight(self, power):
        """Class-loss weights, background first: each class n ** -power over its n training
        instances, scaled so the instances average 1, and 1 for the background (Model 1 has no
        background, so its weights average 1 over the classes instead). The parts therefore
        weigh as much against the background as before; only their mix changes."""
        counts = torch.zeros(NUM_CLASSES + 1)
        for anns in self.anns.values():
            for a in anns:
                counts[a["category_id"]] += 1
        weight = torch.where(counts > 0, counts.clamp(min=1) ** -power, 0.0)
        weight *= counts.sum() / (weight * counts).sum()
        weight[0] = 1.0
        return weight

    def repeat_factors(self, threshold):
        """Repeat-factor sampling weights (Gupta et al., LVIS, 2019), one per tile.

        A class present on a fraction f of the tiles gets r = max(1, sqrt(threshold / f)),
        so classes rarer than the threshold are drawn more often; a tile gets the largest
        r of its classes, and 1 if it has none.
        """
        classes = [{a["category_id"] for a in self.anns[t["id"]]} for t in self.tiles]
        tiles_with = collections.Counter(c for cs in classes for c in cs)
        r = {
            c: max(1.0, math.sqrt(threshold * len(self.tiles) / n))
            for c, n in tiles_with.items()
        }
        return torch.tensor([max((r[c] for c in cs), default=1.0) for cs in classes])

    def __getitem__(self, i):
        tile = self.tiles[i]
        image = decode_image(str(self.root / tile["file_name"]))
        size = image.shape[-1]
        anns = self.anns[tile["id"]]
        masks = torch.zeros((len(anns), size, size), dtype=torch.uint8)
        for k, a in enumerate(anns):
            if a["has_true_mask"] or self.mode == "both_naive":
                masks[k] = torch.from_numpy(decode(a["segmentation"]))
            else:
                masks[k] = UNKNOWN
        boxes = torch.tensor(
            [[x, y, x + w, y + h] for x, y, w, h in (a["bbox"] for a in anns)],
            dtype=torch.float32,
        ).reshape(-1, 4)
        labels = torch.tensor([a["category_id"] for a in anns], dtype=torch.int64)
        if self.augment:
            image, masks, boxes = flip_rotate(image, masks, boxes, size)
        target = {"boxes": boxes, "labels": labels, "masks": masks}
        image = image.float() / 255
        return (brightness_contrast(image) if self.colour else image), target


def brightness_contrast(image):
    """Brightness and contrast each scaled by a random factor in [0.8, 1.2], as Model 1 does
    per crop: the same board can be photographed brighter or flatter, and Graph-F's colour
    processing changes both."""
    brightness = 1 + 0.2 * (2 * torch.rand(()) - 1)
    contrast = 1 + 0.2 * (2 * torch.rand(()) - 1)
    mean = image.mean()
    return (((image - mean) * contrast + mean) * brightness).clamp(0, 1)


def flip_rotate(image, masks, boxes, size):
    """One of the 8 flips and right-angle turns of a square tile, applied to everything.

    Boxes are moved with the same map as the pixels: a horizontal flip sends x to
    size - x, and a quarter turn sends (x, y) to (y, size - x).
    """
    # torch's generator, not numpy's: DataLoader workers get distinct torch seeds.
    if torch.rand(()) < 0.5:
        image, masks = image.flip(-1), masks.flip(-1)
        boxes = torch.stack(
            [size - boxes[:, 2], boxes[:, 1], size - boxes[:, 0], boxes[:, 3]], 1
        )
    for _ in range(int(torch.randint(4, ()))):
        image, masks = image.rot90(1, (-2, -1)), masks.rot90(1, (-2, -1))
        boxes = torch.stack(
            [boxes[:, 1], size - boxes[:, 2], boxes[:, 3], size - boxes[:, 0]], 1
        )
    return image.contiguous(), masks.contiguous(), boxes


def collate(batch):
    return tuple(zip(*batch, strict=True))
