"""Training and validation tiles for the Mask2Former: an image and, per component, its class and
mask.

The tiles are Assignment I's (1024 px, cut from the boards with 256 px overlap; see
scripts/build_tiles.py). Masks come at half the tile's resolution (512 px), area-averaged, so a
mask pixel holds the fraction of it the component covers: the loss never needs more (it works at
1/4 or 1/2 resolution), and half-resolution masks keep the loading fast.

Training augments every tile (augment):
- scale: zoomed by a factor drawn log-uniformly from scale_range, then cropped back to 1024 px or
  padded, so components are seen at sizes far from the ones in the source photos (the DSLR
  photos' scale differs from the sources'). Large-scale jitter is part of Mask2Former's own
  training recipe. The padding is a random backdrop 4 times in 5 (backdrop()), black otherwise:
  the DSLR photos show boards lying on a surface (the dataset ships whole-board masks for that
  reason), the teacher's quality control removes whatever it detects off the board (Sec. 3, T3),
  and the source images hardly ever show anything but board.
- resolution: half the tiles are shrunk by a factor drawn uniformly in [1, 4], then enlarged
  back, so they hold the detail of a coarser photo. The DSLR photos have about 8.7 px/mm (220
  ppi) against roughly 25-40 px/mm in the source photos, and are enlarged about 3x at inference
  (src/instance/infer.py), so their components look like this: the right size, less detail.
- one of the 8 flips and right-angle turns
- colour: brightness, contrast and saturation +-30%, hue +-0.05 (solder masks come in many
  colours), and a slight Gaussian blur on 20% of tiles (focus and resampling differ by camera).
  This one runs on the GPU, per batch (colour()), since on the CPU it took 3/4 of the loading time.
"""

import collections
import json
import math
import pathlib

import cv2
import numpy as np
import torch
from torchvision.transforms.v2 import functional as TF

from src.common.masks import decode

TILE = 1024
TARGET = 512  # mask resolution handed to the loss
MIN_TARGET_AREA = 4.0  # a component smaller than this after zooming (in 512 px pixels) is dropped


class Tiles(torch.utils.data.Dataset):
    def __init__(self, root, annotations, keep, augment=False, scale_range=(0.5, 2.0), degrade=0.5):
        """root: tile folder; annotations: its COCO file (masks per tile); keep(board name) says
        which boards' tiles to use; degrade: the share of training tiles given less detail."""
        self.root, self.augment, self.degrade = pathlib.Path(root), augment, degrade
        self.log_scale = (math.log(scale_range[0]), math.log(scale_range[1]))
        doc = json.loads((self.root / annotations).read_text())
        self.tiles = [im for im in doc["images"] if keep(im["board"])]
        self.anns = {im["id"]: [] for im in self.tiles}
        for a in doc["annotations"]:
            if a["image_id"] in self.anns:
                self.anns[a["image_id"]].append(a)

    def __len__(self):
        return len(self.tiles)

    def repeat_factors(self, threshold):
        """Repeat-factor sampling weights (Gupta et al., LVIS, 2019), one per tile: a class on a
        fraction f of the tiles gets r = max(1, sqrt(threshold / f)), and a tile the largest r of
        its classes, so tiles with rare classes are drawn more often."""
        classes = [{a["category_id"] for a in self.anns[t["id"]]} for t in self.tiles]
        tiles_with = collections.Counter(c for cs in classes for c in cs)
        r = {c: max(1.0, math.sqrt(threshold * len(self.tiles) / n)) for c, n in tiles_with.items()}
        return torch.tensor([max((r[c] for c in cs), default=1.0) for cs in classes])

    def __getitem__(self, i):
        tile = self.tiles[i]
        image = cv2.cvtColor(cv2.imread(str(self.root / tile["file_name"])), cv2.COLOR_BGR2RGB)
        if self.augment:
            zoom = math.exp(np.random.uniform(*self.log_scale))
            image, place = zoom_tile(image, zoom)
            if np.random.rand() < self.degrade:
                image = coarsen(image, np.random.uniform(1, 4))
        else:
            zoom, place = 1.0, (0, 0, 0, 0)
        labels, masks = [], torch.zeros(len(self.anns[tile["id"]]), TARGET, TARGET)
        for a in self.anns[tile["id"]]:
            placed = place_mask(decode(a["segmentation"]), a["bbox"], zoom, place)
            if placed is not None and placed[2].sum() >= MIN_TARGET_AREA:
                x, y, patch = placed
                masks[len(labels), y : y + patch.shape[0], x : x + patch.shape[1]] = (
                    torch.from_numpy(patch)
                )
                labels.append(a["category_id"] - 1)
        image, masks = torch.from_numpy(image).permute(2, 0, 1), masks[: len(labels)]
        if self.augment:
            image, masks = flip_turn(image, masks)
        return image, {"labels": torch.tensor(labels, dtype=torch.int64), "masks": masks.half()}


def zoom_tile(image, zoom):
    """The tile zoomed by `zoom` into a TILE x TILE frame: a random window of a zoomed-in tile,
    or the zoomed-out tile at a random place on black. Returns the frame and the placement
    (x, y of the window in the tile; x, y of the tile in the frame), in tile pixels."""
    if zoom >= 1:
        w = round(TILE / zoom)
        x, y = np.random.randint(0, TILE - w + 1, size=2)
        crop = image[y : y + w, x : x + w]
        return cv2.resize(crop, (TILE, TILE), interpolation=cv2.INTER_LINEAR), (x, y, 0, 0)
    n = round(TILE * zoom)
    ox, oy = np.random.randint(0, TILE - n + 1, size=2)
    frame = backdrop() if np.random.rand() < 0.8 else np.zeros_like(image)
    frame[oy : oy + n, ox : ox + n] = cv2.resize(image, (n, n), interpolation=cv2.INTER_AREA)
    return frame, (0, 0, ox, oy)


def backdrop():
    """A random surface with no components on it: one colour (dark more often than light) with
    soft blotches and fine noise."""
    colour = np.random.uniform(0, 255, 3) * np.random.uniform(0, 1) ** 2
    blotches = np.random.normal(0, np.random.uniform(0, 25), (16, 16)).astype(np.float32)
    blotches = cv2.resize(blotches, (TILE, TILE), interpolation=cv2.INTER_CUBIC)[..., None]
    noise = np.random.normal(0, np.random.uniform(0, 8), (TILE, TILE, 3)).astype(np.float32)
    return np.clip(colour + blotches + noise, 0, 255).astype(np.uint8)


def coarsen(image, factor):
    """The image with the detail of one `factor` times coarser: shrunk, then enlarged back."""
    size = image.shape[1::-1]
    small = cv2.resize(
        image, (round(size[0] / factor), round(size[1] / factor)), interpolation=cv2.INTER_AREA
    )
    return cv2.resize(small, size, interpolation=cv2.INTER_LINEAR)


def place_mask(mask, bbox, zoom, place):
    """A tile mask moved and zoomed as zoom_tile moved the image, at TARGET resolution:
    (x, y, patch) with patch the component's area-averaged footprint at (x, y), or None if it
    left the frame. Only its box is resampled, at full resolution, then averaged over exact
    2 x 2 blocks, so a small part keeps its true area (rounding its corners at half resolution
    would grow a 10 px part by up to 40%)."""
    x, y, ox, oy = place
    window = round(TILE / zoom) if zoom >= 1 else TILE
    bx, by, bw, bh = bbox
    x0, y0 = max(bx, x), max(by, y)
    x1, y1 = min(bx + bw, x + window), min(by + bh, y + window)
    if x0 >= x1 or y0 >= y1:
        return None
    # The box's corners in the frame, in full-resolution pixels.
    fx0, fx1 = (round((v - x) * zoom + ox) for v in (x0, x1))
    fy0, fy1 = (round((v - y) * zoom + oy) for v in (y0, y1))
    fx1, fy1 = min(fx1, TILE), min(fy1, TILE)
    if fx0 >= fx1 or fy0 >= fy1:
        return None
    patch = mask[y0:y1, x0:x1].astype(np.float32)
    if patch.shape != (fy1 - fy0, fx1 - fx0):
        shrink = zoom < 1
        patch = cv2.resize(
            patch,
            (fx1 - fx0, fy1 - fy0),
            interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR,
        )
    # Pad to even corners, then average 2 x 2 blocks.
    ex0, ey0 = fx0 - fx0 % 2, fy0 - fy0 % 2
    ex1, ey1 = fx1 + fx1 % 2, fy1 + fy1 % 2
    buf = np.zeros((ey1 - ey0, ex1 - ex0), dtype=np.float32)
    buf[fy0 - ey0 : fy1 - ey0, fx0 - ex0 : fx1 - ex0] = patch
    small = buf.reshape(buf.shape[0] // 2, 2, buf.shape[1] // 2, 2).mean(axis=(1, 3))
    return ex0 // 2, ey0 // 2, small


def flip_turn(image, masks):
    """One of the 8 flips and right-angle turns, the same for the image and its masks."""
    if torch.rand(()) < 0.5:
        image, masks = image.flip(-1), masks.flip(-1)
    k = int(torch.randint(4, ()))
    return image.rot90(k, (-2, -1)).contiguous(), masks.rot90(k, (-2, -1)).contiguous()


def colour(images):
    """Random brightness, contrast, saturation and hue per image of a float batch in [0, 1] on
    the GPU, then a slight blur on 20% of them."""
    out = []
    for image in images:
        for adjust, low, high in (
            (TF.adjust_brightness, 0.7, 1.3),
            (TF.adjust_contrast, 0.7, 1.3),
            (TF.adjust_saturation, 0.7, 1.3),
            (TF.adjust_hue, -0.05, 0.05),
        ):
            image = adjust(image, float(torch.empty(()).uniform_(low, high)))
        if torch.rand(()) < 0.2:
            sigma = float(torch.empty(()).uniform_(0.1, 1.2))
            image = TF.gaussian_blur(image, [5, 5], [sigma, sigma])
        out.append(image)
    return torch.stack(out)


def collate(batch):
    images, targets = zip(*batch, strict=True)
    return torch.stack(images), list(targets)


def worker_seed(worker_id):
    """numpy's generator differs per loading process (torch's already does)."""
    np.random.seed((torch.initial_seed() + worker_id) % 2**32)
