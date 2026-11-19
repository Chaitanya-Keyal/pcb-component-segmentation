"""Training and validation tiles for the Mask2Former: an image and, per component, its class and
mask.

The tiles are Assignment I's (1024 px, cut from the boards with 256 px overlap; see
scripts/build_tiles.py). Training shows the model a `crop` px frame of each (768: a step costs
about half of one on whole tiles, and a component is 40 to 60 px, so the frame still holds
plenty around it); validation tiles are whole. Masks come at half the frame's resolution,
area-averaged, so a mask pixel holds the fraction of it the component covers: the loss never
needs more (it works at 1/4 or 1/2 resolution), and half-resolution masks keep the loading fast.

Training augments every tile (augment). What the DSLR photos are like comes from the
assignment and the dataset's description (boards photographed whole, in 3 to 5 orientations
each, at about 220 ppi, each photo with a whole-board mask) and from looking at a few of the
photos themselves, unlabeled: a board lies at some angle on a dark cloth with dust on it, next
to the edge of a lighter surface, and fills a small part of the frame. No DSLR label, board
mask, IC box, teacher output or prediction went into any of this, and nothing was tuned on DSLR
photos.
- scale: zoomed by a factor drawn log-uniformly from scale_range and placed at random, so
  components are seen at sizes far from the ones in the source photos. Large-scale jitter is
  part of Mask2Former's own training recipe.
- angle: half the tiles are turned by a random angle (rotate), the others by a right angle,
  and half of all are mirrored. The source boards are all photographed square to the frame;
  the DSLR boards lie at any angle.
- surface: where the zoomed, turned tile leaves the frame empty, a random backdrop shows 4
  times in 5 (backdrop()), black otherwise; 1 tile in 20 is backdrop alone. The source images
  hardly ever show anything but board, and the teacher's quality control removes whatever it
  detects off the board (Sec. 3, T3), so the model must find nothing there.
- resolution: half the tiles are shrunk by a factor drawn uniformly in [1, 4], then enlarged
  back, so they hold the detail of a coarser photo. The DSLR photos have about 8.7 px/mm
  against roughly 25-40 px/mm in the source photos, and are enlarged at inference
  (src/instance/infer.py), so their components look like this: the right size, less detail.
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
MIN_TARGET_AREA = 4.0  # a component smaller than this after zooming (in mask pixels) is dropped
BACKDROP_ONLY = 0.05  # share of training tiles that show the backdrop alone
IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
CENTRED = np.mgrid[:TILE, :TILE].astype(np.float32) - TILE / 2  # y and x from the tile's centre


class Tiles(torch.utils.data.Dataset):
    def __init__(
        self,
        root,
        annotations,
        keep,
        augment=False,
        crop=TILE,
        scale_range=(0.5, 2.0),
        rotate=0.5,
        degrade=0.5,
    ):
        """root: tile folder; annotations: its COCO file (masks per tile); keep(board name) says
        which boards' tiles to use. With augment: crop is the frame's side, and rotate and
        degrade the shares of tiles turned by a random angle and given less detail."""
        self.root, self.augment = pathlib.Path(root), augment
        self.frame = crop if augment else TILE
        self.rotate, self.degrade = rotate, degrade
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
        tile, frame = self.tiles[i], self.frame
        if self.augment and np.random.rand() < BACKDROP_ONLY:
            image = torch.from_numpy(backdrop(frame)).permute(2, 0, 1)
            nothing = torch.zeros(0, dtype=torch.int64), torch.zeros(0, frame // 2, frame // 2)
            return image, {"labels": nothing[0], "masks": nothing[1].half()}
        image = cv2.cvtColor(cv2.imread(str(self.root / tile["file_name"])), cv2.COLOR_BGR2RGB)
        to_frame = IDENTITY
        if self.augment:
            zoom = math.exp(np.random.uniform(*self.log_scale))
            free = np.random.rand() < self.rotate
            angle = np.random.uniform(0, 360) if free else 90.0 * np.random.randint(4)
            shrink, warp, to_frame = placement(zoom, angle, np.random.rand() < 0.5, frame)
            image = place_tile(image, shrink, warp, frame)
            if np.random.rand() < self.degrade:
                image = coarsen(image, np.random.uniform(1, 4))
        labels, masks = [], torch.zeros(len(self.anns[tile["id"]]), frame // 2, frame // 2)
        for a in self.anns[tile["id"]]:
            placed = place_mask(decode(a["segmentation"]), a["bbox"], to_frame, frame)
            if placed is not None and placed[2].sum() >= MIN_TARGET_AREA:
                x, y, patch = placed
                masks[len(labels), y : y + patch.shape[0], x : x + patch.shape[1]] = (
                    torch.from_numpy(patch)
                )
                labels.append(a["category_id"] - 1)
        image, masks = torch.from_numpy(image).permute(2, 0, 1), masks[: len(labels)].half()
        return image, {"labels": torch.tensor(labels, dtype=torch.int64), "masks": masks}


def placement(zoom, angle, mirror=False, frame=TILE):
    """Where a tile zoomed by `zoom`, turned by `angle` degrees and perhaps mirrored goes in a
    frame x frame picture, at random: a tile larger than the frame shows a random window, a
    smaller one sits at a random place. Returns (shrink, warp, to_frame): the tile is first
    shrunk by `shrink` (pixels averaged, so a zoomed-out tile does not alias), then moved by the
    2 x 3 matrix `warp`; `to_frame` is the 2 x 3 matrix from tile to frame coordinates the two
    amount to."""
    side = round(TILE * min(zoom, 1.0))  # of the tile after shrinking
    shrink, scale = side / TILE, max(zoom, 1.0)
    reach = frame / (2 * scale)  # half of what the frame shows, in shrunk-tile pixels
    pivot = np.random.uniform(reach, side - reach, 2) if side / 2 > reach else (side / 2,) * 2
    lands = (frame / 2,) * 2
    if side < frame:
        lands = np.random.uniform(side / 2, frame - side / 2, 2)
    warp = cv2.getRotationMatrix2D((float(pivot[0]), float(pivot[1])), angle, scale)
    warp[:, 2] += np.asarray(lands) - np.asarray(pivot)
    if mirror:  # x -> side - 1 - x, before the turn
        warp = compose(warp, np.array([[-1.0, 0.0, side - 1.0], [0.0, 1.0, 0.0]]))
    # cv2.resize keeps pixel centres: x -> shrink * (x + 0.5) - 0.5
    first = np.array([[shrink, 0, (shrink - 1) / 2], [0, shrink, (shrink - 1) / 2]])
    return shrink, warp, compose(warp, first)


def compose(second, first):
    """The 2 x 3 matrix of `first` followed by `second`."""
    return np.hstack(
        [second[:, :2] @ first[:, :2], (second[:, :2] @ first[:, 2] + second[:, 2])[:, None]]
    )


def place_tile(image, shrink, warp, frame=TILE):
    """The tile shrunk and moved as placement() says; the part of the frame it leaves empty
    shows a random backdrop 4 times in 5, black otherwise."""
    if shrink < 1:
        side = round(TILE * shrink)
        image = cv2.resize(image, (side, side), interpolation=cv2.INTER_AREA)
    out = cv2.warpAffine(image, warp, (frame, frame), flags=cv2.INTER_LINEAR)
    covered = cv2.warpAffine(
        np.full(image.shape[:2], 255, np.uint8), warp, (frame, frame), flags=cv2.INTER_NEAREST
    )
    empty = covered == 0
    if empty.any() and np.random.rand() < 0.8:
        out[empty] = backdrop(frame)[empty]
    return out


def backdrop(size=TILE):
    """A random surface with no components on it: one colour (dark more often than light),
    sometimes meeting a second one along a straight edge, with soft blotches, fine noise and
    bright specks, as dust shows on a dark cloth."""

    def shade():
        return np.random.uniform(0, 255, 3) * np.random.uniform(0, 1) ** 2

    def noise(sigma, cells, how):
        grid = np.random.normal(0, sigma, (cells, cells)).astype(np.float32)
        return cv2.resize(grid, (size, size), interpolation=how)[..., None]

    out = np.empty((size, size, 3), np.float32)
    out[:] = shade()
    if np.random.rand() < 0.3:
        turn, offset = np.random.uniform(0, np.pi), np.random.uniform(-size / 2, size / 2)
        y, x = CENTRED[:, :size, :size]
        out[x * np.cos(turn) + y * np.sin(turn) > offset] = shade()
    out += noise(np.random.uniform(0, 25), 16, cv2.INTER_CUBIC)
    out += noise(np.random.uniform(0, 8), size // 2, cv2.INTER_NEAREST)
    out = np.clip(out, 0, 255).astype(np.uint8)
    for _ in range(np.random.randint(0, 200)):
        centre = tuple(int(v) for v in np.random.randint(0, size, 2))
        grey = int(np.random.randint(80, 256))
        cv2.circle(out, centre, int(np.random.randint(1, 4)), (grey, grey, grey), -1)
    return out


def coarsen(image, factor):
    """The image with the detail of one `factor` times coarser: shrunk, then enlarged back."""
    size = image.shape[1::-1]
    small = cv2.resize(
        image, (round(size[0] / factor), round(size[1] / factor)), interpolation=cv2.INTER_AREA
    )
    return cv2.resize(small, size, interpolation=cv2.INTER_LINEAR)


def move_patch(patch, x, y, matrix, width, height, even=False):
    """A mask patch whose top-left pixel is (x, y), moved by the 2 x 3 `matrix` into a
    width x height frame: (x0, y0, the float patch that lands at (x0, y0)), or None if it leaves
    the frame. Only the region the patch lands in is computed; with even, on even corners."""
    h, w = patch.shape
    corners = np.array([[x, y], [x + w - 1, y], [x, y + h - 1], [x + w - 1, y + h - 1]])
    moved = corners @ matrix[:, :2].T + matrix[:, 2]
    # A pixel wider than the corners, for the interpolation.
    x0, y0 = (max(int(v) - 1, 0) for v in np.floor(moved.min(axis=0)))
    x1, y1 = (int(v) + 2 for v in np.ceil(moved.max(axis=0)))
    x1, y1 = min(x1, width), min(y1, height)
    if even:
        x0, y0, x1, y1 = x0 - x0 % 2, y0 - y0 % 2, x1 + x1 % 2, y1 + y1 % 2
    if x0 >= x1 or y0 >= y1:
        return None
    to_region = matrix.copy()
    to_region[:, 2] += matrix[:, :2] @ (x, y) - (x0, y0)
    size = (x1 - x0, y1 - y0)
    return x0, y0, cv2.warpAffine(patch.astype(np.float32), to_region, size, flags=cv2.INTER_LINEAR)


def place_mask(mask, bbox, to_frame, frame=TILE):
    """A tile mask moved as `to_frame` (2 x 3, tile to frame) moved the image, at half the
    frame's resolution: (x, y, patch) with patch the component's area-averaged footprint at
    (x, y), or None if it left the frame. Only its box is resampled, at full resolution, then
    averaged over exact 2 x 2 blocks, so a small part keeps its true area (rounding its corners
    at half resolution would grow a 10 px part by up to 40%)."""
    bx, by, bw, bh = bbox
    patch = mask[by : by + bh, bx : bx + bw]
    moved = move_patch(patch, bx, by, to_frame, frame, frame, even=True)
    if moved is None:
        return None
    x, y, full = moved
    small = full.reshape(full.shape[0] // 2, 2, full.shape[1] // 2, 2).mean(axis=(1, 3))
    return x // 2, y // 2, small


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


def worker_setup(worker_id):
    """For each loading process: its own numpy random stream (torch's already differs), and no
    OpenCV threads, which a process forked after the parent used OpenCV can hang on, and which
    3 processes on 4 CPUs have no use for."""
    np.random.seed((torch.initial_seed() + worker_id) % 2**32)
    cv2.setNumThreads(0)
