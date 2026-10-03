"""Whole-board prediction: cut the board into tiles, predict each, stitch the pieces.

Validation, test and the standalone inference script all go through predict_board, so
every reported number comes from the same path. Tiles are cut from the board image on
the fly, so no part of a board is skipped (training drops most empty tiles; this must not).
"""

import torch

from src.data.tiles import cut_tile, tile_grid
from src.segmentation.stitch import piece, stitch, to_rle


@torch.no_grad()
def predict_board(model, image, tile, overlap, merge_iou, batch_size=4):
    """Stitched instances (Pieces) for an H x W x 3 uint8 RGB board image."""
    model.eval()
    device = next(model.parameters()).device
    height, width = image.shape[:2]
    starts = tile_grid(width, height, tile, overlap)
    pieces = []
    for i in range(0, len(starts), batch_size):
        batch = starts[i : i + batch_size]
        tiles = [
            torch.tensor(cut_tile(image, x0, y0, tile)).permute(2, 0, 1).to(device)
            for x0, y0 in batch
        ]
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            outputs = model([t.float() / 255 for t in tiles])
        for (x0, y0), out in zip(batch, outputs, strict=True):
            masks = (out["masks"][:, 0] > 0.5).cpu().numpy()
            for mask, label, score in zip(
                masks, out["labels"].tolist(), out["scores"].tolist(), strict=True
            ):
                p = piece(mask, label, score, x0, y0, tile, width, height)
                if p is not None:
                    pieces.append(p)
    return stitch(pieces, merge_iou)


def to_coco(pieces, image_id, height, width):
    """Stitched instances as COCO result dicts, the format pycocotools scores."""
    return [
        {
            "image_id": image_id,
            "category_id": p.label,
            "segmentation": to_rle(p, height, width),
            "score": p.score,
        }
        for p in pieces
    ]
