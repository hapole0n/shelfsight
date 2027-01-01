"""A detector without mistakes, to test the way around the network alone."""

from __future__ import annotations

import numpy as np

from shelfsight.inference.detector import Detection
from shelfsight.inference.tiled_inference import Tile, TileSettings, generate_tiles, offset_detection_to_image


def perfect_pieces(
    boxes: np.ndarray, classes: np.ndarray, settings: TileSettings, width: int, height: int
) -> list[tuple[Tile, list[Detection]]]:
    """What a detector without mistakes says about every tile: each box cut at the border of the tile."""
    pieces = []
    for number, tile in enumerate(generate_tiles(width, height, settings)):
        view = np.array([tile.left, tile.top, tile.right, tile.bottom], float)
        found = []
        for k, (box, kind) in enumerate(zip(boxes, classes, strict=True)):
            low, high = np.maximum(box[:2], view[:2]), np.minimum(box[2:], view[2:])
            if (high - low).min() < 5 or (high - low).prod() < 0.05 * (box[2:] - box[:2]).prod():
                continue
            own = (*(low - view[:2]), *(high - view[:2]))
            score = 0.5 + ((number * 7 + k) % 40) / 100
            found.append(offset_detection_to_image(Detection(own, score, int(kind)), tile, width, height))
        pieces.append((tile, found))
    return pieces
