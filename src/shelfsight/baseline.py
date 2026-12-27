"""A detector without a network, for comparison.

It learns from drawn shelves which product a colour usually belongs to. A photo becomes a map of products, connected
areas become boxes, and an area that is too wide for its product is divided into equal parts.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage

from shelfsight.inference.detector import Detection
from shelfsight.shelves import PRODUCTS, make_shelf

LEVELS = 12
CELL = 4  # pixels
FIRST_SEED = 20_000_000


class ColourBaseline:
    def __init__(self, table: np.ndarray) -> None:
        self.table = table  # colour bin x (products + background): share

    @classmethod
    def learn(cls, photos: int = 60) -> ColourBaseline:
        counts = np.full((LEVELS**3, len(PRODUCTS) + 1), 0.05)
        for k in range(photos):
            shelf = make_shelf(FIRST_SEED + k, 640, 448)
            bins = _bins(shelf.image)
            label = np.full(bins.shape, len(PRODUCTS))
            for item in shelf.items:
                x1, y1, x2, y2 = (round(v / CELL) for v in item.box)
                label[y1:y2, x1:x2] = item.category
            np.add.at(counts, (bins.ravel(), label.ravel()), 1)
        return cls(counts / counts.sum(1, keepdims=True))

    def predict_source(self, source: Image.Image) -> list[Detection]:
        share = self.table[_bins(source)]
        share = ndimage.uniform_filter(share, (5, 5, 0))
        winner = share.argmax(2)
        out = []
        for kind, product in enumerate(PRODUCTS):
            areas, _ = ndimage.label(winner == kind)
            for number, spot in enumerate(ndimage.find_objects(areas), 1):
                h, w = (s.stop - s.start for s in spot)
                if h < 4 or w < 2:
                    continue
                inside = areas[spot] == number
                score = float((share[spot][..., kind] * inside).mean())
                parts = max(1, round(w / (h * product.aspect)))
                for i in range(parts):
                    left, width = spot[1].start + i * w / parts, w / parts
                    box = (left * CELL, spot[0].start * CELL, (left + width) * CELL, spot[0].stop * CELL)
                    out.append(Detection(tuple(float(v) for v in box), min(1.0, score), kind, product.name))
        return out


def _bins(image: Image.Image) -> np.ndarray:
    small = image.convert("RGB").resize(
        (max(1, image.width // CELL), max(1, image.height // CELL)), Image.Resampling.BOX
    )
    q = np.asarray(small, int)
    # colour without brightness, and brightness: a dark photo keeps its colours
    bright = q.max(2, keepdims=True)
    chroma = (q * (LEVELS - 1) // np.maximum(bright, 1)).astype(int)
    low = chroma.min(2)
    first, second = chroma[..., 0] - chroma[..., 2], chroma[..., 1] - chroma[..., 2]
    hue = (first + LEVELS - 1) * (2 * LEVELS - 1) + second + LEVELS - 1
    return np.minimum(hue * 3 + np.clip(low // 4, 0, 2), LEVELS**3 - 1)
