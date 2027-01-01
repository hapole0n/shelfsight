"""The small network behind the same interface as the YOLO detector of the first version."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from shelfsight.inference.detector import Detection
from shelfsight.inference.ensemble import merge_same_class_detections
from shelfsight.inference.tiled_inference import TileSettings, predict_joined
from shelfsight.net.model import decode
from shelfsight.net.train import load_weights
from shelfsight.shelves import PRODUCTS

PRODUCT_HEIGHT = 32.0  # pixels: the network works best near this size, see `sweep` in study.py
WEIGHTS = Path(__file__).with_name("tiny.npz")
TILES = TileSettings(slice_width=256, slice_height=256, overlap_width_ratio=0.25, overlap_height_ratio=0.25)


class TinyDetector:
    def __init__(self, weights: Path = WEIGHTS, threshold: float = 0.1, limit: int = 800) -> None:
        self.net = load_weights(Path(weights))
        self.threshold, self.limit = threshold, limit

    def predict_source(self, source: Image.Image) -> list[Detection]:
        """One pass over the picture as it is. The sides are filled up to a multiple of 16 pixels."""
        width, height = source.size
        pixels = np.asarray(source.convert("RGB"), np.float32) / 255
        pixels = np.pad(pixels, ((0, -height % 16), (0, -width % 16), (0, 0)), mode="edge")
        with torch.inference_mode():
            heat, size = self.net(torch.from_numpy(pixels).permute(2, 0, 1)[None])
            boxes, scores, classes = decode(heat[0], size[0], self.threshold, self.limit)
        boxes = boxes.numpy().clip(0, [width, height, width, height])
        return merge_same_class_detections(
            [
                Detection(tuple(float(v) for v in box), float(score), int(kind), PRODUCTS[int(kind)].name)
                for box, score, kind in zip(boxes, scores, classes, strict=True)
                if box[2] - box[0] > 1 and box[3] - box[1] > 1
            ],
            0.5,
        )

    def predict_reduced(self, image: Image.Image, longest: int) -> list[Detection]:
        """The whole photo at once, first made smaller, as a detector with a fixed input does it."""
        return self.on_smaller(image, longest / max(image.size), self.predict_source)

    def predict_tiles(self, image: Image.Image, settings: TileSettings = TILES) -> list[Detection]:
        """Tiles of the photo at its full size."""
        return predict_joined(self, image, settings)

    def predict(self, image: Image.Image, settings: TileSettings = TILES) -> list[Detection]:
        """The usual way: the photo is reduced until its products have the height that the network likes, then tiles."""
        return self.on_smaller(image, self.scale_for(image), lambda small: predict_joined(self, small, settings))

    def scale_for(self, image: Image.Image, wanted: float = PRODUCT_HEIGHT) -> float:
        """A quick look at small copies of the photo gives the usual height of a product. Photos are never enlarged."""
        for longest in (384, 768):
            heights = [d.xyxy[3] - d.xyxy[1] for d in self.predict_reduced(image, longest) if d.score >= 0.3]
            if len(heights) >= 8:
                return float(np.clip(wanted / np.median(heights), 256 / max(image.size), 1.0))
        return 1.0

    @staticmethod
    def on_smaller(image: Image.Image, scale: float, look: Callable[[Image.Image], list[Detection]]) -> list[Detection]:
        if scale >= 1:
            return look(image)
        small = reduce(image, scale)
        sx, sy = image.width / small.width, image.height / small.height
        return [replace(d, xyxy=(d.xyxy[0] * sx, d.xyxy[1] * sy, d.xyxy[2] * sx, d.xyxy[3] * sy)) for d in look(small)]


def reduce(image: Image.Image, scale: float) -> Image.Image:
    size = (round(image.width * scale), round(image.height * scale))
    return image.resize(size, Image.Resampling.BOX if scale < 0.5 else Image.Resampling.HAMMING)
