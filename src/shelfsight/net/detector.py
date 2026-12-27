"""The small network behind the same interface as the YOLO detector of the first version."""

from __future__ import annotations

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

WEIGHTS = Path(__file__).with_name("tiny.npz")
TILES = TileSettings(slice_width=256, slice_height=256, overlap_width_ratio=0.25, overlap_height_ratio=0.25)


class TinyDetector:
    def __init__(self, weights: Path = WEIGHTS, threshold: float = 0.05, limit: int = 1000) -> None:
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
        k = longest / max(image.size)
        small = image.resize(
            (round(image.width * k), round(image.height * k)),
            Image.Resampling.BOX if k < 0.5 else Image.Resampling.HAMMING,
        )
        sx, sy = image.width / small.width, image.height / small.height
        return [
            Detection(
                (d.xyxy[0] * sx, d.xyxy[1] * sy, d.xyxy[2] * sx, d.xyxy[3] * sy), d.score, d.class_index, d.class_name
            )
            for d in self.predict_source(small)
        ]

    def predict_tiles(self, image: Image.Image, settings: TileSettings = TILES) -> list[Detection]:
        return predict_joined(self, image, settings)
