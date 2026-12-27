"""From boxes to what the network has to say, and the loss."""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional

from shelfsight.net.model import STRIDE

SMALLEST = 5.0  # pixels: a narrower product is not asked for
SEEN = 0.25  # a product that is hidden more than this allows is not asked for, and finding it is no mistake


def targets(boxes: np.ndarray, classes: np.ndarray, asked: np.ndarray, count: int, side: int):
    """heat: goal of the heat map. size and weight: goal of the box in the cells near a centre.
    care: 0 where nothing is judged.
    """
    n = side // STRIDE
    heat = np.zeros((count, n, n), np.float32)
    size, weight, care = (
        np.zeros((4, n, n), np.float32),
        np.zeros((n, n), np.float32),
        np.ones((count, n, n), np.float32),
    )
    ys, xs = np.mgrid[0:n, 0:n] + 0.5
    order = np.argsort(-(boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])) if len(boxes) else []
    for i in order:  # small products are written last, so they win
        x1, y1, x2, y2 = boxes[i] / STRIDE
        cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
        if not asked[i]:
            spot = (np.abs(xs - cx) < w / 2) & (np.abs(ys - cy) < h / 2)
            care[classes[i]][spot] = 0
            continue
        sx, sy = max(w * 0.12, 0.45), max(h * 0.10, 0.45)
        bell = np.exp(-((xs - cx) ** 2) / (2 * sx * sx) - (ys - cy) ** 2 / (2 * sy * sy)).astype(np.float32)
        ix, iy = min(n - 1, max(0, int(cx))), min(n - 1, max(0, int(cy)))
        bell[iy, ix] = 1.0
        heat[classes[i]] = np.maximum(heat[classes[i]], bell)
        near = (np.abs(xs - ix - 0.5) <= 1.01) & (np.abs(ys - iy - 0.5) <= 1.01) & (bell > 0.15)
        size[:, near] = np.stack(
            [cx - xs[near], cy - ys[near], np.full(near.sum(), np.log(w)), np.full(near.sum(), np.log(h))]
        )
        weight[near] = bell[near]
    care = np.maximum(care, heat == 1.0)
    return heat, size, weight, care


def loss(heat_out: torch.Tensor, size_out: torch.Tensor, heat, size, weight, care) -> tuple[torch.Tensor, float, float]:
    p = heat_out.sigmoid().clamp(1e-4, 1 - 1e-4)
    centre = heat.eq(1.0).float()
    found = centre * (1 - p) ** 2 * p.log()
    quiet = (1 - centre) * (1 - heat) ** 4 * p**2 * (1 - p).log() * care
    heat_loss = -(found + quiet).sum() / centre.sum().clamp(min=1)
    error = functional.smooth_l1_loss(size_out, size, reduction="none", beta=0.1).sum(1)
    size_loss = (error * weight).sum() / weight.sum().clamp(min=1)
    return heat_loss + size_loss, float(heat_loss.detach()), float(size_loss.detach())
