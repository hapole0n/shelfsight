"""Several boxes for one product become one box."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from shelfsight.inference.detector import Detection

if TYPE_CHECKING:
    from shelfsight.inference.tiled_inference import Tile


def iou_matrix(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Intersection over union of every box of the first list with every box of the second, boxes as x1, y1, x2, y2."""
    both = _intersection(first, second)
    total = _area(first)[:, None] + _area(second)[None, :] - both
    return np.divide(both, total, out=np.zeros_like(both), where=total > 0)


def merge_same_class_detections(detections: list[Detection], iou_threshold: float = 0.70) -> list[Detection]:
    """The joining of the first version: the best score wins, boxes of the same class that cover it are dropped."""
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("IoU threshold must be in [0, 1]")
    ordered = sorted(detections, key=lambda item: item.score, reverse=True)
    if not ordered:
        return []
    boxes, classes = _boxes(ordered), np.array([d.class_index for d in ordered])
    alive = np.ones(len(ordered), bool)
    for kind in np.unique(classes):  # row by row: a table of all pairs would need gigabytes for a large photo
        rest = np.flatnonzero(classes == kind)
        while len(rest):
            first, rest = rest[0], rest[1:]
            iou = iou_matrix(boxes[first][None], boxes[rest])[0]
            covered = (iou >= iou_threshold) & (iou > 0)
            alive[rest[covered]] = False
            rest = rest[~covered]
    return [d for d, keep in zip(ordered, alive, strict=True) if keep]


def join_tiles(
    pieces: Sequence[tuple[Tile, Sequence[Detection]]], agree: float = 0.5, covered: float = 0.6
) -> list[Detection]:
    """Joins what the tiles of one photo have found. The boxes are already in the coordinates of the photo.

    Two boxes of one class from two tiles show the same product when they agree in the part that both tiles see.
    A box that is not cut by a tile border wins. If all of them are cut, the product is larger than the overlap and
    the pieces are put together. A cut box that lies mostly inside a whole one is dropped, whatever its class.
    """
    found = [(tile, d) for tile, detections in pieces for d in detections]
    if not found:
        return []
    boxes = _boxes([d for _, d in found])
    views = np.array([[t.left, t.top, t.right, t.bottom] for t, _ in found], float)
    classes = np.array([d.class_index for _, d in found])
    group = np.arange(len(found))
    for i in range(len(found) - 1):
        others = np.arange(i + 1, len(found))
        others = others[(classes[others] == classes[i]) & (views[others] != views[i]).any(1)]
        if not len(others):
            continue
        common = _cut(views[others], views[i])
        same = _iou_pairs(_cut(boxes[others], common), _cut(np.broadcast_to(boxes[i], common.shape), common)) >= agree
        for j in others[same]:
            group[group == group[j]] = group[i]

    whole, cut = [], []
    for g in np.unique(group):
        members = [found[k][1] for k in np.flatnonzero(group == g)]
        complete = [d for d in members if not d.cut]
        if complete:
            whole.append(max(complete, key=lambda d: d.score))
        else:
            b = _boxes(members)
            box = (*(float(v) for v in b[:, :2].min(0)), *(float(v) for v in b[:, 2:].max(0)))
            cut.append(replace(max(members, key=lambda d: d.score), xyxy=box))
    if whole and cut:
        big, parts = _boxes(whole), _boxes(cut)
        inside = [_intersection(part[None], big).max() / max(_area(part[None])[0], 1e-9) for part in parts]
        cut = [d for d, share in zip(cut, inside, strict=True) if share < covered]
    return merge_same_class_detections([*whole, *cut], agree)


def _boxes(detections: Sequence[Detection]) -> np.ndarray:
    return np.array([d.xyxy for d in detections], float).reshape(-1, 4)


def _area(boxes: np.ndarray) -> np.ndarray:
    return np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)


def _intersection(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    low = np.maximum(first[:, None, :2], second[None, :, :2])
    high = np.minimum(first[:, None, 2:], second[None, :, 2:])
    return np.clip(high - low, 0, None).prod(2)


def _cut(boxes: np.ndarray, view: np.ndarray) -> np.ndarray:
    """Every box cut at its view, an empty box where they do not meet."""
    low, high = np.maximum(boxes[:, :2], view[..., :2]), np.minimum(boxes[:, 2:], view[..., 2:])
    return np.concatenate([low, np.maximum(high, low)], 1)


def _iou_pairs(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    meet = _cut(first, second)
    both = _area(meet)
    total = _area(first) + _area(second) - both
    return np.divide(both, total, out=np.zeros_like(both), where=total > 0)
