"""Several boxes for one product become one box."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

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
    pairs = [np.empty((0, 2), int)]
    for kind in np.unique(classes):
        mine = np.flatnonzero(classes == kind)
        for start in range(0, len(mine), 256):
            rows = mine[start : start + 256]
            same = _agreement(boxes[rows], views[rows], boxes[mine], views[mine]) >= agree
            i, j = np.nonzero(same)
            pairs.append(np.column_stack([rows[i], mine[j]]))
    first, second = np.concatenate(pairs).T
    links = coo_matrix((np.ones(len(first)), (first, second)), shape=(len(found), len(found)))
    count, group = connected_components(links, directed=False)
    groups: list[list[Detection]] = [[] for _ in range(count)]
    for number, (_, d) in zip(group, found, strict=True):
        groups[number].append(d)

    whole, cut = [], []
    for members in groups:
        complete = [d for d in members if not d.cut]
        if complete:
            whole.append(max(complete, key=lambda d: d.score))
        else:
            x1, y1, x2, y2 = zip(*(d.xyxy for d in members), strict=True)
            cut.append(replace(max(members, key=lambda d: d.score), xyxy=(min(x1), min(y1), max(x2), max(y2))))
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


def _agreement(first: np.ndarray, first_view: np.ndarray, second: np.ndarray, second_view: np.ndarray) -> np.ndarray:
    """Intersection over union of every pair inside the part that both tiles see. Zero for two boxes of one tile."""
    a, u, b, v = first[:, None], first_view[:, None], second[None], second_view[None]
    low, high = np.maximum(u[..., :2], v[..., :2]), np.minimum(u[..., 2:], v[..., 2:])
    a_low, a_high = np.maximum(a[..., :2], low), np.minimum(a[..., 2:], high)
    b_low, b_high = np.maximum(b[..., :2], low), np.minimum(b[..., 2:], high)
    both = np.clip(np.minimum(a_high, b_high) - np.maximum(a_low, b_low), 0, None).prod(-1)
    total = np.clip(a_high - a_low, 0, None).prod(-1) + np.clip(b_high - b_low, 0, None).prod(-1) - both
    result = np.divide(both, total, out=np.zeros_like(both), where=total > 0)
    result[(first_view[:, None] == second_view[None]).all(-1)] = 0
    return result
