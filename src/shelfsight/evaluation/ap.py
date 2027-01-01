"""Average precision as COCO counts it, in numpy, with products that may be ignored and with intervals over photos.

`tests/test_ap.py` compares it with pycocotools.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from shelfsight.inference.ensemble import iou_matrix

THRESHOLDS = np.linspace(0.5, 0.95, 10)
RECALLS = np.linspace(0.0, 1.0, 101)


@dataclass(frozen=True)
class Truth:
    boxes: np.ndarray  # n x 4, x1 y1 x2 y2
    classes: np.ndarray
    ignore: np.ndarray  # True: finding it is neither right nor wrong


@dataclass(frozen=True)
class Found:
    boxes: np.ndarray
    classes: np.ndarray
    scores: np.ndarray


@dataclass(frozen=True)
class Matches:
    """All detections of one class, best score first."""

    photo: np.ndarray
    hit: np.ndarray  # thresholds x detections
    judged: np.ndarray  # thresholds x detections, False where the detection does not count
    wanted: np.ndarray  # products per photo


def match(truth: Sequence[Truth], found: Sequence[Found], kind: int, low: float = 0.0, high: float = 1e9) -> Matches:
    """Greedy matching of COCO. Only products with a height from `low` to `high` count, the others are ignored."""
    photo, hit, judged, score, wanted = [], [], [], [], []
    for number, (t, f) in enumerate(zip(truth, found, strict=True)):
        real = np.flatnonzero(t.classes == kind)
        height = t.boxes[real, 3] - t.boxes[real, 1]
        skip = t.ignore[real] | (height < low) | (height >= high)
        real, skip = real[np.argsort(skip, kind="stable")], np.sort(skip)
        mine = np.flatnonzero(f.classes == kind)
        mine = mine[np.argsort(-f.scores[mine], kind="stable")]
        iou = iou_matrix(f.boxes[mine], t.boxes[real])
        h = np.zeros((len(THRESHOLDS), len(mine)), bool)
        j = np.ones_like(h)
        size = f.boxes[mine, 3] - f.boxes[mine, 1]
        outside = (size < low) | (size >= high)
        # most detections touch one or two products, only those are compared
        near: list[list[tuple[int, float]]] = [[] for _ in mine]
        for i, r in zip(*np.nonzero(iou >= THRESHOLDS[0] - 1e-10), strict=True):
            near[i].append((int(r), float(iou[i, r])))
        j[:] = ~outside
        for k, threshold in enumerate(THRESHOLDS):
            free = [True] * len(real)
            for i, candidates in enumerate(near):
                best, value = -1, threshold - 1e-10
                for r, overlap in candidates:
                    if best >= 0 and skip[r] and not skip[best]:
                        break
                    if free[r] and overlap >= value:
                        best, value = r, overlap
                if best >= 0:
                    free[best] = False
                    h[k, i] = j[k, i] = not skip[best]
        photo.append(np.full(len(mine), number))
        hit.append(h)
        judged.append(j)
        score.append(f.scores[mine])
        wanted.append(int((~skip).sum()))
    order = np.argsort(-np.concatenate(score), kind="stable")
    return Matches(
        np.concatenate(photo)[order],
        np.concatenate(hit, 1)[:, order],
        np.concatenate(judged, 1)[:, order],
        np.array(wanted),
    )


def average_precision(m: Matches, weights: np.ndarray | None = None) -> np.ndarray:
    """One value for every IoU threshold. weights: how often each photo counts, for the bootstrap."""
    weights = np.ones(len(m.wanted)) if weights is None else weights
    total = float((m.wanted * weights).sum())
    if total == 0:
        return np.full(len(THRESHOLDS), np.nan)
    w = weights[m.photo]
    right = np.cumsum(m.hit * w, 1)
    wrong = np.cumsum((m.judged & ~m.hit) * w, 1)
    recall = right / total
    precision = right / np.maximum(right + wrong, 1e-12)
    precision = np.maximum.accumulate(precision[:, ::-1], 1)[:, ::-1]
    out = np.zeros(len(THRESHOLDS))
    for k in range(len(THRESHOLDS)):
        at = np.searchsorted(recall[k], RECALLS - 1e-12, side="left")
        out[k] = precision[k][at[at < recall.shape[1]]].sum() / len(RECALLS)
    return out


def summary(matches: Sequence[Matches], weights: np.ndarray | None = None) -> tuple[float, float]:
    """mAP at IoU 0.50 and the mean over 0.50 to 0.95, over all classes."""
    table = np.array([average_precision(m, weights) for m in matches])
    return float(np.nanmean(table[:, 0])), float(np.nanmean(table))


def resamples(photos: int, rounds: int, seed: int = 5) -> np.ndarray:
    """Bootstrap over photos: how often each photo is drawn in every round."""
    return np.random.default_rng(seed).multinomial(photos, np.full(photos, 1 / photos), rounds)


def interval(values: Sequence[float]) -> list[float]:
    return [round(float(v), 4) for v in np.nanpercentile(values, [2.5, 97.5])]
