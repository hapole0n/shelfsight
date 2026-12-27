"""Empty places on a shelf, found only from the boxes of the products."""

from __future__ import annotations

from collections.abc import Sequence

Box = tuple[float, float, float, float]


def find_gaps(boxes: Sequence[Box], photo_height: float | None = None, wide: float = 0.85) -> list[Box]:
    """A gap is a free stretch between a product and the next one on the same board, wider than `wide` times the mean
    width of the two. Boards need not be level: the next product is the nearest one to the right that stands nearly as
    high. With `photo_height`, nothing is said about boards that the photo cuts off at the top or at the bottom.
    """
    gaps = []
    for box in boxes:
        x1, y1, x2, y2 = box
        height, width = y2 - y1, x2 - x1
        right = []
        for other in boxes:
            if other is box or other[0] + other[2] <= x1 + x2:
                continue
            shared = min(y2, other[3]) - max(y1, other[1])
            level = abs(other[3] - y2) < 0.35 * max(height, other[3] - other[1])
            if level and shared > 0.4 * min(height, other[3] - other[1]):
                right.append(other)
        if not right:
            continue
        nearest = min(right, key=lambda other: other[0])
        if any(other[0] < x2 for other in right) or (photo_height and _cut_off((box, nearest), photo_height)):
            continue
        free = nearest[0] - x2
        if free > wide * (width + nearest[2] - nearest[0]) / 2:
            gaps.append((x2, min(y1, nearest[1]), nearest[0], max(y2, nearest[3])))
    return gaps


def _cut_off(boxes: Sequence[Box], photo_height: float) -> bool:
    return any(box[1] < 3 or box[3] > photo_height - 3 for box in boxes)
