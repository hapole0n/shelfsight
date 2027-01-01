"""One more icon of the kit: a shelf with three products."""

from __future__ import annotations

import ikony
from ikony import CRD, B, D, E, K, R, W, Y, _new


def shelf(size: int):
    im, d = _new(size)
    if size == 16:
        d.rectangle([0, 0, 15, 15], fill=W, outline=K)
        for y in (6, 13):
            d.line([(1, y), (14, y)], fill=CRD)
        for x, y, c in ((2, 2, R), (6, 3, B), (10, 2, Y), (2, 9, E), (10, 9, R)):
            d.rectangle([x, y, x + 2, 5 if y < 6 else 12], fill=c)
        return im
    d.rectangle([1, 1, 30, 30], fill=W, outline=K)
    d.rectangle([2, 14, 29, 16], fill=CRD)
    d.rectangle([2, 27, 29, 29], fill=CRD)
    for x, y, w, c in ((4, 5, 5, R), (12, 7, 6, B), (21, 4, 7, Y), (4, 20, 6, E), (21, 18, 7, R)):
        d.rectangle([x, y, x + w, 13 if y < 14 else 26], fill=c, outline=K)
    d.rectangle([12, 19, 18, 26], outline=D)
    return im


ikony.ICONS["shelf"] = shelf
