from __future__ import annotations

import contextlib
import io

import numpy as np
import pytest

from shelfsight.evaluation.ap import Found, Truth, average_precision, match, resamples, summary


def random_photos(seed: int, photos: int = 12, kinds: int = 3):
    rng = np.random.default_rng(seed)
    truth, found = [], []
    for _ in range(photos):
        n = int(rng.integers(3, 15))
        low = rng.uniform(0, 300, (n, 2))
        boxes = np.column_stack([low, low + rng.uniform(15, 120, (n, 2))])
        classes = rng.integers(0, kinds, n)
        truth.append(Truth(boxes, classes, np.zeros(n, bool)))
        near = boxes + rng.normal(0, 6, boxes.shape)
        extra = rng.uniform(0, 300, (4, 2))
        near = np.concatenate(
            [near[rng.random(n) < 0.85], np.column_stack([extra, extra + rng.uniform(15, 90, (4, 2))])]
        )
        found.append(Found(near, rng.integers(0, kinds, len(near)), rng.permutation(1000)[: len(near)] / 1000))
        keep = min(n, len(near) - 4)
        found[-1].classes[:keep] = classes[:keep]
    return truth, found


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_same_numbers_as_pycocotools(seed) -> None:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    truth, found = random_photos(seed)
    kinds = 3
    data = {"images": [{"id": i + 1} for i in range(len(truth))], "categories": [{"id": k} for k in range(kinds)]}
    data["annotations"] = [
        {"id": 100 * i + j + 1, "image_id": i + 1, "category_id": int(c), "iscrowd": 0}
        | {"bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "area": (b[2] - b[0]) * (b[3] - b[1])}
        for i, t in enumerate(truth)
        for j, (b, c) in enumerate(zip(t.boxes.tolist(), t.classes, strict=True))
    ]
    rows = [
        {"image_id": i + 1, "category_id": int(c), "score": float(s), "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]]}
        for i, f in enumerate(found)
        for b, c, s in zip(f.boxes.tolist(), f.classes, f.scores, strict=True)
    ]
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = {**data, "info": {}}
        coco.createIndex()
        judge = COCOeval(coco, coco.loadRes(rows), "bbox")
        judge.evaluate()
        judge.accumulate()
        judge.summarize()
    ours = summary([match(truth, found, k) for k in range(kinds)])
    assert ours[0] == pytest.approx(judge.stats[1], abs=1e-9)
    assert ours[1] == pytest.approx(judge.stats[0], abs=1e-9)


def box(*rows) -> np.ndarray:
    return np.array(rows, float).reshape(-1, 4)


def test_known_answer() -> None:
    truth = [Truth(box([0, 0, 10, 10], [20, 0, 30, 10]), np.array([0, 0]), np.array([False, False]))]
    boxes = box([0, 0, 10, 10], [50, 0, 60, 10], [20, 0, 30, 10])
    found = [Found(boxes, np.array([0, 0, 0]), np.array([0.9, 0.8, 0.7]))]
    # precision 1 up to a recall of 0.5 (51 of the 101 points), then 2/3 (the other 50)
    assert average_precision(match(truth, found, 0))[0] == pytest.approx((51 + 50 * 2 / 3) / 101)


def test_ignored_products_cost_nothing() -> None:
    truth = [Truth(box([0, 0, 10, 10], [20, 0, 30, 10]), np.array([0, 0]), np.array([False, True]))]
    one = [Found(box([0, 0, 10, 10]), np.array([0]), np.array([0.6]))]
    both = [Found(box([20, 0, 30, 10], [0, 0, 10, 10]), np.array([0, 0]), np.array([0.9, 0.6]))]
    assert average_precision(match(truth, one, 0))[0] == pytest.approx(1.0)
    assert average_precision(match(truth, both, 0))[0] == pytest.approx(1.0)


def test_only_the_asked_heights_count() -> None:
    truth = [Truth(box([0, 0, 10, 10], [20, 0, 30, 100]), np.array([0, 0]), np.array([False, False]))]
    found = [Found(box([0, 0, 10, 10]), np.array([0]), np.array([0.6]))]
    assert average_precision(match(truth, found, 0, 0, 50))[0] == pytest.approx(1.0)
    assert average_precision(match(truth, found, 0, 50, 1e9))[0] == 0.0


def test_a_photo_drawn_twice_counts_like_two_photos() -> None:
    truth, found = random_photos(7, photos=4)
    weights = np.array([2, 0, 1, 1])
    order = [0, 0, 2, 3]
    direct = [match([truth[i] for i in order], [found[i] for i in order], k) for k in range(3)]
    weighted = [match(truth, found, k) for k in range(3)]
    assert summary(weighted, weights) == pytest.approx(summary(direct), abs=1e-9)
    assert (resamples(4, 50).sum(1) == 4).all()
