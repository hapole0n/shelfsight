from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from shelfsight.inference.detector import Detection, InferenceSettings, UltralyticsDetector
from shelfsight.inference.ensemble import iou_matrix, join_tiles, merge_same_class_detections
from shelfsight.inference.tiled_inference import TileSettings, generate_tiles, offset_detection_to_image, predict_joined
from shelfsight.shelves import ShelfOptions, make_shelf

WIDTH, HEIGHT = 1024, 768


def perfect_pieces(boxes, classes, settings, width=WIDTH, height=HEIGHT):
    """What a detector without mistakes says about every tile: each box cut at the border of the tile."""
    pieces = []
    for number, tile in enumerate(generate_tiles(width, height, settings)):
        view = np.array([tile.left, tile.top, tile.right, tile.bottom], float)
        found = []
        for k, (box, kind) in enumerate(zip(boxes, classes, strict=True)):
            low, high = np.maximum(box[:2], view[:2]), np.minimum(box[2:], view[2:])
            if (high - low).min() < 5 or (high - low).prod() < 0.05 * (box[2:] - box[:2]).prod():
                continue
            own = (*(low - view[:2]), *(high - view[:2]))
            score = 0.5 + ((number * 7 + k) % 40) / 100
            found.append(offset_detection_to_image(Detection(own, score, int(kind)), tile, width, height))
        pieces.append((tile, found))
    return pieces


@pytest.mark.parametrize("overlap", [0.25, 0.5])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_joining_gives_back_exactly_the_products(seed, overlap) -> None:
    shelf = make_shelf(seed, WIDTH, HEIGHT, ShelfOptions(boards=(3, 6), overlap=(0.0, 0.2)))
    boxes = np.array([i.box for i in shelf.items])
    classes = np.array([i.category for i in shelf.items])
    pieces = perfect_pieces(boxes, classes, TileSettings(256, 256, overlap, overlap))

    joined = join_tiles(pieces)
    iou = iou_matrix(np.array([d.xyxy for d in joined]), boxes)
    assert len(joined) == pytest.approx(len(boxes), abs=max(1, 0.02 * len(boxes)))
    assert (iou.max(0) > 0.95).mean() > 0.97
    assert (iou.max(1) > 0.95).mean() > 0.97

    # the first version compared only the overlap of the boxes, so the halves of cut products stayed
    old = merge_same_class_detections([d for _, detections in pieces for d in detections], 0.70)
    assert len(old) > 1.2 * len(boxes)


def test_a_product_larger_than_the_overlap_is_put_together() -> None:
    boxes, classes = np.array([[150, 20, 330, 240]], float), np.array([2])
    pieces = perfect_pieces(boxes, classes, TileSettings(256, 256, 0.25, 0.25), 512, 256)
    assert all(d.cut for _, found in pieces for d in found)
    assert [d.xyxy for d in join_tiles(pieces)] == [(150.0, 20.0, 330.0, 240.0)]


def test_two_equal_products_side_by_side_stay_two() -> None:
    boxes = np.array([[180, 50, 228, 200], [230, 50, 278, 200], [280, 50, 328, 200]], float)
    pieces = perfect_pieces(boxes, np.zeros(3), TileSettings(256, 256, 0.25, 0.25), 512, 256)
    assert sorted(d.xyxy for d in join_tiles(pieces)) == [tuple(b) for b in boxes.tolist()]


def test_a_cut_piece_with_another_name_does_not_stay_inside_a_whole_box() -> None:
    left, right = generate_tiles(448, 256, TileSettings(256, 256, 0.25, 0.25))
    whole = Detection((200, 50, 250, 200), 0.6, 1)
    slice_ = Detection((192, 52, 249, 199), 0.9, 3, cut=True)
    assert join_tiles([(left, [whole]), (right, [slice_])]) == [whole]


def test_nothing_found() -> None:
    assert join_tiles([]) == []


def test_the_yolo_detector_uses_tiles_when_the_setting_says_so(tmp_path) -> None:
    """In the first version the setting had no effect on predict.py. Only the network is replaced here."""
    shelf = make_shelf(1, 1600, 800, ShelfOptions(boards=(3, 3)))
    path = tmp_path / "1.png"
    shelf.image.save(path)
    seen = []

    class Recorder(UltralyticsDetector):
        def __init__(self, **settings) -> None:
            self.settings = InferenceSettings(tile_size=800, tile_overlap=0.0, **settings)

        def predict_source(self, source):
            seen.append(getattr(source, "size", None))
            return []

    Recorder(enable_tiling=True).predict(path)
    assert seen == [(800, 800), (800, 800)]
    seen.clear()
    Recorder(enable_tiling=False).predict(path)
    assert seen == [None]


def test_border_of_the_photo_does_not_cut() -> None:
    class Everything:
        def predict_source(self, source):
            return [Detection((0, 0, source.width, source.height), 0.9, 0)]

    shelf = make_shelf(1, 256, 256)
    assert not predict_joined(Everything(), shelf.image, TileSettings(256, 256, 0.0, 0.0))[0].cut


def test_thirty_thousand_boxes_need_little_memory() -> None:
    """A table of all pairs took 14 GB here and the process was killed."""
    rng = np.random.default_rng(1)
    corners = rng.uniform(0, 1500, (30_000, 2))
    many = [Detection((x, y, x + 60, y + 90), 0.1 + k / 1e5, k % 8) for k, (x, y) in enumerate(corners.tolist())]
    tracemalloc.start()
    kept = merge_same_class_detections(many, 0.5)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert 100 < len(kept) < len(many)
    assert peak < 50e6
