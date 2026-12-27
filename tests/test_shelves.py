from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image, ImageDraw

from shelfsight.shelves import PRODUCTS, ShelfOptions, make_shelf
from shelfsight.shelves.export import write_coco
from shelfsight.shelves.scene import _bounds, _place, homography, project


def test_same_seed_gives_the_same_photo_and_boxes() -> None:
    a, b, other = make_shelf(3, 320, 240), make_shelf(3, 320, 240), make_shelf(4, 320, 240)
    assert np.array_equal(np.asarray(a.image), np.asarray(b.image))
    assert a.items == b.items
    assert a.gaps == b.gaps
    assert not np.array_equal(np.asarray(a.image), np.asarray(other.image))


def test_homography_takes_the_four_points_and_back() -> None:
    source = np.array([[0, 0], [100, 0], [100, 50], [0, 50]], float)
    target = np.array([[5, 7], [98, -3], [120, 61], [-4, 44]], float)
    m = homography(source, target)
    assert np.allclose(project(m, source), target)
    assert np.allclose(project(np.linalg.inv(m), target), source)


def test_box_is_the_box_of_the_drawn_pixels() -> None:
    """A leaning product goes through the camera as a picture and as an outline. Both have to end at the same place."""
    w, h = 400, 300
    for seed, kind, angle in ((1, 0, 17), (2, 5, 0), (3, 7, -25)):
        rng = np.random.default_rng(seed)
        corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], float) + rng.uniform(-30, 30, (4, 2))
        to_front = homography(np.array([[0, 0], [w, 0], [w, h], [0, h]], float), corners)
        shape = Image.new("L", (round(150 * PRODUCTS[kind].aspect), 150), 255).rotate(angle, expand=True)
        product = Image.merge("RGBA", (shape, shape, shape, shape))
        front, owner = Image.new("RGB", (w, h)), np.full((h, w), -1, np.int32)
        areas: list[int] = []
        placed: list = []
        _place(front, ImageDraw.Draw(front), owner, areas, placed, product, 140, 60, kind, angle, 0, 0)
        front.paste(product, (140, 60), product)
        coefficients = tuple((to_front / to_front[2, 2]).reshape(-1)[:8])
        photo = np.asarray(
            front.transform((w, h), Image.Transform.PERSPECTIVE, coefficients, Image.Resampling.BILINEAR)
        )
        ys, xs = np.nonzero(photo[..., 0] > 127)
        seen = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
        assert np.abs(np.array(_bounds(project(np.linalg.inv(to_front), placed[0][1]))) - seen).max() < 1.6


def test_hidden_share_is_counted_in_pixels() -> None:
    w, h = 200, 100
    front, owner = Image.new("RGB", (w, h)), np.full((h, w), -1, np.int32)
    areas: list[int] = []
    placed: list = []
    square = Image.new("RGBA", (40, 50), (255, 0, 0, 255))
    for left in (20, 30):  # the second one covers three quarters of the first
        _place(front, ImageDraw.Draw(front), owner, areas, placed, square, left, 40, 0, 0.0, 0, 90)
    seen = np.bincount(owner[owner >= 0])
    assert seen[0] / areas[0] == pytest.approx(0.25)
    assert seen[1] / areas[1] == 1.0


def test_items_are_inside_the_photo_and_gaps_are_empty() -> None:
    gaps = 0
    for seed in range(20, 32):
        shelf = make_shelf(seed, 640, 480, ShelfOptions(boards=(3, 5)))
        assert len(shelf.items) > 10
        for item in shelf.items:
            x1, y1, x2, y2 = item.box
            assert 0 <= x1 < x2 <= 640
            assert 0 <= y1 < y2 <= 480
            assert 0 <= item.visible <= 1
        for gap in shelf.gaps:
            gaps += 1
            middle = (gap.box[0] + gap.box[2]) / 2
            level = gap.box[3] - 0.1 * (gap.box[3] - gap.box[1])
            for item in shelf.items:
                x1, y1, x2, y2 = item.box
                assert not (x1 < middle < x2 and y1 < level < y2)
    assert gaps > 5


def test_coco_file_has_the_boxes_of_the_generator(tmp_path) -> None:
    write_coco(tmp_path, [5, 6], 320, 240)
    data = json.loads((tmp_path / "annotations.json").read_text(encoding="utf-8"))
    assert [i["id"] for i in data["images"]] == [5, 6]
    mine = [a for a in data["annotations"] if a["image_id"] == 6]
    items = make_shelf(6, 320, 240).items
    assert len(mine) == len(items)
    x1, y1, x2, y2 = items[0].box
    assert mine[0]["bbox"] == pytest.approx([x1, y1, x2 - x1, y2 - y1], abs=0.01)
    assert len({a["id"] for a in data["annotations"]}) == len(data["annotations"])
    with Image.open(tmp_path / "images" / "000005.png") as image:
        assert image.size == (320, 240)
