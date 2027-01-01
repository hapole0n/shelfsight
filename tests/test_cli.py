from __future__ import annotations

import json

import numpy as np
import pytest

from shelfsight.baseline import ColourBaseline
from shelfsight.cli import main
from shelfsight.inference.ensemble import iou_matrix
from shelfsight.net.detector import TinyDetector
from shelfsight.shelves import ShelfOptions, make_shelf


def found_share(found, items) -> float:
    truth = [i for i in items if i.visible > 0.6]
    iou = iou_matrix(np.array([i.box for i in truth]), np.array([d.xyxy for d in found]).reshape(-1, 4))
    same = np.array([[i.category == d.class_index for d in found] for i in truth]).reshape(iou.shape)
    return float(((iou * same).max(1, initial=0) >= 0.5).mean())


def test_make_detect_check(tmp_path, capsys) -> None:
    main(["make", "--out", str(tmp_path), "--count", "1", "--seed", "501", "--width", "512", "--height", "384"])
    images, output = str(tmp_path / "images"), str(tmp_path / "found.json")
    main(["detect", "--input", images, "--output", output, "--draw", str(tmp_path / "drawn")])
    main(["check", "--predictions", output, "--input", images, "--taxonomy", str(tmp_path / "taxonomy.json")])
    rows = json.loads((tmp_path / "found.json").read_text(encoding="utf-8"))
    assert rows
    assert {r["image_id"] for r in rows} == {501}
    assert (tmp_path / "drawn" / "000501.png").exists()
    assert f"{len(rows)} predictions, all valid" in capsys.readouterr().out


def test_the_stored_weights_find_products_on_a_new_photo() -> None:
    shelf = make_shelf(502, 1536, 1024, ShelfOptions(boards=(4, 5), light=(0.8, 1.0), blur=(0, 0.5)))
    detector = TinyDetector(threshold=0.3)
    assert 0.17 <= detector.scale_for(shelf.image) < 0.5  # products of about 180 px become about 32 px high
    good = found_share(detector.predict(shelf.image), shelf.items)
    assert good > 0.85
    assert found_share(detector.predict_tiles(shelf.image), shelf.items) < good


def test_the_colour_baseline_finds_something_and_less_than_the_network() -> None:
    shelf = make_shelf(502, 768, 512, ShelfOptions(boards=(4, 5), light=(0.8, 1.0), blur=(0, 0.5)))
    share = found_share(ColourBaseline.learn(8).predict_source(shelf.image), shelf.items)
    assert 0.1 < share < 0.8


def test_photos_without_a_number_in_the_name_are_refused(tmp_path) -> None:
    make_shelf(1, 64, 48).image.save(tmp_path / "shop.png")
    with pytest.raises(SystemExit, match="Cannot resolve image_id"):
        main(["detect", "--input", str(tmp_path), "--output", str(tmp_path / "out.json")])
