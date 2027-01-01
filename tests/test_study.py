from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from shelfsight.cli import main
from shelfsight.shelves import Shelf, make_shelf
from shelfsight.shelves.scene import Item
from shelfsight.study import recall_by, truth_of

pytestmark = pytest.mark.filterwarnings("ignore:All-NaN slice")  # one photo leaves some groups empty


def test_products_cut_by_the_edge_do_not_pass_for_small_ones() -> None:
    rows = [  # box, visible share, found
        ((10, 10, 40, 60), 1.0, True),
        ((100, 5, 120, 30), 0.5, False),
        ((130, 5, 150, 30), 0.1, False),  # hidden too much, nobody asks for it
        ((60, 0, 90, 90), 1.0, False),  # cut at the top, left, right and bottom
        ((0, 20, 12, 60), 1.0, False),
        ((170, 20, 200, 60), 1.0, True),
        ((100, 30, 130, 100), 1.0, False),
    ]
    items = [Item(0, box, visible, angle=0.0, board=0) for box, visible, _ in rows]
    shelf = Shelf(Image.new("RGB", (200, 100)), items, [], light=0.4, blur=0.0, seed=0)
    result = recall_by([shelf], [np.array([found for *_, found in rows])], np.ones((1, 1)))

    def counts(name: str) -> list:
        return [result[name].get(k) for k in ("products", "found", "recall", "cut_left_out")]

    assert counts("whole on the photo") == [2, 1, 0.5, None]
    assert counts("cut by the edge of the photo") == [4, 1, 0.25, None]
    assert counts("small, below 64 px") == [2, 1, 0.5, 2]
    assert counts("medium, 64 to 112 px")[::3] == [0, 2]
    assert counts("hidden, 25 to 60 % visible") == [1, 0, 0.0, 0]
    assert counts("dark photo, light below 0.55") == [2, 1, 0.5, 4]


def test_every_product_of_a_photo_is_in_one_group_by_edge_and_in_one_by_size() -> None:
    shelf = make_shelf(3, 768, 512)
    asked = int((~truth_of(shelf).ignore).sum())
    result = recall_by([shelf], [np.ones(len(shelf.items), bool)], np.ones((1, 1)))
    whole, cut = (result[name]["products"] for name in ("whole on the photo", "cut by the edge of the photo"))
    sizes = [value for name, value in result.items() if name.startswith(("small", "medium", "large"))]
    assert whole > 0 < cut
    assert whole + cut == asked
    assert sum(v["products"] for v in sizes) == whole
    assert sum(v["cut_left_out"] for v in sizes) == cut


def test_study_measures_the_time_on_one_thread(tmp_path, capsys) -> None:
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        main(["study", "--folder", str(tmp_path), "--seconds=-1"])
        assert torch.get_num_threads() == 1
    finally:
        torch.set_num_threads(before)
    assert "0 of 54 photos done" in capsys.readouterr().out
