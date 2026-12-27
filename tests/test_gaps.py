from __future__ import annotations

from shelfsight.inference.gaps import find_gaps
from shelfsight.shelves import make_shelf
from shelfsight.study import gap_score


def test_one_free_place() -> None:
    row = [(0, 10, 40, 100), (45, 12, 85, 100), (170, 10, 210, 100)]
    assert find_gaps(row) == [(85, 10, 170, 100)]


def test_no_gap_between_two_boards_or_at_the_end() -> None:
    assert find_gaps([(0, 0, 40, 90), (200, 300, 240, 390)]) == []
    assert find_gaps([(0, 0, 40, 90)]) == []
    assert find_gaps([]) == []


def test_a_board_that_the_photo_cuts_off_is_not_judged() -> None:
    row = [(0, 0, 40, 60), (120, 0, 160, 60)]
    assert len(find_gaps(row)) == 1
    assert find_gaps(row, photo_height=400) == []
    assert find_gaps([(x1, 340, x2, 400) for x1, _, x2, _ in row], photo_height=400) == []


def test_boards_may_rise() -> None:
    row = [(x, 100 - x * 0.05, x + 40, 190 - x * 0.05) for x in (0, 45, 90, 200, 245)]
    assert [(g[0], g[2]) for g in find_gaps(row)] == [(130, 200)]


def test_with_true_boxes_nearly_every_gap_is_found() -> None:
    shelves = [make_shelf(seed, 960, 640) for seed in range(300, 312)]
    score = gap_score(shelves, [[i.box for i in s.items] for s in shelves])
    assert score["gaps"] > 20
    assert score["recall"] > 0.9
    assert score["precision"] > 0.9
