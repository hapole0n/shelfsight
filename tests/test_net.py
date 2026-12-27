from __future__ import annotations

import numpy as np
import pytest
import torch

from shelfsight.net.model import TinyNet, decode, parameters
from shelfsight.net.targets import loss, targets
from shelfsight.net.train import FIRST_SEED, batch, load_weights, tiles, train
from shelfsight.shelves import PRODUCTS
from shelfsight.study import TEST_SEEDS, TUNE_SEEDS


def test_size_of_the_network() -> None:
    net = TinyNet(len(PRODUCTS))
    assert parameters(net) < 300_000
    heat, size = net.eval()(torch.zeros(1, 3, 192, 256))
    assert heat.shape == (1, len(PRODUCTS), 48, 64)
    assert size.shape == (1, 4, 48, 64)


def test_perfect_answers_decode_to_the_boxes() -> None:
    boxes = np.array([[10, 20, 50, 140], [80.5, 30.2, 120, 90], [150, 100, 186, 190]], float)
    classes = np.array([0, 3, 7])
    heat, size, _, _ = targets(boxes, classes, np.ones(3, bool), len(PRODUCTS), 192)
    sure = torch.from_numpy(np.where(heat == 1, 8.0, np.where(heat > 0.5, 0.0, -8.0)).astype(np.float32))
    found, scores, kinds = decode(sure, torch.from_numpy(size), 0.9, 50)
    order = np.argsort(kinds.numpy())
    assert kinds.numpy()[order].tolist() == classes.tolist()
    assert np.abs(found.numpy()[order] - boxes).max() < 0.01
    assert (scores > 0.99).all()


def test_loss_of_a_perfect_answer_is_nearly_zero_and_ignored_places_cost_nothing() -> None:
    boxes, classes = np.array([[10, 20, 50, 140], [90, 20, 130, 140]], float), np.array([0, 1])
    goal = targets(boxes, classes, np.array([True, False]), len(PRODUCTS), 192)
    heat, size, weight, care = (torch.from_numpy(v)[None] for v in goal)
    answer = torch.where(heat == 1, 9.0, -9.0)
    good, _, _ = loss(answer, size, heat, size, weight, care)
    assert float(good) < 0.01
    ignored = answer.clone()
    ignored[0, 1, 20, 27] = 9.0  # the product that nobody asks for is found
    assert float(loss(ignored, size, heat, size, weight, care)[0]) == pytest.approx(float(good), abs=1e-4)
    wrong = answer.clone()
    wrong[0, 5, 20, 27] = 9.0  # the same place with a wrong name
    assert float(loss(wrong, size, heat, size, weight, care)[0]) > 1


def test_no_photo_of_the_study_is_drawn_in_training() -> None:
    assert max(*TEST_SEEDS, *TUNE_SEEDS) < FIRST_SEED
    assert not set(TEST_SEEDS) & set(TUNE_SEEDS)
    picture, heat, *_ = next(iter(tiles(FIRST_SEED)))
    assert picture.shape == (192, 192, 3)
    assert heat.max() == 1.0


def test_two_jobs_give_the_same_network_as_one(tmp_path) -> None:
    whole = train(tmp_path / "one", 1000, 4, photos=1)
    first = train(tmp_path / "two", 0, 4, photos=1)
    assert first["step"] == 0
    second = train(tmp_path / "two", 1000, 4, photos=1)
    assert whole["step"] == second["step"] == 4
    a, b = (load_weights(tmp_path / name / "tiny.npz").state_dict() for name in ("one", "two"))
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_batches_are_the_same_every_time() -> None:
    a, b = batch(5, 1), batch(5, 1)
    assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))
