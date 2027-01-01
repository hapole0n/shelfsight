from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import predict
from shelfsight.inference.detector import Detection, InferenceSettings
from shelfsight.shelves import make_shelf


class FakeYolo:
    settings = InferenceSettings()

    def __init__(self, *names: str) -> None:
        self.model = SimpleNamespace(names=dict(enumerate(names)))

    def predict(self, path):
        return [Detection((-5, 10, 20, 400), 0.75, 1, "bottle"), Detection((10, 10, 10, 20), 0.9, 0, "cup")]


def run(monkeypatch, folder: Path, detector) -> list:
    make_shelf(1, 64, 48).image.save(folder / "000012.png")
    monkeypatch.setattr(predict, "build_detector", lambda: detector)
    monkeypatch.setattr(sys, "argv", ["predict.py", "--input", str(folder), "--output", str(folder / "out.json")])
    predict.main()
    return json.loads((folder / "out.json").read_text(encoding="utf-8"))


def test_boxes_are_cut_at_the_photo_and_names_become_numbers(tmp_path, monkeypatch) -> None:
    rows = run(monkeypatch, tmp_path, FakeYolo("cup", "bottle"))
    assert rows == [{"image_id": 12, "category_id": 39, "bbox": [0.0, 10.0, 20.0, 38.0], "score": 0.75}]


def test_a_model_with_unknown_names_is_refused(tmp_path, monkeypatch) -> None:
    with pytest.raises(RuntimeError, match="Oblem"):
        run(monkeypatch, tmp_path, FakeYolo("bottle", "Oblem"))


def test_without_a_model_neither_torch_nor_ultralytics_is_loaded(tmp_path) -> None:
    make_shelf(1, 64, 48).image.save(tmp_path / "000001.png")
    code = "import sys, predict; predict.main(); assert not {'torch', 'ultralytics'} & set(sys.modules)"
    root = Path(__file__).resolve().parents[1]
    command = [sys.executable, "-c", code, "--input", str(tmp_path), "--output", str(tmp_path / "out.json")]
    env = {"SHELFSIGHT_SKIP_MODEL": "1", "PYTHONPATH": f"{root}{':'}{root / 'src'}", "PATH": "/usr/bin:/bin"}
    subprocess.run(command, check=True, env=env, cwd=root)
