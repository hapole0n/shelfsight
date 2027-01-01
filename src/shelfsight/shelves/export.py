"""Drawn shelves as a data set in COCO format, the same format that the first version reads and writes."""

from __future__ import annotations

import json
from pathlib import Path

from shelfsight.shelves.products import PRODUCTS
from shelfsight.shelves.scene import Shelf, ShelfOptions, make_shelf


def categories() -> list[dict]:
    return [{"id": i + 1, "name": p.name, "supercategory": p.shape} for i, p in enumerate(PRODUCTS)]


def annotations(shelf: Shelf, image_id: int, first_id: int = 1) -> list[dict]:
    rows = []
    for number, item in enumerate(shelf.items):
        x1, y1, x2, y2 = item.box
        rows.append(
            {
                "id": first_id + number,
                "image_id": image_id,
                "category_id": item.category + 1,
                "bbox": [round(v, 2) for v in (x1, y1, x2 - x1, y2 - y1)],
                "area": round((x2 - x1) * (y2 - y1), 2),
                "iscrowd": 0,
                "visible": round(item.visible, 3),
                "angle": round(item.angle, 1),
            }
        )
    return rows


def write_coco(folder: Path, seeds: list[int], width: int, height: int, options: ShelfOptions | None = None) -> dict:
    """images/000001.png, annotations.json and taxonomy.json. The number of an image is its seed."""
    (folder / "images").mkdir(parents=True, exist_ok=True)
    data: dict = {"images": [], "annotations": [], "categories": categories()}
    for seed in seeds:
        shelf = make_shelf(seed, width, height, options)
        name = f"{seed:06d}.png"
        shelf.image.save(folder / "images" / name)
        data["images"].append({"id": seed, "file_name": name, "width": width, "height": height})
        data["annotations"] += annotations(shelf, seed, len(data["annotations"]) + 1)
    (folder / "annotations.json").write_text(json.dumps(data) + "\n", encoding="utf-8")
    (folder / "taxonomy.json").write_text(json.dumps({"categories": categories()}, indent=1) + "\n", encoding="utf-8")
    return data
