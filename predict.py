"""Detection with a YOLO model, as in the first version: a folder of photos in, one COCO file out.

Settings come from the environment, see `configs/inference_best.yaml`. The small network of this repository has its own
command, `shelfsight detect`.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

from shelfsight.inference.category_mapping import CategoryMapper
from shelfsight.inference.coco_writer import prediction_from_detection, validate_coco_predictions
from shelfsight.inference.config import parse_bool
from shelfsight.inference.detector import UltralyticsDetector
from shelfsight.inference.image_ids import discover_images, load_image_id_mapping, resolve_image_id

REPO = Path(__file__).resolve().parent


def build_detector(repo_root: Path = REPO) -> UltralyticsDetector:
    detector = UltralyticsDetector.from_default(repo_root)
    detector.settings = replace(detector.settings, conf=float(os.environ.get("SHELFSIGHT_CONF", "0.001")))
    return detector


def write(path: Path, predictions: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(predictions, separators=(",", ":")), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a YOLO detector and write COCO detection predictions.")
    parser.add_argument("--input", required=True, type=Path, help="Directory containing images.")
    parser.add_argument("--output", required=True, type=Path, help="Output predictions JSON path.")
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input directory does not exist: {args.input}")
    images = discover_images(args.input)
    if not images:
        raise RuntimeError(f"No images found in {args.input}")
    mapper = CategoryMapper.from_taxonomy(Path(os.environ.get("SHELFSIGHT_TAXONOMY", str(REPO / "taxonomy.json"))))
    if parse_bool(os.environ.get("SHELFSIGHT_SKIP_MODEL")):
        write(args.output, [])
        print(f"SHELFSIGHT_SKIP_MODEL=1; wrote empty predictions to {args.output}")
        return

    ids = load_image_id_mapping(input_dir=args.input, repo_root=REPO)
    detector = build_detector()
    missing = {str(name) for name in detector.model.names.values()} - set(mapper.name_to_category_id)
    if missing:
        raise RuntimeError(f"Model classes missing from taxonomy: {sorted(missing)[:30]}")
    predictions = []
    for path in images:
        image_id = resolve_image_id(image_path=path, input_dir=args.input, mapping=ids)
        width, height = image_size(path)
        for d in detector.predict(path):
            category = mapper.category_id_for_model_class(d.class_index, d.class_name)
            row = prediction_from_detection(image_id, category, d.xyxy, d.score, width, height)
            if row is not None:
                predictions.append(row)
    validate_coco_predictions(predictions, mapper.valid_category_ids)
    write(args.output, predictions)
    print(f"Wrote {len(predictions)} predictions to {args.output}")


def image_size(path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as image:
        return image.size


if __name__ == "__main__":
    main()
