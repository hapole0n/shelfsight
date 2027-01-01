"""shelfsight make | train | detect | check | study"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def make(args: argparse.Namespace) -> None:
    from shelfsight.shelves.export import write_coco

    data = write_coco(args.out, list(range(args.seed, args.seed + args.count)), args.width, args.height)
    print(f"{len(data['images'])} photos with {len(data['annotations'])} products in {args.out}")


def train(args: argparse.Namespace) -> None:
    from shelfsight.net.train import train as run

    state = run(args.out, args.seconds, args.steps)
    print(
        f"step {state['step']} of {args.steps}, {state['cpu_seconds']:.0f} s of processor time, {args.out / 'tiny.npz'}"
    )


def detect(args: argparse.Namespace) -> None:
    from PIL import Image

    from shelfsight.draw import draw_boxes
    from shelfsight.inference.coco_writer import prediction_from_detection, validate_coco_predictions
    from shelfsight.inference.gaps import find_gaps
    from shelfsight.inference.image_ids import discover_images, load_image_id_mapping, resolve_image_id
    from shelfsight.net.detector import WEIGHTS, TinyDetector

    detector = TinyDetector(args.weights or WEIGHTS, threshold=args.threshold)
    images = discover_images(args.input)
    if not images:
        raise SystemExit(f"no photos in {args.input}")
    ids = load_image_id_mapping(args.input, args.input)
    predictions = []
    for path in images:
        with Image.open(path) as opened:
            photo = opened.convert("RGB")
        try:
            image_id = resolve_image_id(path, args.input, ids)
        except KeyError as problem:
            raise SystemExit(problem.args[0]) from None
        found = detector.predict_tiles(photo) if args.full_size else detector.predict(photo)
        rows = [prediction_from_detection(image_id, d.class_index + 1, d.xyxy, d.score, *photo.size) for d in found]
        predictions += [r for r in rows if r is not None]
        gaps = find_gaps([d.xyxy for d in found], photo.height)
        print(f"{path.name}: {len(found)} products, {len(gaps)} gaps")
        if args.draw:
            args.draw.mkdir(parents=True, exist_ok=True)
            draw_boxes(photo, found, gaps).save(args.draw / f"{path.stem}.png")
    validate_coco_predictions(predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(predictions) + "\n", encoding="utf-8")


def check(args: argparse.Namespace) -> None:
    from shelfsight.inference.validate_predictions import validate_prediction_file

    count = validate_prediction_file(args.predictions, args.input, args.taxonomy)
    print(f"{count} predictions, all valid")


def study(args: argparse.Namespace) -> None:
    import torch

    from shelfsight.net.detector import WEIGHTS, TinyDetector
    from shelfsight.study import collect, evaluate

    torch.set_num_threads(1)  # the seconds per photo are processor time, several threads would add up
    detector = TinyDetector(args.weights or WEIGHTS)
    done, total = collect(args.folder, args.seconds, detector, args.part, args.parts)
    print(f"{done} of {total} photos done")
    if done < total:
        print("repeat the command to go on")
        return
    result = evaluate(args.folder)
    training = Path(args.weights or WEIGHTS).with_name("training.json")
    if training.exists():
        known = json.loads(training.read_text(encoding="utf-8"))
        result["training"] = {k: known[k] for k in ("parameters", "step", "tiles", "side", "cpu_seconds")}
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(args.out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="shelfsight", description="Products and gaps on drawn shop shelves.")
    commands = parser.add_subparsers(required=True)

    p = commands.add_parser("make", help="draw shelves and write them as a COCO data set")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=2)
    p.add_argument("--seed", type=int, default=1, help="number of the first photo")
    p.add_argument("--width", type=int, default=1536)
    p.add_argument("--height", type=int, default=1024)
    p.set_defaults(run=make)

    p = commands.add_parser("train", help="train the small network, or go on from its checkpoint")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seconds", type=float, default=170, help="stop after this time and leave a checkpoint")
    p.add_argument("--steps", type=int, default=500)
    p.set_defaults(run=train)

    p = commands.add_parser("detect", help="find products on every photo of a folder")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="predictions in COCO format")
    p.add_argument("--weights", type=Path)
    p.add_argument("--threshold", type=float, default=0.3)
    p.add_argument("--full-size", action="store_true", help="do not reduce the photo first, more tiles")
    p.add_argument("--draw", type=Path, help="folder for photos with boxes")
    p.set_defaults(run=detect)

    p = commands.add_parser("check", help="check predictions against the photos and the list of products")
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--taxonomy", type=Path, required=True)
    p.set_defaults(run=check)

    p = commands.add_parser("study", help="repeat the measurements behind the tables and charts")
    p.add_argument("--folder", type=Path, default=Path("runs/study"))
    p.add_argument("--seconds", type=float, default=1e9, help="stop after this time, the next call goes on")
    p.add_argument("--part", type=int, default=0, help="number of this part, with --parts, to work side by side")
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--weights", type=Path)
    p.add_argument("--out", type=Path, default=Path("results.json"))
    p.set_defaults(run=study)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
