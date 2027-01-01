"""Draws the films of the README: python tools/films.py banner tiles learning

The boxes of the products come from the network of this repository, the gaps from the rule in gaps.py. Nothing is placed
by a person.
WebP goes to docs/assets, the same film as mp4 to --mp4 FOLDER when it is given.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools" / "style"), str(ROOT / "src")]

import okna as o  # noqa: E402
import shelf_icon  # noqa: E402, F401
from okna import NAVY, Box  # noqa: E402
from ostre import Ostry, zapisz  # noqa: E402

from shelfsight.inference.detector import Detection  # noqa: E402
from shelfsight.inference.ensemble import join_tiles, merge_same_class_detections  # noqa: E402
from shelfsight.inference.gaps import find_gaps  # noqa: E402
from shelfsight.inference.tiled_inference import TileSettings, predict_joined, predict_pieces  # noqa: E402
from shelfsight.net.detector import TILES, WEIGHTS, TinyDetector, reduce  # noqa: E402
from shelfsight.shelves import ShelfOptions, make_shelf  # noqa: E402

ASSETS = ROOT / "docs" / "assets"
FONT = str(ROOT / "tools" / "style" / "fonts" / "LiberationSans-Bold.ttf")
# colours of the boxes: far from the colour of the product they mark
COLOUR = {
    "Miruk": (0, 210, 235),
    "Tarplo": (255, 90, 200),
    "Zublo": (255, 170, 0),
    "Fenku": (90, 235, 90),
    "Klunox": (235, 40, 40),
    "Wobri": (40, 90, 255),
    "Draplu": (20, 200, 160),
    "Oblem": (190, 255, 60),
}
YELLOW = (255, 235, 60)


def letters(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT, size)


def tag(d: ImageDraw.ImageDraw, x: float, y: float, text: str, colour, size: int) -> None:
    font = letters(size)
    w = d.textlength(text, font=font)
    d.rectangle((x, y - size - 5, x + w + 7, y), fill=colour)
    dark = colour[0] * 0.3 + colour[1] * 0.59 + colour[2] * 0.11 > 120
    d.text((x + 4, y - size - 4), text, font=font, fill=(0, 0, 0) if dark else (255, 255, 255))


def frame(d: ImageDraw.ImageDraw, box, colour, width: int = 3, scale: float = 1.0) -> None:
    x1, y1, x2, y2 = box
    cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / 2 * scale, (y2 - y1) / 2 * scale
    d.rectangle((cx - w, cy - h, cx + w, cy + h), outline=colour, width=width)


def hatch(d: ImageDraw.ImageDraw, box, colour) -> None:
    x1, y1, x2, y2 = (round(v) for v in box)
    for k in range(x1 - (y2 - y1), x2, 14):
        a, b = max(k, x1), min(k + y2 - y1, x2)
        if b > a:
            d.line((a, y2 - (a - k), b, y2 - (b - k)), fill=colour, width=2)
    d.rectangle((x1, y1, x2, y2), outline=colour, width=3)


def mp4(frames: list[np.ndarray], path: Path, ms: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    command = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        f"{1000 / ms}",
    ]
    command += ["-i", "-", "-an", "-threads", "1", "-c:v", "libx264", "-crf", "19", "-preset", "veryfast"]
    command += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", "-map_metadata", "-1", str(path)]
    subprocess.run(command, input=b"".join(f.tobytes() for f in frames), check=True)


def banner(detector: TinyDetector, folder: Path | None, seed: int = 26) -> None:
    """A long rack rolls by. Behind the line in the window the boxes of the network appear, the counters go up."""
    pw, ph, step, ms = 548, 176, 22, 100
    length = step * 108
    # a front view with four boards, the film shows the two in the middle
    options = ShelfOptions(boards=(4, 4), turn=(0, 0), roll=0, gap=(0.13, 0.13), overlap=(0.12, 0.12), leaning=0.07)
    shelf = make_shelf(seed, length, 620, replace(options, light=(0.98, 0.98), blur=(0, 0), noise=(0, 0)))
    floor = max(i.box[3] for i in shelf.items if i.board == 2 and not i.angle)
    top = round(floor) + 24 - 2 * ph
    rack = shelf.image.crop((0, top, length, top + 2 * ph))
    d = ImageDraw.Draw(rack)
    d.rectangle(
        (0, 0, 15, 2 * ph), fill=(118, 122, 130)
    )  # the upright of the rack hides the place where the film starts again
    d.rectangle((4, 0, 6, 2 * ph), fill=(170, 174, 182))
    for y in range(14, 2 * ph, 32):
        d.rectangle((9, y, 12, y + 12), fill=(60, 62, 70))
    wide = Image.new("RGB", (length + 2 * pw, 2 * ph))
    wide.paste(rack, (0, 0))
    wide.paste(rack.crop((0, 0, 2 * pw, 2 * ph)), (length, 0))
    found = [f for f in detector.predict(wide) if f.score >= 0.3]
    gaps = find_gaps([f.xyxy for f in found])
    line = round(2 * pw * 0.74)
    base = Ostry(840, 280)
    c = base.window(
        8,
        8,
        266,
        238,
        "shelfsight",
        "shelf",
        menu=["File", "View", "Help"],
        status=["Synthetic shelves", "no real shop"],
    )
    base.text(c.x + 9, c.y + 5, "ShelfSight", "h1", NAVY)
    base.lines(c.x + 10, c.y + 50, ["Finds products on shelves", "and the gaps between them."], "lead", step=19)
    facts = [
        ("tiles", "tiles for large photos"),
        ("chart", "a network of 187 000 numbers"),
        ("photos", "shelves drawn by code"),
        ("computer", "first version: Hackology II"),
    ]
    for i, (icon, text) in enumerate(facts):
        base.icon(icon, c.x + 10, c.b - 84 + 20 * i, 16)
        base.text(c.x + 32, c.b - 82 + 20 * i, text, "ui")
    frames = []
    for n in range(length // step):
        shift = n * step
        view = wide.crop((shift, 0, shift + 2 * pw, 2 * ph))
        d = ImageDraw.Draw(view)
        here = products = empty = 0
        for f in sorted(found, key=lambda f: f.xyxy[3]):
            x1, y1, x2, y2 = f.xyxy
            middle = (x1 + x2) / 2 - shift
            products += middle < line and (x1 + x2) / 2 < length + line
            if not -80 < middle < line:
                continue
            here += middle > 0
            age = (line - middle) / step
            scale = np.interp(age, [0, 1, 2, 3, 4], [1.55, 1.22, 0.94, 1.04, 1.0])
            colour = COLOUR[f.class_name]
            frame(d, (x1 - shift, y1, x2 - shift, y2), colour, 4 if age < 3 else 3, scale)
        for f in found:
            x1, y1, x2, _ = f.xyxy
            if -80 < (x1 + x2) / 2 - shift < line - 2 * step:
                tag(d, x1 - shift, y1 + 17, f.class_name, COLOUR[f.class_name], 13)
        for g in gaps:
            middle = (g[0] + g[2]) / 2 - shift
            empty += middle < line
            if -120 < middle < line:
                hatch(d, (g[0] - shift + 4, g[1], g[2] - shift - 4, g[3]), YELLOW)
                tag(d, g[0] - shift + 4, g[1] + 21, "gap", YELLOW, 16)
        d.line((line, 0, line, 2 * ph), fill=(255, 255, 255), width=3)
        s = base.copy()
        c = s.window(282, 14, 550, 232, "shelf.avi", "camera")
        s.foto(Box(c.x, c.y + 1, pw - 6, ph), view.crop((0, 0, 2 * (pw - 6), 2 * ph)))
        s.text(c.x + 6, c.b - 23, "products", "ui")
        s.sunken(Box(c.x + 58, c.b - 26, 50, 21), o.BLACK)
        s.text(c.x + 102, c.b - 23, f"{products:04d}", "monob", o.GREEN, 14, "ra")
        s.text(c.x + 122, c.b - 23, "gaps", "ui")
        s.sunken(Box(c.x + 152, c.b - 26, 36, 21), o.BLACK)
        s.text(c.x + 182, c.b - 23, f"{empty:02d}", "monob", YELLOW, 14, "ra")
        s.text(c.x + 204, c.b - 23, "boxes: the network, gaps: a rule", "ui", o.SHADOW)
        s.taskbar([("shelf", "shelfsight"), ("camera", "shelf.avi")], "01.01.2027", active=1)
        frames.append(s.gotowa())
    print("banner", len(frames), "frames,", zapisz(frames, ASSETS / "banner.webp", ms, 52), "bytes")
    if folder:
        mp4(frames, folder / "shelfsight_banner.mp4", ms)


def fit(image: Image.Image, scale: float) -> Image.Image:
    return image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)


def shrink(d: Detection, k: float) -> Detection:
    return replace(d, xyxy=tuple(v * k for v in d.xyxy))


def tiles(detector: TinyDetector, folder: Path | None, seed: int = 1) -> None:
    """One photo: looked at as a whole, cut into tiles, joined as in the first version and as now."""
    ms, pw, ph = 100, 604, 354
    shelf = make_shelf(seed, 1536, 1024)
    photo, wanted = shelf.image, sum(i.visible >= 0.25 for i in shelf.items)
    settings = TileSettings(256, 256, 0.25, 0.25)
    keep = 0.3
    small = [d for d in detector.predict_reduced(photo, 256) if d.score >= keep]
    big = photo
    photo = reduce(photo, detector.scale_for(photo))
    small = [shrink(d, photo.width / big.width) for d in small]
    pieces = [(t, [d for d in found if d.score >= keep]) for t, found in predict_pieces(detector, photo, settings)]
    flat = [d for _, found in pieces for d in found]
    old, new = merge_same_class_detections(flat, 0.70), join_tiles(pieces)
    k = min((2 * pw - 24) / photo.width, (2 * ph - 24) / photo.height)
    view = fit(big, k * photo.width / big.width)
    left, top = pw - view.width // 2, ph - view.height // 2
    grey = (52, 56, 66)
    base = Ostry(840, 446)
    c = base.window(
        8,
        8,
        824,
        404,
        "tiles.avi",
        "tiles",
        status=[
            f"Photo {big.width} x {big.height}",
            f"reduced to {photo.width} x {photo.height}",
            "tiles of 256 x 256",
            "every box is an answer of the network",
        ],
    )
    picture = Box(c.x + 1, c.y + 1, pw, ph)
    x0 = picture.r + 14
    base.text(x0, c.y + 6, "One photo", "h2", NAVY)
    base.text(x0, c.y + 34, f"{wanted} products to find", "ui")
    steps = [
        "1  the photo in one input",
        f"2  {len(pieces)} tiles, one by one",
        "3  joined as in May",
        "4  joined as now",
    ]
    frames: list[np.ndarray] = []

    def show(image: Image.Image, active: int, numbers: list[int | None], times: int = 1) -> None:
        s = base.copy()
        s.foto(picture, image)
        for i, text in enumerate(steps):
            y = c.y + 66 + i * 62
            if i == active:
                s.rect(Box(x0 - 5, y - 3, 196, 20), NAVY)
            s.text(x0, y, text, "uib" if i == active else "ui", o.WHITE if i == active else o.BLACK)
            s.sunken(Box(x0, y + 21, 64, 25), o.BLACK)
            if numbers[i] is not None:
                s.text(x0 + 57, y + 25, str(numbers[i]), "monob", o.GREEN if i == 3 else YELLOW, 16, "ra")
                s.text(x0 + 72, y + 27, "boxes", "ui")
        s.taskbar([("shelf", "shelfsight"), ("tiles", "tiles.avi")], "27.12.2026", active=1)
        frames.extend([s.gotowa()] * times)

    def canvas() -> tuple[Image.Image, ImageDraw.ImageDraw]:
        im = Image.new("RGB", (2 * pw, 2 * ph), grey)
        im.paste(view, (left, top))
        return im, ImageDraw.Draw(im)

    def place(d: Detection) -> tuple[float, ...]:
        x1, y1, x2, y2 = d.xyxy
        return left + x1 * k, top + y1 * k, left + x2 * k, top + y2 * k

    def with_boxes(found: list[Detection], names: bool = False) -> Image.Image:
        im, d = canvas()
        for f in found:
            colour = COLOUR[f.class_name] if names else (255, 110, 0) if f.cut else (60, 255, 90)
            frame(d, place(f), colour, 3)
        return im

    im, _ = canvas()
    show(im, 0, [None] * 4, 5)
    show(with_boxes(small), 0, [len(small), None, None, None], 14)
    order = list(range(len(pieces)))
    seen = 0
    z = big.width / photo.width
    crops = [
        big.crop((round(t.left * z), round(t.top * z), round(t.right * z), round(t.bottom * z))).resize(
            (round(t.width * k), round(t.height * k)), Image.Resampling.LANCZOS
        )
        for t, _ in pieces
    ]
    xs, ys = sorted({t.left for t, _ in pieces}), sorted({t.top for t, _ in pieces})
    side = crops[0].width
    small_tile = min(
        (2 * pw - 12 * (len(xs) + 1)) / len(xs) / side, (2 * ph - 12 * (len(ys) + 1)) / len(ys) / side, 0.9
    )
    space_x = (2 * pw - len(xs) * side * small_tile) / (len(xs) + 1)
    space_y = (2 * ph - len(ys) * side * small_tile) / (len(ys) + 1)

    def spread(part: float, done: int) -> Image.Image:
        """part 0: all tiles at their place, part 1: far apart and smaller."""
        im = Image.new("RGB", (2 * pw, 2 * ph), grey)
        z = 1 - (1 - small_tile) * part
        for n, (tile, found) in enumerate(pieces):
            col, row = xs.index(tile.left), ys.index(tile.top)
            ax, ay = left + tile.left * k, top + tile.top * k
            bx = space_x + col * (side * small_tile + space_x)
            by = space_y + row * (side * small_tile + space_y)
            x, y = ax + (bx - ax) * part, ay + (by - ay) * part
            t = crops[n] if z == 1 else fit(crops[n], z)
            if n >= done and part > 0.95:
                t = Image.blend(t, Image.new("RGB", t.size, grey), 0.55)
            t = t.copy()
            if n < done:
                d = ImageDraw.Draw(t)
                for f in found:
                    q = [(f.xyxy[i] - (tile.left, tile.top)[i % 2]) * k * z for i in range(4)]
                    d.rectangle(q, outline=(255, 110, 0) if f.cut else (60, 255, 90), width=2)
            im.paste(t, (round(x), round(y)))
        return im

    for part in (0.15, 0.4, 0.7, 0.9, 1.0):
        show(spread(part, 0), 1, [len(small), 0, None, None])
    for n in range(1, len(order) + 1):
        seen = sum(len(found) for _, found in pieces[:n])
        show(spread(1.0, n), 1, [len(small), seen, None, None], 3)
    show(spread(1.0, len(order)), 1, [len(small), len(flat), None, None], 5)
    for part in (0.9, 0.7, 0.4, 0.15):
        show(spread(part, len(order)), 1, [len(small), len(flat), None, None])
    show(with_boxes(flat), 1, [len(small), len(flat), None, None], 6)
    show(with_boxes(old), 2, [len(small), len(flat), len(old), None], 16)
    show(with_boxes(new, True), 3, [len(small), len(flat), len(old), len(new)], 24)
    print(
        "tiles",
        wanted,
        len(small),
        len(flat),
        len(old),
        len(new),
        len(frames),
        zapisz(frames, ASSETS / "tiles.webp", ms, 70),
    )
    if folder:
        mp4(frames, folder / "shelfsight_tiles.mp4", ms)


def learning(detector: TinyDetector, folder: Path | None, seed: int = 12) -> None:
    """The same photo after every job of the training, `shelfsight train --out runs/net` keeps the weights of each."""
    snapshots = sorted((ROOT / "runs" / "net" / "snapshots").glob("*.npz"), key=lambda p: int(p.stem))
    known = json.loads((WEIGHTS.with_name("training.json")).read_text(encoding="utf-8"))
    log, last = np.array(known["log"]), known["step"]
    snapshots = [p for p in snapshots if int(p.stem) <= last - 30 or int(p.stem) == last]
    shelf = make_shelf(seed, 1024, 704, ShelfOptions(boards=(4, 4), light=(0.9, 1.0), blur=(0, 0.3)))
    wanted, scale = sum(i.visible >= 0.25 for i in shelf.items), detector.scale_for(shelf.image)
    pw, ph = 512, 352
    base = Ostry(840, 424)
    c = base.window(8, 8, 526, 382, "same_photo.avi", "camera", active=False)
    b = base.window(542, 34, 290, 330, "training.log", "chart", status=["one thread, no graphics card"])
    frames, times = [], []
    for path in snapshots:
        step = int(path.stem)
        early = TinyDetector(path, threshold=0.3)
        found = early.on_smaller(shelf.image, scale, lambda small, early=early: predict_joined(early, small, TILES))
        view = shelf.image.copy()
        d = ImageDraw.Draw(view)
        for f in found:
            frame(d, f.xyxy, COLOUR[f.class_name], 3)
        for f in found:
            tag(d, f.xyxy[0], f.xyxy[1] + 17, f.class_name, COLOUR[f.class_name], 13)
        s = base.copy()
        s.foto(Box(c.x + 2, c.y + 1, pw, ph), view)
        s.text(b.x + 10, b.y + 6, f"step {step}", "h2", NAVY)
        s.text(b.x + 10, b.y + 36, f"{step * 18} tiles seen", "ui")
        s.text(b.x + 10, b.y + 54, f"{len(found)} boxes, {wanted} products", "ui")
        plot = Box(b.x + 10, b.y + 92, b.w - 20, b.h - 112)
        s.text(plot.x, plot.y - 16, "error while learning", "small")
        s.scope_grid(plot)
        until = log[log[:, 0] <= step + 10]
        total, top = last, (log[:, 1] + log[:, 2]).max()
        points = [
            (plot.x + 3 + (plot.w - 6) * t / total, plot.b - 4 - (plot.h - 8) * (a + z) / top)
            for t, a, z in until.tolist()
        ]
        if len(points) > 1:
            s.d.line([(round(x), round(y)) for x, y in points], fill=o.GREEN, width=2)
        s.text(plot.x, plot.b + 4, "0", "small")
        s.text(plot.r, plot.b + 4, f"{int(total)} steps", "small", anchor="ra")
        s.taskbar(
            [("shelf", "shelfsight"), ("camera", "same_photo.avi"), ("chart", "training.log")], "27.12.2026", active=2
        )
        frames.append(s.gotowa())
        times.append(900)
    times[-1] = 3500
    print("learning", len(frames), zapisz(frames, ASSETS / "learning.webp", times, 80))
    if folder:
        slow = [f for f, t in zip(frames, times, strict=True) for _ in range(t // 100)]
        mp4(slow, folder / "shelfsight_learning.mp4", 100)


def main() -> None:
    films = {"banner": banner, "tiles": tiles, "learning": learning}
    parser = argparse.ArgumentParser()
    parser.add_argument("films", nargs="*", default=list(films))
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--mp4", type=Path)
    args = parser.parse_args()
    detector = TinyDetector(args.weights, threshold=0.2)
    for name in args.films:
        films[name](detector, args.mp4)


if __name__ == "__main__":
    main()
