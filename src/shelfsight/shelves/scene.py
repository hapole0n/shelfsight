"""A photo of shelves that never existed, with boxes that are known exactly.

The rack is drawn from the front, then the whole picture goes through one homography. The outline of every product goes
through the same homography, so its box is the box of its true outline and not of a guessed rectangle.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from shelfsight.shelves.products import PRODUCTS, VARIANTS, sprite

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class ShelfOptions:
    """What can vary. Ranges are inclusive, one value is drawn per photo."""

    boards: tuple[int, int] = (4, 10)
    turn: tuple[float, float] = (-0.22, 0.22)  # camera from the side: change of the scale over the width
    roll: float = 1.5  # degrees
    gap: tuple[float, float] = (0.02, 0.16)  # chance of an empty place after a product
    overlap: tuple[float, float] = (0.0, 0.45)  # chance that a product is pushed over its neighbour
    leaning: float = 0.05  # chance that a product leans by 8 to 28 degrees
    light: tuple[float, float] = (0.35, 1.15)
    blur: tuple[float, float] = (0.0, 1.3)
    noise: tuple[float, float] = (1.0, 7.0)


@dataclass(frozen=True)
class Item:
    category: int
    box: Box  # x1, y1, x2, y2 of the whole outline, also where a neighbour hides it, cut at the border of the photo
    visible: float  # share of the outline that is not hidden by other products
    angle: float  # degrees from standing straight
    board: int


@dataclass(frozen=True)
class Gap:
    box: Box
    board: int


@dataclass
class Shelf:
    image: Image.Image
    items: list[Item]
    gaps: list[Gap]
    light: float
    blur: float
    seed: int
    extra: dict = field(default_factory=dict)


def homography(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The 3x3 matrix that takes four source points to four target points."""
    rows = []
    for (x, y), (u, v) in zip(source, target, strict=True):
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
    solution = np.linalg.solve(np.asarray(rows, float), np.asarray(target, float).reshape(-1))
    return np.append(solution, 1.0).reshape(3, 3)


def project(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    p = np.column_stack([points, np.ones(len(points))]) @ matrix.T
    return p[:, :2] / p[:, 2:]


def make_shelf(seed: int, width: int = 1536, height: int = 1024, options: ShelfOptions | None = None) -> Shelf:
    o = options or ShelfOptions()
    rng = np.random.default_rng(seed)
    corners, front_w, front_h = _camera(rng, width, height, o)
    to_front = homography(np.array([[0, 0], [width, 0], [width, height], [0, height]], float), corners)
    to_photo = np.linalg.inv(to_front)

    rack, placed, gaps = _rack(rng, front_w, front_h, o)
    coefficients = (to_front / to_front[2, 2]).reshape(-1)[:8]
    photo = rack.transform((width, height), Image.Transform.PERSPECTIVE, tuple(coefficients), Image.Resampling.BILINEAR)
    light, blur = float(rng.uniform(*o.light)), float(rng.uniform(*o.blur))
    photo = _camera_effects(rng, photo, light, blur, float(rng.uniform(*o.noise)))

    items = []
    for category, outline, visible, angle, board in placed:
        box = _clip(_bounds(project(to_photo, outline)), width, height)
        if box is not None:
            items.append(Item(category, box, visible, angle, board))
    free = []
    for (x0, y0, x1, y1), board in gaps:
        whole = _bounds(project(to_photo, np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)))
        if whole[0] >= 0 and whole[1] >= 0 and whole[2] <= width and whole[3] <= height:
            free.append(Gap(whole, board))
    return Shelf(photo, items, free, light, blur, seed)


def _camera(rng, width: int, height: int, o: ShelfOptions) -> tuple[np.ndarray, int, int]:
    """Where the four corners of the photo lie on the front of the rack."""
    turn, tilt = rng.uniform(*o.turn), rng.uniform(-0.05, 0.05)
    c = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float) * [width / 2, height / 2]
    scale = 1 + turn * c[:, 0] / width + tilt * c[:, 1] / height
    a = np.deg2rad(rng.uniform(-o.roll, o.roll))
    c = (c * scale[:, None]) @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    c -= c.min(0) - 6
    front_w, front_h = (np.ceil(c.max(0)) + 6).astype(int)
    return c, int(front_w), int(front_h)


def _rack(rng, w: int, h: int, o: ShelfOptions):
    panel = np.array(
        [(226, 224, 216), (200, 204, 208), (150, 154, 160), (96, 92, 92), (196, 170, 134)][rng.integers(5)], float
    )
    rows = np.linspace(1.04, 0.82, 64)[:, None, None] * panel
    boards = int(rng.integers(o.boards[0], o.boards[1] + 1))
    pitch = h / (boards - rng.uniform(0.0, 0.7))
    rack = Image.new("RGB", (w, h), tuple(int(c) for c in panel))
    d = ImageDraw.Draw(rack)
    owner = np.full((h, w), -1, np.int32)
    areas: list[int] = []
    placed, gaps = [], []
    offset = -rng.uniform(0.0, 0.5) * pitch
    edge = max(3, round(pitch * 0.10))
    edge_colour = tuple(int(c) for c in np.clip(panel * rng.uniform(0.55, 1.15) + rng.uniform(-10, 25), 20, 250))
    board = 0
    shade = Image.fromarray(np.clip(rows, 0, 255).astype(np.uint8))
    while offset + pitch * 0.4 < h:
        floor = round(offset + pitch - edge)
        top = round(offset)
        rack.paste(shade.resize((w, max(1, floor - top))), (0, top))
        d.rectangle([0, top, w, top + max(1, round(pitch * 0.06))], fill=tuple(int(c * 0.5) for c in panel))
        _fill_board(rng, rack, d, owner, areas, placed, gaps, w, floor, pitch - edge, board, o)
        d.rectangle([0, floor, w, floor + edge], fill=edge_colour)
        d.line([(0, floor), (w, floor)], fill=tuple(min(255, c + 40) for c in edge_colour), width=max(1, edge // 8))
        _tags(rng, d, w, floor, edge)
        offset += pitch
        board += 1
    seen = np.bincount(owner[owner >= 0], minlength=len(areas))
    result = []
    for i, (category, outline, angle, b) in enumerate(placed):
        inside = areas[i]
        result.append((category, outline, float(seen[i] / inside) if inside else 0.0, angle, b))
    return rack, result, gaps


def _fill_board(rng, rack, d, owner, areas, placed, gaps, w, floor, free, board, o) -> None:
    """Places products from left to right in groups of the same kind. Whoever is placed later stands in front."""
    x = -rng.uniform(0, free * 0.6)
    gap_chance, overlap_chance = rng.uniform(*o.gap), rng.uniform(*o.overlap)
    before = False
    while x < w:
        kind = int(rng.integers(len(PRODUCTS)))
        variant = int(rng.integers(VARIANTS))
        product = PRODUCTS[kind]
        height = max(6, round(free * product.height * rng.uniform(0.90, 1.06)))
        width = height * product.aspect
        for _ in range(int(rng.integers(2, 8))):
            if x > w:
                return
            if before and rng.random() < gap_chance:
                empty = width * rng.uniform(1.15, 2.2)
                gaps.append(((x, floor - height, x + empty, floor), board))
                x += empty
                before = False
                continue
            angle = float(rng.uniform(8, 28) * rng.choice([-1, 1])) if rng.random() < o.leaning else 0.0
            picture = sprite(kind, variant, height)
            if angle:
                picture = picture.rotate(angle, Image.Resampling.BICUBIC, expand=True)
                picture = picture.crop(picture.getbbox())
            if before and rng.random() < overlap_chance:
                x -= width * rng.uniform(0.15, 0.55)
            left, top = round(x), floor - picture.height + (round(free * 0.02) if rng.random() < 0.3 else 0)
            _place(rack, d, owner, areas, placed, picture, left, top, kind, angle, board, floor)
            x = left + picture.width + width * rng.uniform(0.02, 0.14)
            before = True


def _place(rack, d, owner, areas, placed, picture, left, top, kind, angle, board, floor) -> None:
    mask = np.asarray(picture.getchannel("A")) > 127
    rows = np.flatnonzero(mask.any(1))
    first, last = mask.argmax(1)[rows], mask.shape[1] - mask[:, ::-1].argmax(1)[rows]
    outline = np.concatenate(
        [
            np.column_stack([first, rows]),
            np.column_stack([last, rows]),
            np.column_stack([first, rows + 1]),
            np.column_stack([last, rows + 1]),
        ]
    )
    outline = outline + np.array([left, top])
    h, w = owner.shape
    x0, y0, x1, y1 = max(0, left), max(0, top), min(w, left + picture.width), min(h, top + picture.height)
    if x1 <= x0 or y1 <= y0:
        return
    part = mask[y0 - top : y1 - top, x0 - left : x1 - left]
    owner[y0:y1, x0:x1][part] = len(areas)
    areas.append(int(part.sum()))
    d.ellipse([left - 2, floor - 3, left + picture.width + 2, floor + 2], fill=(60, 58, 56))
    rack.paste(picture, (left, top), picture)
    placed.append((kind, outline.astype(float), angle, board))


def _tags(rng, d, w, floor, edge) -> None:
    """Price tags on the front of the board."""
    x = rng.uniform(0, 5 * edge)
    while x < w:
        tw, th = edge * rng.uniform(1.8, 2.6), edge * 0.86
        colour = [(252, 252, 248), (252, 224, 72), (240, 96, 80)][int(rng.choice(3, p=[0.72, 0.2, 0.08]))]
        d.rectangle([x, floor + 1, x + tw, floor + 1 + th], fill=colour)
        if edge > 7:
            for k in range(3):
                d.rectangle(
                    [x + tw * (0.1 + 0.17 * k), floor + 1 + th * 0.2, x + tw * (0.2 + 0.17 * k), floor + 1 + th * 0.75],
                    fill=(20, 20, 24),
                )
            d.line([(x + tw * 0.66, floor + 1 + th * 0.35), (x + tw * 0.92, floor + 1 + th * 0.35)], fill=(90, 90, 90))
        x += tw + edge * rng.uniform(1.0, 9.0)


def _camera_effects(rng, photo: Image.Image, light: float, blur: float, noise: float) -> Image.Image:
    if blur > 0.25:
        photo = photo.filter(ImageFilter.GaussianBlur(blur))
    a = np.asarray(photo, np.float32)
    h, w = a.shape[:2]
    gx, gy = rng.uniform(-0.18, 0.18, 2)
    field_x = 1 + gx * np.linspace(-1, 1, w, dtype=np.float32)
    field_y = 1 + gy * np.linspace(-1, 1, h, dtype=np.float32)
    tint = np.array([rng.uniform(0.93, 1.07), 1.0, rng.uniform(0.90, 1.07)], np.float32) * light
    a = a * (field_x[None, :, None] * field_y[:, None, None]) * tint
    grain = rng.standard_normal((h, w, 1), np.float32)
    return Image.fromarray(np.clip(a + grain * noise, 0, 255).astype(np.uint8))


def _bounds(points: np.ndarray) -> Box:
    (x0, y0), (x1, y1) = points.min(0), points.max(0)
    return float(x0), float(y0), float(x1), float(y1)


def _clip(box: Box, width: int, height: int) -> Box | None:
    x0, y0, x1, y1 = max(box[0], 0.0), max(box[1], 0.0), min(box[2], float(width)), min(box[3], float(height))
    whole = (box[2] - box[0]) * (box[3] - box[1])
    if x1 <= x0 or y1 <= y0 or (x1 - x0) * (y1 - y0) < 0.2 * whole:
        return None
    return x0, y0, x1, y1
