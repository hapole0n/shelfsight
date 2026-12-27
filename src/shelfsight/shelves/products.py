"""Eight invented products. Names, labels and colours belong to no real brand.

Some of them are alike on purpose: two bottles and two cans differ mainly in colour, the box and the bag have nearly
the same width.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache, lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

MASTER_HEIGHT = 360
VARIANTS = 4
RGB = tuple[int, int, int]


@dataclass(frozen=True)
class Product:
    name: str
    shape: str
    aspect: float  # width divided by height
    height: float  # share of the free height between two shelf boards
    colour: RGB
    second: RGB


PRODUCTS: tuple[Product, ...] = (
    Product("Miruk", "bottle", 0.32, 0.86, (188, 30, 38), (250, 244, 232)),
    Product("Tarplo", "bottle", 0.32, 0.84, (24, 122, 62), (250, 226, 96)),
    Product("Zublo", "can", 0.56, 0.48, (30, 84, 176), (236, 240, 246)),
    Product("Fenku", "can", 0.56, 0.48, (206, 44, 40), (255, 214, 72)),
    Product("Klunox", "carton", 0.46, 0.74, (242, 244, 246), (38, 118, 200)),
    Product("Wobri", "box", 0.68, 0.82, (244, 184, 36), (190, 52, 34)),
    Product("Draplu", "jar", 0.74, 0.52, (222, 112, 32), (250, 246, 236)),
    Product("Oblem", "bag", 0.72, 0.70, (120, 54, 142), (252, 208, 88)),
)


@cache
def master(index: int, variant: int) -> Image.Image:
    """The product standing straight, RGBA, 360 px high, drawn at twice the size and reduced."""
    product = PRODUCTS[index]
    h = MASTER_HEIGHT * 2
    w = round(h * product.aspect)
    rng = np.random.default_rng([index, variant, 77])
    accent = _accent(product, variant)
    mask = Image.new("L", (w, h), 0)
    colour = Image.new("RGB", (w, h), product.colour)
    m, d = ImageDraw.Draw(mask), ImageDraw.Draw(colour)
    round_body = product.shape in {"bottle", "can", "jar"}
    {"bottle": _bottle, "can": _can, "carton": _carton, "box": _box, "jar": _jar, "bag": _bag}[product.shape](
        m, d, w, h, product, accent, rng
    )
    x = np.linspace(-1, 1, w)
    if round_body:
        light = 0.50 + 0.56 * np.sqrt(np.clip(1 - (x * 0.96) ** 2, 0, 1)) + 0.30 * np.exp(-(((x + 0.45) / 0.10) ** 2))
    elif product.shape == "bag":
        light = 0.84 + 0.14 * np.cos(x * 2.6) + 0.07 * np.sin(x * 23 + variant) * np.abs(x)
    else:
        light = np.where(x > 0.80, 0.66, 1.0 - 0.06 * x)
    pixels = np.asarray(colour, float) * light[None, :, None]
    pixels += np.clip(light - 1.02, 0, 1)[None, :, None] * 220
    out = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)).convert("RGBA")
    out.putalpha(mask)
    return out.resize((w // 2, MASTER_HEIGHT), Image.LANCZOS)


@lru_cache(maxsize=6000)
def sprite(index: int, variant: int, height: int) -> Image.Image:
    source = master(index, variant)
    width = max(2, round(source.width * height / source.height))
    return source.resize(
        (width, height), Image.BILINEAR if height > 150 else Image.BOX if height < 40 else Image.HAMMING
    )


def _accent(product: Product, variant: int) -> RGB:
    choices = (product.second, (255, 255, 255), (30, 32, 44), (120, 200, 214))
    return (
        choices[variant % len(choices)]
        if product.name != "Klunox"
        else ((38, 118, 200), (44, 150, 92), (196, 60, 74), (90, 90, 160))[variant % 4]
    )


def _name(d: ImageDraw.ImageDraw, box: tuple[float, float, float, float], text: str, fill: RGB) -> None:
    x0, y0, x1, y1 = box
    size = 12
    while size < 300:
        left, top, right, bottom = d.textbbox((0, 0), text, font=ImageFont.load_default(size + 4))
        if right - left > (x1 - x0) * 0.86 or bottom - top > (y1 - y0) * 0.86:
            break
        size += 4
    d.text(((x0 + x1) / 2, (y0 + y1) / 2), text, font=ImageFont.load_default(size), fill=fill, anchor="mm")


def _ink(background: RGB) -> RGB:
    return (26, 28, 40) if sum(background) > 380 else (255, 255, 255)


def _bottle(m, d, w, h, p, accent, rng) -> None:
    neck, shoulder = 0.34, 0.36
    left = [(0.5 - neck / 2, 0.0), (0.5 - neck / 2, 0.16)]
    curve = [(0.5 - neck / 2 - (0.5 - neck / 2) * t**1.7, 0.16 + (shoulder - 0.16) * t) for t in np.linspace(0, 1, 14)]
    side = left + curve + [(0.0, 0.975), (0.04, 1.0)]
    points = side + [(1 - x, y) for x, y in reversed(side)]
    m.polygon([(x * (w - 1), y * (h - 1)) for x, y in points], fill=255)
    d.rectangle([0, 0, w, h * 0.085], fill=accent if sum(accent) < 700 else (226, 226, 226))
    d.line([(0, h * 0.09), (w, h * 0.09)], fill=(40, 40, 40), width=3)
    d.rectangle([0, h * 0.46, w, h * 0.78], fill=p.second)
    d.rectangle([0, h * 0.70, w, h * 0.75], fill=accent)
    _name(d, (0, h * 0.48, w, h * 0.66), p.name, _ink(p.second))


def _can(m, d, w, h, p, accent, rng) -> None:
    m.rounded_rectangle([0, 0, w - 1, h - 1], radius=w * 0.09, fill=255)
    for y in (0.0, 0.965):
        d.rectangle([0, h * y, w, h * (y + 0.035)], fill=(206, 208, 212))
    d.polygon([(0, h * 0.70), (w, h * 0.50), (w, h * 0.66), (0, h * 0.86)], fill=p.second)
    d.polygon([(0, h * 0.88), (w, h * 0.68), (w, h * 0.72), (0, h * 0.92)], fill=accent)
    _name(d, (w * 0.04, h * 0.18, w * 0.96, h * 0.48), p.name, (255, 255, 255))


def _carton(m, d, w, h, p, accent, rng) -> None:
    m.polygon(
        [
            (w * 0.10, 0),
            (w * 0.90, 0),
            (w * 0.90, h * 0.06),
            (w - 1, h * 0.20),
            (w - 1, h - 1),
            (0, h - 1),
            (0, h * 0.20),
            (w * 0.10, h * 0.06),
        ],
        fill=255,
    )
    d.rectangle([0, 0, w, h * 0.055], fill=(206, 212, 220))
    d.line([(0, h * 0.20), (w, h * 0.20)], fill=(170, 176, 186), width=4)
    d.rectangle([0, h * 0.62, w, h], fill=accent)
    d.ellipse([w * 0.18, h * 0.54, w * 0.70, h * 0.80], fill=(255, 255, 255))
    d.ellipse([w * 0.28, h * 0.60, w * 0.60, h * 0.74], fill=accent)
    _name(d, (0, h * 0.28, w * 0.80, h * 0.48), p.name, accent)


def _box(m, d, w, h, p, accent, rng) -> None:
    m.rectangle([0, 0, w - 1, h - 1], fill=255)
    d.rectangle([0, 0, w * 0.80, h * 0.12], fill=p.second)
    _name(d, (0, h * 0.14, w * 0.80, h * 0.38), p.name, p.second)
    d.ellipse([w * 0.12, h * 0.44, w * 0.68, h * 0.86], fill=accent)
    for _ in range(16):
        a, r = rng.uniform(0, 6.28), rng.uniform(0, 0.20)
        cx, cy = w * (0.40 + r * np.cos(a)), h * (0.65 + 0.72 * r * np.sin(a))
        d.ellipse([cx - w * 0.055, cy - w * 0.055, cx + w * 0.055, cy + w * 0.055], outline=(150, 84, 20), width=9)
    d.rectangle([0, h * 0.92, w, h], fill=p.second)


def _jar(m, d, w, h, p, accent, rng) -> None:
    m.rounded_rectangle([w * 0.05, 0, w * 0.95, h * 0.22], radius=w * 0.04, fill=255)
    m.rounded_rectangle([0, h * 0.20, w - 1, h - 1], radius=w * 0.13, fill=255)
    d.rectangle([0, 0, w, h * 0.20], fill=accent if sum(accent) < 700 else (212, 214, 218))
    for x in np.linspace(0.08, 0.92, 15):
        d.line([(w * x, h * 0.02), (w * x, h * 0.18)], fill=(120, 120, 124), width=3)
    d.rectangle([0, h * 0.38, w, h * 0.84], fill=p.second)
    d.rectangle([0, h * 0.76, w, h * 0.80], fill=p.colour)
    _name(d, (0, h * 0.42, w, h * 0.72), p.name, _ink(p.second))


def _bag(m, d, w, h, p, accent, rng) -> None:
    xs = np.linspace(0, 1, 40)
    bulge = [(0.03 * np.cos(6.28 * y) + 0.03, y) for y in np.linspace(0, 1, 30)]
    top = [(x, 0.012 * (i % 2)) for i, x in enumerate(np.linspace(0.06, 0.94, 30))]
    points = (
        top + [(1 - x, y) for x, y in bulge] + [(1 - x, 1.0) for x in xs[2:-2]] + [(x, y) for x, y in reversed(bulge)]
    )
    m.polygon([(x * (w - 1), y * (h - 1)) for x, y in points], fill=255)
    d.rectangle([0, 0, w, h * 0.07], fill=tuple(int(c * 0.75) for c in p.colour))
    d.ellipse([w * 0.08, h * 0.18, w * 0.92, h * 0.52], fill=p.second)
    _name(d, (w * 0.14, h * 0.24, w * 0.86, h * 0.46), p.name, p.colour)
    for _ in range(14):
        cx, cy = w * rng.uniform(0.15, 0.85), h * rng.uniform(0.62, 0.88)
        d.ellipse(
            [cx - w * 0.08, cy - w * 0.06, cx + w * 0.08, cy + w * 0.06], fill=accent, outline=(90, 40, 30), width=4
        )
