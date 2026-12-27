"""Boxes with names on a photo."""

from __future__ import annotations

from collections.abc import Sequence

from PIL import Image, ImageDraw, ImageFont

from shelfsight.inference.detector import Detection

COLOURS = (
    (208, 32, 32),
    (26, 152, 80),
    (16, 82, 206),
    (255, 120, 60),
    (0, 128, 128),
    (140, 80, 0),
    (242, 178, 51),
    (122, 59, 150),
)


def draw_boxes(
    image: Image.Image, detections: Sequence[Detection], gaps: Sequence[tuple] = (), names: bool = True
) -> Image.Image:
    out = image.convert("RGB")
    d = ImageDraw.Draw(out)
    size = max(11, round(max(image.size) / 110))
    font = ImageFont.load_default(size)
    line = max(2, size // 6)
    for x1, y1, x2, y2 in gaps:
        d.rectangle((x1, y1, x2, y2), outline=(255, 235, 60), width=line * 2)
    for item in detections:
        colour = COLOURS[item.class_index % len(COLOURS)]
        d.rectangle(item.xyxy, outline=colour, width=line)
        if names:
            text = f"{item.class_name or item.class_index} {item.score:.2f}"
            x, y = item.xyxy[0], max(0.0, item.xyxy[1] - size - 3)
            d.rectangle((x, y, x + d.textlength(text, font=font) + 5, y + size + 3), fill=colour)
            d.text((x + 3, y), text, font=font, fill=(255, 255, 255))
    return out
