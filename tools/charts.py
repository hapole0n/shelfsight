"""Draws the charts of the README from results.json, and the sheet with the worst errors from the photos of the study.

python tools/charts.py variants sizes conditions errors
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools" / "style"), str(ROOT / "src")]

import shelf_icon  # noqa: E402, F401
from wykres import CRUST, GRAY, NAVY, RED, TEAL, okno, plt  # noqa: E402

from shelfsight.evaluation.ap import iou_matrix  # noqa: E402
from shelfsight.net.detector import PRODUCT_HEIGHT  # noqa: E402
from shelfsight.shelves import PRODUCTS, make_shelf  # noqa: E402
from shelfsight.study import (  # noqa: E402
    HEIGHT,
    MAIN,
    TEST_SEEDS,
    WIDTH,
    assign,
    cut_by_the_edge,
    found_of,
    truth_of,
)

ASSETS = ROOT / "docs" / "assets"
FONT = str(ROOT / "tools" / "style" / "fonts" / "LiberationSans-Bold.ttf")
NAMES = {
    "colour": "colours only, no network",
    "whole_256": "whole photo in one input of 256 px",
    "tiles_full_new": "full size, tiles joined as now",
    "whole_full": "full size, one pass",
    "tiles_fit_old": "right size, tiles joined as in May",
    "tiles_fit_new": "right size, tiles joined as now",
    "whole_fit": "right size, one pass",
}


def variants(result: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.1), sharey=True, width_ratios=[1.25, 1])
    y = np.arange(len(NAMES))[::-1]
    rows = [result["variants"][n] for n in NAMES]
    colours = [GRAY, CRUST, TEAL, TEAL, NAVY, NAVY, NAVY]
    for value, place, colour in zip(rows, y, colours, strict=True):
        low, high = value["map50_interval"]
        axes[0].barh(place, value["map50"], color=colour, height=0.62)
        axes[0].plot([low, high], [place, place], color="black", lw=1.4)
        axes[0].text(high + 0.015, place, f"{100 * value['map50']:.1f} %", va="center", fontsize=10)
    axes[0].set(yticks=y, yticklabels=list(NAMES.values()), xlim=(0, 1.2), xticks=np.arange(0, 1.1, 0.2))
    axes[0].set_title("mAP at IoU 0.50, 95 % interval")
    for shift, size, colour in ((0.24, "small", RED), (0, "medium", TEAL), (-0.24, "large", NAVY)):
        name = {"small": "below 64 px", "medium": "64 to 112 px", "large": "112 px and more"}[size]
        axes[1].barh(y + shift, [r[f"map50_{size}"] for r in rows], height=0.22, color=colour, label=name)
    axes[1].set(xlim=(0, 1.0), title="the same, by height of the product")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower right", ncols=3, frameon=False, fontsize=9)
    for a in axes:
        a.grid(axis="y", visible=False)
        a.xaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f} %")
    status = [f"{result['photos']} drawn photos", f"{result['products']} products", "no real shop"]
    okno(fig, ASSETS / "variants.png", "tiles_or_not.csv", "chart", status=status)


def sizes(result: dict) -> None:
    rows = result["by_product_height"]
    x = [int(h) for h in rows]
    fig, ax = plt.subplots(figsize=(9.2, 3.2))
    for key, name, colour in (("map50", "IoU 0.50", NAVY), ("map50_95", "IoU 0.50 to 0.95", TEAL)):
        ax.plot(x, [r[key] for r in rows.values()], "s-", color=colour, label=name, ms=6)
    ax.axvline(PRODUCT_HEIGHT, color=RED, lw=1.2, ls="--")
    ax.text(PRODUCT_HEIGHT + 1.5, 0.05, f"{PRODUCT_HEIGHT:.0f} px, used from here on", color=RED, fontsize=10)
    ax.set(xlabel="height of the usual product in the picture that the network gets, px", ylim=(0, 1.03), xticks=x)
    ax.set_title("mAP by the size of the photo")
    ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f} %")
    ax.legend(loc="lower right")
    okno(fig, ASSETS / "sizes.png", "right_size.csv", "chart", status=["6 other photos", "not part of the measurement"])


def conditions(result: dict) -> None:
    """Red: products cut by the edge of the photo. Blue: whole ones, everything below the heading is only about them."""
    rows = list(result["recall_by"].items())
    fig, ax = plt.subplots(figsize=(9.2, 5.3))
    y, places, last = 0.0, [], None
    groups = [0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5]
    for (name, value), group in zip(rows, groups, strict=True):
        y -= 1.0 if group == last else 2.7 if group == 1 else 1.6
        if group == 1 != last:
            heading = {"ha": "right", "va": "center", "fontweight": "bold", "transform": ax.get_yaxis_transform()}
            ax.text(-0.016, y + 1.15, "only the whole ones:", **heading)
        last = group
        places.append(y)
        colour = RED if name.startswith("cut") else NAVY
        ax.plot(value["interval"], [y, y], color=colour, lw=2.4, solid_capstyle="butt")
        ax.plot(value["recall"], y, "s", color=colour, ms=7)
        text = f"{100 * value['recall']:.1f} %   of {value['products']}"
        ax.text(1.012, y, text, va="center", fontsize=9.5, transform=ax.get_yaxis_transform())
    low = min(v["interval"][0] for _, v in rows)
    ax.set(yticks=places, yticklabels=[n for n, _ in rows], xlim=(max(0, low - 0.04), 1.0))
    ax.set_title(
        f"Share of the products that are found, 95 % interval, score above {result['working_point']['threshold']}"
    )
    ax.xaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f} %")
    ax.grid(axis="y", visible=False)
    okno(
        fig,
        ASSETS / "conditions.png",
        "what_is_missed.csv",
        "chart",
        status=["same photos", "right size, tiles, joined as now"],
    )


def errors(result: dict, folder: Path) -> None:
    """The false boxes with the highest score of every kind and the largest free products that are missed."""
    threshold = result["working_point"]["threshold"]
    cases = []
    for seed in TEST_SEEDS:
        rows = json.loads((folder / f"{seed:06d}.json").read_text(encoding="utf-8"))["found"][MAIN]
        shelf = make_shelf(seed, WIDTH, HEIGHT)
        truth, found = truth_of(shelf), found_of(rows, threshold=threshold)
        hit = assign(truth, found)
        iou = iou_matrix(found.boxes, truth.boxes)
        for i in np.flatnonzero(hit == -1):
            best = int(iou[i].argmax()) if iou.shape[1] else -1
            overlap = iou[i, best] if best >= 0 else 0.0
            own = PRODUCTS[found.classes[i]].name
            real = PRODUCTS[truth.classes[best]].name
            if overlap >= 0.5 and own != real:
                kind, text = "wrong name", f"{real}, says {own}"
            elif overlap >= 0.5:
                kind, text = "twice", f"second box on {real}"
            elif overlap >= 0.1:
                kind, text = "wrong place", f"{own}, box too far off"
            else:
                kind, text = "nothing", f"says {own}, nothing there"
            cases.append(
                (
                    kind,
                    float(found.scores[i]),
                    f"{text}, {found.scores[i]:.2f}",
                    seed,
                    found.boxes[i],
                    truth.boxes[best],
                )
            )
        missed = set(np.flatnonzero(~truth.ignore)) - set(hit[hit >= 0])
        for k in missed:
            item = shelf.items[k]
            visible = f"{100 * item.visible:.0f} % visible"
            note = "cut by the photo" if cut_by_the_edge(item, shelf) else "leaning" if item.angle else visible
            weight = item.visible * (item.box[3] - item.box[1]) / 300
            cases.append(
                ("missed", weight, f"{PRODUCTS[item.category].name} missed, {note}", seed, None, np.array(item.box))
            )
    chosen, seeds = [], {}
    for kind, count in (("wrong name", 2), ("missed", 3), ("wrong place", 1), ("twice", 1), ("nothing", 1)):
        for case in sorted((c for c in cases if c[0] == kind), key=lambda c: -c[1]):
            if count and seeds.get((kind, case[3]), 0) < 1:
                chosen.append(case)
                seeds[kind, case[3]] = 1
                count -= 1
    rest = sorted((c for c in cases if c[0] == "missed" and c not in chosen), key=lambda c: -c[1])
    chosen = (chosen + rest)[:8]
    w, h, cap = 400, 330, 34
    sheet = Image.new("RGB", (4 * w + 40, 2 * (h + cap) + 24), (255, 255, 255))
    d, font = ImageDraw.Draw(sheet), ImageFont.truetype(FONT, 21)
    for n, (_, _, text, seed, wrong, real) in enumerate(chosen):
        photo = make_shelf(seed, WIDTH, HEIGHT).image
        focus = wrong if wrong is not None else real
        size = max(focus[2] - focus[0], (focus[3] - focus[1]) * w / h) * 2.1
        cx, cy = (focus[0] + focus[2]) / 2, (focus[1] + focus[3]) / 2
        cw, ch = size, size * h / w
        x, y = np.clip(cx - cw / 2, 0, WIDTH - cw), np.clip(cy - ch / 2, 0, HEIGHT - ch)
        crop = photo.resize((w, h), Image.Resampling.BICUBIC, box=(x, y, x + cw, y + ch))
        c, k = ImageDraw.Draw(crop), w / cw
        for box, colour, width in ((real, (255, 255, 255), 5), (wrong, (255, 40, 40), 4)):
            if box is not None:
                c.rectangle([(box[i] - (x, y)[i % 2]) * k for i in range(4)], outline=colour, width=width)
        px, py = 8 + (n % 4) * (w + 8), 8 + (n // 4) * (h + cap + 8)
        sheet.paste(crop, (px, py + cap))
        d.text((px + 2, py + 5), text, font=font, fill=(0, 0, 0))
    status = ["white: the product", "red: the answer of the network", "number: its score"]
    okno(sheet, ASSETS / "errors.png", "worst_errors.bmp", "error", status=status)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("charts", nargs="*", default=["variants", "sizes", "conditions", "errors"])
    parser.add_argument("--folder", type=Path, default=ROOT / "runs" / "study")
    args = parser.parse_args()
    result = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
    for name in args.charts:
        if name == "errors":
            errors(result, args.folder)
        else:
            {"variants": variants, "conditions": conditions, "sizes": sizes}[name](result)


if __name__ == "__main__":
    main()
