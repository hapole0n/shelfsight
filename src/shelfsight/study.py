"""The tables and charts of the README: one network with and without tiles, at two sizes of the photo, two ways of
joining, a baseline without a network.

The photos are drawn from seeds that the training never uses. The work can be stopped: every finished photo is a file.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np

from shelfsight.baseline import ColourBaseline
from shelfsight.evaluation.ap import Found, Truth, average_precision, interval, match, resamples, summary
from shelfsight.evaluation.perfect import perfect_pieces
from shelfsight.inference.detector import Detection
from shelfsight.inference.ensemble import iou_matrix, join_tiles, merge_same_class_detections
from shelfsight.inference.gaps import find_gaps
from shelfsight.inference.tiled_inference import TileSettings, predict_pieces
from shelfsight.net.detector import TinyDetector
from shelfsight.net.targets import SEEN
from shelfsight.shelves import PRODUCTS, Shelf, make_shelf
from shelfsight.shelves.scene import Item

WIDTH, HEIGHT = 1536, 1024
TEST_SEEDS, TUNE_SEEDS, SIZE_SEEDS = range(1, 41), range(101, 109), range(111, 117)
PRODUCT_HEIGHTS = (12, 16, 24, 32, 40, 48, 64, 80, 100)
MAIN = "tiles_fit_new"
SIZES = {"small": (0.0, 64.0), "medium": (64.0, 112.0), "large": (112.0, 1e9)}
ROUNDS = 1000


def tile_settings(overlap: float) -> TileSettings:
    return TileSettings(256, 256, overlap, overlap)


def look(shelf: Shelf, detector: TinyDetector, colour: ColourBaseline) -> dict:
    """All variants on one photo: rows of x1, y1, x2, y2, score, class, and the processor time."""
    out: dict = {"found": {}, "seconds": {}}

    def run(name: str, action: Callable[[], list[Detection]], before: float = 0.0) -> None:
        begin = time.process_time()
        found = action()
        out["seconds"][name] = round(before + time.process_time() - begin, 4)
        out["found"][name] = as_rows(found)

    photo = shelf.image
    run("colour", lambda: colour.predict_source(photo))
    run("whole_256", lambda: detector.predict_reduced(photo, 256))
    begin = time.process_time()
    scale = detector.scale_for(photo)
    choosing = time.process_time() - begin
    out["scale"] = scale
    for size, k, first in (("full", 1.0, 0.0), ("fit", scale, choosing)):
        run(f"whole_{size}", partial(detector.on_smaller, photo, k, detector.predict_source), first)
        for overlap in (0.25,) if size == "full" else (0.25, 0.0, 0.5):
            name = f"tiles_{size}" + ("" if overlap == 0.25 else f"_{round(100 * overlap)}")
            kept: list = []

            def cut(small, settings, kept) -> list[Detection]:
                kept[:] = predict_pieces(detector, small, settings)
                return []

            begin = time.process_time()
            detector.on_smaller(photo, k, partial(cut, settings=tile_settings(overlap), kept=kept))
            spent = first + time.process_time() - begin
            flat = [d for _, found in kept for d in found]
            out.setdefault("tiles", {})[name] = len(kept)
            if overlap == 0.25:
                old = partial(merge_same_class_detections, flat, 0.70)
                run(f"{name}_old", partial(detector.on_smaller, photo, k, lambda _, old=old: old()), spent)
            new = partial(join_tiles, kept)
            run(f"{name}_new", partial(detector.on_smaller, photo, k, lambda _, new=new: new()), spent)
    return out


def as_rows(found: list[Detection]) -> list[list]:
    return [[*(round(v, 1) for v in d.xyxy), round(d.score, 4), d.class_index] for d in found]


def look_at_sizes(shelf: Shelf, detector: TinyDetector) -> dict:
    """One pass over the photo, reduced so that its usual product gets a certain height."""
    usual = float(np.median([_height(i) for i in shelf.items if i.visible > 0.6]))
    found = {}
    for wanted in PRODUCT_HEIGHTS:
        rows = detector.on_smaller(shelf.image, min(1.0, wanted / usual), detector.predict_source)
        found[str(wanted)] = as_rows(rows)
    return {"found": found}


def collect(folder: Path, seconds: float, detector: TinyDetector, part: int = 0, parts: int = 1) -> tuple[int, int]:
    """Works until the time is over. Returns how many photos are done and how many there are.
    Parts can run side by side."""
    folder.mkdir(parents=True, exist_ok=True)
    begin, colour = time.monotonic(), None
    seeds = [*TUNE_SEEDS, *SIZE_SEEDS, *TEST_SEEDS]
    for seed in seeds[part::parts]:
        path = folder / f"{seed:06d}.json"
        if path.exists():
            continue
        if time.monotonic() - begin > seconds:
            break
        shelf = make_shelf(seed, WIDTH, HEIGHT)
        if seed in SIZE_SEEDS:
            rows = look_at_sizes(shelf, detector)
        else:
            colour = colour or ColourBaseline.learn()
            rows = look(shelf, detector, colour)
        path.write_text(json.dumps(rows), encoding="utf-8")
    return sum((folder / f"{s:06d}.json").exists() for s in seeds), len(seeds)


def truth_of(shelf: Shelf, one_class: bool = False) -> Truth:
    boxes = np.array([i.box for i in shelf.items], float).reshape(-1, 4)
    classes = np.array([0 if one_class else i.category for i in shelf.items], int)
    return Truth(boxes, classes, np.array([i.visible < SEEN for i in shelf.items], bool))


def found_of(rows: list, one_class: bool = False, threshold: float = 0.0) -> Found:
    a = np.array([r for r in rows if r[4] >= threshold], float).reshape(-1, 6)
    return Found(a[:, :4], np.zeros(len(a), int) if one_class else a[:, 5].astype(int), a[:, 4])


def assign(truth: Truth, found: Found, iou: float = 0.5) -> np.ndarray:
    """For every detection the product it is matched to, best score first. -1: none, -2: a product that is ignored."""
    table = iou_matrix(found.boxes, truth.boxes) * (found.classes[:, None] == truth.classes[None, :])
    result, free = np.full(len(found.scores), -1), np.ones(len(truth.classes), bool)
    for i in np.argsort(-found.scores, kind="stable"):
        row = np.where(free & ~truth.ignore, table[i], 0)
        if len(row) and row.max() >= iou:
            result[i] = row.argmax()
            free[result[i]] = False
        elif len(row) and (table[i] * truth.ignore).max() >= iou:
            result[i] = -2
    return result


def best_threshold(truths: list[Truth], rows: list[list]) -> tuple[float, float]:
    """The score with the best F1 on photos that are used for nothing else."""
    best = (0.0, 0.0)
    for threshold in np.arange(0.10, 0.75, 0.025):
        right = wrong = wanted = 0
        for t, r in zip(truths, rows, strict=True):
            a = assign(t, found_of(r, threshold=threshold))
            right, wrong, wanted = right + (a >= 0).sum(), wrong + (a == -1).sum(), wanted + (~t.ignore).sum()
        f1 = 2 * right / max(1, right + wrong + wanted)
        if f1 > best[0]:
            best = (float(f1), float(threshold))
    return round(best[1], 3), round(best[0], 4)


def score_variant(truths: list[Truth], rows: list[list], weights: np.ndarray) -> tuple[dict, np.ndarray]:
    found = [found_of(r) for r in rows]
    matches = [match(truths, found, k) for k in range(len(PRODUCTS))]
    map50, map5095 = summary(matches)
    drawn = np.array([summary(matches, w) for w in weights])
    result = {
        "map50": round(map50, 4),
        "map50_interval": interval(drawn[:, 0]),
        "map50_95": round(map5095, 4),
        "map50_95_interval": interval(drawn[:, 1]),
        "ap50_by_product": {
            p.name: round(float(average_precision(m)[0]), 4) for p, m in zip(PRODUCTS, matches, strict=True)
        },
    }
    for name, (low, high) in SIZES.items():
        part = [match(truths, found, k, low, high) for k in range(len(PRODUCTS))]
        some = [summary(part, w)[0] for w in weights[:300]]
        result[f"map50_{name}"] = round(summary(part)[0], 4)
        result[f"map50_{name}_interval"] = interval(some)
    single_truth = [Truth(t.boxes, np.zeros_like(t.classes), t.ignore) for t in truths]
    any_product = match(single_truth, [found_of(r, one_class=True) for r in rows], 0)
    result["ap50_any_product"] = round(float(average_precision(any_product)[0]), 4)
    return result, drawn


def cut_by_the_edge(item: Item, shelf: Shelf) -> bool:
    """The product goes on outside the photo. The generator cuts its box there, so a side lies exactly on the edge."""
    x1, y1, x2, y2 = item.box
    return x1 <= 0 or y1 <= 0 or x2 >= shelf.image.width or y2 >= shelf.image.height


def recall_by(shelves: list[Shelf], hits: list[np.ndarray], weights: np.ndarray) -> dict:
    """Share of the products that are found: whole ones against those that the edge of the photo cuts, then only the
    whole ones by size, by how much is hidden, by angle, by light, by blur.

    A cut product has a cut box, so it would pass for a small one. `cut_left_out` counts the cut ones of a group.
    """
    edge: dict[str, Callable] = {
        "whole on the photo": lambda i, s: not cut_by_the_edge(i, s),
        "cut by the edge of the photo": cut_by_the_edge,
    }
    whole: dict[str, Callable] = {
        "small, below 64 px": lambda i, s: _height(i) < 64,
        "medium, 64 to 112 px": lambda i, s: 64 <= _height(i) < 112,
        "large, 112 px and more": lambda i, s: _height(i) >= 112,
        "hidden, 25 to 60 % visible": lambda i, s: i.visible < 0.6,
        "partly hidden, 60 to 95 %": lambda i, s: 0.6 <= i.visible < 0.95,
        "free, 95 % and more": lambda i, s: i.visible >= 0.95,
        "straight": lambda i, s: i.angle == 0,
        "leaning, 8 to 28 degrees": lambda i, s: i.angle != 0,
        "dark photo, light below 0.55": lambda i, s: s.light < 0.55,
        "normal light": lambda i, s: s.light >= 0.55,
        "sharp photo, blur below 0.5 px": lambda i, s: s.blur < 0.5,
        "blurred photo, 0.9 px and more": lambda i, s: s.blur >= 0.9,
    }
    out = {}
    for name, belongs in (edge | whole).items():
        asked, found, left_out = np.zeros(len(shelves)), np.zeros(len(shelves)), 0
        for n, (shelf, hit) in enumerate(zip(shelves, hits, strict=True)):
            for k, item in enumerate(shelf.items):
                if item.visible < SEEN or not belongs(item, shelf):
                    continue
                if name in whole and cut_by_the_edge(item, shelf):
                    left_out += 1
                    continue
                asked[n] += 1
                found[n] += hit[k]
        with np.errstate(invalid="ignore", divide="ignore"):
            drawn = (weights @ found) / (weights @ asked)
        out[name] = {
            "products": int(asked.sum()),
            "found": int(found.sum()),
            "recall": round(float(found.sum() / max(1, asked.sum())), 4),
            "interval": interval(drawn),
        } | ({"cut_left_out": left_out} if name in whole else {})
    return out


def _height(item) -> float:
    return item.box[3] - item.box[1]


def kinds_of_error(truths: list[Truth], rows: list[list], threshold: float) -> tuple[dict, dict]:
    """What the false boxes are, and which products are taken for which."""
    kinds, confused = Counter(), Counter()
    for t, r in zip(truths, rows, strict=True):
        f = found_of(r, threshold=threshold)
        a = assign(t, f)
        iou = iou_matrix(f.boxes, t.boxes)
        for i in np.flatnonzero(a == -1):
            same = iou[i] * (t.classes == f.classes[i])
            other = iou[i] * (t.classes != f.classes[i])
            if other.max(initial=0) >= 0.5 and other.max() > same.max(initial=0):
                kinds["wrong product"] += 1
                confused[f"{PRODUCTS[t.classes[other.argmax()]].name} taken for {PRODUCTS[f.classes[i]].name}"] += 1
            elif same.max(initial=0) >= 0.5:
                kinds["second box for one product"] += 1
            elif max(same.max(initial=0), other.max(initial=0)) >= 0.1:
                kinds["box in the wrong place"] += 1
            else:
                kinds["nothing there"] += 1
        kinds["right"] += int((a >= 0).sum())
        kinds["missed"] += int((~t.ignore).sum() - (a >= 0).sum())
    return dict(kinds.most_common()), dict(confused.most_common(8))


def gap_score(shelves: list[Shelf], boxes: list[list[tuple]]) -> dict:
    right = found_all = wanted = 0
    for shelf, own in zip(shelves, boxes, strict=True):
        real = [g.box for g in shelf.gaps]
        found = find_gaps(own, shelf.image.height)
        free = set(range(len(real)))
        for f in found:
            hit = next((k for k in free if _same_gap(f, real[k])), None)
            if hit is not None:
                free.remove(hit)
                right += 1
        found_all, wanted = found_all + len(found), wanted + len(real)
    return {
        "gaps": wanted,
        "reported": found_all,
        "right": right,
        "precision": round(right / max(1, found_all), 4),
        "recall": round(right / max(1, wanted), 4),
    }


def _same_gap(a: tuple, b: tuple) -> bool:
    wide = min(a[2], b[2]) - max(a[0], b[0])
    high = min(a[3], b[3]) - max(a[1], b[1])
    return wide > 0.5 * (max(a[2], b[2]) - min(a[0], b[0])) and high > 0.5 * min(a[3] - a[1], b[3] - b[1])


def joining_alone(shelves: list[Shelf], overlap: float = 0.25) -> dict:
    """How many boxes are left when every tile gives perfect answers. Only the joining can make mistakes here."""
    products = pieces_count = old = new = 0
    for shelf in shelves:
        boxes, classes = np.array([i.box for i in shelf.items]), np.array([i.category for i in shelf.items])
        pieces = perfect_pieces(boxes, classes, tile_settings(overlap), WIDTH, HEIGHT)
        flat = [d for _, found in pieces for d in found]
        products, pieces_count = products + len(boxes), pieces_count + len(flat)
        old += len(merge_same_class_detections(flat, 0.70))
        new += len(join_tiles(pieces))
    return {"products": products, "boxes_in_tiles": pieces_count, "joined_as_before": old, "joined_now": new}


def height_of_large(shelves: list[Shelf], rows: list[list], least: float = 150.0) -> dict:
    """Height of the box divided by the true height, for free products of `least` pixels and more that have a box."""
    ratios = []
    for shelf, r in zip(shelves, rows, strict=True):
        f = found_of(r, threshold=0.3)
        middle = (f.boxes[:, :2] + f.boxes[:, 2:]) / 2
        for item in shelf.items:
            low, high = np.array(item.box[:2]), np.array(item.box[2:])
            if high[1] - low[1] < least or item.visible < 0.95:
                continue
            here = (f.classes == item.category) & (np.abs(middle - (low + high) / 2) < 0.25 * (high - low)).all(1)
            if here.any():
                best = np.flatnonzero(here)[f.scores[here].argmax()]
                ratios.append((f.boxes[best, 3] - f.boxes[best, 1]) / (high[1] - low[1]))
    return {"products": len(ratios), "median_share_of_the_true_height": round(float(np.median(ratios)), 3)}


def sweep(folder: Path) -> dict:
    """mAP on six other photos by the height of the usual product. PRODUCT_HEIGHT in detector.py comes from here."""
    truths = [truth_of(make_shelf(s, WIDTH, HEIGHT)) for s in SIZE_SEEDS]
    rows = [json.loads((folder / f"{s:06d}.json").read_text(encoding="utf-8"))["found"] for s in SIZE_SEEDS]
    out = {}
    for wanted in PRODUCT_HEIGHTS:
        found = [found_of(r[str(wanted)]) for r in rows]
        map50, map5095 = summary([match(truths, found, k) for k in range(len(PRODUCTS))])
        out[str(wanted)] = {"map50": round(map50, 4), "map50_95": round(map5095, 4)}
    return out


def evaluate(folder: Path) -> dict:
    rows = {s: json.loads((folder / f"{s:06d}.json").read_text(encoding="utf-8")) for s in (*TUNE_SEEDS, *TEST_SEEDS)}
    tune, shelves = ([make_shelf(s, WIDTH, HEIGHT) for s in seeds] for seeds in (TUNE_SEEDS, TEST_SEEDS))
    truths = [truth_of(s) for s in shelves]
    weights = resamples(len(shelves), ROUNDS)
    results, drawn = {}, {}
    for name in rows[TEST_SEEDS[0]]["found"]:
        results[name], drawn[name] = score_variant(truths, [rows[s]["found"][name] for s in TEST_SEEDS], weights)
        results[name]["seconds_per_photo"] = round(float(np.mean([rows[s]["seconds"][name] for s in TEST_SEEDS])), 2)
    pairs = [(MAIN, other) for other in results if other != MAIN]
    differences = {
        f"{a} minus {b}": {
            "map50": round(results[a]["map50"] - results[b]["map50"], 4),
            "interval": interval(drawn[a][:, 0] - drawn[b][:, 0]),
        }
        for a, b in pairs
    }
    mine = [rows[s]["found"][MAIN] for s in TEST_SEEDS]
    threshold, tune_f1 = best_threshold([truth_of(s) for s in tune], [rows[s]["found"][MAIN] for s in TUNE_SEEDS])
    hits, counts, right, wrong = [], [], 0, 0
    for t, r in zip(truths, mine, strict=True):
        f = found_of(r, threshold=threshold)
        a = assign(t, f)
        hit = np.zeros(len(t.classes), bool)
        hit[a[a >= 0]] = True
        hits.append(hit)
        right, wrong = right + int((a >= 0).sum()), wrong + int((a == -1).sum())
        counts.append((int((~t.ignore).sum()), int((a != -2).sum())))
    wanted = sum(c[0] for c in counts)
    kinds, confused = kinds_of_error(truths, mine, threshold)
    return {
        "photos": len(shelves),
        "photo_size": [WIDTH, HEIGHT],
        "products": wanted,
        "products_hidden_too_much": int(sum(t.ignore.sum() for t in truths)),
        "main": MAIN,
        "variants": results,
        "differences_map50": differences,
        "working_point": {
            "threshold": threshold,
            "chosen_on_photos": len(TUNE_SEEDS),
            "f1_there": tune_f1,
            "precision": round(right / max(1, right + wrong), 4),
            "recall": round(right / wanted, 4),
            "count_error_median_percent": round(float(np.median([100 * abs(b - a) / a for a, b in counts])), 1),
            "count_error_worst_percent": round(float(max(100 * abs(b - a) / a for a, b in counts)), 1),
        },
        "recall_by": recall_by(shelves, hits, weights),
        "boxes": kinds,
        "confused": confused,
        "gaps": gap_score(shelves, [[tuple(b[:4]) for b in r if b[4] >= threshold] for r in mine]),
        "tiles_per_photo": {
            name: round(float(np.mean([rows[s]["tiles"][name] for s in TEST_SEEDS])), 1)
            for name in rows[TEST_SEEDS[0]]["tiles"]
        },
        "reduced_to": round(float(np.median([rows[s]["scale"] for s in TEST_SEEDS])), 3),
        "by_product_height": sweep(folder),
        "boxes_of_products_over_150_px": {
            name: height_of_large(shelves, [rows[s]["found"][name] for s in TEST_SEEDS])
            for name in ("whole_full", MAIN)
        },
        "joining_alone": joining_alone(shelves),
        "gaps_from_true_boxes": gap_score(shelves, [[i.box for i in s.items] for s in shelves]),
    }
