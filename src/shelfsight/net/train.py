"""Training on tiles that are drawn while the network learns. Nothing is stored except the weights.

A job stops after a given time and leaves a checkpoint, the next job continues from it.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from shelfsight.net.model import TinyNet, parameters
from shelfsight.net.targets import SEEN, SMALLEST, loss, targets
from shelfsight.shelves import PRODUCTS, ShelfOptions, make_shelf

SIDE = 192
PER_PHOTO = 6
FIRST_SEED = 10_000_000  # test photos use small seeds, so no test photo is ever drawn here


def tiles(seed: int, count: int = PER_PHOTO, side: int = SIDE):
    """Tiles from one drawn photo. Distance between the boards 22 to 330 px, so products are about 10 to 280 px high."""
    rng = np.random.default_rng(seed)
    width, height = 560, 400
    boards = max(2, round(height / math.exp(rng.uniform(math.log(22), math.log(330)))))
    shelf = make_shelf(seed, width, height, ShelfOptions(boards=(boards, boards)))
    pixels = np.asarray(shelf.image)
    boxes = np.array([i.box for i in shelf.items], float).reshape(-1, 4)
    classes = np.array([i.category for i in shelf.items], int)
    visible = np.array([i.visible for i in shelf.items], float)
    for _ in range(count):
        x, y = int(rng.integers(0, width - side + 1)), int(rng.integers(0, height - side + 1))
        moved = boxes - [x, y, x, y]
        cut = np.clip(moved, 0, side)
        area = (cut[:, 2] - cut[:, 0]) * (cut[:, 3] - cut[:, 1])
        inside = area / np.maximum((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]), 1e-6)
        use = inside > 0.05
        narrow = np.minimum(cut[:, 2] - cut[:, 0], cut[:, 3] - cut[:, 1])
        asked = (inside >= 0.35) & (visible >= SEEN) & (narrow >= SMALLEST)
        tile = pixels[y : y + side, x : x + side]
        yield tile, *targets(cut[use], classes[use], asked[use], len(PRODUCTS), side)


def batch(seed: int, photos: int):
    rows = [row for k in range(photos) for row in tiles(FIRST_SEED + seed * photos + k)]
    columns = list(zip(*rows, strict=True))
    picture = torch.from_numpy(np.stack(columns[0])).permute(0, 3, 1, 2).float() / 255
    return picture, *(torch.from_numpy(np.stack(c)) for c in columns[1:])


def train(folder: Path, seconds: float, steps: int, photos: int = 3, rate: float = 4e-3) -> dict:
    """One job. The learning rate follows the number of the step, so the jobs together are one training.

    A later job may ask for another number of steps. The rate then follows the new plan, and `plan` in the state says
    from which step on.
    """
    torch.set_num_threads(1)
    torch.manual_seed(1)
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "checkpoint.pt"
    net = TinyNet(len(PRODUCTS))
    best = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=1e-3)
    state = {"step": 0, "cpu_seconds": 0.0, "log": [], "plan": []}
    if checkpoint.exists():
        saved = torch.load(checkpoint, weights_only=True)
        net.load_state_dict(saved["net"])
        best.load_state_dict(saved["optimiser"])
        state = saved["state"]
    if not state["plan"] or state["plan"][-1][1] != steps:
        state["plan"].append([state["step"], steps])
    net.train()
    begin, cpu, sums, before = time.monotonic(), time.process_time(), [], state["cpu_seconds"]
    while state["step"] < steps and time.monotonic() - begin < seconds:
        step = state["step"]
        for group in best.param_groups:
            group["lr"] = (
                rate * min(1.0, (step + 1) / 30) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * step / steps)))
            )
        picture, *goal = batch(step, photos)
        total, heat_loss, size_loss = loss(*net(picture), *goal)
        best.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        best.step()
        sums.append((heat_loss, size_loss))
        state["step"] = step + 1
        state["cpu_seconds"] = before + time.process_time() - cpu
        if len(sums) == 10:
            state["log"].append([state["step"], *(round(float(v), 4) for v in np.mean(sums, 0))])
            sums = []
            print(state["log"][-1], f"{state['cpu_seconds']:.0f} s", flush=True)
    torch.save({"net": net.state_dict(), "optimiser": best.state_dict(), "state": state}, checkpoint)
    save_weights(net, folder / "tiny.npz")
    save_weights(net, folder / "snapshots" / f"{state['step']}.npz")
    summary = {"parameters": parameters(net), "tiles": state["step"] * photos * PER_PHOTO, "side": SIDE, **state}
    (folder / "training.json").write_text(json.dumps(summary) + "\n", encoding="utf-8")
    return summary


def save_weights(net: TinyNet, path: Path) -> None:
    """Half precision in a plain numpy archive: small, and nothing in it can be executed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        k: v.numpy().astype(np.float16) if v.is_floating_point() else v.numpy() for k, v in net.state_dict().items()
    }
    np.savez_compressed(path, **arrays)


def load_weights(path: Path) -> TinyNet:
    with np.load(path, allow_pickle=False) as archive:
        state = {
            k: torch.from_numpy(archive[k].astype(np.float32) if archive[k].dtype == np.float16 else archive[k])
            for k in archive.files
        }
    net = TinyNet(state["heat.weight"].shape[0])
    net.load_state_dict(state)
    return net.eval()
