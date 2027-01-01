"""The network. Input: RGB in the range 0 to 1, any size divisible by 16. Output: one cell for every 4 x 4 pixels."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional

STRIDE = 4


def block(inside: int, outside: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inside, outside, 3, stride, 1, bias=False), nn.BatchNorm2d(outside), nn.ReLU(inplace=True)
    )


class TinyNet(nn.Module):
    def __init__(self, classes: int, width: int = 16) -> None:
        super().__init__()
        a, b, c, d = width, width * 2, width * 3, width * 5
        self.classes = classes
        self.first = nn.Sequential(block(3, a, 2), block(a, b, 2), block(b, b))
        self.second = nn.Sequential(block(b, c, 2), block(c, c))
        self.third = nn.Sequential(block(c, d, 2), block(d, d))
        self.side3, self.side2 = nn.Conv2d(d, c, 1), nn.Conv2d(c, b, 1)
        self.smooth2, self.smooth1 = block(c, c), block(b, b)
        self.heat = nn.Conv2d(b, classes, 1)
        self.size = nn.Sequential(block(b, b), nn.Conv2d(b, 4, 1))
        nn.init.constant_(self.heat.bias, -4.0)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f4 = self.first(x)
        f8 = self.second(f4)
        f16 = self.third(f8)
        f8 = self.smooth2(f8 + functional.interpolate(self.side3(f16), scale_factor=2.0, mode="nearest"))
        f4 = self.smooth1(f4 + functional.interpolate(self.side2(f8), scale_factor=2.0, mode="nearest"))
        return self.heat(f4), self.size(f4)


def parameters(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())


def decode(
    heat: torch.Tensor, size: torch.Tensor, threshold: float, limit: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One picture: boxes in pixels (x1, y1, x2, y2), scores, classes. A product is a local maximum of the heat map."""
    p = heat.sigmoid()
    peak = functional.max_pool2d(p[None], 3, 1, 1)[0]
    p = torch.where(p == peak, p, torch.zeros_like(p))
    values, flat = p.flatten().topk(min(limit, p.numel()))
    keep = values >= threshold
    values, flat = values[keep], flat[keep]
    h, w = p.shape[1:]
    classes, cell = flat // (h * w), flat % (h * w)
    y, x = cell // w, cell % w
    dx, dy, lw, lh = size[:, y, x]
    cx, cy = (x + 0.5 + dx) * STRIDE, (y + 0.5 + dy) * STRIDE
    half_w, half_h = lw.clamp(-3, 6).exp() * STRIDE / 2, lh.clamp(-3, 6).exp() * STRIDE / 2
    return torch.stack([cx - half_w, cy - half_h, cx + half_w, cy + half_h], 1), values, classes
