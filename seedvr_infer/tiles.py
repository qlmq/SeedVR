# Added in this fork (2026-12-24). Licensed under the Apache License, Version 2.0,
# like the rest of SeedVR (see LICENSE).
"""Overlapping tiles for the VAE, all of one size, and how to put them together."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Tile:
    """A part of the picture, in latents. ``top`` and ``left``: how far it overlaps the
    tile above and the one to the left (0 at the picture's edge)."""

    y: int
    x: int
    height: int
    width: int
    top: int
    left: int

    def cut(self, picture, scale=1):
        return picture[..., self.y * scale : (self.y + self.height) * scale,
                       self.x * scale : (self.x + self.width) * scale]

    def paste(self, picture, part, scale=1):
        """Lay ``part`` over ``picture``, faded in where tiles already lie. Tiles must come
        in order: row by row, from the left."""
        target = self.cut(picture, scale)
        if self.top or self.left:
            mask = _ramp(self.height * scale, self.top * scale, part)[:, None]
            mask = mask * _ramp(self.width * scale, self.left * scale, part)
            part = torch.lerp(target.float(), part.float(), mask)
        target.copy_(part)


def _ramp(length, overlap, like):
    """0 to 1 across the overlap, but not in its outer quarters, where one of the tiles is
    close to its edge."""
    position = torch.arange(length, device=like.device, dtype=torch.float32) + 0.5
    if not overlap:
        return torch.ones_like(position)
    return ((position / overlap - 0.25) * 2).clamp(0, 1)


def _axis(length, count, overlap):
    """(size, starts) of ``count`` tiles over ``length``, in even numbers of latents."""
    size = min(length, 2 * math.ceil((length + (count - 1) * overlap) / count / 2))
    return size, [2 * round(i * (length - size) / max(1, count - 1) / 2) for i in range(count)]


def tile_grid(height, width, largest, overlap):
    """Tiles of up to ``largest`` latents each over a picture of ``height`` x ``width``
    latents, overlapping by at least ``overlap``, with the least work in all."""
    best = None
    for rows in range(1, max(1, height // (2 * overlap)) + 1):
        for columns in range(1, max(1, width // (2 * overlap)) + 1):
            tile_height, ys = _axis(height, rows, overlap)
            tile_width, xs = _axis(width, columns, overlap)
            area = tile_height * tile_width
            key = (rows * columns * area, rows * columns)
            if area <= largest and (best is None or key < best[0]):
                best = key, tile_height, ys, tile_width, xs
    if best is None:
        raise ValueError(f"No tiles of {largest} latents over {width}x{height} latents.")
    _, tile_height, ys, tile_width, xs = best
    return [
        Tile(y, x, tile_height, tile_width,
             ys[row - 1] + tile_height - y if row else 0,
             xs[column - 1] + tile_width - x if column else 0)
        for row, y in enumerate(ys) for column, x in enumerate(xs)
    ]
