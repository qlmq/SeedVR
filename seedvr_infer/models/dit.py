# Added in this fork (2026-12-24). Licensed under the Apache License, Version 2.0,
# like the rest of SeedVR (see LICENSE). Adapted from models/dit_v2 (3B) and models/dit
# (7B), and from the sampler in common/diffusion (ByteDance).
"""SeedVR2's diffusion transformer: one step from noise to the restored latents.

The video's tokens attend in windows of a quarter of the clip and, at 720p, a ninth of the
picture (larger pictures have more windows, not larger ones), together with the text's
tokens, which every window shares; every second block's windows are shifted by half. A
window reads and writes only its own tokens, so the blocks update the tokens in place, a
few windows at a time: besides the tokens themselves only a batch of windows is in memory,
whatever the size of the video.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import torch
import torch.nn.functional as F

HEAD_DIM = 128
PATCH = 2  # latents per token, each way
STEPS = 1000.0  # the time step of pure noise, where the one step starts
_EPS = 1e-5
_BATCH_TOKENS = 32768  # tokens in a batch of windows, or in one piece of the MLP


@dataclass(frozen=True)
class Config:
    dim: int
    blocks: int
    separate: int  # the first blocks, which have weights of their own for the text
    second: bool  # models/dit_v2: SwiGLU, positions for the text, a norm at the end

    @property
    def heads(self):
        return self.dim // HEAD_DIM


CONFIGS = {"3b": Config(2560, 32, 10, True), "7b": Config(3072, 36, 36, False)}


def windows(frames, height, width, shifted):
    """The windows over a grid of tokens, as (start, stop) of each axis: a quarter of the
    clip (of 30 latents at most), and a ninth of a picture scaled to 45x80 tokens."""
    scale = math.sqrt(45 * 80 / (height * width))
    sizes = (
        math.ceil(min(frames, 30) / 4),
        math.ceil(round(height * scale) / 3),
        math.ceil(round(width * scale) / 3),
    )
    axes = []
    for length, size in zip((frames, height, width), sizes):
        shift = 0.5 if shifted and size < length else 0
        count = math.ceil((length - shift) / size) + (1 if shift else 0)
        spans = [
            (max(int((i - shift) * size), 0), min(int((i - shift + 1) * size), length))
            for i in range(count)
        ]
        axes.append([(start, stop) for start, stop in spans if stop > start])
    return [(t, h, w) for w in axes[2] for h in axes[1] for t in axes[0]]


class Rotary:
    """Rotations of the queries and keys by their positions, as complex numbers."""

    def __init__(self, second, text_tokens, device):
        self.second, self.text_tokens, self.device = second, text_tokens, device

    def _axis(self, length, offset=0):
        if self.second:
            position = torch.arange(offset, offset + length, device=self.device).float()
            count = HEAD_DIM // 3  # 42: 21 pairs per axis
            exponent = torch.arange(0, count, 2, device=self.device)[: count // 2].float()
            frequency = 1.0 / (10000 ** (exponent / count))
        else:
            position = torch.linspace(-1, 1, length, device=self.device)
            count = HEAD_DIM // 2 // 3  # 21: 10 pairs per axis
            frequency = torch.linspace(1.0, 128.0, count // 2, device=self.device) * math.pi
        return position[:, None] * frequency

    @staticmethod
    def _table(angles):
        table = torch.polar(torch.ones_like(angles), angles)
        return F.pad(table, (0, HEAD_DIM // 2 - table.shape[-1]), value=1)

    def video(self, frames, height, width):
        t = self._axis(frames, self.text_tokens if self.second else 0)
        h, w = self._axis(height), self._axis(width)
        angles = torch.cat(
            (
                t[:, None, None].expand(-1, height, width, -1),
                h[None, :, None].expand(frames, -1, width, -1),
                w[None, None].expand(frames, height, -1, -1),
            ),
            -1,
        )
        return self._table(angles.flatten(0, 2))

    def text(self):
        return self._table(self._axis(self.text_tokens).repeat(1, 3)) if self.second else None


def rotate(x, table):
    """Rotates FP32 ``x`` [..., tokens, heads, 128] by a table [tokens, 64]."""
    pairs = torch.view_as_complex(x.unflatten(-1, (-1, 2)))
    return torch.view_as_real(pairs * table[:, None]).flatten(-2)


def rms_norm(x, weight=None):
    return F.rms_norm(x, (x.shape[-1],), weight, _EPS)


def _in_place(x, dtype):
    """The tokens x in another type of the same size, in the same memory."""
    if x.dtype == dtype:
        return x
    result = x.view(dtype)
    for part, before in zip(result.split(_BATCH_TOKENS), x.split(_BATCH_TOKENS)):
        part.copy_(before.to(dtype))
    return result


class WindowPlan:
    """The batches of equally large windows of both kinds of block: (the tokens' indices
    [windows, tokens], the rotations of their positions)."""

    def __init__(self, grid, rotary):
        frames, height, width = grid
        tokens = torch.arange(frames * height * width, device=rotary.device).view(grid)
        self.kinds = []
        for shifted in (False, True):
            groups = defaultdict(list)
            for window in windows(*grid, shifted):
                groups[tuple(stop - start for start, stop in window)].append(window)
            batches = []
            for shape, members in groups.items():
                table = rotary.video(*shape)
                size = max(1, _BATCH_TOKENS // (len(table) + rotary.text_tokens))
                for start in range(0, len(members), size):
                    index = torch.stack(
                        [tokens[tuple(slice(*axis) for axis in window)].flatten()
                         for window in members[start : start + size]]
                    )
                    batches.append((index, table))
            self.kinds.append((sum(map(len, groups.values())), batches))


class DiT:
    """The network over ``weights`` (see weights.BlockWeights) with the prompt's
    embedding ``text`` [tokens, 5120]."""

    VIDEO = TEXT = torch.bfloat16  # the tokens between the blocks

    def __init__(self, config, weights, text):
        self.config, self.weights = config, weights
        rest = weights.rest
        self.device = rest["txt_in.weight"].device
        text = text.to(self.device, torch.bfloat16)
        self.text = F.linear(text, rest["txt_in.weight"], rest["txt_in.bias"])
        # There is one time step, so its embedding [dim, attention / mlp, shift / scale /
        # gate] never changes.
        self.time = self._time(STEPS).view(config.dim, 2, 3).float()
        self.rotary = Rotary(config.second, len(text), self.device)
        self.text_table = self.rotary.text()
        self.plan = self.grid = None

    def _time(self, step):
        rest = self.weights.rest
        exponent = -math.log(10000) * torch.arange(128, device=self.device).float() / 128
        angle = step * exponent.exp()
        x = torch.cat((angle.sin(), angle.cos()))[None].to(torch.bfloat16)
        for name in ("proj_in", "proj_hid", "proj_out"):
            x = x if name == "proj_in" else F.silu(x)
            x = F.linear(x, rest[f"emb_in.{name}.weight"], rest[f"emb_in.{name}.bias"])
        return x[0]

    def __call__(self, latents):
        """[33, T, H, W] (noise, LQ latents, a mask of ones) -> the velocity [16, T, H, W]."""
        frames, height, width = latents.shape[1:]
        grid = (frames, height // PATCH, width // PATCH)
        if self.grid != grid:
            self.grid, self.plan = grid, WindowPlan(grid, self.rotary)
        rest = self.weights.rest
        x = latents.unflatten(3, (-1, PATCH)).unflatten(2, (-1, PATCH))
        x = x.permute(1, 2, 4, 3, 5, 0).reshape(math.prod(grid), -1).to(torch.bfloat16)
        x = F.linear(x, rest["vid_in.proj.weight"], rest["vid_in.proj.bias"])
        x, text = _in_place(x, self.VIDEO), self.text.to(self.TEXT)
        with self.weights.on_gpu() as blocks:
            for index, weights in enumerate(blocks):
                text = self._block(index, weights, x, text)
        if self.config.second:
            shift, scale = self.time[:, 0, 0], self.time[:, 0, 1]
            shift = shift + rest["vid_out_ada.out_shift"]
            scale = scale + rest["vid_out_ada.out_scale"]
            for part in x.split(_BATCH_TOKENS):
                y = rms_norm(part.float(), rest["vid_out_norm.weight"])
                part.copy_(y.mul_(scale).add_(shift))
        x = _in_place(x, torch.bfloat16)
        x = F.linear(x, rest["vid_out.proj.weight"], rest["vid_out.proj.bias"])
        x = x.view(*grid, PATCH, PATCH, -1).permute(5, 0, 1, 3, 2, 4)
        return x.flatten(4, 5).flatten(2, 3)

    def _block(self, index, w, x, text):
        """Updates the video's tokens ``x`` in place; returns the text's."""
        shared = index >= self.config.separate
        last = index == self.config.blocks - 1
        video, prompt = ("all", "all") if shared else ("vid", "txt")

        def modulation(branch, layer):
            return [
                self.time[:, int(layer == "mlp"), part] + w[f"ada.{branch}.{layer}_{name}"]
                for part, name in enumerate(("shift", "scale", "gate"))
            ]

        def qkv(tokens, branch, table):
            q, k, v = (
                F.linear(tokens, w[f"attn.proj_qkv.{branch}.weight"])
                .unflatten(-1, (3, self.config.heads, HEAD_DIM))
                .unbind(-3)
            )
            q = rms_norm(q.float(), w[f"attn.norm_q.{branch}.weight"])
            k = rms_norm(k.float(), w[f"attn.norm_k.{branch}.weight"])
            if table is not None:
                q, k = rotate(q, table), rotate(k, table)
            return q.to(v.dtype), k.to(v.dtype), v

        def project(tokens, branch):
            name = f"attn.proj_out.{branch}"
            return F.linear(tokens, w[f"{name}.weight"], w[f"{name}.bias"])

        # Attention. dit_v2's last block leaves the text unmodulated: nothing reads the
        # text after it.
        y = rms_norm(text)
        if not (last and self.config.second):
            text_shift, text_scale, text_gate = modulation(prompt, "attn")
            y = y.mul_(text_scale).add_(text_shift)
        text_qkv = qkv(y, prompt, self.text_table)
        shift, scale, gate = modulation(video, "attn")
        count, batches = self.plan.kinds[index % 2]
        total = 0
        for tokens, table in batches:
            flat, size = tokens.flatten(), tokens.shape
            before = x.index_select(0, flat)
            y = rms_norm(before).mul_(scale).add_(shift).view(*size, -1)
            q, k, v = (
                torch.cat((a, b.expand(size[0], -1, -1, -1)), 1).transpose(1, 2)
                for a, b in zip(qkv(y, video, table), text_qkv)
            )
            y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
            del q, k, v
            if not last:
                total = total + y[:, size[1] :].float().sum(0)
            y = project(y[:, : size[1]], video).mul_(gate)
            x.index_copy_(0, flat, y.flatten(0, 1).add_(before))
        if not last:
            # Every window has an answer for the text: their mean.
            y = project((total / count).to(x.dtype), prompt).mul_(text_gate)
            text = text + y

        shift, scale, gate = modulation(video, "mlp")
        for part in x.split(_BATCH_TOKENS):
            y = rms_norm(part).mul_(scale).add_(shift)
            part.add_(self._mlp(y, w, video).mul_(gate))
        if not last:
            shift, scale, gate = modulation(prompt, "mlp")
            y = rms_norm(text).mul_(scale).add_(shift)
            text = text + self._mlp(y, w, prompt).mul_(gate)
        return text

    def _mlp(self, x, w, branch):
        name = f"mlp.{branch}"
        if self.config.second:
            x = F.silu(F.linear(x, w[f"{name}.proj_in_gate.weight"])).mul_(
                F.linear(x, w[f"{name}.proj_in.weight"])
            )
            return F.linear(x, w[f"{name}.proj_out.weight"])
        x = F.linear(x, w[f"{name}.proj_in.weight"], w[f"{name}.proj_in.bias"])
        x = F.gelu(x, approximate="tanh")
        return F.linear(x, w[f"{name}.proj_out.weight"], w[f"{name}.proj_out.bias"])
