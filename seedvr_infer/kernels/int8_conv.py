# Added in this fork (2026-12-24). Licensed under the Apache License, Version 2.0,
# like the rest of SeedVR (see LICENSE). Adapted from the ReCaVSR fork's
# recavsr_infer/kernels/int8_conv.py (Apache License 2.0).
"""The VAE's convolutions in INT8 (``--vae-dtype int8``), as matrix products.

A picture is a matrix [pixels, channels], row by row. A convolution's output pixels are
rows of a product whose input rows a Triton program gathers, one position of the kernel
after the other. GeForce Ada GPUs multiply INT8 with INT32 sums at four times the rate of
FP16 with FP32 sums, which is what cuDNN uses.

Every pixel has a scale of its own, and every output channel's weights one per position of
the kernel, so the sum turns to FP32 after each position. (One scale per channel or per
picture, which would leave the whole sum in INT32, costs 12 to 17 dB: a few values are
far larger than the rest.) What comes out of SiLU is never below -LOW: it is stored as
s * (q + 128) - LOW and uses all 256 values.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

LOW = 0.2784645427610738  # -min(silu(x))
_KERNEL = 9  # positions per frame
# (BM, BN, BK, warps, stages), the fastest on an RTX 4070 Ti Super for 128 to 512 channels.
_CONFIG = (128, 64, 128, 4, 3)
_GROUP = 8


@triton.jit(do_not_specialize=["P", "HEIGHT", "WIDTH", "FRAME"])
def _quantize(
    X, MEAN, RSTD, WEIGHT, BIAS, Q, S, P, WIDTH, FRAME,
    C: tl.constexpr, CG: tl.constexpr, NORM: tl.constexpr, SPLIT: tl.constexpr,
    BP: tl.constexpr,
):  # fmt: skip
    """The pixels X [P, C] in INT8, Q [P, C] with the scales S [P].
    NORM: silu(group_norm(X)), with a mean and 1 / deviation per CG channels.
    SPLIT: X is [P / 4, 2, 2, SPLIT, C], the pixels of 2x2 blocks and SPLIT frames, of which
    frame FRAME is taken; WIDTH is the width of the picture P."""
    p = tl.program_id(0) * BP + tl.arange(0, BP)
    valid = p < P
    c = tl.arange(0, C)
    if SPLIT:
        y, x = p // WIDTH, p % WIDTH
        row = y // 2 * (WIDTH // 2) + x // 2
        source = (row.to(tl.int64) * 4 + y % 2 * 2 + x % 2) * SPLIT + FRAME
    else:
        source = p.to(tl.int64)
    x = tl.load(X + source[:, None] * C + c[None, :], mask=valid[:, None], other=0.0)
    x = x.to(tl.float32)
    if NORM:
        x = (x - tl.load(MEAN + c // CG)[None, :]) * tl.load(RSTD + c // CG)[None, :]
        x = x * tl.load(WEIGHT + c)[None, :] + tl.load(BIAS + c)[None, :]
        x = x * tl.sigmoid(x) + 0.2784645427610738
        scale = tl.maximum(tl.max(x, 1), 1e-6) / 255.0
        q = (x * (1.0 / scale)[:, None] + 0.5).to(tl.int32) - 128
    else:
        scale = tl.maximum(tl.max(tl.abs(x), 1), 1e-12) / 127.0
        x = x * (1.0 / scale)[:, None]
        q = tl.where(x >= 0, x + 0.5, x - 0.5).to(tl.int32)  # half away from zero
    target = Q + p.to(tl.int64)[:, None] * C + c[None, :]
    tl.store(target, q.to(tl.int8), mask=valid[:, None])
    tl.store(S + p, scale, mask=valid)


@triton.jit(do_not_specialize=["P", "M", "HEIGHT", "WIDTH", "OUT_WIDTH", "f0", "f1", "f2"])
def _convolve(
    Q, S, P, f0, f1, f2, B, B_SCALE, OFFSET, BIAS, RESIDUAL, OUT, MOMENTS,
    M, HEIGHT, WIDTH, OUT_WIDTH,
    C: tl.constexpr, N: tl.constexpr, FRAMES: tl.constexpr, STRIDE: tl.constexpr,
    SHIFTED: tl.constexpr, ADD: tl.constexpr, SUMS: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr,
):  # fmt: skip
    """OUT [M, N]: the 3x3 (FRAMES x 3 x 3) convolution of the frames f0, f1, f2 of Q
    [frames, P, C], pictures of HEIGHT x WIDTH = P pixels. Zeros surround them; with a
    STRIDE of 2, only below and on the right.
    SHIFTED: the input is S * (Q + 128) - LOW, not S * Q; OFFSET has what the 128 adds, and
    BIAS what -LOW does. ADD: + RESIDUAL [M, N]. SUMS: MOMENTS [2, programs, N] get the
    sums of the program's values and of their squares."""
    pid = tl.program_id(0)
    tiles_m = tl.cdiv(M, BM)
    TILES_N: tl.constexpr = N // BN
    per_group = GROUP * TILES_N
    first = pid // per_group * GROUP
    group = min(tiles_m - first, GROUP)
    tile_m = first + pid % per_group % group
    rows = tile_m * BM + tl.arange(0, BM)
    columns = pid % per_group // group * BN + tl.arange(0, BN)
    depth = tl.arange(0, BK)
    row_valid = rows < M
    EDGE: tl.constexpr = 1 if STRIDE == 1 else 0
    top, left = rows // OUT_WIDTH * STRIDE - EDGE, rows % OUT_WIDTH * STRIDE - EDGE
    STEPS: tl.constexpr = C // BK
    total = tl.zeros([BM, BN], dtype=tl.float32)
    # B's rows are read along C (contiguous) and transposed.
    b_pointer = B + columns[:, None] * (9 * FRAMES * C) + depth[None, :]
    for step in range(0, 9 * FRAMES * STEPS):
        position = step // STEPS
        y, x = top + position // 3 % 3, left + position % 3
        valid = row_valid & (y >= 0) & (y < HEIGHT) & (x >= 0) & (x < WIDTH)
        frame = tl.where(position < 9, f0, tl.where(position < 18, f1, f2))
        token = tl.where(valid, y * WIDTH + x, 0) + frame * P
        a_pointer = Q + token.to(tl.int64)[:, None] * C + step % STEPS * BK + depth[None, :]
        a = tl.load(a_pointer, mask=valid[:, None], other=0)
        b = tl.trans(tl.load(b_pointer))
        if SHIFTED:  # a zero outside of the picture is s * (0 + 128) - LOW
            scale = tl.load(S + token, mask=valid, other=0.2784645427610738 / 128)
            offset = tl.load(OFFSET + step * N + columns)[None, :].broadcast_to(BM, BN)
            part = tl.dot(a, b, offset, out_dtype=tl.int32).to(tl.float32)
        else:
            scale = tl.load(S + token, mask=valid, other=0.0)
            part = tl.dot(a, b, out_dtype=tl.int32).to(tl.float32)
        part = part * tl.load(B_SCALE + position * N + columns)[None, :]
        total += part * scale[:, None]
        b_pointer += BK
    total += tl.load(BIAS + columns)[None, :]
    offsets = rows.to(tl.int64)[:, None] * N + columns[None, :]
    if ADD:
        total += tl.load(RESIDUAL + offsets, mask=row_valid[:, None], other=0.0).to(tl.float32)
    result = total.to(OUT.dtype.element_ty)
    tl.store(OUT + offsets, result, mask=row_valid[:, None])
    if SUMS:
        value = tl.where(row_valid[:, None], result.to(tl.float32), 0.0)
        target = MOMENTS + tile_m * N + columns
        tl.store(target, tl.sum(value, 0))
        tl.store(target + tiles_m * N, tl.sum(value * value, 0))


@triton.jit(do_not_specialize=["P"])
def _moments(X, MOMENTS, P, C: tl.constexpr, BP: tl.constexpr):
    tile = tl.program_id(0)
    p = tile * BP + tl.arange(0, BP)
    c = tl.arange(0, C)
    x = tl.load(X + p.to(tl.int64)[:, None] * C + c[None, :], mask=(p < P)[:, None], other=0.0)
    x = x.to(tl.float32)
    target = MOMENTS + tile * C + c
    tl.store(target, tl.sum(x, 0))
    tl.store(target + tl.num_programs(0) * C, tl.sum(x * x, 0))


def moments(x):
    """What ``Norm`` needs of x [P, C]: the sums over blocks of pixels."""
    pixels, channels = x.shape
    block = 8192 // channels
    sums = torch.empty((2, triton.cdiv(pixels, block), channels), device=x.device)
    _moments[(sums.shape[1],)](x, sums, pixels, C=channels, BP=block, num_warps=4,
                               enable_fp_fusion=True)
    return sums


class Norm:
    """GroupNorm and SiLU before a convolution, with its quantization."""

    def __init__(self, norm, groups, eps):
        self.weight, self.bias = norm.weight.float(), norm.bias.float()
        self.groups, self.eps = groups, eps

    def __call__(self, x, sums, values, scales):
        """Quantize silu(norm(x)) of x [P, C], whose ``moments`` are ``sums``."""
        pixels, channels = x.shape
        size = channels // self.groups
        total, squares = sums.sum(1, dtype=torch.float64).view(2, self.groups, size).sum(2)
        mean = total / (pixels * size)
        rstd = (squares / (pixels * size) - mean * mean).clamp_(min=0).add_(self.eps).rsqrt_()
        _launch_quantize(x, values, scales, (mean.float(), rstd.float(), self.weight, self.bias),
                         size)


def _launch_quantize(x, values, scales, norm=None, size=1, *, split=0, frame=0, width=0):
    pixels, channels = values.shape
    block = 8192 // channels
    _quantize[(triton.cdiv(pixels, block),)](
        x, *(norm or (scales,) * 4), values, scales, pixels, width, frame,
        C=channels, CG=size, NORM=norm is not None, SPLIT=split, BP=block,
        num_warps=4, enable_fp_fusion=True,
    )  # fmt: skip


def quantize(x, values, scales):
    """Quantize x [P, C]."""
    _launch_quantize(x, values, scales)


def quantize_split(x, values, scales, frames, frame, width):
    """Quantize a frame [P, C] ``width`` pixels wide out of x [P / 4, 4 * frames * C]: of 2x2
    pixels, by row, ``frames`` frames each."""
    _launch_quantize(x, values, scales, split=frames, frame=frame, width=width)


class Int8Conv:
    """A 3x3 convolution over one or three frames, from FP weights [N, frames * C, 3, 3]."""

    def __init__(self, weight, bias, frames, stride=1):
        weight = weight.float().unflatten(1, (frames, -1))  # [N, frames, C, 3, 3]
        weight = weight.permute(0, 1, 3, 4, 2).flatten(1, 3).contiguous()  # [N, positions, C]
        bias = bias.float()
        self.outputs, positions, self.channels = weight.shape
        self.block_n = min(_CONFIG[1], triton.next_power_of_2(max(16, self.outputs)))
        padding = -self.outputs % self.block_n
        if padding:  # columns nobody reads
            weight = torch.cat((weight, weight.new_zeros(padding, positions, self.channels)))
            bias = torch.cat((bias, bias.new_zeros(padding)))
        if self.channels % _CONFIG[2]:
            raise ValueError(f"Unsupported INT8 convolution of {self.channels} channels.")
        scale = weight.abs().amax(2, keepdim=True).clamp(min=1e-12) / 127
        self.weight = (weight / scale).round().to(torch.int8)
        exact = self.weight.float() * scale
        self.scale = scale[:, :, 0].t().contiguous()
        chunks = self.weight.int().unflatten(2, (-1, _CONFIG[2])).sum(3).flatten(1)
        self.offset = (128 * chunks).t().contiguous().int()
        self.bias = bias
        self.shifted_bias = bias - LOW * exact.sum((1, 2))
        self.frames, self.stride = frames, stride

    def __call__(self, values, scales, slots, height, width, *, shifted, residual=None,
                 sums=False):
        """FP16 [M, N] (and its ``moments`` with ``sums``) from the frames ``slots`` (oldest
        first) of ``values`` [frames, height * width, C]."""
        block_m, _, block_k, warps, stages = _CONFIG
        out_height, out_width = height // self.stride, width // self.stride
        outputs, rows = len(self.weight), out_height * out_width
        tiles = triton.cdiv(rows, block_m)
        out = torch.empty((rows, outputs), dtype=torch.float16, device=values.device)
        moments = torch.empty((2, tiles, outputs), device=values.device) if sums else scales
        _convolve[(tiles * (outputs // self.block_n),)](
            values, scales, height * width, *(slots if self.frames == 3 else slots * 3),
            self.weight, self.scale, self.offset, self.shifted_bias if shifted else self.bias,
            out if residual is None else residual, out, moments,
            rows, height, width, out_width,
            C=self.channels, N=outputs, FRAMES=self.frames, STRIDE=self.stride,
            SHIFTED=shifted, ADD=residual is not None, SUMS=sums,
            BM=block_m, BN=self.block_n, BK=block_k, GROUP=_GROUP,
            num_warps=warps, num_stages=stages, enable_fp_fusion=True,
        )  # fmt: skip
        out = out[:, : self.outputs]
        return (out, moments) if sums else out
