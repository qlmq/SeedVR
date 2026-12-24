# Added in this fork (2026-12-24, changed 2026-12-25). Licensed under the Apache License,
# Version 2.0, like the rest of SeedVR (see LICENSE). Adapted from the ReCaVSR fork's
# recavsr_infer/kernels/int8_conv.py (Apache License 2.0).
"""The VAE's convolutions in FP16 or INT8 (``--vae-dtype fp16-fast`` and ``int8``).

cuDNN multiplies FP16 with FP32 sums. GeForce Ada GPUs multiply it with FP16 sums at twice
that rate, and INT8 with INT32 sums at four times. A picture inside the network is a matrix
[pixels, channels], row by row. The causal 3x3x3 convolutions are a CUDA C kernel, conv.cu; the
three that halve the picture, and all that is around the convolutions, are Triton's.

FP16: the sum turns to FP32 after each position of the kernel and 64 channels, so the result
is as close to FP32's as cuDNN's.

INT8: every pixel has a scale for each 128 of its channels, and every output channel's
weights one for each position and 128 channels, so that is what is summed in INT32. (One scale
per channel or per picture, which would leave the whole sum in INT32, costs 12 to 17 dB: a few
values are far larger than the rest.) What comes out of SiLU is never below -LOW: it is
stored as s * q - LOW in UINT8 and uses all 256 values.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl

from .nvrtc import Kernel

LOW = 0.2784645427610738  # -min(silu(x))
_CHUNK = 128  # channels with a scale of their own
_TILE = 16  # conv.cu's tiles of pixels, each way
_GROUP = 8


@lru_cache(maxsize=None)
def _zero():
    """The value and FP16 scale whose value * scale - LOW is the closest to 0: 3e-6."""
    values = torch.arange(1, 256, dtype=torch.float64)
    scales = (LOW / values).to(torch.float16)
    best = (values * scales.double() - LOW).abs().argmin()
    return int(values[best]), scales[best].item()


class Frames:
    """The last ``count`` frames of a convolution's input, each with a border of zeros [pixels, C]:
    FP16, or with FP16 scales s [C / 128, pixels] INT8, s * q, or UINT8, s * q - LOW."""

    def __init__(self, height, width, channels, device, dtype, count=3):
        self.height, self.width, self.channels = height, width, channels
        self.device, self.dtype, self.count = device, dtype, count
        self.stride = (width + 3) & ~1  # conv.cu copies two scales at a time
        self.pixels = (height + 2) * self.stride
        self.kept, self.seen = [], 0  # (values, scales) of the last frames; how many there were

    def add(self):
        """(values, scales): new memory for the next frame. The scales of FP16 are unused."""
        values = torch.empty((self.pixels, self.channels), dtype=self.dtype, device=self.device)
        scales = values if self.dtype == torch.float16 else torch.empty(
            (self.channels // _CHUNK, self.pixels), dtype=torch.float16, device=self.device)
        self.kept.append((values, scales))
        self.seen += 1
        return values, scales

    def last(self):
        """The values and the scales of the last frames, from the oldest. The first frame stands
        for those before it."""
        return zip(*self.kept[:1] * (self.count - len(self.kept)), *self.kept)

    def release(self):
        """The oldest frame's memory, once its last convolution is under way: the next layer
        takes it for its new frame."""
        del self.kept[: max(0, len(self.kept) - self.count + 1)]


# --- Into these frames ---


@triton.jit
def _store(
    x, Q, S, place, valid, inside, chunk, PIXELS,
    C: tl.constexpr, ZERO: tl.constexpr, ZERO_SCALE: tl.constexpr,
):  # fmt: skip
    """128 channels of some pixels, of which those not ``inside`` are the border. The scales'
    lower bounds are normal FP16 numbers."""
    target = Q + place[:, None] * C + (chunk * 128 + tl.arange(0, 128))[None, :]
    x = tl.where(inside[:, None], x, 0.0)
    if Q.dtype.element_ty == tl.float16:
        tl.store(target, x.to(tl.float16), mask=valid[:, None])
    else:
        if Q.dtype.element_ty == tl.uint8:
            x += 0.2784645427610738
            scale = (tl.maximum(tl.max(x, 1), 0.0157) / 255.0).to(tl.float16)
            q = x * (1.0 / scale.to(tl.float32))[:, None] + 0.5
            scale = tl.where(inside, scale, ZERO_SCALE)
            q = tl.where(inside[:, None], q, ZERO)
        else:
            scale = (tl.maximum(tl.max(tl.abs(x), 1), 0.0078) / 127.0).to(tl.float16)
            q = x * (1.0 / scale.to(tl.float32))[:, None]
            q = tl.where(q >= 0, q + 0.5, q - 0.5)  # half away from zero
        tl.store(target, q.to(tl.int32).to(Q.dtype.element_ty), mask=valid[:, None])
        tl.store(S + chunk * PIXELS + place, scale, mask=valid)


@triton.jit(do_not_specialize=["HEIGHT", "WIDTH", "STRIDE", "PIXELS"])
def _quantize(
    X, MEAN, RSTD, WEIGHT, BIAS, TURN, Q, S, HEIGHT, WIDTH, STRIDE, PIXELS,
    C: tl.constexpr, CG: tl.constexpr, KIND: tl.constexpr, ZERO: tl.constexpr,
    ZERO_SCALE: tl.constexpr, BP: tl.constexpr,
):  # fmt: skip
    """The pixels X [HEIGHT * WIDTH, C] and a border into Q [PIXELS, C]. "norm":
    silu(group_norm(X)), with a mean and 1 / deviation per CG channels. "turned": each 128
    channels times TURN [128, 128]."""
    place = tl.program_id(0) * BP + tl.arange(0, BP)
    y, x = place // STRIDE - 1, place % STRIDE - 1
    valid = place < PIXELS
    inside = (y >= 0) & (y < HEIGHT) & (x >= 0) & (x < WIDTH)
    source = tl.where(inside, y * WIDTH + x, 0).to(tl.int64)
    place = place.to(tl.int64)
    for chunk in tl.static_range(C // 128):
        c = chunk * 128 + tl.arange(0, 128)
        x = tl.load(X + source[:, None] * C + c[None, :], mask=inside[:, None], other=0.0)
        if KIND == "turned":
            turn = tl.load(TURN + tl.arange(0, 128)[:, None] * 128 + tl.arange(0, 128)[None, :])
            x = tl.dot(x, turn, out_dtype=tl.float32)
        x = x.to(tl.float32)
        if KIND == "norm":
            x = (x - tl.load(MEAN + c // CG)[None, :]) * tl.load(RSTD + c // CG)[None, :]
            x = x * tl.load(WEIGHT + c)[None, :] + tl.load(BIAS + c)[None, :]
            x = x * tl.sigmoid(x)
        _store(x, Q, S, place, valid, inside, chunk, PIXELS, C, ZERO, ZERO_SCALE)


@lru_cache(maxsize=None)
def _turn(device):
    """[128, 128] of +-1, its own inverse but for a factor of 128 (a Hadamard matrix). It
    spreads the few channels with far larger values than the rest over all 128."""
    matrix = torch.ones(1, 1)
    while len(matrix) < _CHUNK:
        matrix = torch.cat((torch.cat((matrix, matrix), 1), torch.cat((matrix, -matrix), 1)))
    return matrix.to(device, torch.float16)


def quantize(x, frames, norm=None, size=1, turned=False):
    """x [pixels, C] as the next of the ``Frames``. ``norm``: (mean, 1 / deviation, weight,
    bias), the first two per ``size`` channels: silu(group_norm(x))."""
    values, scales = frames.add()
    channels = x.shape[1]
    block, (zero, zero_scale) = 8192 // channels, _zero()
    _quantize[(triton.cdiv(frames.pixels, block),)](
        x, *(norm or (scales,) * 4), _turn(x.device), values, scales, frames.height,
        frames.width, frames.stride, frames.pixels, C=channels, CG=size,
        KIND="norm" if norm else "turned" if turned else "", ZERO=zero, ZERO_SCALE=zero_scale,
        BP=block, num_warps=4, enable_fp_fusion=True,
    )  # fmt: skip


# --- GroupNorm ---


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
    """What ``Norm`` needs of x [P, C]: the sums over blocks of pixels [2, blocks, C], of the
    values and of their squares."""
    pixels, channels = x.shape
    block = 8192 // channels
    sums = torch.empty((2, triton.cdiv(pixels, block), channels), device=x.device)
    _moments[(sums.shape[1],)](x, sums, pixels, C=channels, BP=block, num_warps=4,
                               enable_fp_fusion=True)
    return sums


@triton.jit(do_not_specialize=["BLOCKS"])
def _statistics(
    MOMENTS, OUT, BLOCKS, count, eps, CG: tl.constexpr, GROUPS: tl.constexpr, BT: tl.constexpr,
):  # fmt: skip
    """OUT [2, GROUPS]: the mean and 1 / deviation of CG channels, count values, each."""
    group = tl.program_id(0)
    columns = group * CG + tl.arange(0, CG)
    values, squares = tl.zeros((CG,), tl.float64), tl.zeros((CG,), tl.float64)
    for start in range(0, BLOCKS, BT):
        rows = start + tl.arange(0, BT)
        source = MOMENTS + rows[:, None] * (GROUPS * CG) + columns[None, :]
        valid = (rows < BLOCKS)[:, None]
        values += tl.sum(tl.load(source, valid, 0.0), 0).to(tl.float64)
        source += BLOCKS * (GROUPS * CG)
        squares += tl.sum(tl.load(source, valid, 0.0), 0).to(tl.float64)
    mean = tl.sum(values, 0) / count
    variance = tl.maximum(tl.sum(squares, 0) / count - mean * mean, 0.0) + eps
    tl.store(OUT + group, mean.to(tl.float32))
    tl.store(OUT + GROUPS + group, tl.rsqrt(variance.to(tl.float32)))


class Norm:
    """GroupNorm and SiLU before a convolution, with its quantization."""

    def __init__(self, norm, groups, eps):
        self.weight, self.bias = norm.weight.float(), norm.bias.float()
        self.groups, self.eps = groups, eps

    def __call__(self, x, sums, frames):
        """silu(norm(x)) of x [P, C], whose ``moments`` are ``sums``, into ``frames``."""
        size = x.shape[1] // self.groups
        statistics = torch.empty((2, self.groups), device=x.device)
        _statistics[(self.groups,)](
            sums, statistics, sums.shape[1], float(len(x) * size), self.eps,
            CG=size, GROUPS=self.groups, BT=512, num_warps=8, enable_fp_fusion=True,
        )  # fmt: skip
        quantize(x, frames, (*statistics.unbind(0), self.weight, self.bias), size)


# --- Convolutions ---


def _quantize_weight(weight):
    """FP weights [..., C] in INT8 and a scale [...] for each row."""
    scale = weight.abs().amax(-1).clamp_(min=1e-12) / 127
    return (weight / scale[..., None]).round_().to(torch.int8), scale.float()


def _by_position(weight, frames):
    """A convolution's weights [N, frames * C, 3, 3] -> [N, frames, 9, C]"""
    return weight.unflatten(1, (frames, -1)).flatten(3).transpose(2, 3)


@lru_cache(maxsize=None)
def _kernel(channels, outputs, frames, dtype, *, up=False, add=False):
    block_n, lines, groups = (16, 2, 2) if outputs == 16 else (64, 4, 4)
    names = dict(C=channels, N=outputs, FRAMES=frames, BN=block_n, MT=lines, NT=groups,
                 UP=int(up), ADD=int(add), HALF=int(dtype == torch.float16),
                 ATYPE='"u8"' if dtype == torch.uint8 else '"s8"',
                 KERNEL="convolve_up" if up else "convolve")
    options = [f"-D{name}={value}" for name, value in names.items()]
    line = _TILE + (1 if up else 2)
    shared = 2 * (line**2 * _CHUNK + block_n * (_CHUNK + 4) + 2 * line * (_TILE + 2))
    kernel = Kernel(Path(__file__).with_name("conv.cu").read_text(encoding="utf-8"),
                    names["KERNEL"], options, shared)
    return kernel, block_n, _TILE // lines


def _in_order(weight, scale, block_n):
    """Weights [parts, N, frames, positions, C] as conv.cu reads them, [pass, step, bytes]: FP16,
    or INT8 with their scales [parts, N, frames, positions, C / 128]."""
    parts, _, frames, positions, _ = weight.shape
    # [part, pass, row of a tile, frame, position, chunk of 8 x 16 bytes] to [part, pass, frame,
    # chunk, position, row, ...], and each row's 16-byte pieces as place() puts them.
    weight = weight.contiguous().view(torch.int8).view(parts, -1, block_n, frames, positions,
                                                       weight[0, 0, 0, 0].nbytes // 128, 8, 16)
    weight = weight.permute(0, 1, 3, 5, 4, 2, 6, 7)
    row = torch.arange(block_n, device=weight.device)[:, None]
    piece = torch.arange(8, device=weight.device)[None] ^ (row & 7)
    weight = weight[..., row, piece, :].flatten(5)
    if scale is not None:
        scale = scale.view(parts, -1, block_n, frames, positions, scale.shape[4])
        scale = scale.permute(0, 1, 3, 5, 4, 2).contiguous().view(torch.int8)
        weight = torch.cat((weight, scale), 5)
    return weight.flatten(0, 1).flatten(1, 3).contiguous()


def _launch(kernel, frames, weight, bias, residual, outputs, scale=1):
    """(FP16 [pixels, N], its ``moments``) of the last frames, ``scale`` times as wide."""
    kernel, block_n, warps = kernel
    height, width, device = frames.height, frames.width, frames.device
    pixels = height * width * scale * scale
    out = torch.empty((pixels, outputs), dtype=torch.float16, device=device)
    tiles = triton.cdiv(height, _TILE) * triton.cdiv(width, _TILE)
    sums = torch.empty((2, tiles * scale * scale * warps, outputs), device=device)
    items = tiles * scale * scale * (outputs // block_n)
    blocks = min(torch.cuda.get_device_properties(device).multi_processor_count, items)
    values, scales = ((*x, None)[:3] for x in frames.last())
    kernel.launch((blocks,), 256, (*values, *scales, weight, bias, residual, out, sums, height,
                                   width, tiles, triton.cdiv(items, blocks)))
    return out, sums


class _Conv:
    """Reads the last ``count`` frames of its input."""

    def frames(self, height, width):
        return Frames(height, width, self.channels, self.device, self.dtype, self.count)


class CausalConv(_Conv):
    """A 3x3x3 convolution over a frame and the two before it, from FP weights [N, 3 * C, 3, 3];
    ``dtype``: FP16 or UINT8."""

    count = 3

    def __init__(self, weight, bias, dtype):
        weight, bias = _by_position(weight.float(), 3), bias.float()
        self.dtype, self.device, self.channels = dtype, weight.device, weight.shape[-1]
        self.used = len(weight)
        if self.used < 16:  # columns nobody reads
            weight = torch.nn.functional.pad(weight, (0,) * 7 + (16 - self.used,))
            bias = torch.nn.functional.pad(bias, (0, 16 - self.used))
        if dtype == torch.float16:
            weight, scale = weight.half()[None], None
        else:
            weight, scale = _quantize_weight(weight.unflatten(3, (-1, _CHUNK)))
            bias = bias - LOW * (weight.float() * scale[..., None]).flatten(1).sum(1)
            weight, scale = weight.flatten(3)[None], scale[None]
        self.bias, self.outputs = bias, len(bias)
        self.weight = _in_order(weight, scale, _kernel(self.channels, self.outputs, 3, dtype)[1])

    def __call__(self, frames, residual=None):
        """(FP16 [pixels, N], its ``moments``), plus ``residual`` [pixels, N]."""
        kernel = _kernel(self.channels, self.outputs, 3, self.dtype, add=residual is not None)
        out, sums = _launch(kernel, frames, self.weight, self.bias, residual, self.outputs)
        return out[:, : self.used], sums


class UpsamplingConv(_Conv):
    """The 1x1 convolution that makes 2x2 pixels of ``results`` (1 or 2) frames from each pixel,
    and the causal 3x3x3 one after it, as one matrix. Nothing lies between the two; together
    they read 12 or 8 pixels of the small frames instead of 27 of the large ones.

    ``dtype``: FP16, or INT8, for "turned" frames. (Without the turn it costs 3 to 7 dB.)"""

    def __init__(self, expand, conv, results, dtype):
        self.results, self.count = results, 3 if results == 1 else 2
        self.channels = channels = conv.bias.numel()
        self.dtype, self.device = dtype, conv.bias.device
        first = expand.weight.double().view(4, results, channels, channels)  # [part, frame, C, K]
        first_bias = expand.bias.double().view(4, results, channels)
        second = _by_position(conv.weight.double(), 3)  # [N, time, position, C]
        block_n = _kernel(channels, channels, self.count, dtype, up=True)[1]
        turn = _turn(self.device).double() / _CHUNK
        self.weight, self.bias = [], []
        # The first frame of a clip becomes one frame, not two. It also stands for those
        # before it, so the first two frames need weights of their own.
        for start in (False, True) if results == 2 else (False,):
            for result in range(results):
                weight = second.new_zeros(4, channels, self.count, 4, channels)
                bias = conv.bias.double().repeat(4, 4, 1)  # by the edges the pixel lies at
                for part in range(4):
                    for time in range(3):
                        large = results * (self.count - 1) + result + time - 2
                        small, which = divmod(large, results)
                        if start and small == 0:
                            which = 0
                        for position in range(9):
                            row, column = divmod(position, 3)
                            y, x = part // 2 + row - 1, part % 2 + column - 1
                            source = y % 2 * 2 + x % 2  # the part of the small pixel read
                            place = (y // 2 + 1 - part // 2) * 2 + x // 2 + 1 - part % 2
                            weights = second[:, time, position]
                            weight[part, :, small, place] += weights @ first[source, which]
                            outer_y, outer_x = row == part // 2 * 2, column == part % 2 * 2
                            for edge in range(4):
                                if not (outer_y and edge // 2 or outer_x and edge % 2):
                                    bias[part, edge] += weights @ first_bias[source, which]
                if dtype == torch.float16:
                    weight, scale = weight.half(), None
                else:
                    weight = weight.unflatten(4, (-1, _CHUNK)) @ turn
                    weight, scale = _quantize_weight(weight)
                    weight = weight.flatten(4)
                self.weight.append(_in_order(weight, scale, block_n))
                self.bias.append(bias.float().contiguous())

    def __call__(self, frames, result):
        """(FP16 [4 * pixels, N], its ``moments``): one of the frames of the last small one."""
        index = result + self.results * (self.results == 2 and frames.seen <= 2)
        kernel = _kernel(self.channels, self.channels, self.count, self.dtype, up=True)
        return _launch(kernel, frames, self.weight[index], self.bias[index], None, self.channels, 2)


@triton.jit(do_not_specialize=["M", "WIDTH", "STRIDE", "PIXELS"])
def _convolve_half(
    Q0, Q1, Q2, S0, S1, S2, B, B_SCALE, BIAS, OUT, MOMENTS, M, WIDTH, STRIDE, PIXELS,
    C: tl.constexpr, N: tl.constexpr, FRAMES: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, GROUP: tl.constexpr,
):  # fmt: skip
    """OUT [M, N], pictures WIDTH wide: the 3x3 (FRAMES x 3 x 3) convolution at every second
    pixel, each way, of the frames Q0, Q1, Q2, with zeros below and on the right.
    MOMENTS [2, programs, N] get the sums of the values and of their squares."""
    pid = tl.program_id(0)
    tiles_m = tl.cdiv(M, BM)
    per_group = GROUP * (N // BN)
    first = pid // per_group * GROUP
    group = min(tiles_m - first, GROUP)
    tile_m = first + pid % per_group % group
    rows = tile_m * BM + tl.arange(0, BM)
    columns = pid % per_group // group * BN + tl.arange(0, BN)
    depth = tl.arange(0, 128)
    valid = rows < M
    corner = tl.where(valid, (rows // WIDTH * 2 + 1) * STRIDE + rows % WIDTH * 2 + 1, 0)
    CHUNKS: tl.constexpr = C // 128
    total = tl.zeros([BM, BN], dtype=tl.float32)
    # B's rows are read along C (contiguous) and transposed.
    b_pointer = B + columns[:, None] * (9 * FRAMES * C) + depth[None, :]
    for frame in tl.static_range(FRAMES):
        Q = Q0 if frame == 0 else (Q1 if frame == 1 else Q2)
        S = S0 if frame == 0 else (S1 if frame == 1 else S2)
        for step in range(0, 9 * CHUNKS):
            position, chunk = step // CHUNKS, step % CHUNKS
            place = corner + position // 3 * STRIDE + position % 3
            token = place.to(tl.int64)[:, None] * C + chunk * 128 + depth[None, :]
            a = tl.load(Q + token, valid[:, None], 0)
            b = tl.trans(tl.load(b_pointer))
            if Q.dtype.element_ty == tl.float16:
                total += tl.dot(a, b, out_dtype=tl.float16).to(tl.float32)
            else:
                part = tl.dot(a, b, out_dtype=tl.int32).to(tl.float32)
                scale = tl.load(S + chunk * PIXELS + place, valid, 0.0).to(tl.float32)
                b_scale = tl.load(B_SCALE + columns * (9 * FRAMES) + frame * 9 + position)
                total += part * b_scale[None, :] * scale[:, None]
            b_pointer += 128
    total += tl.load(BIAS + columns)[None, :]
    result = total.to(tl.float16)
    tl.store(OUT + rows.to(tl.int64)[:, None] * N + columns[None, :], result, valid[:, None])
    value = tl.where(valid[:, None], result.to(tl.float32), 0.0)
    target = MOMENTS + tile_m * N + columns
    tl.store(target, tl.sum(value, 0))
    tl.store(target + tiles_m * N, tl.sum(value * value, 0))


class HalvingConv(_Conv):
    """A 3x3 convolution with a stride of 2 over ``count`` frames, one or three, from FP weights
    [N, count * C, 3, 3]; ``dtype``: FP16 or INT8."""

    def __init__(self, weight, bias, count, dtype):
        weight = _by_position(weight.float(), count).flatten(1, 2)
        self.channels, self.count = weight.shape[2], count
        self.dtype, self.device, self.bias = dtype, weight.device, bias.float()
        weight, self.scale = (weight.half(), self.bias) if dtype == torch.float16 else (
            _quantize_weight(weight))
        self.weight = weight.contiguous()

    def __call__(self, frames):
        """(FP16 [pixels / 4, N], its ``moments``)"""
        outputs, channels, width = len(self.weight), self.channels, frames.width // 2
        rows = frames.height // 2 * width
        tiles = triton.cdiv(rows, 128)
        out = torch.empty((rows, outputs), dtype=torch.float16, device=self.device)
        sums = torch.empty((2, tiles, outputs), device=self.device)
        values, scales = ((x * 3)[:3] for x in frames.last())
        _convolve_half[(tiles * (outputs // 64),)](
            *values, *scales, self.weight, self.scale, self.bias, out, sums, rows, width,
            frames.stride, frames.pixels,
            C=channels, N=outputs, FRAMES=self.count, BM=128, BN=64, GROUP=_GROUP,
            num_warps=4, num_stages=3, enable_fp_fusion=True,
        )  # fmt: skip
        return out, sums


# --- The encoder's first convolution ---


@triton.jit(do_not_specialize=["HEIGHT", "WIDTH"])
def _convolve_picture(
    X0, X1, X2, B, BIAS, OUT, MOMENTS, HEIGHT, WIDTH, N: tl.constexpr, BM: tl.constexpr,
):  # fmt: skip
    """OUT [HEIGHT * WIDTH, N]: the 3x3x3 convolution of three pictures [3, HEIGHT, WIDTH], in
    FP16. B [N, 3, 32]: per frame, the weights of 9 positions of 3 channels, and 5 zeros."""
    tile = tl.program_id(0)
    pixels = HEIGHT * WIDTH
    p = tile * BM + tl.arange(0, BM)
    valid = p < pixels
    n = tl.arange(0, N)
    k = tl.arange(0, 32)
    y = (p // WIDTH)[:, None] + (k // 9 - 1)[None, :]
    x = (p % WIDTH)[:, None] + (k // 3 % 3 - 1)[None, :]
    inside = valid[:, None] & (k < 27)[None, :] & (y >= 0) & (y < HEIGHT) & (x >= 0) & (x < WIDTH)
    offsets = (k % 3 * pixels)[None, :] + y * WIDTH + x
    total = tl.load(BIAS + n)[None, :].broadcast_to(BM, N)
    for frame in tl.static_range(3):
        X = X0 if frame == 0 else (X1 if frame == 1 else X2)
        a = tl.load(X + offsets, inside, 0.0)
        b = tl.load(B + (n[:, None] * 3 + frame) * 32 + k[None, :])
        total = tl.dot(a, tl.trans(b), total, out_dtype=tl.float32)
    result = total.to(tl.float16)
    tl.store(OUT + p.to(tl.int64)[:, None] * N + n[None, :], result, valid[:, None])
    value = tl.where(valid[:, None], result.to(tl.float32), 0.0)
    target = MOMENTS + tile * N + n
    tl.store(target, tl.sum(value, 0))
    tl.store(target + tl.num_programs(0) * N, tl.sum(value * value, 0))


class PictureConv:
    """The causal 3x3x3 convolution of RGB pictures, in FP16, from weights [N, 9, 3, 3]."""

    def __init__(self, weight, bias):
        weight = weight.unflatten(1, (3, 3)).permute(0, 1, 3, 4, 2).flatten(2)
        self.weight = torch.nn.functional.pad(weight, (0, 5)).half().contiguous()
        self.bias = bias.float()

    def __call__(self, picture, memory):
        """(FP16 [H * W, N], its ``moments``) of [1, 3, H, W] and the two before it."""
        picture = picture.contiguous()
        before, last = memory.get(self, (picture, picture))
        memory[self] = last, picture
        height, width = picture.shape[-2:]
        outputs, block = len(self.weight), 64
        out = torch.empty((height * width, outputs), dtype=torch.float16, device=picture.device)
        sums = torch.empty((2, triton.cdiv(len(out), block), outputs), device=out.device)
        _convolve_picture[(sums.shape[1],)](
            before, last, picture, self.weight, self.bias, out, sums, height, width,
            N=outputs, BM=block, num_warps=4, enable_fp_fusion=True,
        )  # fmt: skip
        return out, sums
