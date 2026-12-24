# Added in this fork (2026-12-24). Licensed under the Apache License, Version 2.0,
# like the rest of SeedVR (see LICENSE). Adapted from the ReCaVSR fork's
# recavsr_infer/kernels/int8_linear.py (Apache License 2.0).
"""The transformer's linear layers in INT8 (``--dit-linear int8``).

Weights have a scale per output channel, tokens (rows) one each, both symmetric to
[-127, 127]; the product's sums are INT32, which GeForce Ada GPUs run at four times the rate
of BF16 with FP32 sums. One Triton kernel normalizes, modulates and quantizes the tokens,
another multiplies and applies what follows the layer. Both can take their rows from
anywhere in the video's tokens (``index``), so a window's tokens need not be gathered
first, and the product writes its result right back to them.

The hidden layer of the MLP never exists in BF16: the product's program that computes 128
of its columns quantizes them too, with a scale of their own per token. The next product
turns its INT32 sum to FP32 after every such group.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl

# (BM, BN, BK, warps, stages), the fastest on an RTX 4070 Ti Super.
_PLAIN = (256, 128, 128, 8, 3)
_SWIGLU = (128, 128, 128, 8, 3)  # of each of the two factors
_GROUPED = (128, 128, 128, 8, 3)
_COLUMNS = 128  # of the hidden layer per scale
_GROUP = 8


@triton.jit(do_not_specialize=["M", "row_stride", "head_stride"])
def _quantize(
    X, INDEX, FACTOR, ADD, Q, S, M, row_stride, head_stride, window, window_stride, eps,
    K: tl.constexpr, INDEXED: tl.constexpr, NORM: tl.constexpr, HEADS: tl.constexpr,
    ROWS: tl.constexpr, BK: tl.constexpr,
):  # fmt: skip
    """Q[m] = round(x[m] / S[m]), S[m] = max|x[m]| / 127. INDEXED: row m is X[INDEX[m]].
    NORM: x = rms_norm(X) * FACTOR + ADD. HEADS: X is an attention's output [windows, heads,
    tokens, 128], and the rows the first ``window`` tokens of each window."""
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    columns = tl.arange(0, BK)
    row_valid = rows < M
    mask = row_valid[:, None] & (columns < K)[None, :]
    if HEADS:
        source = (rows // window).to(tl.int64) * window_stride + rows % window * 128
        offsets = source[:, None] + (columns // 128 * head_stride + columns % 128)[None, :]
    else:
        source = rows.to(tl.int64)
        if INDEXED:
            source = tl.load(INDEX + rows, mask=row_valid, other=0)
        offsets = source[:, None] * row_stride + columns[None, :]
    x = tl.load(X + offsets, mask=mask, other=0.0).to(tl.float32)
    if NORM:
        inverse = tl.rsqrt(tl.sum(x * x, axis=1) / K + eps)
        x = x * inverse[:, None] * tl.load(FACTOR + columns, mask=columns < K, other=0.0)[None, :]
        x += tl.load(ADD + columns, mask=columns < K, other=0.0)[None, :]
    scale = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-12) / 127.0
    y = x * (1.0 / scale)[:, None]
    y = tl.where(y >= 0, y + 0.5, y - 0.5)  # half away from zero
    tl.store(Q + rows.to(tl.int64)[:, None] * K + columns[None, :], y.to(tl.int8), mask=mask)
    tl.store(S + rows, scale, mask=row_valid)


@triton.jit(do_not_specialize=["M", "up", "up_scale"])
def _matmul(
    A, A_SCALE, B, B_SCALE, BIAS, GATE, INDEX, X, OUT, OUT_SCALE, M, N, up, up_scale,
    K: tl.constexpr, GROUPED: tl.constexpr, HAS_BIAS: tl.constexpr, HIDDEN: tl.constexpr,
    UPDATE: tl.constexpr, INDEXED: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr,
):  # fmt: skip
    """y [M, N] = (A [M, K] @ B [N, K]^T) * A_SCALE[:, None] * B_SCALE + BIAS.
    GROUPED: A has a scale per row and BK columns.
    HIDDEN: "gelu", or "swiglu", whose second factor's weights are ``up`` and ``up_scale``
    elements after B and B_SCALE; OUT is then INT8 with a scale per row and 128 columns.
    UPDATE: X += y * GATE, in the rows INDEX of X; otherwise OUT = y."""
    pid = tl.program_id(0)
    tiles_m = tl.cdiv(M, BM)
    tiles_n = tl.cdiv(N, BN)
    per_group = GROUP * tiles_n
    first_m = (pid // per_group) * GROUP
    group_m = min(tiles_m - first_m, GROUP)
    tile_m = first_m + (pid % per_group) % group_m
    tile_n = (pid % per_group) // group_m
    rows = tile_m * BM + tl.arange(0, BM)
    depth = tl.arange(0, BK)
    row_valid = rows < M
    safe_rows = tl.where(row_valid, rows, 0).to(tl.int64)
    columns = tile_n * BN + tl.arange(0, BN)
    # B's rows are read along K (contiguous) and transposed.
    b_pointer = B + columns.to(tl.int64)[:, None] * K + depth[None, :]
    b_scale = tl.load(B_SCALE + columns)
    a_pointer = A + safe_rows[:, None] * K + depth[None, :]
    if GROUPED:
        y = tl.zeros([BM, BN], dtype=tl.float32)
        scale_pointer = A_SCALE + safe_rows * (K // 128)
        for _ in range(0, K, BK):
            part = tl.dot(tl.load(a_pointer), tl.trans(tl.load(b_pointer)), out_dtype=tl.int32)
            y += part.to(tl.float32) * tl.load(scale_pointer)[:, None]
            a_pointer += BK
            b_pointer += BK
            scale_pointer += 1
        y = y * b_scale[None, :]
    else:
        total = tl.zeros([BM, BN], dtype=tl.int32)
        if HIDDEN == "swiglu":
            second = tl.zeros([BM, BN], dtype=tl.int32)
        for _ in range(0, K, BK):
            a = tl.load(a_pointer)
            total = tl.dot(a, tl.trans(tl.load(b_pointer)), total, out_dtype=tl.int32)
            if HIDDEN == "swiglu":
                b = tl.trans(tl.load(b_pointer + up))
                second = tl.dot(a, b, second, out_dtype=tl.int32)
            a_pointer += BK
            b_pointer += BK
        a_scale = tl.load(A_SCALE + rows, mask=row_valid, other=0.0)
        y = total.to(tl.float32) * a_scale[:, None] * b_scale[None, :]
    if HAS_BIAS:
        y += tl.load(BIAS + columns)[None, :]
    if HIDDEN != "none":
        if HIDDEN == "swiglu":
            up_scales = tl.load(B_SCALE + up_scale + columns)
            value = second.to(tl.float32) * a_scale[:, None] * up_scales[None, :]
            y = y * tl.sigmoid(y) * value
        else:  # GELU with the tanh approximation
            inner = 0.7978845608028654 * (y + 0.044715 * y * y * y)
            y = 0.5 * y * (1.0 + tl.extra.cuda.libdevice.tanh(inner))
        scale = tl.maximum(tl.max(tl.abs(y), axis=1), 1e-12) / 127.0
        y = y * (1.0 / scale)[:, None]
        y = tl.where(y >= 0, y + 0.5, y - 0.5)
        offsets = rows.to(tl.int64)[:, None] * N + columns[None, :]
        tl.store(OUT + offsets, y.to(tl.int8), mask=row_valid[:, None])
        tl.store(OUT_SCALE + rows * tiles_n + tile_n, scale, mask=row_valid)
    elif UPDATE:
        target = rows.to(tl.int64)
        if INDEXED:
            target = tl.load(INDEX + rows, mask=row_valid, other=0)
        offsets = target[:, None] * N + columns[None, :]
        y = y * tl.load(GATE + columns)[None, :]
        y += tl.load(X + offsets, mask=row_valid[:, None], other=0.0).to(tl.float32)
        tl.store(X + offsets, y.to(X.dtype.element_ty), mask=row_valid[:, None])
    else:
        offsets = rows.to(tl.int64)[:, None] * N + columns[None, :]
        tl.store(OUT + offsets, y.to(OUT.dtype.element_ty), mask=row_valid[:, None])


class Tokens(NamedTuple):
    """Quantized rows."""

    values: torch.Tensor  # INT8 [rows, K]
    scales: torch.Tensor  # FP32 [rows], or [rows, K / 128] for a hidden layer


class Weight(NamedTuple):
    """A layer's weights in INT8 [N, K], their scales [N] and an FP32 bias, or None."""

    values: torch.Tensor
    scales: torch.Tensor
    bias: torch.Tensor | None


def quantize_weight(weight):
    """(INT8, scales) of a weight [N, K]."""
    scale = weight.float().abs().amax(1).clamp_(min=1e-12) / 127
    return (weight.float() / scale[:, None]).round_().to(torch.int8), scale


def _empty(rows, columns, device):
    return Tokens(torch.empty((rows, columns), dtype=torch.int8, device=device),
                  torch.empty(rows, device=device))


def _launch_quantize(x, tokens, *, index=None, norm=None, heads=None):
    rows, depth = tokens.values.shape
    width = triton.next_power_of_2(depth)
    per_program = max(1, 8192 // width)
    eps, factor, add = norm or (0.0, tokens.scales, tokens.scales)
    window, window_stride, head_stride = heads or (1, 0, 0)
    _quantize[(triton.cdiv(rows, per_program),)](
        x, tokens.scales if index is None else index, factor, add, *tokens,
        rows, depth, head_stride, window, window_stride, eps,
        K=depth, INDEXED=index is not None, NORM=norm is not None, HEADS=heads is not None,
        ROWS=per_program, BK=width, num_warps=8, enable_fp_fusion=True,
    )  # fmt: skip
    return tokens


def quantize_modulated(x, factor, add, eps, index=None):
    """rms_norm(x) * factor + add of tokens x [T, K], or of its rows ``index``, quantized."""
    rows = len(x) if index is None else len(index)
    return _launch_quantize(x, _empty(rows, x.shape[1], x.device), index=index,
                            norm=(eps, factor, add))


def quantize_heads(y, tokens):
    """The first ``tokens`` tokens of each window of y [windows, heads, more tokens, 128],
    quantized as rows [windows * tokens, heads * 128]."""
    windows, heads, length, dim = y.shape
    if dim != 128 or not y.is_contiguous():
        raise ValueError("Unexpected attention output for the INT8 layers.")
    return _launch_quantize(y, _empty(windows * tokens, heads * dim, y.device),
                            heads=(tokens, heads * length * dim, length * dim))


def _launch_matmul(tokens, weight, config, *, hidden="none", up=None, out=None, out_scale=None,
                   update=None, gate=None, index=None):
    rows, depth = tokens.values.shape
    outputs = len(weight.values)
    block_m, block_n, block_k, warps, stages = config
    if depth % block_k or outputs % block_n or (hidden != "none" and block_n != _COLUMNS):
        raise ValueError(f"Unsupported INT8 layer {tuple(weight.values.shape)}.")
    unused = tokens.scales
    distance = (0, 0) if up is None else (
        up.values.data_ptr() - weight.values.data_ptr(),
        (up.scales.data_ptr() - weight.scales.data_ptr()) // 4)
    _matmul[(triton.cdiv(rows, block_m) * (outputs // block_n),)](
        *tokens, weight.values, weight.scales, unused if weight.bias is None else weight.bias,
        unused if gate is None else gate, unused if index is None else index,
        unused if update is None else update, unused if out is None else out,
        unused if out_scale is None else out_scale, rows, outputs, *distance,
        K=depth, GROUPED=tokens.scales.ndim == 2, HAS_BIAS=weight.bias is not None,
        HIDDEN=hidden, UPDATE=update is not None, INDEXED=index is not None,
        BM=block_m, BN=block_n, BK=block_k, GROUP=_GROUP,
        num_warps=warps, num_stages=stages, enable_fp_fusion=True,
    )  # fmt: skip


def _config(tokens):
    return _GROUPED if tokens.scales.ndim == 2 else _PLAIN


def multiply(tokens, weight, dtype=torch.bfloat16):
    """The layer's output [rows, N]."""
    out = torch.empty((len(tokens.values), len(weight.values)), dtype=dtype,
                      device=tokens.values.device)
    _launch_matmul(tokens, weight, _config(tokens), out=out)
    return out


def multiply_add(tokens, weight, gate, x, index=None):
    """x += output * gate, in the rows ``index`` of x [T, N] (or all)."""
    _launch_matmul(tokens, weight, _config(tokens), update=x, gate=gate, index=index)


def hidden_layer(tokens, weight, up=None):
    """gelu(output), or silu(output) * (the output with the weights ``up``), quantized."""
    rows, outputs = len(tokens.values), len(weight.values)
    device = tokens.values.device
    values = torch.empty((rows, outputs), dtype=torch.int8, device=device)
    scales = torch.empty((rows, outputs // _COLUMNS), device=device)
    _launch_matmul(tokens, weight, _PLAIN if up is None else _SWIGLU, out=values,
                   out_scale=scales, up=up, hidden="gelu" if up is None else "swiglu")
    return Tokens(values, scales)


@triton.jit(do_not_specialize=["ROWS", "TOKENS", "LENGTH", "WINDOWS"])
def _split_heads(
    P, Q_WEIGHT, K_WEIGHT, TABLE, OUT, ROWS, TOKENS, LENGTH, WINDOWS, eps,
    HEADS: tl.constexpr, ROTATE: tl.constexpr, BT: tl.constexpr,
):  # fmt: skip
    """OUT [3, WINDOWS, HEADS, LENGTH, 128] from P [ROWS = WINDOWS * TOKENS, 3, HEADS, 128]:
    queries and keys normalized and turned by TABLE [TOKENS, 64, (cos, sin)], and values."""
    head = tl.program_id(1)
    rows = (tl.program_id(0) * BT + tl.arange(0, BT)).to(tl.int64)
    valid = rows < ROWS
    window, token = rows // TOKENS, rows % TOKENS
    d = tl.arange(0, 128)
    pair = tl.arange(0, 64)
    if ROTATE:
        cosine = tl.load(TABLE + token[:, None] * 128 + 2 * pair[None, :], valid[:, None], 0.0)
        sine = tl.load(TABLE + token[:, None] * 128 + 2 * pair[None, :] + 1, valid[:, None], 0.0)
    source = P + (rows * (3 * HEADS) + head)[:, None] * 128 + d[None, :]
    target = OUT + ((window * HEADS + head) * LENGTH + token)[:, None] * 128 + d[None, :]
    for part in tl.static_range(3):
        x = tl.load(source + part * HEADS * 128, valid[:, None], 0.0)
        if part < 2:
            x = x.to(tl.float32)
            inverse = tl.rsqrt(tl.sum(x * x, 1) / 128 + eps)
            weight = tl.load((Q_WEIGHT if part == 0 else K_WEIGHT) + d)
            x = x * inverse[:, None] * weight[None, :]
            if ROTATE:
                even, odd = tl.split(tl.reshape(x, (BT, 64, 2)))
                x = tl.join(even * cosine - odd * sine, even * sine + odd * cosine)
                x = tl.reshape(x, (BT, 128))
        tl.store(target, x.to(OUT.dtype.element_ty), valid[:, None])
        target += WINDOWS.to(tl.int64) * HEADS * LENGTH * 128


def split_heads(projected, windows, heads, q_weight, k_weight, table, eps, out, first=0):
    """Queries, keys and values from ``projected`` [windows * tokens, 3 * heads * 128] into
    out [3, windows, heads, length, 128], from its token ``first`` on. ``table``: the tokens'
    rotations, complex [tokens, 64], or None."""
    rows, length = len(projected), out.shape[3]
    _split_heads[(triton.cdiv(rows, 64), heads)](
        projected, q_weight, k_weight,
        q_weight if table is None else torch.view_as_real(table).contiguous(),
        out[:, :, :, first:], rows, rows // windows, length, out.shape[1], eps,
        HEADS=heads, ROTATE=table is not None, BT=64, num_warps=4, enable_fp_fusion=True,
    )  # fmt: skip
