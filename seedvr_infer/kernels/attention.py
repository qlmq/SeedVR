# Added in this fork (2026-12-25). Licensed under the Apache License, Version 2.0,
# like the rest of SeedVR (see LICENSE). The attention follows the RelayVSR fork's
# refvsr_inference/models/flash/_tile_attention_triton.py (Apache License 2.0).
"""Attention with INT8 or FP16 queries and keys (``--dit-linear`` and ``--vae-dtype``).

INT8 queries and keys have a scale each, so their products are exact up to the rounding of the
two. The result is as far from FP32's as that of PyTorch with BF16 (52 dB in the
transformer), in half its time. FP16 ones have FP32 sums: it is far closer, in 5/6 of the time.
The values and the probabilities are FP16.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .linear import Tokens

# (queries, keys, warps, stages) by the size of a head, the fastest on an RTX 4070 Ti Super.
_CONFIG = {128: (128, 64, 8, 3), 512: (32, 32, 4, 2)}


@triton.jit(do_not_specialize=["LENGTH"])
def _attention(
    Q, Q_SCALE, K, K_SCALE, V, OUT, LENGTH, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
):  # fmt: skip
    """OUT = softmax(Q @ K^T / sqrt(D)) @ V, each [batches, LENGTH, D]."""
    first = tl.program_id(1).to(tl.int64) * LENGTH
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    row_valid = rows < LENGTH
    d = tl.arange(0, D)
    q = tl.load(Q + (first + rows)[:, None] * D + d[None, :], row_valid[:, None], 0)
    softmax_scale: tl.constexpr = D**-0.5 * 1.4426950408889634  # 1 / log(2), for exp2
    q_scale = tl.load(Q_SCALE + first + rows, row_valid, 0.0) * softmax_scale
    total = tl.zeros((BM, D), tl.float32)
    denominator = tl.zeros((BM,), tl.float32)
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    for start in range(0, LENGTH, BN):
        keys = start + tl.arange(0, BN)
        valid = keys < LENGTH
        k = tl.load(K + (first + keys)[None, :] * D + d[:, None], valid[None, :], 0)
        k_scale = tl.load(K_SCALE + first + keys, valid, 0.0)
        if Q.dtype.element_ty == tl.float16:
            scores = tl.dot(q, k, out_dtype=tl.float32) * softmax_scale
        else:
            scores = tl.dot(q, k).to(tl.float32) * (q_scale[:, None] * k_scale[None, :])
        scores = tl.where(valid[None, :], scores, -float("inf"))
        new_maximum = tl.maximum(maximum, tl.max(scores, 1))
        p = tl.exp2(scores - new_maximum[:, None])
        correction = tl.exp2(maximum - new_maximum)
        maximum = new_maximum
        denominator = denominator * correction + tl.sum(p, 1)
        v = tl.load(V + (first + keys)[:, None] * D + d[None, :], valid[:, None], 0.0)
        # FP16 sums within a block of keys (twice as fast), FP32 across the blocks.
        part = tl.dot(p.to(tl.float16), v, out_dtype=tl.float16)
        total = total * correction[:, None] + part.to(tl.float32)
    total = total * (1.0 / denominator)[:, None]
    target = OUT + (first + rows)[:, None] * D + d[None, :]
    tl.store(target, total.to(OUT.dtype.element_ty), row_valid[:, None])


def attention(q: Tokens, k: Tokens, v, dtype=torch.float16):
    """The attention of q and k [..., length, dim] to the FP16 values v. INT8 ones have a scale
    per token; FP16 ones are taken as they are."""
    *_, length, dim = v.shape
    block_m, block_n, warps, stages = _CONFIG[dim]
    out = torch.empty(v.shape, dtype=dtype, device=v.device)
    _attention[(triton.cdiv(length, block_m), v.numel() // (length * dim))](
        *q, *k, v, out, length, D=dim, BM=block_m, BN=block_n,
        num_warps=warps, num_stages=stages, enable_fp_fusion=True,
    )  # fmt: skip
    return out


@triton.jit(do_not_specialize=["ROWS", "TOKENS", "LENGTH", "WINDOWS"])
def _split_heads(
    P, Q_WEIGHT, K_WEIGHT, TABLE, QK, SCALES, V, ROWS, TOKENS, LENGTH, WINDOWS, eps,
    HEADS: tl.constexpr, ROTATE: tl.constexpr, BT: tl.constexpr,
):  # fmt: skip
    """P [ROWS = WINDOWS * TOKENS, 3, HEADS, 128] into QK [2, WINDOWS, HEADS, LENGTH, 128],
    queries and keys normalized, turned by TABLE [TOKENS, 64, (cos, sin)] and, in INT8,
    quantized, and the values V."""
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
    place = (window * HEADS + head) * LENGTH + token
    for part in tl.static_range(2):
        x = tl.load(source + part * HEADS * 128, valid[:, None], 0.0).to(tl.float32)
        inverse = tl.rsqrt(tl.sum(x * x, 1) / 128 + eps)
        weight = tl.load((Q_WEIGHT if part == 0 else K_WEIGHT) + d)
        x = x * inverse[:, None] * weight[None, :]
        if ROTATE:
            even, odd = tl.split(tl.reshape(x, (BT, 64, 2)))
            x = tl.join(even * cosine - odd * sine, even * sine + odd * cosine)
            x = tl.reshape(x, (BT, 128))
        target = part * WINDOWS.to(tl.int64) * HEADS * LENGTH + place
        if QK.dtype.element_ty == tl.int8:
            scale = tl.maximum(tl.max(tl.abs(x), 1), 1e-12) / 127.0
            x = x * (1.0 / scale)[:, None]
            x = tl.where(x >= 0, x + 0.5, x - 0.5)  # half away from zero
            tl.store(SCALES + target, scale, valid)
        tl.store(QK + target[:, None] * 128 + d[None, :], x.to(QK.dtype.element_ty),
                 valid[:, None])
    x = tl.load(source + 2 * HEADS * 128, valid[:, None], 0.0).to(tl.float32)
    tl.store(V + place[:, None] * 128 + d[None, :], x.to(tl.float16), valid[:, None])


class Heads:
    """The queries and keys, INT8 or FP16, and values of ``length`` tokens in each of some
    windows."""

    def __init__(self, windows, heads, length, dtype, device):
        self.shape = windows, heads, length
        self.qk = torch.empty((2, *self.shape, 128), dtype=dtype, device=device)
        self.scales = torch.empty((2, *self.shape), device=device)
        self.v = torch.empty((*self.shape, 128), dtype=torch.float16, device=device)

    def split(self, projected, q_weight, k_weight, table, eps):
        """Set the windows' first tokens from ``projected`` [windows * tokens, 3 * heads * 128].
        ``table``: the tokens' rotations, complex [tokens, 64], or None."""
        rows, (windows, heads, length) = len(projected), self.shape
        _split_heads[(triton.cdiv(rows, 64), heads)](
            projected, q_weight, k_weight,
            q_weight if table is None else torch.view_as_real(table).contiguous(),
            self.qk, self.scales, self.v, rows, rows // windows, length, windows, eps,
            HEADS=heads, ROTATE=table is not None, BT=64, num_warps=4, enable_fp_fusion=True,
        )  # fmt: skip

    def append(self, other):
        """Make the tokens of ``other``, of one window, the last ones of every window."""
        count = other.shape[2]
        self.qk[..., -count:, :] = other.qk
        self.scales[..., -count:] = other.scales
        self.v[..., -count:, :] = other.v

    def attend(self, dtype):
        """[windows, heads, length, 128]"""
        return attention(*map(Tokens, self.qk, self.scales), self.v, dtype)
