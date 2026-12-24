# Added in this fork (2026-12-24). Licensed under the Apache License, Version 2.0,
# like the rest of SeedVR (see LICENSE).
"""SiLU and the concatenation of a convolution's three frames, in one pass over the memory.

The result is bit for bit that of ``F.silu`` and ``torch.cat`` (tests/test_kernels.py goes
through every FP16 and BF16 value)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit(do_not_specialize=["P"])
def _append(X, BEFORE, LAST, OUT, P, C: tl.constexpr, BP: tl.constexpr):
    """X [P, C] = silu(X); OUT [P, 3 * C] = BEFORE, LAST, X."""
    p = (tl.program_id(0) * BP + tl.arange(0, BP)).to(tl.int64)
    c = tl.arange(0, C)
    mask = (p < P)[:, None]
    source = p[:, None] * C + c[None, :]
    target = OUT + p[:, None] * (3 * C) + c[None, :]
    tl.store(target, tl.load(BEFORE + source, mask=mask), mask=mask)
    tl.store(target + C, tl.load(LAST + source, mask=mask), mask=mask)
    x = tl.load(X + source, mask=mask, other=0.0).to(tl.float32)
    x = libdevice.div_rn(x, 1.0 + libdevice.exp(-x)).to(X.dtype.element_ty)
    tl.store(X + source, x, mask=mask)
    tl.store(target + 2 * C, x, mask=mask)


def activate_and_append(x, before, last):
    """x = silu(x), in place; returns the frames (before, last, x), one after the other in
    the channels. All [1, C, H, W], channels last."""
    if not all(t.is_contiguous(memory_format=torch.channels_last) for t in (x, before, last)):
        raise ValueError("The frames must have channels last.")
    _, channels, height, width = x.shape
    out = torch.empty((1, 3 * channels, height, width), dtype=x.dtype, device=x.device,
                      memory_format=torch.channels_last)
    pixels, block = height * width, 8192 // triton.next_power_of_2(channels)
    _append[(triton.cdiv(pixels, block),)](
        x, before, last, out, pixels, C=channels, BP=block, num_warps=4, enable_fp_fusion=False)
    return out
