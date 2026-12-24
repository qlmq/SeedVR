# Added in this fork (2026-12-24, changed 2026-12-25). Licensed under the Apache License,
# Version 2.0, like the rest of SeedVR (see LICENSE).
"""The transformer of ``dit.py`` with the linear layers of kernels/linear.py and the attention
of kernels/attention.py, in FP16 or INT8: the type of the weights. The video's tokens are
FP16 between the blocks, the text's FP32 (the 7B model's go up to 120,000)."""

from __future__ import annotations

import torch

from ..kernels.attention import Heads
from ..kernels.linear import (
    Weight,
    hidden_layer,
    multiply,
    multiply_add,
    quantize_heads,
    quantize_modulated,
)
from .dit import _BATCH_TOKENS, _EPS, DiT


class FusedDiT(DiT):
    """``weights`` are ``BlockWeights`` in FP16 or INT8."""

    VIDEO, TEXT = torch.float16, torch.float32

    def _block(self, index, w, x, text):
        shared = index >= self.config.separate
        last = index == self.config.blocks - 1
        video, prompt = ("all", "all") if shared else ("vid", "txt")
        heads, dtype = self.config.heads, self.weights.dtype

        def layer(name):
            return Weight(w[f"{name}.weight"], w[f"{name}.scale"], w.get(f"{name}.bias"))

        def modulation(branch, part):
            return [
                (self.time[:, int(part == "mlp"), i] + w[f"ada.{branch}.{part}_{name}"])
                for i, name in enumerate(("shift", "scale", "gate"))
            ]

        def heads_of(tokens, branch, table, out):
            out.split(multiply(tokens, layer(f"attn.proj_qkv.{branch}")),
                      w[f"attn.norm_q.{branch}.weight"], w[f"attn.norm_k.{branch}.weight"],
                      table, _EPS)

        def mlp(tokens, branch):
            name = f"mlp.{branch}"
            if self.config.second:
                return hidden_layer(tokens, layer(f"{name}.proj_in_gate"),
                                    layer(f"{name}.proj_in"))
            return hidden_layer(tokens, layer(f"{name}.proj_in"))

        # Attention. (dit_v2's last block leaves the text unmodulated.)
        count = len(text)
        if last and self.config.second:
            text_shift = torch.zeros_like(self.time[:, 0, 0])
            text_scale = torch.ones_like(text_shift)
        else:
            text_shift, text_scale, text_gate = modulation(prompt, "attn")
        text_qkv = Heads(1, heads, count, dtype, x.device)
        heads_of(quantize_modulated(text, text_scale, text_shift, _EPS, dtype), prompt,
                 self.text_table, text_qkv)
        shift, scale, gate = modulation(video, "attn")
        windows, batches = self.plan.kinds[index % 2]
        total = 0
        for tokens, table in batches:
            flat, (number, length) = tokens.flatten(), tokens.shape
            qkv = Heads(number, heads, length + count, dtype, x.device)
            heads_of(quantize_modulated(x, scale, shift, _EPS, dtype, flat), video, table, qkv)
            qkv.append(text_qkv)
            y = qkv.attend(x.dtype)
            del qkv
            if not last:
                total = total + y[:, :, length:].sum(0, dtype=torch.float32)
            multiply_add(quantize_heads(y, length, dtype), layer(f"attn.proj_out.{video}"), gate,
                         x, flat)
        if not last:
            # Every window has an answer for the text: their mean.
            y = (total / windows).to(x.dtype).contiguous()[None]
            text = text.clone()
            multiply_add(quantize_heads(y, count, dtype), layer(f"attn.proj_out.{prompt}"),
                         text_gate, text)

        shift, scale, gate = modulation(video, "mlp")
        for part in x.split(_BATCH_TOKENS):
            hidden = mlp(quantize_modulated(part, scale, shift, _EPS, dtype), video)
            multiply_add(hidden, layer(f"mlp.{video}.proj_out"), gate, part)
        if not last:
            shift, scale, gate = modulation(prompt, "mlp")
            hidden = mlp(quantize_modulated(text, scale, shift, _EPS, dtype), prompt)
            multiply_add(hidden, layer(f"mlp.{prompt}.proj_out"), gate, text)
        return text
