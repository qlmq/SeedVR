# Added in this fork (2026-12-24). Licensed under the Apache License, Version 2.0,
# like the rest of SeedVR (see LICENSE).
"""The VAE of ``vae.py`` with INT8 convolutions (kernels/int8_conv.py).

A frame inside the network is [pixels, channels], FP16, and travels as (x, sums, height,
width), ``sums`` being what the next GroupNorm needs, from the kernel that wrote x. In
``memory`` each convolution has the last three frames of its input, in INT8.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..kernels.int8_conv import Int8Conv, Norm, moments, quantize, quantize_split
from .vae import _EPS, _GROUPS


class _Ring:
    """The last three frames of a convolution's input."""

    def __init__(self, pixels, channels, device, frames=3):
        self.values = torch.empty((frames, pixels, channels), dtype=torch.int8, device=device)
        self.scales = torch.empty((frames, pixels), device=device)
        self.count = 0

    def slot(self):
        """Where the next frame goes."""
        index = self.count % len(self.values)
        self.count += 1
        return self.values[index], self.scales[index]

    def last(self):
        """The last three frames' places; the first frame stands for those before it."""
        return tuple(max(self.count - back, 0) % 3 for back in (3, 2, 1))


class _Causal:
    """A 3x3x3 convolution over the frame it is given and the two before it."""

    def __init__(self, conv, norm=None):
        self.conv = Int8Conv(conv.weight, conv.bias, 3, conv.stride)
        self.norm = None if norm is None else Norm(norm, _GROUPS, _EPS)

    def ring(self, memory, pixels, device):
        ring = memory.get(self)
        if ring is None:
            ring = memory[self] = _Ring(pixels, self.conv.channels, device)
        return ring

    def __call__(self, frame, memory, residual=None, sums=True):
        x, moments, height, width = frame
        ring = self.ring(memory, len(x), x.device)
        self.norm(x, moments, *ring.slot())
        return self.run(ring, height, width, residual, sums)

    def run(self, ring, height, width, residual=None, sums=True):
        return self.conv(ring.values, ring.scales, ring.last(), height, width,
                         shifted=self.norm is not None, residual=residual, sums=sums)


class _Resnet:
    def __init__(self, resnet):
        self.conv1 = _Causal(resnet.conv1, resnet.norm1)
        self.conv2 = _Causal(resnet.conv2, resnet.norm2)
        self.shortcut = _linear(resnet.conv_shortcut) if resnet.conv_shortcut else None

    def __call__(self, frame, memory):
        x, _, height, width = frame
        y = self.conv1(frame, memory)
        if self.shortcut is not None:
            x = F.linear(x, *self.shortcut)
        return *self.conv2((*y, height, width), memory, x), height, width


def _linear(conv):
    """A 1x1 convolution's weights as a linear layer's."""
    return conv.weight.flatten(1).contiguous(), conv.bias


def _planes(x, height, width):
    return x.view(1, height, width, -1).permute(0, 3, 1, 2)


def _pixels(x):
    """[1, C, H, W] -> (x, sums, height, width)"""
    height, width = x.shape[-2:]
    x = x.permute(0, 2, 3, 1).reshape(height * width, -1)
    return x, moments(x), height, width


class _Middle:
    def __init__(self, middle):
        self.first, self.second = (_Resnet(resnet) for resnet in middle.resnets)
        self.attention = middle.attentions[0]

    def __call__(self, frame, memory):
        x, _, height, width = self.first(frame, memory)
        return self.second(_pixels(self.attention(_planes(x, height, width))), memory)


class _SpatialDownsample:
    def __init__(self, down):
        self.conv = Int8Conv(down.conv.weight, down.conv.bias, 1, 2)

    def __call__(self, frame, memory):
        x, _, height, width = frame
        ring = _Ring(len(x), x.shape[1], x.device, 1)
        quantize(x, *ring.slot())
        y = self.conv(ring.values, ring.scales, (0,), height, width, shifted=False, sums=True)
        return *y, height // 2, width // 2


class _Downsample:
    def __init__(self, down):
        self.conv = _Causal(down.conv)

    def __call__(self, frame, memory):
        x, _, height, width = frame
        ring = self.conv.ring(memory, len(x), x.device)
        quantize(x, *ring.slot())
        if not ring.count % 2:
            return None
        return *self.conv.run(ring, height, width), height // 2, width // 2


class _Upsample:
    def __init__(self, up):
        self.frames, self.expand, self.conv = up.frames, _linear(up.upscale_conv), _Causal(up.conv)

    def __call__(self, frame, memory):
        x, _, height, width = frame
        x = F.linear(x, *self.expand)
        height, width = 2 * height, 2 * width
        first = self.conv not in memory
        ring = self.conv.ring(memory, height * width, x.device)
        for index in range(1 if first else self.frames):
            quantize_split(x, *ring.slot(), self.frames, index, width)
            yield *self.conv.run(ring, height, width), height, width


class Int8Encoder:
    def __init__(self, encoder):
        self.conv_in, self.conv_out = encoder.conv_in, encoder.conv_out
        self.blocks = []
        for block in encoder.down_blocks:
            down = getattr(block, "downsamplers", (None,))[0]
            if down is not None:
                down = (_SpatialDownsample if "Spatial" in type(down).__name__ else _Downsample)(
                    down)
            self.blocks.append(([_Resnet(resnet) for resnet in block.resnets], down))
        self.middle, self.norm = _Middle(encoder.mid_block), encoder.conv_norm_out

    def __call__(self, frame, memory):
        frame = _pixels(self.conv_in(frame, memory))
        for resnets, down in self.blocks:
            for resnet in resnets:
                frame = resnet(frame, memory)
            if down is not None:
                frame = down(frame, memory)
                if frame is None:
                    return None
        x, _, height, width = self.middle(frame, memory)
        x = F.silu(self.norm(_planes(x, height, width)))
        return self.conv_out(x.contiguous(memory_format=torch.channels_last), memory)


class Int8Decoder:
    def __init__(self, decoder):
        self.conv_in, self.middle = decoder.conv_in, _Middle(decoder.mid_block)
        self.blocks = [
            ([_Resnet(resnet) for resnet in block.resnets],
             _Upsample(block.upsamplers[0]) if hasattr(block, "upsamplers") else None)
            for block in decoder.up_blocks
        ]
        self.conv_out = _Causal(decoder.conv_out, decoder.conv_norm_out)

    def __call__(self, latent, memory):
        yield from self._from(0, self.middle(_pixels(self.conv_in(latent, memory)), memory), memory)

    def _from(self, index, frame, memory):
        resnets, up = self.blocks[index]
        for resnet in resnets:
            frame = resnet(frame, memory)
        if up is None:
            height, width = frame[2:]
            yield _planes(self.conv_out(frame, memory, sums=False), height, width)
            return
        for frame in up(frame, memory):
            yield from self._from(index + 1, frame, memory)


class Int8VAE:
    """Takes the place of ``vae.VAE``, from its FP16 weights."""

    def __init__(self, vae):
        self.dtype = vae.dtype
        self.encoder, self.decoder = Int8Encoder(vae.encoder), Int8Decoder(vae.decoder)
