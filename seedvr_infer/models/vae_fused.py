# Added in this fork (2026-12-24, changed 2026-12-25). Licensed under the Apache License,
# Version 2.0, like the rest of SeedVR (see LICENSE).
"""The VAE of ``vae.py`` with the convolutions of kernels/conv.py, in FP16 or INT8.

In ``memory`` each convolution has the ``Frames`` it needs again, ready for its kernel.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..kernels.attention import attention
from ..kernels.conv import (
    CausalConv,
    HalvingConv,
    Norm,
    PictureConv,
    UpsamplingConv,
    moments,
    quantize,
)
from ..kernels.linear import Tokens, quantize_rows
from .vae import _EPS, _GROUPS


class _Picture:
    """A frame inside the network: ``x`` [pixels, channels], FP16, and ``sums``, what the next
    GroupNorm needs, from the kernel that wrote x."""

    def __init__(self, x, sums, height, width):
        self.x, self.sums, self.height, self.width = x, sums, height, width

    def take(self):
        """x, whose memory is free after its last use, whoever still holds the picture."""
        x, self.x = self.x, None
        return x


def _frames(memory, layer, picture):
    """Those of the layer's convolution."""
    if layer not in memory:
        memory[layer] = layer.conv.frames(picture.height, picture.width)
    return memory[layer]


class _Causal:
    """GroupNorm, SiLU and a 3x3x3 convolution over the frame it is given and the two before."""

    def __init__(self, conv, norm, int8):
        self.conv = CausalConv(conv.weight, conv.bias, torch.uint8 if int8 else torch.float16)
        self.norm = Norm(norm, _GROUPS, _EPS)

    def __call__(self, picture, memory, residual=None):
        frames = _frames(memory, self, picture)
        self.norm(picture.take(), picture.sums, frames)
        result = _Picture(*self.conv(frames, residual), picture.height, picture.width)
        frames.release()
        return result


class _Resnet:
    def __init__(self, resnet, int8):
        self.conv1 = _Causal(resnet.conv1, resnet.norm1, int8)
        self.conv2 = _Causal(resnet.conv2, resnet.norm2, int8)
        self.shortcut = _linear(resnet.conv_shortcut) if resnet.conv_shortcut else None

    def __call__(self, picture, memory):
        x = picture.x
        y = self.conv1(picture, memory)
        if self.shortcut is not None:
            x = F.linear(x, *self.shortcut)
        return self.conv2(y, memory, x)


def _linear(conv):
    """A 1x1 convolution's weights as a linear layer's."""
    return conv.weight.flatten(1).contiguous(), conv.bias


def _planes(x, height, width):
    return x.view(1, height, width, -1).permute(0, 3, 1, 2)


def _pixels(x):
    """[1, C, H, W] -> a picture"""
    height, width = x.shape[-2:]
    x = x.permute(0, 2, 3, 1).reshape(height * width, -1)
    return _Picture(x, moments(x), height, width)


class _Middle:
    def __init__(self, middle, int8):
        self.first, self.second = (_Resnet(resnet, int8) for resnet in middle.resnets)
        self.attention, self.int8 = middle.attentions[0], int8

    def __call__(self, picture, memory):
        picture = self.first(picture, memory)
        x, height, width = picture.take(), picture.height, picture.width
        layers = self.attention
        y = layers.group_norm(_planes(x, height, width))[0].flatten(1).t().contiguous()
        q, k = layers.to_q(y), layers.to_k(y)
        q, k = (quantize_rows(t) if self.int8 else Tokens(t, t) for t in (q, k))
        x = x + layers.to_out[0](attention(q, k, layers.to_v(y)))
        return self.second(_Picture(x, moments(x), height, width), memory)


class _Downsample:
    """Half the size. Over three ``frames`` also half the frames: a result for the first one
    and then for every second one, None for the others."""

    def __init__(self, conv, frames, int8):
        self.conv = HalvingConv(conv.weight, conv.bias, frames,
                                torch.int8 if int8 else torch.float16)

    def __call__(self, picture, memory):
        frames, result = _frames(memory, self, picture), None
        quantize(picture.take(), frames)
        if frames.count == 1 or frames.seen % 2:
            result = _Picture(*self.conv(frames), picture.height // 2, picture.width // 2)
        frames.release()
        return result


class _Upsample:
    def __init__(self, up, int8):
        self.conv = UpsamplingConv(up.upscale_conv, up.conv, up.frames,
                                   torch.int8 if int8 else torch.float16)
        self.int8 = int8

    def __call__(self, picture, memory):
        frames = _frames(memory, self, picture)
        quantize(picture.take(), frames, turned=self.int8)
        for index in range(1 if frames.seen == 1 else self.conv.results):
            yield _Picture(*self.conv(frames, index), 2 * picture.height, 2 * picture.width)
        frames.release()


class FusedEncoder:
    def __init__(self, encoder, int8):
        self.conv_in = PictureConv(encoder.conv_in.weight, encoder.conv_in.bias)
        self.conv_out, self.blocks = encoder.conv_out, []
        for block in encoder.down_blocks:
            down = getattr(block, "downsamplers", (None,))[0]
            if down is not None:
                down = _Downsample(down.conv, 1 if "Spatial" in type(down).__name__ else 3, int8)
            self.blocks.append(([_Resnet(resnet, int8) for resnet in block.resnets], down))
        self.middle, self.norm = _Middle(encoder.mid_block, int8), encoder.conv_norm_out

    def __call__(self, frame, memory):
        picture = _Picture(*self.conv_in(frame, memory), *frame.shape[-2:])
        for resnets, down in self.blocks:
            for resnet in resnets:
                picture = resnet(picture, memory)
            if down is not None:
                picture = down(picture, memory)
                if picture is None:
                    return None
        picture = self.middle(picture, memory)
        x = F.silu(self.norm(_planes(picture.x, picture.height, picture.width)))
        return self.conv_out(x.contiguous(memory_format=torch.channels_last), memory)


class FusedDecoder:
    def __init__(self, decoder, int8):
        self.conv_in, self.middle = decoder.conv_in, _Middle(decoder.mid_block, int8)
        self.blocks = [
            ([_Resnet(resnet, int8) for resnet in block.resnets],
             _Upsample(block.upsamplers[0], int8) if hasattr(block, "upsamplers") else None)
            for block in decoder.up_blocks
        ]
        self.conv_out = _Causal(decoder.conv_out, decoder.conv_norm_out, int8)

    def __call__(self, latent, memory):
        yield from self._from(0, self.middle(_pixels(self.conv_in(latent, memory)), memory), memory)

    def _from(self, index, picture, memory):
        resnets, up = self.blocks[index]
        for resnet in resnets:
            picture = resnet(picture, memory)
        if up is None:
            picture = self.conv_out(picture, memory)
            yield _planes(picture.x, picture.height, picture.width)
            return
        for larger in up(picture, memory):
            yield from self._from(index + 1, larger, memory)


class FusedVAE:
    """Takes the place of ``vae.VAE``, from its FP16 weights."""

    def __init__(self, vae, int8):
        self.dtype = vae.dtype
        self.encoder = FusedEncoder(vae.encoder, int8)
        self.decoder = FusedDecoder(vae.decoder, int8)
