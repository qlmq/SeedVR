# Added in this fork (2026-12-24). Licensed under the Apache License, Version 2.0,
# like the rest of SeedVR (see LICENSE). Adapted from models/video_vae_v3/modules/
# attn_video_vae.py and causal_inflation_lib.py (ByteDance).
"""SeedVR2's causal video VAE (8x in space, 4x in time, 16 channels), one frame at a time.

The original runs 3x3x3 convolutions over slices of four frames and keeps the last frames
of every convolution's input for the next slice. Causal in time, the network gives the
same result with slices of a single frame, and then nothing but those kept frames has to
be in memory at full size: each convolution here takes one frame and remembers the two
before it. The three frames are its channels, so it is a 2D convolution.

``memory`` is a dict the caller makes for a clip: empty, it starts a clip, whose first
frame stands for the ones before it. The frames are [1, C, H, W], channels last.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..kernels.activate import activate_and_append

CHANNELS = (128, 256, 512, 512)
LATENT_CHANNELS = 16
SCALE = 8  # pixels per latent, each way
FRAMES = 4  # frames per latent, except the first latent of a clip: one frame
SCALING_FACTOR = 0.9152
_GROUPS, _EPS = 32, 1e-6


class GroupNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(channels))
        self.bias = nn.Parameter(torch.empty(channels))

    def forward(self, x):
        return F.group_norm(x, _GROUPS, self.weight, self.bias, _EPS)


class Conv(nn.Conv2d):
    """A convolution with no extent in time; its checkpoint weight is [O, I, 1, H, W]."""

    def _load_from_state_dict(self, state, prefix, *args):
        weight = state.get(prefix + "weight")
        if weight is not None and weight.ndim == 5:
            state[prefix + "weight"] = weight.squeeze(2)
        super()._load_from_state_dict(state, prefix, *args)


class CausalConv(nn.Module):
    """A 3x3x3 convolution over the frame it is given and the two before it."""

    def __init__(self, inputs, outputs, *, stride=1, padding=1):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(outputs, 3 * inputs, 3, 3))
        self.bias = nn.Parameter(torch.empty(outputs))
        self.stride, self.padding = stride, padding

    def _load_from_state_dict(self, state, prefix, *args):
        weight = state.get(prefix + "weight")
        if weight is not None and weight.ndim == 5:  # [O, I, T, H, W]
            state[prefix + "weight"] = weight.transpose(1, 2).flatten(1, 2)
        super()._load_from_state_dict(state, prefix, *args)

    def convolve(self, frames):
        """``frames``: the three of them, one after the other in the channels."""
        return F.conv2d(frames, self.weight, self.bias, self.stride, self.padding)

    def forward(self, x, memory):
        before, last = memory.get(self, (x, x))
        memory[self] = (last, x)
        return self.convolve(torch.cat((before, last, x), 1))

    def activated(self, x, memory):
        """``forward`` of silu(x), which takes the place of x."""
        if self not in memory:
            return self(F.silu(x, inplace=True), memory)
        before, last = memory[self]
        memory[self] = (last, x)
        return self.convolve(activate_and_append(x, before, last))


class Resnet(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.norm1, self.conv1 = GroupNorm(inputs), CausalConv(inputs, outputs)
        self.norm2, self.conv2 = GroupNorm(outputs), CausalConv(outputs, outputs)
        self.conv_shortcut = Conv(inputs, outputs, 1) if inputs != outputs else None

    def forward(self, x, memory):
        y = self.conv1.activated(_normalize(self.norm1, x), memory)
        y = self.conv2.activated(_normalize(self.norm2, y), memory)
        return y.add_(x if self.conv_shortcut is None else self.conv_shortcut(x))


def _normalize(norm, x):
    # The convolutions are 25% faster with channels last.
    return norm(x).to(memory_format=torch.channels_last)


class Attention(nn.Module):
    """Every position of a frame attends to all of them, one head."""

    def __init__(self, channels):
        super().__init__()
        self.group_norm = GroupNorm(channels)
        self.to_q, self.to_k, self.to_v = (nn.Linear(channels, channels) for _ in range(3))
        self.to_out = nn.ModuleList([nn.Linear(channels, channels)])

    def forward(self, x):
        height, width = x.shape[-2:]
        y = self.group_norm(x).flatten(2).transpose(1, 2)[:, None]  # [1, 1, H * W, C]
        y = F.scaled_dot_product_attention(self.to_q(y), self.to_k(y), self.to_v(y))
        y = self.to_out[0](y)[:, 0].unflatten(1, (height, width)).permute(0, 3, 1, 2)
        return x + y


class Middle(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.resnets = nn.ModuleList([Resnet(channels, channels) for _ in range(2)])
        self.attentions = nn.ModuleList([Attention(channels)])

    def forward(self, x, memory):
        x = self.attentions[0](self.resnets[0](x, memory))
        return self.resnets[1](x.to(memory_format=torch.channels_last), memory)


class SpatialDownsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = Conv(channels, channels, 3, stride=2)

    def forward(self, x, memory):
        return self.conv(F.pad(x, (0, 1, 0, 1)))


class Downsample(nn.Module):
    """Half the size and half the frames: a result for the first frame and then for every
    second one, None for the others."""

    def __init__(self, channels):
        super().__init__()
        self.conv = CausalConv(channels, channels, stride=2, padding=0)

    def forward(self, x, memory):
        x = F.pad(x, (0, 1, 0, 1))
        frames = memory.get(self, (x, x)) + (x,)
        memory[self] = frames if len(frames) < 3 else (x,)
        return None if len(frames) < 3 else self.conv.convolve(torch.cat(frames, 1))


class Upsample(nn.Module):
    """Twice the size, and with ``temporal`` two frames for each but the first."""

    def __init__(self, channels, temporal):
        super().__init__()
        self.frames = 2 if temporal else 1
        self.upscale_conv = Conv(channels, channels * 4 * self.frames, 1)
        self.conv = CausalConv(channels, channels)

    def forward(self, x, memory):
        height, width = x.shape[-2:]
        # The channels are [down, right, frame, channel].
        x = self.upscale_conv(x).permute(0, 2, 3, 1).view(height, width, 2, 2, self.frames, -1)
        for index in range(1 if self.conv not in memory else self.frames):
            frame = x[:, :, :, :, index].transpose(1, 2).reshape(1, 2 * height, 2 * width, -1)
            yield self.conv(frame.permute(0, 3, 1, 2), memory)


class Block(nn.Module):
    """The resnets of one size, and what leads to the next."""

    def __init__(self, inputs, outputs, resnets, **after):
        super().__init__()
        self.resnets = nn.ModuleList(
            [Resnet(inputs if index == 0 else outputs, outputs) for index in range(resnets)]
        )
        for name, module in after.items():
            setattr(self, name, nn.ModuleList([module]))

    def forward(self, x, memory):
        for resnet in self.resnets:
            x = resnet(x, memory)
        return x


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_in = CausalConv(3, CHANNELS[0])
        before = (CHANNELS[0], *CHANNELS)
        downsamplers = (SpatialDownsample, Downsample, Downsample)
        self.down_blocks = nn.ModuleList(
            [Block(before[i], CHANNELS[i], 2, downsamplers=downsamplers[i](CHANNELS[i]))
             for i in range(3)]
            + [Block(before[3], CHANNELS[3], 2)]
        )
        self.mid_block = Middle(CHANNELS[-1])
        self.conv_norm_out = GroupNorm(CHANNELS[-1])
        self.conv_out = CausalConv(CHANNELS[-1], 2 * LATENT_CHANNELS)

    def forward(self, frame, memory):
        """The latent's mean and log variance [1, 32, h, w] with the first frame of a clip
        and with every fourth one after it; None for the others."""
        x = self.conv_in(frame, memory)
        for block in self.down_blocks:
            x = block(x, memory)
            for downsample in getattr(block, "downsamplers", ()):
                x = downsample(x, memory)
                if x is None:
                    return None
        x = _normalize(self.conv_norm_out, self.mid_block(x, memory))
        return self.conv_out.activated(x, memory)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        channels = CHANNELS[::-1]
        self.conv_in = CausalConv(LATENT_CHANNELS, channels[0])
        self.mid_block = Middle(channels[0])
        before = (channels[0], *channels)
        self.up_blocks = nn.ModuleList(
            [Block(before[i], channels[i], 3, upsamplers=Upsample(channels[i], temporal=i < 2))
             for i in range(3)]
            + [Block(before[3], channels[3], 3)]
        )
        self.conv_norm_out = GroupNorm(channels[-1])
        self.conv_out = CausalConv(channels[-1], 3)

    def forward(self, latent, memory):
        """Yields the latent's frames [1, 3, H, W] in about -1..1: one for the first latent
        of a clip, four for every other."""
        yield from self._from(0, self.mid_block(self.conv_in(latent, memory), memory), memory)

    def _from(self, index, x, memory):
        block = self.up_blocks[index]
        x = block(x, memory)
        if index == len(self.up_blocks) - 1:
            yield self.conv_out.activated(_normalize(self.conv_norm_out, x), memory)
            return
        for frame in block.upsamplers[0](x, memory):
            yield from self._from(index + 1, frame, memory)


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder, self.decoder = Encoder(), Decoder()

    @property
    def dtype(self):
        return self.decoder.conv_in.bias.dtype
