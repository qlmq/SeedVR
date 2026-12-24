# Added in this fork (2026-12-24). Licensed under the Apache License, Version 2.0,
# like the rest of SeedVR (see LICENSE). The wavelet correction is the one the original's
# README points to (StableSR's); the LAB one is adapted from lab_color_transfer in
# src/utils/color_fix.py of ComfyUI-SeedVR2_VideoUpscaler (Apache License 2.0).
"""Gives the restored frames the input's colors back, frame by frame.

The network moves colors a little, towards more saturation. ``wavelet`` takes everything
coarser than about 32 pixels from the enlarged input; ``lab`` then also gives the frame
the input's distribution of colors and, by a fifth, of lightness.
"""

import torch
import torch.nn.functional as F

CHOICES = ("none", "wavelet", "lab")
_LIGHTNESS = 0.2  # how much of the input's distribution of lightness lab takes over
_TO_XYZ = ((0.4124564, 0.3575761, 0.1804375),
           (0.2126729, 0.7151522, 0.0721750),
           (0.0193339, 0.1191920, 0.9503041))
_TO_RGB = ((3.2404542, -1.5371385, -0.4985314),
           (-0.9692660, 1.8760108, 0.0415560),
           (0.0556434, -0.2040259, 1.0572252))
_WHITE = (0.95047, 1.0, 1.08883)  # D65
_KNEE = 6 / 29
_KAPPA = (29 / 3) ** 3


def _blur(x, radius):
    taps = x.new_tensor([0.25, 0.5, 0.25])
    kernel = torch.outer(taps, taps).expand(x.shape[1], 1, 3, 3)
    x = F.pad(x, (radius,) * 4, mode="replicate")
    return F.conv2d(x, kernel, groups=x.shape[1], dilation=radius)


def wavelet(frame, reference):
    coarse, coarse_reference = frame, reference
    for radius in (1, 2, 4, 8, 16):
        # A blur wider than the picture's eighth would mostly see its repeated edge.
        radius = min(radius, max(1, min(frame.shape[-2:]) // 8))
        coarse, coarse_reference = _blur(coarse, radius), _blur(coarse_reference, radius)
    return frame - coarse + coarse_reference


def _multiply(x, matrix):
    return torch.einsum("ij,njhw->nihw", x.new_tensor(matrix), x)


def _to_lab(rgb):
    linear = torch.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    xyz = _multiply(linear, _TO_XYZ) / rgb.new_tensor(_WHITE).view(3, 1, 1)
    x, y, z = torch.where(xyz > _KNEE**3, xyz ** (1 / 3), (_KAPPA * xyz + 16) / 116).unbind(1)
    return torch.stack((116 * y - 16, 500 * (x - y), 200 * (y - z)), 1)


def _to_rgb(lab):
    light, a, b = lab.unbind(1)
    y = (light + 16) / 116
    xyz = torch.stack((y + a / 500, y, y - b / 200), 1)
    xyz = torch.where(xyz > _KNEE, xyz**3, (116 * xyz - 16) / _KAPPA)
    linear = _multiply(xyz * lab.new_tensor(_WHITE).view(3, 1, 1), _TO_RGB)
    curved = 1.055 * linear.clamp(min=0) ** (1 / 2.4) - 0.055
    return torch.where(linear > 0.0031308, curved, 12.92 * linear)


def _match(values, reference):
    """``values`` with the distribution of ``reference``: the n-th largest of one becomes
    the n-th largest of the other."""
    order = values.flatten().argsort()
    result = torch.empty_like(order, dtype=values.dtype)
    return result.scatter_(0, order, reference.flatten().sort().values).view(values.shape)


def lab(frame, reference):
    frame = _to_lab(wavelet(frame, reference).clamp(0, 1))
    reference = _to_lab(reference)
    matched = [_match(frame[:, i], reference[:, i]) for i in range(3)]
    matched[0] = torch.lerp(frame[:, 0], matched[0], _LIGHTNESS)
    return _to_rgb(torch.stack(matched, 1))


def color_fix(kind, frame, reference):
    """FP32 RGB frames [1, 3, H, W] in 0..1; the result may leave that range a little."""
    return frame if kind == "none" else {"wavelet": wavelet, "lab": lab}[kind](frame, reference)
