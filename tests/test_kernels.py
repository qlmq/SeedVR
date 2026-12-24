# Added in this fork (2026-12-24).
"""The Triton kernels against PyTorch's own functions, the INT8 ones in FP32, on random data.
Needs a GPU, for a moment (the first time, about 20 s to compile the kernels)."""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from seedvr_infer.kernels import int8_conv as C
from seedvr_infer.kernels import int8_linear as L
from seedvr_infer.kernels.activate import activate_and_append

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
CUDA = "cuda:0"


@pytest.fixture(autouse=True)
def fixed_seed():
    torch.manual_seed(0)
    with torch.inference_mode():
        yield


def snr(result, expected):
    error = (result.float() - expected.float()).square().mean()
    return 10 * torch.log10(expected.float().square().mean() / error).item()


def rows(x):
    """[1, C, H, W] -> [H * W, C]"""
    return x[0].flatten(1).t().contiguous()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_activation_bit_for_bit(dtype):
    every = torch.arange(-(2**15), 2**15, dtype=torch.int16, device=CUDA).view(dtype)
    # BF16's subnormal numbers, below 1e-37, turn to zero.
    every = torch.where(every.isfinite() & (every.abs() >= 3e-38), every, 0)
    x, before, last = (
        t.view(1, 256, 16, 16).contiguous(memory_format=torch.channels_last)
        for t in (every, every.flip(0), every.roll(99)))
    active = F.silu(x)
    expected = torch.cat((before, last, active), 1)
    result = activate_and_append(x, before, last)
    assert torch.equal(result, expected) and torch.equal(x, active)
    assert result.is_contiguous(memory_format=torch.channels_last)


@pytest.mark.parametrize(
    "inputs, outputs, frames, stride, residual",
    [(128, 128, 3, 1, True), (256, 128, 3, 1, False), (128, 3, 3, 1, False),
     (128, 128, 1, 2, False), (256, 256, 3, 2, False)])
def test_convolution(inputs, outputs, frames, stride, residual):
    height, width = 22, 34
    shifted = stride == 1
    weight = torch.randn(outputs, frames * inputs, 3, 3, device=CUDA) * 0.02
    bias = torch.randn(outputs, device=CUDA)
    x = torch.randn(frames, inputs, height, width, device=CUDA) * 3
    x = F.silu(x) if shifted else x
    padded = F.pad(x.flatten(0, 1)[None], (1, 1, 1, 1) if stride == 1 else (0, 1, 0, 1))
    expected = rows(F.conv2d(padded, weight, bias, stride))
    before = torch.randn_like(expected).half() if residual else None

    values = torch.empty((frames, height * width, inputs), dtype=torch.int8, device=CUDA)
    scales = torch.empty((frames, height * width), device=CUDA)
    slots = [2, 0, 1][:frames] if frames == 3 else [0]
    for frame, slot in zip(x, slots):
        if shifted:  # what Norm does after its normalization
            y = rows(frame[None]) + C.LOW
            scale = y.amax(1) / 255
            values[slot], scales[slot] = (y / scale[:, None]).round() - 128, scale
        else:
            C.quantize(rows(frame[None]).half(), values[slot], scales[slot])
    conv = C.Int8Conv(weight, bias, frames, stride)
    result, sums = conv(values, scales, tuple(slots), height, width, shifted=shifted,
                        residual=before, sums=True)
    if residual:
        expected = expected + before
    assert result.shape == expected.shape and snr(result, expected) > 36
    # Nothing special happens at the edges.
    picture = (height // stride, width // stride, outputs)
    edge = [t.float().view(picture)[[0, -1]] for t in (result, expected)]
    assert snr(*edge) > 36
    total = sums.sum(1)[:, :outputs]
    assert torch.allclose(total[0], result.float().sum(0), rtol=1e-3, atol=0.1)
    assert torch.allclose(total[1], result.float().square().sum(0), rtol=1e-3)


@pytest.mark.parametrize("channels", [128, 512])
def test_normalization(channels):
    norm = torch.nn.GroupNorm(32, channels, eps=1e-6, device=CUDA)
    norm.weight.data.uniform_(0.5, 1.5)
    norm.bias.data.normal_()
    x = (torch.randn(1, channels, 26, 30, device=CUDA) * 2 + 5).half()
    values = torch.empty((26 * 30, channels), dtype=torch.int8, device=CUDA)
    scales = torch.empty(26 * 30, device=CUDA)
    C.Norm(norm, 32, 1e-6)(rows(x), C.moments(rows(x)), values, scales)
    result = (values.float() + 128) * scales[:, None] - C.LOW
    assert snr(result, rows(F.silu(norm(x.float())))) > 42


def test_split_frames():
    channels, frames, height, width = 128, 2, 6, 10
    x = torch.randn(height * width, 4 * frames * channels, device=CUDA).half()
    values = torch.empty((4 * height * width, channels), dtype=torch.int8, device=CUDA)
    scales = torch.empty(4 * height * width, device=CUDA)
    pictures = x.view(height, width, 2, 2, frames, channels)
    for frame in range(frames):
        C.quantize_split(x, values, scales, frames, frame, 2 * width)
        expected = pictures[:, :, :, :, frame].transpose(1, 2).reshape(-1, channels)
        assert snr(values * scales[:, None], expected) > 40


def layer(outputs, inputs, bias=True):
    weight = torch.randn(outputs, inputs, device=CUDA) * 0.02
    bias = torch.randn(outputs, device=CUDA) if bias else None
    return weight, bias, L.Weight(*L.quantize_weight(weight), bias)


@pytest.mark.parametrize("hidden", ["gelu", "swiglu"])
def test_mlp(hidden):
    count, dim, width = 300, 256, 384
    x = torch.randn(count, dim, device=CUDA).bfloat16()
    factor, add, gate = (torch.randn(dim, device=CUDA) for _ in range(3))
    first, first_bias, first_int8 = layer(width, dim, hidden == "gelu")
    second, _, second_int8 = layer(width, dim, False)
    last, last_bias, last_int8 = layer(dim, width)
    y = F.rms_norm(x.float(), (dim,), eps=1e-5) * factor + add
    if hidden == "gelu":
        y = F.gelu(F.linear(y, first, first_bias), approximate="tanh")
    else:
        y = F.silu(F.linear(y, first)) * F.linear(y, second)
    expected = F.linear(y, last, last_bias) * gate
    tokens = L.quantize_modulated(x, factor, add, 1e-5)
    tokens = L.hidden_layer(tokens, first_int8, second_int8 if hidden == "swiglu" else None)
    result = torch.zeros_like(x)
    L.multiply_add(tokens, last_int8, gate, result)
    assert snr(result, expected) > 34


def test_attention_layers():
    windows, tokens, text, heads = 3, 50, 7, 2
    dim = 128 * heads
    x = torch.randn(400, dim, device=CUDA).bfloat16()
    index = torch.randperm(400, device=CUDA)[: windows * tokens]
    weight, _, int8 = layer(3 * dim, dim, False)
    one, zero = torch.ones(dim, device=CUDA), torch.zeros(dim, device=CUDA)
    projected = L.multiply(L.quantize_modulated(x, one, zero, 1e-5, index), int8)
    plain = F.linear(F.rms_norm(x[index].float(), (dim,), eps=1e-5), weight)
    assert snr(projected, plain) > 36

    norms = [torch.rand(128, device=CUDA) + 0.5 for _ in range(2)]
    angles = torch.rand(tokens, 64, device=CUDA) * 6
    table = torch.polar(torch.ones_like(angles), angles)
    out = torch.zeros((3, windows, heads, text + tokens, 128), device=CUDA, dtype=torch.bfloat16)
    L.split_heads(projected, windows, heads, *norms, table, 1e-5, out, text)
    parts = projected.view(windows, tokens, 3, heads, 128).permute(2, 0, 3, 1, 4).float()
    for part, norm, result in zip(parts, (*norms, None), out[:, :, :, text:]):
        if norm is not None:
            part = F.rms_norm(part, (128,), norm, 1e-5)
            turned = torch.view_as_complex(part.unflatten(-1, (64, 2)).contiguous()) * table
            part = torch.view_as_real(turned).flatten(-2)
        assert snr(result, part) > 48
    assert not out[:, :, :, :text].any()

    # The answers, back to the tokens they belong to.
    weight, bias, int8 = layer(dim, dim)
    gate = torch.randn(dim, device=CUDA)
    answer = torch.randn(windows, heads, tokens + text, 128, device=CUDA).bfloat16()
    y = answer[:, :, :tokens].float().transpose(1, 2).flatten(2).flatten(0, 1)
    change = torch.zeros(400, dim, device=CUDA)
    change[index] = F.linear(y, weight, bias) * gate
    result = torch.zeros_like(x)
    L.multiply_add(L.quantize_heads(answer, tokens), int8, gate, result, index)
    assert snr(result, change) > 34
    rest = torch.ones(400, dtype=torch.bool, device=CUDA)
    rest[index] = False
    assert not result[rest].any()
