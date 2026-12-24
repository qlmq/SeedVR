# Added in this fork (2026-12-24, changed 2026-12-25).
"""The kernels against PyTorch's own functions, in FP32 where they are INT8 or FP16, on random
data. Needs a GPU, for a moment (the first time, about 40 s to compile the kernels)."""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from seedvr_infer.kernels import attention as A
from seedvr_infer.kernels import conv as C
from seedvr_infer.kernels import linear as L
from seedvr_infer.kernels.activate import activate_and_append

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
CUDA = "cuda:0"
HALF, INT8 = torch.float16, torch.int8
both_types = pytest.mark.parametrize("dtype", [HALF, INT8])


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


def check_moments(sums, result):
    """(They are those of the FP32 values, before the rounding to FP16.)"""
    total, plain = sums.sum(1)[:, : result.shape[1]], result.float()
    squares = plain.square().sum(0)
    assert ((total[0] - plain.sum(0)).abs() <= 1e-3 * (len(plain) * squares).sqrt()).all()
    assert torch.allclose(total[1], squares, rtol=2e-3)


def fill(frames, x):
    """x [C, H, W], which is never below -LOW, as the next frame: what ``Norm`` does after its
    normalization."""
    values, scales = frames.add()
    inside = (slice(1, frames.height + 1), slice(1, frames.width + 1))
    y = x.permute(1, 2, 0)
    if frames.dtype == torch.uint8:
        value, scale = C._zero()
        values.fill_(value), scales.fill_(scale)
        y = y.unflatten(2, (-1, 128)) + C.LOW
        scale = (y.amax(3) / 255).half()
        y = (y / scale[..., None]).round().clamp(0, 255).flatten(2)
        scales.view(len(scales), -1, frames.stride)[:, *inside] = scale.permute(2, 0, 1)
    else:
        values.zero_()
    values.view(-1, frames.stride, values.shape[1])[inside] = y.to(frames.dtype)


@pytest.mark.parametrize("dtype", [HALF, torch.uint8])
@pytest.mark.parametrize("height, width", [(22, 34), (37, 50), (5, 129), (1, 1)])
@pytest.mark.parametrize("inputs, outputs, residual",
                         [(128, 128, True), (256, 128, False), (512, 512, True), (128, 3, False)])
def test_convolution(dtype, height, width, inputs, outputs, residual):
    weight = torch.randn(outputs, 3 * inputs, 3, 3, device=CUDA) * 0.02
    bias = torch.randn(outputs, device=CUDA)
    conv = C.CausalConv(weight, bias, dtype)
    frames = conv.frames(height, width)
    exact = 58 if dtype == HALF else 36
    clip = [F.silu(torch.randn(inputs, height, width, device=CUDA) * 3) for _ in range(5)]
    before = torch.randn(height * width, outputs, device=CUDA).half() if residual else None
    for index, frame in enumerate(clip):
        fill(frames, frame)
        stack = torch.cat([clip[max(index - back, 0)] for back in (2, 1, 0)])[None]
        expected = rows(F.conv2d(stack, weight, bias, padding=1))
        if residual:
            expected = expected + before
        result, sums = conv(frames, before)
        frames.release()
        assert result.shape == expected.shape and snr(result, expected) > exact
        # Nothing special happens at the edges.
        edge = [t.float().view(height, width, -1)[[0, -1]] for t in (result, expected)]
        assert snr(*edge) > exact
        check_moments(sums, result)


@both_types
@pytest.mark.parametrize("channels, frames", [(128, 1), (256, 3)])
def test_halving(dtype, channels, frames):
    height, width = 22, 34
    weight = torch.randn(channels, frames * channels, 3, 3, device=CUDA) * 0.02
    bias = torch.randn(channels, device=CUDA)
    conv = C.HalvingConv(weight, bias, frames, dtype)
    kept = conv.frames(height, width)
    x = torch.randn(4, channels, height, width, device=CUDA) * 3
    for frame in x:
        kept.release()
        C.quantize(rows(frame[None]).half(), kept)
    result, sums = conv(kept)
    padded = F.pad(x[-frames:].flatten(0, 1)[None], (0, 1, 0, 1))
    assert snr(result, rows(F.conv2d(padded, weight, bias, 2))) > (58 if dtype == HALF else 36)
    check_moments(sums, result)


@both_types
@pytest.mark.parametrize("height, width", [(18, 34), (1, 1)])
@pytest.mark.parametrize("channels, frames", [(256, 1), (512, 2)])
def test_upsampling(dtype, height, width, channels, frames):
    """As the 1x1 convolution, the pixels put in their places and the 3x3x3 convolution."""
    expand = torch.nn.Conv2d(channels, 4 * frames * channels, 1, device=CUDA)
    conv = torch.nn.Conv2d(3 * channels, channels, 3, padding=1, device=CUDA)
    up = C.UpsamplingConv(expand, conv, frames, dtype)
    kept = up.frames(height, width)
    large = []
    for number in range(4):
        x = torch.randn(1, channels, height, width, device=CUDA)
        x[:, 7] *= 20  # some channels are far larger than the rest
        C.quantize(rows(x).half(), kept, turned=dtype == INT8)
        pictures = expand(x)[0].view(2, 2, frames, channels, height, width)
        for frame in range(frames if number else 1):  # the clip's first frame stays one
            picture = pictures[:, :, frame].permute(2, 3, 0, 4, 1)
            large.append(picture.reshape(channels, 2 * height, 2 * width))
            stack = [large[max(len(large) - back, 0)] for back in (3, 2, 1)]
            expected = rows(conv(torch.cat(stack)[None]))
            result, sums = up(kept, frame)
            assert snr(result, expected) > (58 if dtype == HALF else 38)
            check_moments(sums, result)
        kept.release()


def test_first_convolution():
    height, width = 21, 30
    weight = torch.randn(128, 9, 3, 3, device=CUDA)
    bias = torch.randn(128, device=CUDA)
    conv, memory = C.PictureConv(weight, bias), {}
    pictures = [torch.randn(1, 3, height, width, device=CUDA).half() for _ in range(4)]
    for index, picture in enumerate(pictures):
        result, sums = conv(picture, memory)
        stack = torch.cat([pictures[max(index - back, 0)] for back in (2, 1, 0)], 1)
        assert snr(result, rows(F.conv2d(stack.float(), weight, bias, padding=1))) > 60
        check_moments(sums, result)


@pytest.mark.parametrize("dtype", [HALF, torch.uint8])
@pytest.mark.parametrize("channels", [128, 512])
def test_normalization(dtype, channels):
    height, width = 26, 31
    norm = torch.nn.GroupNorm(32, channels, eps=1e-6, device=CUDA)
    norm.weight.data.uniform_(0.5, 1.5)
    norm.bias.data.normal_()
    x = (torch.randn(1, channels, height, width, device=CUDA) * 2 + 5).half()
    frames = C.Frames(height, width, channels, CUDA, dtype)
    C.Norm(norm, 32, 1e-6)(rows(x), C.moments(rows(x)), frames)
    (values, scales), = frames.kept
    result = values.view(height + 2, frames.stride, -1).float()
    if dtype == torch.uint8:
        scales = scales.view(-1, height + 2, frames.stride).float()
        result = result * scales.repeat_interleave(128, 0).permute(1, 2, 0) - C.LOW
    expected = rows(F.silu(norm(x.float())))
    inside = result[1:-1, 1 : width + 1].flatten(0, 1)
    assert snr(inside, expected) > (62 if dtype == HALF else 42)
    assert result[[0, -1]].abs().max() < 1e-4 and result[:, 0].abs().max() < 1e-4


def layer(outputs, inputs, dtype, bias=True):
    weight = (torch.randn(outputs, inputs, device=CUDA) * 0.02).half().float()
    bias = torch.randn(outputs, device=CUDA) if bias else None
    return weight, bias, L.Weight(*L.quantize_weight(weight, dtype), bias)


def test_fp16_weights_are_kept():
    weight = torch.randn(64, 256, device=CUDA).half() * 0.02
    values, scales = L.quantize_weight(weight, HALF)
    assert torch.equal(values.float() * scales[:, None], weight.float())


@both_types
@pytest.mark.parametrize("hidden", ["gelu", "swiglu"])
def test_mlp(dtype, hidden):
    count, dim, width = 300, 256, 384
    x = torch.randn(count, dim, device=CUDA).bfloat16()
    factor, add, gate = (torch.randn(dim, device=CUDA) for _ in range(3))
    first, first_bias, first_fused = layer(width, dim, dtype, hidden == "gelu")
    second, _, second_fused = layer(width, dim, dtype, False)
    last, last_bias, last_fused = layer(dim, width, dtype)
    y = F.rms_norm(x.float(), (dim,), eps=1e-5) * factor + add
    if hidden == "gelu":
        y = F.gelu(F.linear(y, first, first_bias), approximate="tanh")
    else:
        y = F.silu(F.linear(y, first)) * F.linear(y, second)
    expected = F.linear(y, last, last_bias) * gate
    tokens = L.quantize_modulated(x, factor, add, 1e-5, dtype)
    tokens = L.hidden_layer(tokens, first_fused, second_fused if hidden == "swiglu" else None)
    result = torch.zeros_like(x).half()
    L.multiply_add(tokens, last_fused, gate, result)
    assert snr(result, expected) > (56 if dtype == HALF else 34)


@both_types
@pytest.mark.parametrize("length", [1, 300])
def test_wide_attention(dtype, length):
    """One head of 512, as in the VAE."""
    x = torch.randn(3, length, 512, device=CUDA).half()
    q, k = (L.Tokens(t, t) if dtype == HALF else L.quantize_rows(t.contiguous()) for t in x[:2])
    expected = F.scaled_dot_product_attention(*x.float()[:, None])[0]
    assert snr(A.attention(q, k, x[2]), expected) > (56 if dtype == HALF else 36)


@both_types
def test_attention_layers(dtype):
    windows, tokens, text, heads = 3, 50, 7, 2
    dim = 128 * heads
    x = torch.randn(400, dim, device=CUDA).bfloat16()
    index = torch.randperm(400, device=CUDA)[: windows * tokens]
    weight, _, fused = layer(3 * dim, dim, dtype, False)
    one, zero = torch.ones(dim, device=CUDA), torch.zeros(dim, device=CUDA)
    projected = L.multiply(L.quantize_modulated(x, one, zero, 1e-5, dtype, index), fused)
    plain = F.linear(F.rms_norm(x[index].float(), (dim,), eps=1e-5), weight)
    assert snr(projected, plain) > (56 if dtype == HALF else 36)

    norms = [torch.rand(128, device=CUDA) + 0.5 for _ in range(2)]
    angles = torch.rand(tokens, 64, device=CUDA) * 6
    table = torch.polar(torch.ones_like(angles), angles)
    qkv = A.Heads(windows, heads, tokens + text, dtype, CUDA)
    qkv.split(projected, *norms, table, 1e-5)
    same = A.Heads(1, heads, text, dtype, CUDA)
    same.split(projected[:text], *norms, None, 1e-5)
    qkv.append(same)
    parts = projected.view(windows, tokens, 3, heads, 128).permute(2, 0, 3, 1, 4).float()
    whole = []
    q, k = qkv.qk.float() * (1 if dtype == HALF else qkv.scales[..., None])
    for part, norm, result in zip(parts, (*norms, None), (q, k, qkv.v)):
        last = part[:1, :, :text]
        if norm is not None:
            part, last = (F.rms_norm(t, (128,), norm, 1e-5) for t in (part, last))
            turned = torch.view_as_complex(part.unflatten(-1, (64, 2)).contiguous()) * table
            part = torch.view_as_real(turned).flatten(-2)
        whole.append(torch.cat((part, last.expand(windows, -1, -1, -1)), 2))
        assert snr(result, whole[-1]) > (58 if dtype == HALF else 40)
    expected = F.scaled_dot_product_attention(*whole)
    assert snr(qkv.attend(HALF), expected) > (56 if dtype == HALF else 36)

    # The answers, back to the tokens they belong to.
    weight, bias, fused = layer(dim, dim, dtype)
    gate = torch.randn(dim, device=CUDA)
    answer = torch.randn(windows, heads, tokens + text, 128, device=CUDA).half()
    y = answer[:, :, :tokens].float().transpose(1, 2).flatten(2).flatten(0, 1)
    change = torch.zeros(400, dim, device=CUDA)
    change[index] = F.linear(y, weight, bias) * gate
    result = torch.zeros_like(x).half()
    L.multiply_add(L.quantize_heads(answer, tokens, dtype), fused, gate, result, index)
    assert snr(result, change) > (56 if dtype == HALF else 34)
    rest = torch.ones(400, dtype=torch.bool, device=CUDA)
    rest[index] = False
    assert not result[rest].any()
