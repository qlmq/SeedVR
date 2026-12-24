"""The networks here against the original code in models/, on small inputs, with the real
weights. Needs the dev dependencies, a GPU and ckpts/. The original's flash-attn and apex
are replaced by PyTorch's own functions."""

import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
CKPTS = ROOT / "ckpts"
CUDA = "cuda:0"


class FusedRMSNorm(nn.Module):
    def __init__(self, normalized_shape, eps, elementwise_affine):
        super().__init__()
        self.shape, self.eps = (normalized_shape,), eps
        self.weight = nn.Parameter(torch.ones(normalized_shape)) if elementwise_affine else None

    def forward(self, x):
        return F.rms_norm(x.float(), self.shape, self.weight, self.eps).to(x.dtype)


def flash_attn_varlen_func(q, k, v, cu_seqlens_q, **_):
    sizes = cu_seqlens_q.diff().tolist()
    parts = zip(*(x.split(sizes) for x in (q, k, v)))
    return torch.cat([
        F.scaled_dot_product_attention(*(x.transpose(0, 1)[None] for x in part))[0].transpose(0, 1)
        for part in parts
    ])


@pytest.fixture(scope="module", autouse=True)
def stand_ins():
    import diffusers  # noqa: F401  (looks for the real flash_attn)

    flash = types.ModuleType("flash_attn")
    flash.flash_attn_varlen_func = flash_attn_varlen_func
    apex, norms = types.ModuleType("apex"), types.ModuleType("apex.normalization")
    norms.FusedRMSNorm, norms.FusedLayerNorm = FusedRMSNorm, nn.LayerNorm
    sys.modules.update({"flash_attn": flash, "apex": apex, "apex.normalization": norms})


def psnr(a, b):
    a, b = a.float(), b.float()
    return 10 * torch.log10((b.max() - b.min()) ** 2 / (a - b).square().mean()).item()


@torch.inference_mode()
def test_vae():
    import yaml
    from models.video_vae_v3.modules.attn_video_vae import VideoAutoencoderKLWrapper

    from seedvr_infer.weights import VAE_FILE, Checkpoint, load_vae

    config = yaml.safe_load((ROOT / "models/video_vae_v3/s8_c16_t4_inflation_sd3.yaml").read_text())
    config.pop("__object__")
    original = VideoAutoencoderKLWrapper(**config, freeze_encoder=False).to(CUDA).eval()
    checkpoint = Checkpoint(CKPTS / VAE_FILE)
    missing = original.load_state_dict(dict(checkpoint.read(checkpoint.tensors)), strict=True)
    print(missing)
    original.set_causal_slicing(split_size=4, memory_device="same")
    vae = load_vae(CKPTS / VAE_FILE, CUDA, torch.float32)

    torch.manual_seed(0)
    video = F.interpolate(torch.rand(1, 3, 13, 20, 28), (13, 160, 224), mode="trilinear") * 2 - 1
    video = video.to(CUDA)
    expected = original.encode(video).posterior
    memory = {}
    latents = [vae.encoder(frame, memory) for frame in video.unbind(2)]
    assert [i for i, x in enumerate(latents) if x is not None] == [0, 4, 8, 12]
    moments = torch.stack([x for x in latents if x is not None], 2)
    print("encoder", psnr(moments[:, :16], expected.mean), psnr(moments[:, 16:], expected.logvar))
    assert psnr(moments[:, :16], expected.mean) > 80

    frames = original.decode(expected.mean).sample
    memory = {}
    result = [y for z in expected.mean.unbind(2) for y in vae.decoder(z, memory)]
    assert len(result) == 13
    print("decoder", psnr(torch.stack(result, 2), frames))
    assert psnr(torch.stack(result, 2), frames) > 80

    from seedvr_infer.models.vae_fused import FusedVAE

    half = load_vae(CKPTS / VAE_FILE, CUDA, torch.float16)

    def ready(x):
        return x.half().contiguous(memory_format=torch.channels_last)

    def errors(vae):
        memory = {}
        latents = [vae.encoder(ready(frame), memory) for frame in video.unbind(2)]
        moments = torch.stack([x for x in latents if x is not None], 2)
        memory = {}
        result = [y for z in expected.mean.unbind(2) for y in vae.decoder(ready(z), memory)]
        return psnr(moments[:, :16], expected.mean), psnr(torch.stack(result, 2), frames)

    usual, fused, int8 = errors(half), errors(FusedVAE(half, False)), errors(FusedVAE(half, True))
    print("FP16", usual, "fused", fused, "INT8", int8)
    assert all(a > b - 1 for a, b in zip(fused, usual))
    assert int8[0] > 50 and int8[1] > 46


def test_windows():
    from models.dit_v2.window import get_window_op

    from seedvr_infer.models.dit import windows

    for grid in ((7, 34, 60), (21, 68, 120), (5, 135, 240), (1, 30, 40), (2, 45, 80), (31, 20, 90)):
        for shifted, name in enumerate(("720pwin_by_size_bysize", "720pswin_by_size_bysize")):
            expected = get_window_op(name)(grid, (4, 3, 3))
            assert windows(*grid, shifted) == [
                tuple((axis.start, axis.stop) for axis in window) for window in expected]


@pytest.mark.parametrize("name", ["3b", "7b"])
@torch.inference_mode()
def test_dit(name):
    from omegaconf import OmegaConf

    from common.config import load_config
    from models.dit.nadit import NaDiT as First
    from models.dit_v2 import rope
    from models.dit_v2.nadit import NaDiT as Second

    from seedvr_infer.models.dit import CONFIGS, DiT
    from seedvr_infer.weights import DIT_FILES, BlockWeights, Checkpoint

    # The same table of positions, but only as large as needed (else 8 GiB, twice).
    table = rope.RotaryEmbeddingBase.get_axial_freqs
    rope.NaMMRotaryEmbedding3d.get_axial_freqs = lambda self, *dims: table(
        self, *(dims if len(dims) == 1 else (80, 64, 64)))
    # The first and the last blocks of the model only: all of it would not fit in FP32.
    keep = {"3b": [0, 1, 10, 31], "7b": [0, 1, 35]}[name]
    config = OmegaConf.to_container(load_config(str(ROOT / f"configs_{name}/main.yaml")).dit.model,
                                    resolve=True)
    config.pop("__object__")
    config["num_layers"] = len(keep)
    for key in ("block_type", "window", "window_method"):
        config[key] = config[key][: len(keep)]
    if name == "3b":
        config["mm_layers"] = 2
    original = (Second if name == "3b" else First)(**config)
    checkpoint = Checkpoint(CKPTS / DIT_FILES[name])
    state = {}
    for key, tensor in checkpoint.read(checkpoint.tensors):
        if key.startswith("blocks."):
            index, rest = key.split(".", 2)[1:]
            if int(index) not in keep or rest.endswith("rope.freqs"):
                continue  # rounded to FP16 in the file; computed here
            key = f"blocks.{keep.index(int(index))}.{rest}"
        state[key] = tensor.float().clone()
    problems = original.load_state_dict(state, strict=False)
    assert not problems.unexpected_keys
    assert all(key.endswith("rope.freqs") for key in problems.missing_keys)
    original.to(CUDA).eval()

    text = torch.load(ROOT / "pos_emb.pt", weights_only=True).to(CUDA)
    torch.manual_seed(1)
    grid = (7, 68, 120)
    x = torch.randn(*grid, 33, device=CUDA)
    x[..., 32] = 1
    def run(network, autocast):
        with torch.autocast("cuda", torch.bfloat16, enabled=autocast):
            y = network(
                vid=x.flatten(0, 2), txt=text.float(),
                vid_shape=torch.tensor([grid], device=CUDA),
                txt_shape=torch.tensor([[len(text)]], device=CUDA),
                timestep=torch.tensor([1000.0], device=CUDA),
            ).vid_sample
        return y.view(*grid, 16).permute(3, 0, 1, 2)

    exact, rounded = run(original, False), run(original, True)
    del original
    torch.cuda.empty_cache()

    full = CONFIGS[name]
    small = type(full)(full.dim, len(keep), 2 if name == "3b" else len(keep), full.second)

    def here(network, **options):
        weights = BlockWeights(CKPTS / DIT_FILES[name], full.blocks, CUDA, **options)
        weights.host = [weights.host[i] for i in keep]
        weights.layouts = [weights.layouts[i] for i in keep]
        weights.count = len(keep)
        return network(small, weights, text)(x.permute(3, 0, 1, 2))

    result = here(DiT)
    # As far from FP32 as the original in BF16, no further.
    error, usual = psnr(result, exact), psnr(rounded, exact)
    print(name, "here", error, "original", usual, "between", psnr(result, rounded))
    assert error > usual - 0.5

    from seedvr_infer.models.dit_fused import FusedDiT

    half, int8 = (psnr(here(FusedDiT, dtype=kind), exact) for kind in (torch.float16, torch.int8))
    print(name, "FP16", half, "INT8", int8)
    assert half > usual and int8 > 50
