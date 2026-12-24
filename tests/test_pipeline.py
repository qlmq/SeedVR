"""The video's way through the pipeline, with stand-ins for the networks. Needs a GPU, for
a moment (page-locked memory, CUDA streams)."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from seedvr_infer.models.vae import SCALE, SCALING_FACTOR
from seedvr_infer.pipeline import Pipeline, layout
from seedvr_infer.tiles import tile_grid


class FakeVAE(torch.nn.Module):
    """A latent is the mean of its frames; decoded, each of its frames shows that."""

    def __init__(self):
        super().__init__()
        self.dtype = torch.float32

    def encoder(self, frame, memory):
        seen = memory.setdefault("frames", [])
        seen.append(frame[:, :1, ::8, ::8])
        if (len(seen) - 1) % 4:
            return None
        mean = torch.stack(seen[-4:]).mean(0).expand(-1, 16, -1, -1)
        return torch.cat((mean, torch.full_like(mean, -100)), 1)

    def decoder(self, latent, memory):
        for _ in range(4 if memory else 1):
            memory["started"] = True
            yield latent[:, :3].repeat_interleave(8, 2).repeat_interleave(8, 3)


def fake_dit(x):
    return x[:16] - x[16:32]  # noise - velocity is the input's latent


@pytest.mark.parametrize(
    "window, overlap, windows", [(21, 3, 3), (5, 2, 1), (4, 0, 2), (6, 3, 2), (1, 0, 1)])
@torch.inference_mode()
def test_every_frame_comes_out_in_its_place(window, overlap, windows):
    for total in (1, 2, 5, 6, 17, 18, 21, 22, 37, 73, 77, 78, 82, 100, 230):
        frames = [np.full((18, 30, 3), index, np.uint8) for index in range(total)]
        reports = []
        pipeline = Pipeline(
            FakeVAE(), fake_dit, 36, 60, window=window, overlap=overlap, windows=windows,
            tile=40, tile_overlap=1, seed=0, device="cuda", on_progress=reports.append)
        assert len(pipeline.tiles) > 1
        source = min(total, 256)
        padded = [min(i, source - 1) for i in range(source + 3)]
        count = 0
        for index, frame, reference in pipeline.run(frames):
            assert index == count and frame.shape == reference.shape == (1, 3, 36, 60)
            group = [0] if index == 0 else [padded[(index - 1) // 4 * 4 + k] for k in range(1, 5)]
            # (0.06: the frames that wait for the next round are kept in FP16.)
            assert (frame * 255 - np.mean(group)).abs().max() < 0.07, (total, index)
            assert (reference * 255 - index).abs().max() < 0.01
            count += 1
        assert count == total == pipeline.finished
        most = layout(36, 60, window=window, overlap=overlap, windows=windows, tile=40,
                      tile_overlap=1, total=total)[1]
        assert len(pipeline.host) <= most * len(pipeline.tiles)
        assert max(len(pipeline.input), 4 * len(pipeline.output)) <= 4 * (windows * window + 5) + 1
        assert all(0 <= x for x in reports)


@torch.inference_mode()
def test_new_memory_may_hold_anything(monkeypatch):
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *size, **options: empty(*size, **options).fill_(
        torch.nan))
    pipeline = Pipeline(FakeVAE(), fake_dit, 36, 60, window=5, overlap=2, windows=1, tile=40,
                        tile_overlap=1, seed=0, device="cuda")
    frames = [np.full((18, 30, 3), 9, np.uint8)] * 30
    for _, frame, _ in pipeline.run(frames):
        assert (frame * 255 - 9).abs().max() < 0.07


@pytest.mark.parametrize("small, large", [
    ((270, 480), (1080, 1920)), ((1080, 1920), (2160, 3840)), ((810, 1440), (1080, 1920)),
    ((480, 720), (1080, 1440)), ((480, 854), (1080, 1922)), ((1080, 1920), (1080, 1920)),
    ((2160, 3840), (1080, 1920))])
@torch.inference_mode()
def test_a_tile_of_the_input_is_the_same_bit_for_bit(small, large):
    pipeline = Pipeline(FakeVAE(), fake_dit, *large, window=5, overlap=2, windows=1, tile=112**2,
                        tile_overlap=8, seed=0, device="cuda")
    pipeline.input[0] = torch.randint(0, 256, (*small, 3), dtype=torch.uint8)
    bottom, right = (a - b for a, b in zip(pipeline.padded, large))
    whole = torch.nn.functional.pad(pipeline._enlarged(0) * 2 - 1, (0, right, 0, bottom),
                                    mode="replicate")
    for tile in pipeline.tiles:
        assert torch.equal(pipeline._tile_input(0, tile), tile.cut(whole, SCALE))


def test_noise_belongs_to_the_latent():
    pipeline = Pipeline(FakeVAE(), fake_dit, 32, 32, window=5, overlap=2, windows=1, tile=400,
                        tile_overlap=4, seed=5, device="cuda")
    assert torch.equal(pipeline._noise(3, 0), pipeline._noise(3, 0))
    assert not torch.equal(pipeline._noise(3, 0), pipeline._noise(4, 0))
    assert not torch.equal(pipeline._noise(3, 0), pipeline._noise(3, 1))


def test_tiles_cover_the_picture():
    for height, width in ((136, 240), (270, 480), (68, 120), (240, 136), (8, 8), (12, 300)):
        for largest, overlap in ((112**2, 8), (64**2, 8), (64**2, 16)):
            tiles = tile_grid(height, width, largest, overlap)
            assert len({(t.height, t.width) for t in tiles}) == 1
            assert tiles[0].height * tiles[0].width <= largest
            total = torch.zeros(height, width)
            for tile in tiles:
                assert not tile.y % 2 and not tile.x % 2
                assert not tile.y or tile.top >= overlap
                assert not tile.x or tile.left >= overlap
                assert tile.y + tile.height <= height and tile.x + tile.width <= width
                tile.paste(total, torch.ones(tile.height, tile.width))
            assert (total - 1).abs().max() < 1e-6


def test_layout_frames():
    shape = dict(window=21, overlap=3, windows=3, tile=112**2, tile_overlap=8)
    assert layout(1080, 1920, **shape)[1] == 232
    assert layout(1080, 1920, **shape, total=33)[1] == 37
    assert SCALING_FACTOR == 0.9152
