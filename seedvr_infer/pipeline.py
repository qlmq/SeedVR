# Added in this fork (2026-12-24). Licensed under the Apache License, Version 2.0,
# like the rest of SeedVR (see LICENSE).
"""A whole video through the encoder, the transformer and the decoder, round by round.

The original takes a whole video at once. Here the video is one long row of latents (the
first stands for the first frame, every other one for four frames):

* The transformer restores overlapping windows of it and fades one into the next. The
  noise belongs to the latent, not to the window, so both see the same.
* The VAE works tile by tile, each tile through all the frames of a round, so only one
  tile's memory of past frames is on the GPU. It is causal, so a round can start anywhere
  if it first takes in a few latents before the ones wanted. What came before those still
  shows a little, in the tones (measured: 2 of 255 after 3 latents, where two frames
  differ by 0.6), so the decoder's rounds share a latent, and its four frames fade.

A round is several windows: the longer, the fewer such joins. Only a round is in CPU
memory: its input frames and its decoded tiles.
"""

from __future__ import annotations

import math
import time
from contextlib import contextmanager

import torch
import torch.nn.functional as F

from .models.vae import FRAMES, LATENT_CHANNELS, SCALE, SCALING_FACTOR
from .tiles import tile_grid

ENCODER_WARM_UP = 4  # latents the VAE takes in before the first one that counts
DECODER_WARM_UP = 3
PAD = 2 * SCALE  # the network's tokens are 16x16 pixels
# Shares of the work, for the progress within a round: per latent of a tile, measured with the
# 7B model (INT8 or not; the 3B model's transformer takes 0.13).
_ENCODE, _TRANSFORM, _DECODE = 0.24, 0.18, 0.58


def layout(height, width, *, window, overlap, windows, tile, tile_overlap, total=None):
    """(tiles, the most frames a round decodes) for an output of this size; ``total``: the
    video's frames, if known."""
    tiles = tile_grid(*(-(-side // PAD) * PAD // SCALE for side in (height, width)),
                      tile, tile_overlap)
    # The last round: its windows and the latent it shares with the round before.
    frames = FRAMES * (windows * (window - overlap) + overlap + 1)
    return tiles, frames if total is None else min(frames, total + FRAMES)


def frames_before(latent):
    return max(0, 1 + FRAMES * (latent - 1))


def frames_of(latent):
    """The frames a latent stands for."""
    return range(frames_before(latent), frames_before(latent + 1))


class Pipeline:
    """``run(frames)`` takes uint8 RGB frames [h, w, 3] and yields (index, restored frame,
    enlarged input frame), both FP32 [1, 3, H, W] in 0..1 on the GPU."""

    def __init__(self, vae, dit, height, width, *, window, overlap, windows, tile,
                 tile_overlap, seed, device, on_progress=None):
        self.vae, self.dit, self.device = vae, dit, torch.device(device)
        self.height, self.width = height, width
        self.padded = [side + (-side) % PAD for side in (height, width)]
        self.latent_size = [side // SCALE for side in self.padded]
        self.window, self.overlap, self.windows, self.seed = window, overlap, windows, seed
        self.tiles = layout(height, width, window=window, overlap=overlap, windows=windows,
                            tile=tile, tile_overlap=tile_overlap)[0]
        self.dtype = vae.dtype
        self.on_progress = on_progress or (lambda frames: None)
        self.input = {}  # frame index -> input frame, CPU
        self.lq = {}  # latent index -> the input's latent [16, h, w]
        self.output = {}  # latent index -> the restored latent
        self.received = 0  # frames, with the repeated ones at the end
        self.frames = None  # of the input, once it has ended
        self.host = []  # a round's decoded frames, tile after tile, in page-locked memory
        self.finished = 0  # frames given out by the rounds before this one
        self.seconds = {"encode": 0.0, "transform": 0.0, "decode": 0.0}

    # --- Input ---

    def _read(self, source, latents):
        """Take in frames for ``latents`` latents, and one more to see if the video goes on.
        Returns how many latents there are. The last one is completed with its last frame, as
        the original does."""
        wanted = FRAMES * (latents - 1) + 2
        while self.frames is None and self.received < wanted:
            frame = next(source, None)
            if frame is None:
                self.frames = self.received
                if not self.frames:
                    raise ValueError("No frames were decoded from the input.")
                while (self.received - 1) % FRAMES:
                    self.input[self.received] = self.input[self.frames - 1]
                    self.received += 1
            else:
                self.input[self.received] = torch.from_numpy(frame)
                self.received += 1
        return min(latents, 1 + (self.received - 1) // FRAMES)

    def _enlarged(self, index):
        frame = self.input[index].to(self.device).permute(2, 0, 1)[None].float() / 255
        frame = F.interpolate(frame, (self.height, self.width), mode="bicubic", antialias=True)
        return frame.clamp_(0, 1)

    def _noise(self, latent, use):
        """The same noise for the same latent, whatever the clips are."""
        generator = torch.Generator(self.device).manual_seed((self.seed << 32) + 2 * latent + use)
        return torch.randn(LATENT_CHANNELS, *self.latent_size, device=self.device,
                           generator=generator)

    # --- The three networks ---

    def _encode(self, start, stop):
        """The latents of the input, from latent ``start`` to before ``stop``."""
        first = max(0, start - ENCODER_WARM_UP)
        moments = torch.zeros(stop - start, 2 * LATENT_CHANNELS, *self.latent_size,
                              device=self.device)
        bottom, right = (a - b for a, b in zip(self.padded, (self.height, self.width)))
        for tile in self.tiles:
            memory = {}
            for latent in range(first, stop):
                # The encoder takes the first frame it sees as a latent of its own.
                frames = frames_of(latent) if latent > first or not first else (FRAMES * latent,)
                for index in frames:
                    frame = F.pad(self._enlarged(index) * 2 - 1, (0, right, 0, bottom),
                                  mode="replicate")
                    frame = tile.cut(frame, SCALE).to(self.dtype)
                    result = self.vae.encoder(frame.contiguous(
                        memory_format=torch.channels_last), memory)
                if latent >= start:
                    tile.paste(moments[latent - start], result[0].float())
                    self._advance(_ENCODE)
        for index, moment in enumerate(moments, start):
            mean, log_variance = moment.chunk(2)
            deviation = torch.exp(0.5 * log_variance.clamp(-30, 20))
            sample = mean + deviation * self._noise(index, 1)
            self.lq[index] = sample * SCALING_FACTOR

    def _transform(self, start, stop):
        """The restored latents of a window [T, 16, h, w]."""
        lq = torch.stack([self.lq[i] for i in range(start, stop)], 1)
        noise = torch.stack([self._noise(i, 0) for i in range(start, stop)], 1)
        velocity = self.dit(torch.cat((noise, lq, torch.ones_like(lq[:1]))))
        # One Euler step from pure noise: x = noise - velocity.
        return (noise - velocity.float()).transpose(0, 1)

    def _decode(self, start, stop):
        """The tiles' frames of latents ``start`` to ``stop``, into ``host``."""
        first = max(0, start - DECODER_WARM_UP)
        frames = frames_before(stop) - frames_before(start)
        self._page_lock(len(self.tiles) * frames)
        for number, tile in enumerate(self.tiles):
            memory, count = {}, number * frames
            for latent in range(first, stop):
                z = tile.cut(self.output[latent] / SCALING_FACTOR)[None].to(self.dtype)
                z = z.contiguous(memory_format=torch.channels_last)
                for frame in self.vae.decoder(z, memory):
                    if latent >= start:
                        self.host[count].copy_(frame[0], non_blocking=True)
                        count += 1
                if latent >= start:
                    torch.cuda.synchronize(self.device)  # also keeps a cancel quick
                    self._advance(_DECODE)
            assert count == (number + 1) * frames

    def _page_lock(self, count):
        """Room for ``count`` frames in ``host``, in pieces of up to 1 GiB: PyTorch rounds each
        up to a power of two."""
        shape = (3, self.tiles[0].height * SCALE, self.tiles[0].width * SCALE)
        piece = max(1, 2**30 // (math.prod(shape) * self.dtype.itemsize))
        while len(self.host) < count:
            self.host += torch.empty(min(piece, count - len(self.host)), *shape,
                                     dtype=self.dtype, pin_memory=True).unbind(0)

    def _pictures(self, start, stop):
        """Yields (index, frame [1, 3, H, W] in 0..1) from the tiles in ``host``."""
        frames = range(frames_before(start), frames_before(stop))
        for position, index in enumerate(frames):
            # Not empty(): the tiles fade in over what is there, and NaN * 0 is NaN.
            picture = torch.zeros(3, *self.padded, device=self.device)
            for tile, host in zip(self.tiles, self.host[position :: len(frames)]):
                tile.paste(picture, host.to(self.device), SCALE)
            yield index, picture[None, :, : self.height, : self.width].add_(1).div_(2)

    # --- The video ---

    @contextmanager
    def _timed(self, name):
        start = time.perf_counter()
        yield
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()  # the next network's pieces have other sizes
        self.seconds[name] += time.perf_counter() - start

    def _advance(self, work):
        self.work_done += work
        self.on_progress(min(1.0, self.work_done / self.work) * self.round_frames)

    def run(self, source):
        source = iter(source)
        step = self.window - self.overlap
        start = 0  # the next window's first latent
        encoded = settled = decoded = 0  # latents: encoded, restored for good, given out
        tail = {}  # the last latent's frames of the round before
        while True:
            stop = self._read(source, start + (self.windows - 1) * step + self.window)
            last = self.frames is not None and stop == 1 + (self.received - 1) // FRAMES
            starts = list(range(start, max(start + 1, stop - self.overlap), step))
            if last:  # a full window at the end too
                starts[-1] = max(0, stop - self.window)
            ready = stop if last else stop - self.overlap
            given = ready if last else ready - 1
            self.round_frames = (self.frames if last else frames_before(given))
            self.round_frames -= frames_before(decoded)
            sizes = [min(self.window, stop - first) for first in starts]
            self.work = len(self.tiles) * (
                _ENCODE * (stop - encoded) + _TRANSFORM * sum(sizes) + _DECODE * (ready - decoded))
            self.work_done = 0.0

            with self._timed("encode"):
                self._encode(encoded, stop)
            encoded = stop
            with self._timed("transform"):
                for first, size in zip(starts, sizes):
                    for index, latent in enumerate(self._transform(first, first + size), first):
                        if index < settled:
                            continue
                        if index in self.output:  # the window before this one had it too
                            weight = (index - settled + 1) / (self.overlap + 1)
                            latent = torch.lerp(self.output[index], latent, weight)
                        self.output[index] = latent.clone()
                    settled = first + step
                    self._advance(_TRANSFORM * len(self.tiles) * size)
            settled = ready
            with self._timed("decode"):
                self._decode(decoded, ready)
            for index, frame in self._pictures(decoded, ready):
                if self.frames is not None and index >= self.frames:
                    break  # the repeated frames at the end
                if index in tail:
                    weight = (index - frames_before(decoded) + 1) / (len(tail) + 1)
                    frame = torch.lerp(tail[index].to(self.device).float(), frame, weight)
                if index >= frames_before(given):
                    tail = {i: x for i, x in tail.items() if i >= frames_before(given)}
                    tail[index] = frame.half().cpu()
                else:
                    yield index, frame, self._enlarged(index)
            self.finished += self.round_frames
            if last:
                return
            decoded, start = given, starts[-1] + step
            self._forget(self.output, decoded - DECODER_WARM_UP)
            self._forget(self.lq, encoded - self.window)
            self._forget(self.input, frames_before(min(encoded - ENCODER_WARM_UP, decoded)) - 1)

    @staticmethod
    def _forget(items, before):
        for index in [index for index in items if index < before]:
            del items[index]
