<div align="center">

<h1>SeedVR2 — 4K on a 16 GB GPU</h1>

<p>An unofficial fork of
<a href="https://github.com/ByteDance-Seed/SeedVR">SeedVR</a>
for one-step video super-resolution up to 4K output on a consumer GPU.</p>

<p>
  <a href="#quick-start">Quick start</a> ·
  <a href="#options">Options</a> ·
  <a href="docs/README_ORIGINAL.md">Original README</a>
</p>

</div>

## Overview

[SeedVR2](https://iceclear.github.io/projects/seedvr2/)
([paper](https://arxiv.org/abs/2506.05301)) by the ByteDance Seed team restores and upscales
videos in a single step of a large diffusion transformer. The method, visual results and
citation are in the [original README](docs/README_ORIGINAL.md).

This fork uses the same models, and replaces the inference code (`inference.py` and
`seedvr_infer/`; the original's code is unchanged beside it):

- **4K on 16 GB:** the 3B and the 7B model run up to 3840x2160 with 5–12 GB of GPU memory,
  on Windows and Linux, without flash-attn or apex.
- **Fast kernels:** for the convolutions, the linear layers and the attention, in FP16, twice
  as fast as PyTorch's and as exact, and in INT8, four times as fast, whose output is hard to
  tell from the FP16 one.
- **Videos of any length:** they are read, restored and written in overlapping parts, whose
  joins are faded, so memory use does not grow with the length of the video.
- **The input's colors:** optional color correction, the input's color matrix and range are
  followed, and the output is tagged BT.709.
- **Output height:** `--height 1080` or `--height 2160`, or a scale factor.
- **Encoding:** H.264, HEVC, AV1 and lossless FFV1, on the CPU or with NVENC, in 8 or 10 bits.
- **For front ends:** machine-readable progress, and canceling through stdin.

Frames a second of a long video on an RTX 4070 Ti Super:

| | 3B, 1080p | 3B, 4K | 7B, 1080p | 7B, 4K |
| --- | --- | --- | --- | --- |
| `--vae-dtype fp16` | 0.65 | 0.16 | 0.61 | 0.15 |
| `--vae-dtype fp16-fast --dit-linear fp16` | 1.3 | 0.33 | 1.2 | 0.30 |
| `--vae-dtype int8 --dit-linear int8` | 2.5 | 0.62 | 2.3 | 0.57 |

The INT8 numbers of the 7B model were measured over 366 frames, encoding included; the others
are estimates from the time each stage takes.

## Requirements

- An NVIDIA GPU with 16 GB of memory
- RAM and, on Windows, free virtual memory (RAM and page file, which also counts GPU memory):

  | Model, output | RAM | Virtual memory | RAM, INT8 | Virtual memory, INT8 |
  | --- | --- | --- | --- | --- |
  | 3B, 1080p | 13 GiB | 28 GiB | 9 GiB | 18 GiB |
  | 3B, 4K | 24 GiB | 42 GiB | 21 GiB | 33 GiB |
  | 7B, 1080p | 23 GiB | 38 GiB | 14 GiB | 23 GiB |
  | 7B, 4K | 34 GiB | 52 GiB | 26 GiB | 39 GiB |

  These are with NVENC; `libsvtav1` takes about 5 GiB more at 4K. `--windows 1` takes about
  7 GiB less at 4K.
- [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.11–3.13

## Quick start

1. Clone this repository and install the locked dependencies:

   ```bash
   git clone https://github.com/qlmq/SeedVR.git
   cd SeedVR
   uv sync --locked --no-dev
   ```

2. Download the model weights into `ckpts/`
   ([FP16 safetensors](https://huggingface.co/numz/SeedVR2_comfyUI) of the original ones),
   for the 7B model `seedvr2_ema_7b_fp16.safetensors` instead of the second file:

   ```bash
   uvx hf download numz/SeedVR2_comfyUI ema_vae_fp16.safetensors seedvr2_ema_3b_fp16.safetensors --local-dir ckpts
   ```

3. Upscale a video to 4K:

   ```bash
   uv run python inference.py --input input.mp4 --height 2160 --color-fix wavelet --vae-dtype int8 --dit-linear int8 --output output_4k.mp4
   ```

The output has no audio, and existing files are not overwritten.

## Options

- `--height 1080` sets the output height. The width follows the input's display aspect ratio,
  also for videos whose pixels are not square (DVDs). `--scale 2` is a multiple of the input
  instead. Without either, the output has about as many pixels as 1280x720, like the
  original's default.
- `--model 7b` has more detail than `3b` (the default), and `7b-sharp` (its file is
  `seedvr2_ema_7b_sharp_fp16.safetensors`) more still.
- `--color-fix wavelet` takes everything coarser than about 32 pixels from the input, so its
  colors and tones stay; `lab` also matches the distribution of colors. The model by itself
  makes colors a little stronger. The default, `none`, leaves them so.
- `--vae-dtype` is the precision of the encoder and the decoder:
  - `bf16` (default), like the original.
  - `fp16`, as quick. Its frames have finer steps than BF16's, which are coarser than those of
    10-bit video.
  - `fp16-fast`, with kernels made for this network: 2.3 times as fast, with a fifth less GPU
    memory, and as close to FP32 as `fp16`.
  - `int8`, with the convolutions in INT8 and the rest in FP16: 4.2 times as fast, with less
    than half of the GPU memory.
- `--dit-linear` is the precision of the transformer's linear layers and attention: `bf16`
  (default), `fp16` (closer to FP32 and 1.5 times as fast) or `int8` (three times as fast, with
  half the RAM for its weights).
- With `int8` for both, the PSNR between the output and the `fp16` one is 48 dB (41 dB in the
  worst frame of seven clips), with `fp16-fast` and `fp16` 53 dB (46 dB). Both are as close to
  the ground truth. The first run with these kernels takes about half a minute longer, to
  compile them.
- `--seed` changes the noise, and with it the details.
- `--window 21` and `--overlap 3`: how many latents (of 4 frames) the transformer restores
  together, and how many of them two windows share.
- `--windows 3`: how many windows go through the encoder and the decoder in one go.
- `--vae-tile 896` and `--vae-tile-overlap 64`: the size and overlap of the tiles of the
  encoder and the decoder, in pixels. The decoder takes about 14.5 GiB of GPU memory per
  million pixels of a tile, 11 with `--vae-dtype fp16-fast` and 6 with `int8`. Larger tiles
  are a little faster, but not better: 1088 costs 0.2 dB against the ground truth.
- `--frames 33` limits the run to a short preview, `--device cuda:1` selects another GPU.

### Output format

The output is `.mp4`, `.mov` or `.mkv`, tagged BT.709 limited range.

| `--video-codec` | `--video-preset` | `--video-quality` | `--video-pix-fmt` |
| --- | --- | --- | --- |
| `libx264` (default) | `slow` | CRF 18 | `yuv420p` |
| `libx265` | `medium` | CRF 20 | `yuv420p10le` |
| `hevc_nvenc` | `p5` | CQ 21 | `yuv420p10le` |
| `h264_nvenc` | `p5` | CQ 19 | `yuv420p` |
| `av1_nvenc` (`.mp4` and `.mkv` only) | `p5` | CQ 26 | `yuv420p10le` |
| `libsvtav1` (`.mp4` and `.mkv` only) | `6` (0–13, 0 is the slowest) | CRF 25 (0–63, whole numbers) | `yuv420p10le` |
| `ffv1` (lossless, `.mp4` and `.mkv` only) | – | – | `yuv420p10le` |

The table shows each codec's defaults. With an odd output width or height the default pixel
format is 4:4:4; `hevc_nvenc`, `av1_nvenc` and `libsvtav1` cannot write such sizes.
`--video-tune`, `--video-threads`, `--x264-params`, `--x265-params`, `--svtav1-params` and
`--nvenc-options="..."` set more (see `--help`). A test encode before the models load reports
options that the encoder does not accept.

The input's color matrix and range follow its tags; untagged video is read as BT.709 from
720 lines up and as BT.601 below. HDR input is processed as SDR, with a warning.

### Progress and canceling

With `--progress-json`, lines of the form `@@progress {json}` report the events `start`,
`temporary`, `chunk` and `done`, and a `cancel` line on stdin stops the run like Ctrl+C: the
temporary file is removed and the exit status is 130. A part of the video takes minutes
before its first frame is written, so `chunk` counts the work done, in frames.

Input may also be a folder of numbered images; use `--fps` to set its playback rate.

## Tests

`uv run pytest tests/test_pipeline.py tests/test_kernels.py` needs a GPU for a moment;
`tests/test_original.py` compares the networks with the original code, and needs the weights of
both models too.

## License and citation

This fork is distributed under the same Apache License 2.0 as the original SeedVR (see
[LICENSE](LICENSE)). Added files say so in their first lines. The `lab` color correction is
adapted from
[ComfyUI-SeedVR2_VideoUpscaler](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler)
(Apache License 2.0). This fork is not affiliated with or endorsed by the SeedVR authors.
Model weights remain subject to their own license.

If you use SeedVR in research, please cite the original papers (see the
[original README](docs/README_ORIGINAL.md)).
