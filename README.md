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

- **4K on 16 GB:** the 3B and the 7B model run up to 3840x2160 with 8–12 GB of GPU memory,
  on Windows and Linux, without flash-attn or apex.
- **INT8:** kernels for the convolutions and the linear layers, more than twice as fast, whose
  output is hard to tell from the FP16 one.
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
| `--vae-dtype fp16` | 0.61 | 0.15 | 0.57 | 0.14 |
| `--vae-dtype int8 --dit-linear int8` | 1.6 | 0.39 | 1.5 | 0.37 |

The INT8 numbers were measured over 366 frames, encoding included; the others are estimates
from the time each stage takes.

## Requirements

- An NVIDIA GPU with 16 GB of memory
- RAM and, on Windows, free virtual memory (RAM and page file, which also counts GPU memory):

  | Model, output | RAM | Virtual memory |
  | --- | --- | --- |
  | 3B, 1080p | 14 GiB | 29 GiB |
  | 3B, 4K | 24 GiB | 41 GiB |
  | 7B, 1080p | 24 GiB | 39 GiB |
  | 7B, 4K | 34 GiB | 51 GiB |

  These are with NVENC; `libsvtav1` takes about 5 GiB more at 4K. `--windows 1` takes about
  7 GiB less at 4K; `--dit-linear int8` about 3 GiB less for the 3B model and 8 GiB less for
  the 7B model.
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
- `--vae-dtype fp16` computes the encoder and the decoder in FP16 instead of BF16, as quickly.
  Its frames have finer steps than BF16's, which are coarser than those of 10-bit video.
- `--vae-dtype int8` computes the convolutions of the encoder and the decoder in INT8 and the
  rest in FP16: 2.6 times as fast, with a third less GPU memory. `--dit-linear int8` does the
  same for the linear layers of the transformer: 2.5 times as fast, with half the RAM for its
  weights. With both, the PSNR between the output and the FP16 one is 47 dB (40 dB in the
  worst frame of seven clips), and the output is as close to the ground truth. The first run
  takes about half a minute longer, to compile the kernels.
- `--seed` changes the noise, and with it the details.
- `--window 21` and `--overlap 3`: how many latents (of 4 frames) the transformer restores
  together, and how many of them two windows share.
- `--windows 3`: how many windows go through the encoder and the decoder in one go.
- `--vae-tile 896` and `--vae-tile-overlap 64`: the size and overlap of the tiles of the
  encoder and the decoder, in pixels. The decoder takes about 14.5 GiB of GPU memory per
  million pixels of a tile, or 9.4 with `--vae-dtype int8`.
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
