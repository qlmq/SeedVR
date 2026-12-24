# Added in this fork (2026-12-24). Licensed under the Apache License, Version 2.0,
# like the rest of SeedVR (see LICENSE). Adapted from the ReCaVSR fork's inference.py
# (Apache License 2.0).
"""SeedVR2 video super-resolution on one GPU, streaming: videos of any length."""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

# Before torch allocates: growable segments, so that the memory freed by one network
# serves the next one, whatever the sizes. A value set by the user wins.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# ruff: noqa: E402
# Only what checking the arguments needs: PyTorch takes seconds to import, so main
# imports it after the cancel watch has started.
from seedvr_infer.color import RGB48_WHITE, probe_colors
from seedvr_infer.encoding import VideoEncoder, add_video_encoder_args
from seedvr_infer.progress import (
    CANCELED_EXIT_CODE,
    PROGRESS_PREFIX,
    emit_progress,
    print_line,
    run,
)
from seedvr_infer.sizing import scaled_size, size_for_area, size_for_height, validate_scale

ROOT = Path(__file__).resolve().parent
MODELS = ("3b", "7b", "7b-sharp")
COLOR_FIXES = ("none", "wavelet", "lab")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path,
                        help="A video, or a folder of images.")
    parser.add_argument("--output", required=True, type=Path,
                        help="Output video: .mp4, .mov or .mkv (no .mov for --video-codec "
                        "ffv1 or libsvtav1).")
    parser.add_argument("--model", choices=MODELS, default="3b",
                        help="7b is slower and has more detail; 7b-sharp more still "
                        "(default: 3b).")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "ckpts",
                        help="Folder of the model files (default: ckpts beside this script).")
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--height", type=int,
                      help="Output height, such as 1080 or 2160. The width follows the "
                      "input's display aspect ratio, rounded to an even number.")
    size.add_argument("--scale", type=float,
                      help="Output size as a multiple of the input's. Default without "
                      "--height: about as many pixels as 1280x720, like the original.")
    parser.add_argument("--seed", type=int, default=666, help="Of the noise (default: 666).")
    parser.add_argument("--window", type=int, default=21, metavar="N",
                        help="Latents the transformer restores together; one is 4 frames. "
                        "More keep details steadier over time and take more GPU memory "
                        "(default: 21, which is 81 frames).")
    parser.add_argument("--overlap", type=int, default=3, metavar="N",
                        help="Latents that two windows share, faded from one into the next "
                        "(default: 3).")
    parser.add_argument("--windows", type=int, default=3, metavar="N",
                        help="Windows that go through the encoder and the decoder in one go. "
                        "More leave fewer joins, are a little faster and take more CPU memory, "
                        "4 GB each at 4K (default: 3).")
    parser.add_argument("--color-fix", choices=COLOR_FIXES, default="none",
                        help="Take the colors from the input: wavelet its coarse colors, lab "
                        "its distribution of colors as well (default: none).")
    parser.add_argument("--vae-dtype", choices=("bf16", "fp16", "fp16-fast", "int8"),
                        default="bf16",
                        help="Precision of the encoder and the decoder. fp16 is finer than bf16 "
                        "and as quick; fp16-fast is as fine, with kernels of its own that are "
                        "more than twice as fast; int8 (the convolutions; the rest is fp16) is "
                        "over four times as fast and changes the output a little (default: bf16, "
                        "like the original).")
    parser.add_argument("--dit-linear", choices=("bf16", "fp16", "int8"), default="bf16",
                        help="Precision of the transformer's linear layers. fp16 is finer than "
                        "bf16 and 1.5 times as fast; int8 is three times as fast, halves the "
                        "weights in CPU memory and changes the output a little (default: bf16, "
                        "like the original).")
    parser.add_argument("--vae-tile", type=int, default=896, metavar="PIXELS",
                        help="The encoder and the decoder work on tiles of up to this size "
                        "squared, in any shape. Larger ones overlap less and take more GPU "
                        "memory (default: 896).")
    parser.add_argument("--vae-tile-overlap", type=int, default=64, metavar="PIXELS",
                        help="How far tiles overlap (default: 64).")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fps", type=float, help="Play the frames at this rate instead.")
    parser.add_argument("--frames", type=int, help="Stop after this many frames.")
    parser.add_argument(
        "--progress-json", action="store_true",
        help=f"Also print machine-readable progress lines ('{PROGRESS_PREFIX}{{json}}') "
        "with the events start, temporary, chunk and done, and stop like Ctrl+C (exit "
        f"status {CANCELED_EXIT_CODE}) when a 'cancel' line arrives on stdin.")
    add_video_encoder_args(parser)
    args = parser.parse_args(argv)
    if args.scale is not None:
        try:
            validate_scale(args.scale)
        except ValueError as error:
            parser.error(str(error))
    if args.height is not None and args.height < 16:
        parser.error("--height must be at least 16.")
    if not 0 <= args.seed < 2**31:
        parser.error("--seed must be from 0 to 2147483647.")
    if args.overlap < 0 or args.window < max(1, 2 * args.overlap):
        parser.error("--overlap must be from 0 to half of --window.")
    if args.windows < 1:
        parser.error("--windows must be positive.")
    if args.vae_tile < 256:
        parser.error("--vae-tile must be at least 256.")
    if not 32 <= args.vae_tile_overlap <= args.vae_tile // 4:
        parser.error("--vae-tile-overlap must be from 32 to a quarter of --vae-tile.")
    if args.output.exists() or args.output.is_symlink():
        parser.error("Output already exists; choose a new output path.")
    try:
        VideoEncoder.from_args(args).validate(args.output)
    except ValueError as error:
        parser.error(str(error))
    if not args.input.exists():
        parser.error(f"Input does not exist: {args.input}")
    if args.fps is not None and (not math.isfinite(args.fps) or args.fps <= 0):
        parser.error("--fps must be finite and positive.")
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive.")
    return args


class Progress:
    """The chunk events. A round of the pipeline takes a minute or more before its first
    frame is out, so its work so far is reported as frames too."""

    SECONDS = 2
    LINE_SECONDS = 15  # between the lines for people

    def __init__(self, enabled, count, limit):
        self.enabled, self.count, self.limit = enabled, count, limit
        self.reported, self.work = 0, 0.0
        self.time = self.line_time = time.perf_counter()

    def __call__(self, frames, finished=False):
        """``frames``: the work done so far."""
        total, exact = self.count.total(self.limit, int(frames))
        produced = int(frames)
        if not finished and total:
            produced = min(produced, total - 1)  # the last one counts when it is out
        now = time.perf_counter()
        if produced <= self.reported or (not finished and now - self.time < self.SECONDS):
            return
        # The time of the whole frames reported, not of the fraction beyond them: a front end
        # works out the speed from the two.
        new, work = produced - self.reported, frames - self.work
        seconds = (now - self.time) * (new / work if work > 0 else 1)
        emit_progress(self.enabled, "chunk", frames=new, produced=produced,
                      seconds=round(seconds, 3), total_frames=total, total_exact=exact)
        self.reported, self.work, self.time = produced, frames, now
        if finished or now - self.line_time >= self.LINE_SECONDS:
            print_line(f"frames {produced}" + (f"/{total}" if total else ""))
            self.line_time = now


def main(args):
    import torch

    from seedvr_infer.color_fix import color_fix
    from seedvr_infer.media import FrameCount, prefetch, probe_input, read_frames
    from seedvr_infer.memory import GIB, check_memory, gpu_bytes, nvenc_bytes
    from seedvr_infer.models.dit import CONFIGS, DiT
    from seedvr_infer.pipeline import Pipeline, costs, layout
    from seedvr_infer.weights import DIT_FILES, VAE_FILE, BlockWeights, Checkpoint, load_vae
    from seedvr_infer.writer import VideoWriter

    torch.set_num_threads(min(8, os.cpu_count() or 1))
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("SeedVR2 needs an NVIDIA GPU (CUDA).")
    if (device.index or 0) >= torch.cuda.device_count():
        raise ValueError(f"There is no {device}.")
    dit_file, vae_file = args.model_dir / DIT_FILES[args.model], args.model_dir / VAE_FILE
    for path in (dit_file, vae_file):
        Checkpoint(path)  # is it there, and whole?
    info = probe_input(args.input, args.fps)
    if args.height is not None:
        height, width = size_for_height(info, args.height)
    elif args.scale is not None:
        height, width = scaled_size(info.height, info.width, args.scale)
    else:
        height, width = size_for_area(info)
    encoder = VideoEncoder.from_args(args).for_size(height, width)
    encoder.preflight(info.rate)
    print_line(f"Encoder: {encoder.describe()}, BT.709 limited range")
    colors = "RGB"
    if not args.input.is_dir():
        colors, hdr = probe_colors(args.input)
        if hdr is not None:
            print_line(f"Warning: the input is HDR ({hdr}); it is processed as SDR and written "
                       "as BT.709 SDR, so its colors and brightness will be wrong.", sys.stderr)
    print_line(f"Input colors: {colors or 'unknown'}")
    count = FrameCount(args.input)
    total, exact = count.total(args.frames)
    emit_progress(args.progress_json, "start", input=str(args.input), output=str(args.output),
                  total_frames=total, total_exact=exact)
    print_line(f"Output size: {width}x{height}")
    shape = dict(window=args.window, overlap=args.overlap, windows=args.windows,
                 tile=(args.vae_tile // 8) ** 2, tile_overlap=args.vae_tile_overlap // 8)
    tiles, round_frames = layout(height, width, **shape, total=total if exact else None)
    tile_height, tile_width = 8 * tiles[0].height, 8 * tiles[0].width
    print_line(f"VAE tiles: {len(tiles)} of {tile_width}x{tile_height}")
    dit_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "int8": torch.int8}[args.dit_linear]
    check_memory(
        gpu=gpu_bytes(args.model, tile_height * tile_width, height * width, args.window,
                      args.vae_dtype, args.dit_linear),
        weights=int((0.55 if dit_dtype == torch.int8 else 1.1) * dit_file.stat().st_size),
        # RGB, 16 bits each, of all tiles but the last
        frames=round_frames * (len(tiles) - 1) * tile_height * tile_width * 6,
        # The input's and the restored ones: 16 channels of 8x8 pixels in FP32
        latents=(round_frames // 2 + args.window) * height * width,
        nvenc=nvenc_bytes(height, width) if encoder.spec.family == "nvenc" else 0,
        encoder=encoder.cpu_memory(height, width),
        device=device,
    )

    white, dtype = (RGB48_WHITE, torch.uint16) if encoder.high_bit_depth else (255, torch.uint8)
    frames = prefetch(
        read_frames(args.input, size=(info.height, info.width), limit=args.frames), depth=16)
    try:
        with torch.inference_mode(), torch.cuda.device(device):
            config = CONFIGS[args.model.split("-")[0]]
            text = torch.load(ROOT / "pos_emb.pt", weights_only=True)
            weights = BlockWeights(dit_file, config.blocks, device, dit_dtype)
            if dit_dtype == torch.bfloat16:
                dit = DiT(config, weights, text)
            else:
                from seedvr_infer.models.dit_fused import FusedDiT
                dit = FusedDiT(config, weights, text)
            vae = load_vae(vae_file, device,
                           torch.bfloat16 if args.vae_dtype == "bf16" else torch.float16)
            if args.vae_dtype in ("fp16-fast", "int8"):
                from seedvr_infer.models.vae_fused import FusedVAE
                vae = FusedVAE(vae, int8=args.vae_dtype == "int8")
            progress = Progress(args.progress_json, count, args.frames)
            torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            with VideoWriter(args.output, info.rate, encoder, prefix=".seedvr-",
                             queue_frames=8) as writer:
                emit_progress(args.progress_json, "temporary", path=str(writer.temporary))
                pipeline = Pipeline(
                    vae, dit, height, width, **shape, seed=args.seed, device=device,
                    costs=costs(args.vae_dtype, args.dit_linear, args.model),
                    on_progress=lambda done: progress(pipeline.finished + done))
                for _, frame, reference in pipeline.run(frames):
                    frame = color_fix(args.color_fix, frame, reference)
                    frame = (frame[0].clamp(0, 1) * white + 0.5).to(torch.int32).to(dtype)
                    writer.write(frame.permute(1, 2, 0).contiguous())
                progress(writer.frames, finished=True)
                writer.finish()
    finally:
        frames.close()
    seconds = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) / GIB
    reserved = torch.cuda.max_memory_reserved(device) / GIB
    emit_progress(args.progress_json, "done", frames=writer.frames,
                  fps=round(writer.frames / seconds, 4), output=str(args.output),
                  inference_seconds=round(seconds, 3), vram_peak_gib=round(peak, 2),
                  vram_reserved_peak_gib=round(reserved, 2))
    times = ", ".join(f"{name} {value:.1f}s" for name, value in pipeline.seconds.items())
    print_line(f"Saved {writer.frames} frames to {args.output} ({seconds:.2f}s, "
               f"{writer.frames / seconds:.3f} fps; {times}; GPU memory {peak:.1f} GiB)")


if __name__ == "__main__":
    arguments = parse_args()
    run(main, arguments, arguments.progress_json)
