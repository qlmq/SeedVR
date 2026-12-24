# Added in this fork (2026-12-24). Licensed under the Apache License, Version 2.0,
# like the rest of SeedVR (see LICENSE). Adapted from the ReCaVSR fork's
# recavsr_infer/runtime/offload.py (Apache License 2.0).
"""What memory is free, on the GPU and in the computer."""

from __future__ import annotations

import ctypes
import os
import sys
from functools import lru_cache

import torch

from .progress import print_line

GIB = 2**30


def nvenc_bytes(height, width):
    """GPU memory of an NVENC session at this output size, with lookahead. It takes as much
    CPU memory."""
    return int((0.25 + 0.25 * height * width / 1e6) * GIB)


@lru_cache(maxsize=None)
def _nvml(index):
    """The driver's management library and its handle of a CUDA device, or None."""
    try:
        name = "nvml.dll" if os.name == "nt" else "libnvidia-ml.so.1"
        library, handle = ctypes.CDLL(name), ctypes.c_void_p()
        uuid = str(torch.cuda.get_device_properties(index).uuid)
        uuid = uuid if uuid.startswith("GPU-") else f"GPU-{uuid}"
        if library.nvmlInit_v2() or library.nvmlDeviceGetHandleByUUID(
            uuid.encode(), ctypes.byref(handle)
        ):
            return None
        return library, handle
    except (AttributeError, OSError):
        return None


def free_gpu_memory(device):
    """GPU memory that no program uses, in bytes. On Windows CUDA's own number leaves out
    what other programs use: it is what this one may have by paging theirs out."""
    free = torch.cuda.mem_get_info(device)[0]
    nvml = _nvml(torch.device(device).index or 0)
    if nvml is not None:
        library, handle = nvml
        memory = (ctypes.c_ulonglong * 3)()  # total, free, used
        if not library.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(memory)):
            free = min(free, memory[1])
    return free


def available_memory():
    """(bytes of CPU memory free, bytes that can still be committed); None if unknown.

    Windows refuses allocations beyond RAM + page file ("commit"), and counts GPU
    memory in it, so a run can fail there with RAM to spare.
    """
    if os.name == "nt":

        class Status(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("load", ctypes.c_ulong),
                ("total", ctypes.c_ulonglong),
                ("available", ctypes.c_ulonglong),
                ("total_commit", ctypes.c_ulonglong),
                ("available_commit", ctypes.c_ulonglong),
                ("others", ctypes.c_ulonglong * 3),
            ]

        status = Status(length=ctypes.sizeof(Status))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.available, status.available_commit
        return None, None
    try:
        with open("/proc/meminfo", encoding="ascii") as stream:
            for line in stream:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024, None
    except (OSError, ValueError):
        pass
    return None, None


# Measured (with what PyTorch's allocator keeps): the decoder per million pixels of a tile,
# beside which the pictures are put together, and the transformer, whose other part grows
# with the window's tokens.
_DECODER = {"bf16": 14.5, "fp16": 14.5, "fp16-fast": 11.2, "int8": 5.9}
_TRANSFORMER = {  # GiB, GiB per million tokens
    "bf16": {"3b": (3.2, 7.2), "7b": (3.8, 8.3)},
    "fp16": {"3b": (2.1, 7.4), "7b": (2.9, 8.2)},
    "int8": {"3b": (1.7, 7.4), "7b": (2.0, 8.5)},
}
_BASE = 6 * GIB  # Python, PyTorch, CUDA and the frames on their way


def gpu_bytes(model, tile_pixels, pixels, window, vae_dtype, dit_linear):
    """GPU memory of a run with ``pixels`` in a frame of the output: the networks take turns,
    so that of the larger one."""
    base, per_million = _TRANSFORMER[dit_linear][model.split("-")[0]]
    decoder = 0.65 + (_DECODER[vae_dtype] * tile_pixels + 0.055 * pixels) / 1e6
    transformer = base + per_million * window * (pixels / 256) / 1e6
    return int(max(decoder, transformer) * GIB)


def check_memory(*, gpu, weights, frames, latents, nvenc, encoder, device):
    """Stops a run that cannot get its CPU memory, before the models load, and warns about
    too little GPU memory. All in bytes: ``gpu``, the ``weights`` and the decoded ``frames``
    in page-locked memory, a round's ``latents``, NVENC's GPU memory, and the CPU memory a
    video encoder reserves (it touches about 2/3 of it)."""
    free = free_gpu_memory(device)
    print_line(f"Memory: estimated GPU use {(gpu + nvenc) / GIB:.1f} GiB of {free / GIB:.1f} GiB "
               f"free; {(weights + frames) / GIB:.1f} GiB page-locked CPU memory")
    total = torch.cuda.get_device_properties(device).total_memory
    if gpu > total:
        raise MemoryError(f"This run needs about {gpu / GIB:.1f} GiB of GPU memory; the GPU has "
                          f"{total / GIB:.1f} GiB. Lower --vae-tile or --window.")
    if gpu + nvenc > free:
        # Not an error: the driver pages other programs' memory out, but slowly.
        print_line(f"Warning: this run needs about {(gpu + nvenc) / GIB:.1f} GiB of GPU memory "
                   f"and other programs leave {free / GIB:.1f} GiB free; it may be very slow or "
                   "stop until they are closed.", sys.stderr)
    ram, commit = available_memory()
    needed = weights + frames + latents + _BASE // 2 + nvenc + 2 * encoder // 3
    if ram is not None and needed > ram:
        raise MemoryError(f"This run needs {needed / GIB:.1f} GiB of RAM; {ram / GIB:.1f} GiB is "
                          "available. Close other programs or lower --windows.")
    needed = weights + frames + latents + _BASE + encoder + gpu + 2 * nvenc
    if commit is not None and needed > commit:
        video = f", {encoder / GIB:.0f} GiB for the video encoder" if encoder else ""
        raise MemoryError(
            f"This run needs about {needed / GIB:.0f} GiB of virtual memory (RAM and page file, "
            f"GPU memory included{video}); {commit / GIB:.1f} GiB is available. Close other "
            "programs, lower --windows or enlarge the page file.")
