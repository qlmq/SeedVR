# Added in this fork (2026-12-24). Licensed under the Apache License, Version 2.0,
# like the rest of SeedVR (see LICENSE).
"""The checkpoints (safetensors, FP16), and the DiT's blocks in page-locked CPU memory.

The DiT works for a few seconds per clip, between a long encode and a long decode. Its
weights stay in CPU memory and pass through the GPU block by block: each is copied while
the one before it computes. The copies are far quicker than the blocks, so this takes no
measurable time, and the GPU's memory is left to the video.
"""

from __future__ import annotations

import json
import math
import struct
from contextlib import contextmanager
from pathlib import Path

import torch

from .models.vae import VAE

GIB = 2**30
_ALIGN = 256  # bytes; every tensor of a block starts at a multiple
_DTYPES = {"F16": torch.float16, "F32": torch.float32, "BF16": torch.bfloat16}

VAE_FILE = "ema_vae_fp16.safetensors"
DIT_FILES = {
    "3b": "seedvr2_ema_3b_fp16.safetensors",
    "7b": "seedvr2_ema_7b_fp16.safetensors",
    "7b-sharp": "seedvr2_ema_7b_sharp_fp16.safetensors",
}


class Checkpoint:
    """Reads tensors of a safetensors file with plain reads. (Memory-mapping these files
    has ended in access violations on Windows.)"""

    def __init__(self, path):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Missing model file: {self.path}")
        size = self.path.stat().st_size
        with self.path.open("rb") as stream:
            head = stream.read(8)
            length = struct.unpack("<Q", head)[0] if len(head) == 8 else size
            if length > size - 8:
                raise ValueError(f"Not a safetensors file: {self.path}")
            header = json.loads(stream.read(length))
        header.pop("__metadata__", None)
        self.start, self.tensors = 8 + length, header
        if self.start + max(t["data_offsets"][1] for t in header.values()) > size:
            raise ValueError(f"Incomplete model file (download it again): {self.path}")

    def read(self, names, staging=None):
        """Yields (name, CPU tensor) in the file's order; with ``staging``, a page-locked
        uint8 tensor, the tensor is only valid until the next one."""
        with self.path.open("rb", buffering=0) as stream:
            for name in sorted(names, key=lambda n: self.tensors[n]["data_offsets"]):
                entry = self.tensors[name]
                begin, end = entry["data_offsets"]
                data = torch.empty(end - begin, dtype=torch.uint8) if staging is None else (
                    staging[: end - begin])
                view, done = memoryview(data.numpy()), 0
                stream.seek(self.start + begin)
                while done < len(view):
                    count = stream.readinto(view[done:])
                    if not count:
                        raise ValueError(f"Incomplete model file: {self.path}")
                    done += count
                yield name, data.view(_DTYPES[entry["dtype"]]).view(entry["shape"])

    def largest(self, names):
        return max(b - a for a, b in (self.tensors[n]["data_offsets"] for n in names))


def load_vae(path, device, dtype):
    checkpoint = Checkpoint(path)
    with torch.device("meta"):
        vae = VAE()
    state = {name: tensor.to(device, dtype) for name, tensor in checkpoint.read(checkpoint.tensors)}
    vae.load_state_dict(state, strict=True, assign=True)
    return vae.to(memory_format=torch.channels_last).eval().requires_grad_(False)


class BlockWeights:
    """``rest``: the DiT's tensors outside its blocks, on the GPU. ``on_gpu()``: the blocks'
    tensors by name, block after block. Matrices are BF16, the small tensors FP32. With a
    ``dtype`` of FP16 or INT8 the matrices of the blocks are those of kernels/linear.py, with
    FP32 scales "<layer>.scale"."""

    _CHUNK = GIB  # PyTorch rounds page-locked allocations up to a power of two

    def __init__(self, path, blocks, device, dtype=torch.bfloat16):
        self.device, self.count, self.dtype = torch.device(device), blocks, dtype
        scaled = dtype != torch.bfloat16
        if scaled:
            from .kernels.linear import quantize_weight
        checkpoint = Checkpoint(path)
        names = [n for n in checkpoint.tensors if not n.endswith("rope.freqs")]
        if f"blocks.{blocks - 1}.ada.{'all' if blocks == 32 else 'vid'}.attn_gate" not in names:
            raise ValueError(f"Not this model's weights: {path}")
        self.layouts = [[] for _ in range(blocks)]  # (name, offset, dtype, shape) of a block
        sizes = [0] * blocks
        for name in names:
            if name.startswith("blocks."):
                index, key = name.split(".", 2)[1:]
                index, shape = int(index), checkpoint.tensors[name]["shape"]
                entries = [(key, torch.float32, shape)]
                if scaled and len(shape) == 2:
                    entries = [(key, dtype, shape),
                               (key.removesuffix("weight") + "scale", torch.float32, shape[:1])]
                elif ".proj_" in name and not scaled:
                    entries = [(key, dtype, shape)]
                for key, kind, shape in entries:
                    self.layouts[index].append((key, sizes[index], kind, shape))
                    size = math.prod(shape) * kind.itemsize
                    sizes[index] += -(-size // _ALIGN) * _ALIGN
        self.host = self._allocate(sizes)
        self.slot_size = max(sizes)
        places = [{key: place for key, *place in layout} for layout in self.layouts]
        staging = torch.empty(checkpoint.largest(names), dtype=torch.uint8, pin_memory=True)
        self.rest = {}
        for name, tensor in checkpoint.read(names, staging):
            tensor = tensor.to(self.device)
            if name.startswith("blocks."):
                index, key = name.split(".", 2)[1:]
                index, tensors = int(index), {key: tensor}
                if scaled and tensor.ndim == 2:
                    values, scales = quantize_weight(tensor, dtype)
                    tensors = {key: values, key.removesuffix("weight") + "scale": scales}
                for key, tensor in tensors.items():
                    target = self._view(self.host[index], *places[index][key])
                    target.copy_(tensor.to(target.dtype))  # (copy_ would convert on the CPU)
            else:
                matrix = ".proj" in name or name.startswith("txt_in")
                self.rest[name] = tensor.to(torch.bfloat16 if matrix else torch.float32)

    def _allocate(self, sizes):
        chunks, host = [], []
        for size in sizes:
            for chunk in chunks:
                if chunk[0].numel() - chunk[1] >= size:
                    break
            else:
                data = torch.empty(max(size, self._CHUNK), dtype=torch.uint8, pin_memory=True)
                chunk = [data, 0]
                chunks.append(chunk)
            host.append(chunk[0][chunk[1] : chunk[1] + size])
            chunk[1] += size
        self.pinned_bytes = sum(chunk[0].numel() for chunk in chunks)
        return host

    @staticmethod
    def _view(storage, offset, dtype, shape):
        size = math.prod(shape) * dtype.itemsize
        return storage[offset : offset + size].view(dtype).view(shape)

    @contextmanager
    def on_gpu(self):
        copies = torch.cuda.Stream(self.device)
        compute = torch.cuda.current_stream(self.device)
        slots = [torch.empty(self.slot_size, dtype=torch.uint8, device=self.device)
                 for _ in range(2)]

        def load(index):
            """Start copying a block into its slot, after what is queued (the block there)."""
            ran = compute.record_event()
            host = self.host[index]
            with torch.cuda.stream(copies):
                copies.wait_event(ran)
                slots[index % 2][: host.numel()].copy_(host, non_blocking=True)
            return copies.record_event()

        def blocks():
            copied = load(0)
            for index in range(self.count):
                compute.wait_event(copied)
                if index + 1 < self.count:
                    copied = load(index + 1)  # while this block computes
                yield {key: self._view(slots[index % 2], *place)
                       for key, *place in self.layouts[index]}

        try:
            yield blocks()
        finally:
            copies.synchronize()
