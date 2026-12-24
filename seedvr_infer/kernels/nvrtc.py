# Added in this fork (2026-12-25). Licensed under the Apache License, Version 2.0,
# like the rest of SeedVR (see LICENSE). Adapted from the FlashVSR+ fork's models/nvrtc.py
# (Apache License 2.0).
"""CUDA C kernels, compiled for this GPU with NVRTC (which PyTorch installs) and started on
PyTorch's current stream through the CUDA driver. No compiler and no build step is needed."""

from __future__ import annotations

import ctypes
import glob
import hashlib
import os
import tempfile
from functools import lru_cache
from pathlib import Path

import torch


def _load(patterns):
    for pattern in patterns:
        for path in sorted(glob.glob(pattern), reverse=True):
            try:
                return ctypes.CDLL(path)
            except OSError:
                continue
    raise RuntimeError(f"Cannot load {patterns[0]}")


@lru_cache(maxsize=None)
def _nvrtc():
    lib = Path(torch.__file__).parent / "lib"
    nvidia = Path(torch.__file__).parents[1] / "nvidia" / f"cu{torch.version.cuda.split('.')[0]}"
    if os.name == "nt":
        return _load([str(nvidia / "bin/x86_64/nvrtc64_*.dll"), str(lib / "nvrtc64_*.dll")])
    return _load([str(nvidia / "lib/libnvrtc.so*"), str(lib / "libnvrtc*.so*")])


@lru_cache(maxsize=None)
def _driver():
    return ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")


def _cache_folder():
    folder = os.environ.get("TRITON_CACHE_DIR")
    return Path(folder) if folder else Path.home() / ".triton" / "cache"


class Kernel:
    """The function ``name`` of a CUDA C ``source``. ``shared``: its dynamic shared memory."""

    def __init__(self, source, name, options=(), shared=0):
        self.name, self.shared = name, shared
        torch.zeros(1, device="cuda")  # makes PyTorch's CUDA context current
        major, minor = torch.cuda.get_device_capability()
        options = [f"-arch=sm_{major}{minor}", "-std=c++17", "-default-device", *options]
        self.binary = self._compiled(source, options)
        self.module, self.function = ctypes.c_void_p(), ctypes.c_void_p()
        driver = _driver()
        self._check(driver.cuModuleLoadData(ctypes.byref(self.module), self.binary))
        self._check(driver.cuModuleGetFunction(ctypes.byref(self.function), self.module,
                                               name.encode()))
        if shared:  # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
            self._check(driver.cuFuncSetAttribute(self.function, 8, shared))

    def _check(self, code):
        if code:
            raise RuntimeError(f"CUDA driver error {code} in the kernel {self.name}")

    def _compiled(self, source, options):
        """The machine code, from the cache on disk if it is there."""
        nvrtc = _nvrtc()
        version = (ctypes.c_int * 2)()
        nvrtc.nvrtcVersion(version, ctypes.byref(version, 4))
        key = hashlib.sha256("\0".join([source, *options, *map(str, version)]).encode())
        path = _cache_folder() / f"nvrtc-{self.name}-{key.hexdigest()[:32]}.cubin"
        try:
            return path.read_bytes()
        except OSError:
            pass
        program = ctypes.c_void_p()

        def check(code):
            if code:
                size = ctypes.c_size_t()
                nvrtc.nvrtcGetProgramLogSize(program, ctypes.byref(size))
                log = ctypes.create_string_buffer(size.value + 1)
                nvrtc.nvrtcGetProgramLog(program, log)
                raise RuntimeError(f"NVRTC error {code} in the kernel {self.name}: "
                                   + log.value.decode(errors="replace"))

        check(nvrtc.nvrtcCreateProgram(ctypes.byref(program), source.encode(),
                                       f"{self.name}.cu".encode(), 0, None, None))
        array = (ctypes.c_char_p * len(options))(*(option.encode() for option in options))
        check(nvrtc.nvrtcCompileProgram(program, len(options), array))
        size = ctypes.c_size_t()
        check(nvrtc.nvrtcGetCUBINSize(program, ctypes.byref(size)))
        binary = ctypes.create_string_buffer(size.value)
        check(nvrtc.nvrtcGetCUBIN(program, binary))
        nvrtc.nvrtcDestroyProgram(ctypes.byref(program))
        try:  # the cache only saves time: a run works without it
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
                file.write(binary.raw)
            os.replace(file.name, path)
        except OSError:
            pass
        return binary.raw

    def registers(self):
        value = ctypes.c_int()
        self._check(_driver().cuFuncGetAttribute(ctypes.byref(value), 4, self.function))
        return value.value

    def launch(self, blocks, threads, arguments):
        """Start ``blocks`` (up to three dimensions) of ``threads``. Tensors and None go as
        pointers, ints and floats as int and float."""
        values = []
        for argument in arguments:
            if argument is None or isinstance(argument, torch.Tensor):
                values.append(ctypes.c_void_p(0 if argument is None else argument.data_ptr()))
            elif isinstance(argument, float):
                values.append(ctypes.c_float(argument))
            else:
                values.append(ctypes.c_int(argument))
        pointers = (ctypes.c_void_p * len(values))(
            *(ctypes.cast(ctypes.byref(value), ctypes.c_void_p) for value in values))
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        self._check(_driver().cuLaunchKernel(
            self.function, *(*blocks, 1, 1)[:3], threads, 1, 1, self.shared, stream, pointers,
            None))
