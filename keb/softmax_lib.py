"""Call the CUDA softmax kernels in csrc/softmax from Python.

The kernels are compiled into a shared library (python -m scripts.build_kernels)
and loaded with ctypes. Tensors are passed as raw GPU addresses, and launches
go on PyTorch's current CUDA stream, so they are timed and ordered exactly like
PyTorch's own kernels.
"""

import ctypes
import pathlib
import sys

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
LIB_PATH = REPO_ROOT / "build" / ("keb_softmax.dll" if sys.platform == "win32" else "libkeb_softmax.so")

_LAUNCH_ERRORS = {1: "variant can't run this config", 2: "kernel launch failed"}


class SoftmaxLib:
    def __init__(self, path=LIB_PATH):
        if not pathlib.Path(path).exists():
            raise FileNotFoundError(f"{path} not found; build it with: python -m scripts.build_kernels")
        lib = ctypes.CDLL(str(path))

        # Tell ctypes the C signatures, so arguments are converted correctly.
        lib.keb_softmax_variant_count.restype = ctypes.c_int
        lib.keb_softmax_variant_name.argtypes = [ctypes.c_int]
        lib.keb_softmax_variant_name.restype = ctypes.c_char_p
        lib.keb_softmax_variant_is_fp16.argtypes = [ctypes.c_int]
        lib.keb_softmax_supported.argtypes = [ctypes.c_int] * 4
        lib.keb_softmax_launch.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        self._lib = lib

        # Variant names from kernels.cu, e.g. "S3_block_shfl" -> 3.
        self.variants = {
            lib.keb_softmax_variant_name(v).decode(): v
            for v in range(lib.keb_softmax_variant_count())
        }

    def is_fp16(self, variant):
        return bool(self._lib.keb_softmax_variant_is_fp16(self.variants[variant]))

    def dtype(self, variant):
        """The tensor dtype this variant reads and writes."""
        return torch.float16 if self.is_fp16(variant) else torch.float32

    def supported(self, variant, M, N, block=256):
        return bool(self._lib.keb_softmax_supported(self.variants[variant], M, N, block))

    def launch(self, variant, x, out, block=256):
        """Softmax over the last dimension of the 2-D tensor x, written into out.

        Asynchronous, like any kernel launch: it returns before the GPU finishes.
        """
        dtype = self.dtype(variant)
        for name, t in (("x", x), ("out", out)):
            if not (t.is_cuda and t.is_contiguous() and t.dim() == 2 and t.dtype == dtype):
                raise ValueError(f"{name} must be a contiguous 2-D {dtype} CUDA tensor")
            # Vectorised variants load 16 bytes at a time, which needs a 16-byte-aligned
            # start. Fresh tensors always are; slices like x[1:] may not be.
            if t.data_ptr() % 16:
                raise ValueError(f"{name} must start at a 16-byte-aligned address (use .clone())")
        if x.shape != out.shape:
            raise ValueError("x and out must have the same shape")

        M, N = x.shape
        stream = torch.cuda.current_stream(x.device).cuda_stream
        rc = self._lib.keb_softmax_launch(
            self.variants[variant], x.data_ptr(), out.data_ptr(), M, N, block, stream
        )
        if rc:
            raise RuntimeError(f"{variant} (M={M}, N={N}, block={block}): {_LAUNCH_ERRORS.get(rc, rc)}")
