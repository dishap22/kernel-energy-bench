"""call the cuda kernels in csrc/<op>/ from python.

each op is built into its own shared library (python -m scripts.build_kernels) that
exports the same keb_<op>_* functions, and loaded here with ctypes. tensors are passed
as raw gpu addresses and launches go on pytorch's current stream, so they're timed
and ordered exactly like pytorch's own kernels.
"""

import ctypes
import hashlib
import pathlib
import sys

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

# every csrc/<op>/ folder with an <op>_api.cu wrapper gets built
OPS = sorted(p.name for p in (REPO_ROOT / "csrc").iterdir() if (p / f"{p.name}_api.cu").exists())

_LAUNCH_ERRORS = {1: "variant can't run this config", 2: "kernel launch failed"}


def lib_path(op):
    return REPO_ROOT / "build" / (f"keb_{op}.dll" if sys.platform == "win32" else f"libkeb_{op}.so")


def lib_sources(op):
    """the files compiled into the library, plus every header."""
    src = REPO_ROOT / "csrc" / op
    return [src / "kernels.cu", src / f"{op}_api.cu", *sorted(src.glob("*.cuh"))]


class KernelLib:
    def __init__(self, op, outputs=1):
        """outputs: how many output tensors the kernels write. launch takes one pointer for each."""
        path = lib_path(op)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; build it with: python -m scripts.build_kernels")
        # results record the git commit, which only means something if the library was built from it
        stale = [s.name for s in lib_sources(op) if s.stat().st_mtime > path.stat().st_mtime]
        if stale:
            raise RuntimeError(f"{path.name} is older than {', '.join(stale)}; "
                               "rebuild it with: python -m scripts.build_kernels")
        self.build_id = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        self.op = op
        self.outputs = outputs
        self._lib = ctypes.CDLL(str(path))

        self._count = self.function("variant_count", restype=ctypes.c_int)
        self._name = self.function("variant_name", [ctypes.c_int], ctypes.c_char_p)
        self._is_fp16 = self.function("variant_is_fp16", [ctypes.c_int], ctypes.c_int)
        self._supported = self.function("supported", [ctypes.c_int] * 4, ctypes.c_int)
        self._launch = self.function("launch", [ctypes.c_int, ctypes.c_void_p, *[ctypes.c_void_p] * outputs,
                                                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p],
                                     ctypes.c_int)

        # variant names from kernels.cu, e.g. "S3_block_shfl" -> 3
        self.variants = {self._name(v).decode(): v for v in range(self._count())}

    def function(self, name, argtypes=(), restype=None):
        """the C function keb_<op>_<name>, with its signature set so ctypes converts arguments right."""
        f = getattr(self._lib, f"keb_{self.op}_{name}")
        f.argtypes = list(argtypes)
        f.restype = restype
        return f

    def dtype(self, variant):
        return torch.float16 if self._is_fp16(self.variants[variant]) else torch.float32

    def supported(self, variant, M, N, block=256):
        return bool(self._supported(self.variants[variant], M, N, block))

    def launch(self, variant, x, out, block=256):
        """run the op over the last dimension of x, into out (a tuple if there are several outputs).
        returns before the gpu finishes."""
        self.launcher(variant, x, out, block)()

    def launcher(self, variant, x, out, block=256):
        """check the arguments once and return fn() that just launches.

        short kernels (~10 us) take about as long as python needs to launch them,
        so any checks inside fn() would leave the gpu waiting on python.
        """
        dtype = self.dtype(variant)
        outs = out if isinstance(out, tuple) else (out,)
        if len(outs) != self.outputs:
            raise ValueError(f"{self.op} kernels write {self.outputs} output(s), got {len(outs)}")
        named = [("x", x)] + [(f"out[{i}]" if self.outputs > 1 else "out", o) for i, o in enumerate(outs)]
        for name, t in named:
            if not (t.is_cuda and t.is_contiguous() and t.dim() == 2):
                raise ValueError(f"{name} must be a contiguous 2-D CUDA tensor")
            # vectorised variants load 16 bytes at a time, so they need a 16-byte aligned start.
            # fresh tensors always are, slices like x[1:] may not be
            if t.data_ptr() % 16:
                raise ValueError(f"{name} must start at a 16-byte-aligned address (use .clone())")
        # x and the first output have the variant's dtype; any others (like expert ids) are up to the workload
        if x.dtype != dtype or outs[0].dtype != dtype:
            raise ValueError(f"x and the first output must be {dtype}")
        if self.outputs == 1 and x.shape != out.shape:
            raise ValueError("x and out must have the same shape")
        if any(o.shape[0] != x.shape[0] for o in outs):
            raise ValueError("every output needs one row per row of x")

        M, N = x.shape
        args = (self.variants[variant], x.data_ptr(), *(o.data_ptr() for o in outs), M, N, block)
        device = x.device.index
        launch = self._launch

        def fn():
            # look the stream up every call so cuda graph capture (which switches streams) still works
            rc = launch(*args, torch.cuda.current_stream(device).cuda_stream)
            if rc:
                raise RuntimeError(f"{variant} (M={M}, N={N}, block={block}): {_LAUNCH_ERRORS.get(rc, rc)}")

        # fn only has the raw addresses, so hold on to the tensors too. otherwise pytorch can free
        fn.tensors = (x, *outs)
        return fn
