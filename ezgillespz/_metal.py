"""Metal runtime backend for ezgillespz.

Compiles _metal_rt.m on first use, then exposes an API that mirrors the
numba.cuda subset used by the engines plus Apple Silicon extensions:

  is_available()                         -> bool
  device_name()                          -> str
  to_device(np_arr, storage_mode=...)    -> MetalArray
  device_array(shape, dtype, ...)        -> MetalArray
  synchronize()                          (no-op; dispatch is synchronous)
  current_context()                      -> object with .get_memory_info()
  dispatch_batch / submit_batch / wait_cb (single-CB / async fusion)

The kernels themselves are produced by ezgillespz/_py2msl.py, which returns MSL source for MetalKernel.
"""

import ctypes
import hashlib
import math
import os
import struct
import subprocess
import tempfile
import threading

import numpy as np

# ---------------------------------------------------------------------------
# Storage / resource mode constants (match mrt_buffer_opts in _metal_rt.m)
# ---------------------------------------------------------------------------

STORAGE_SHARED = 0
STORAGE_SHARED_UNTRACKED = 1
STORAGE_PRIVATE = 2
STORAGE_PRIVATE_UNTRACKED = 3
STORAGE_WRITE_COMBINED = 4
STORAGE_WRITE_COMBINED_UNTRACKED = 5

# ---------------------------------------------------------------------------
# Locate source and compiled dylib
# ---------------------------------------------------------------------------

_PKG  = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_PKG)
_SRC  = os.path.join(_PKG, "_metal_rt.m")
_LIB  = os.path.join(_ROOT, "build", "libmetalrt.dylib")


def _maybe_compile() -> str:
    """Build a source-specific dylib so a branch switch cannot reuse a stale ABI."""
    with open(_SRC, "rb") as source:
        digest = hashlib.sha256(source.read()).hexdigest()[:20]
    stem, suffix = os.path.splitext(_LIB)
    path = f"{stem}-{digest}{suffix}"
    if os.path.exists(path):
        return path

    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    # Publish only a completed library, including when two processes compile it.
    with tempfile.TemporaryDirectory(dir=directory) as temporary:
        output = os.path.join(temporary, os.path.basename(path))
        cmd = [
            "xcrun", "clang", "-fobjc-arc", "-O2", "-dynamiclib",
            "-framework", "Metal", "-framework", "Foundation",
            "-o", output, _SRC,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError("Metal runtime compile failed:\n" + result.stderr)
        os.replace(output, path)
    return path


# ---------------------------------------------------------------------------
# ctypes struct & bindings (loaded lazily)
# ---------------------------------------------------------------------------

class _MrtResOp(ctypes.Structure):
    _fields_ = [
        ("pipe",        ctypes.c_void_p),
        ("groups",      ctypes.c_size_t),
        ("tpb",         ctypes.c_size_t),
        ("bufs",        ctypes.POINTER(ctypes.c_void_p)),
        ("buf_offsets", ctypes.POINTER(ctypes.c_long)),
        ("buf_idxs",    ctypes.POINTER(ctypes.c_int)),
        ("nbufs",       ctypes.c_int),
        ("repeat",      ctypes.c_int),
    ]


class _MrtOp(ctypes.Structure):
    _fields_ = [
        ("pipe",         ctypes.c_void_p),
        ("count",        ctypes.c_size_t),
        ("tpb",          ctypes.c_size_t),
        ("by_threads",   ctypes.c_int),
        ("bufs",         ctypes.POINTER(ctypes.c_void_p)),
        ("buf_offsets",  ctypes.POINTER(ctypes.c_size_t)),
        ("buf_idxs",     ctypes.POINTER(ctypes.c_int)),
        ("nbufs",        ctypes.c_int),
        ("res",          ctypes.POINTER(ctypes.c_void_p)),
        ("nres",         ctypes.c_int),
        ("inline_bytes", ctypes.c_void_p),
        ("inline_len",   ctypes.c_size_t),
        ("inline_idx",   ctypes.c_int),
        ("tg_bytes",     ctypes.c_size_t),
        ("repeat",       ctypes.c_int),
    ]


_lib: ctypes.CDLL | None = None
_lib_lock = threading.Lock()

# Pre-cached ctypes array types & sequential index buffer (eliminates per-launch type creation)
_VOID_P_TYPES: dict[int, type] = {i: ctypes.c_void_p * i for i in range(1, 33)}
_INT_TYPES: dict[int, type] = {i: ctypes.c_int * i for i in range(1, 33)}
_LONG_TYPES: dict[int, type] = {i: ctypes.c_long * i for i in range(1, 33)}
_SIZE_T_TYPES: dict[int, type] = {i: ctypes.c_size_t * i for i in range(1, 33)}
_UBYTE_TYPES: dict[int, type] = {}
_MRT_OP_TYPES: dict[int, type] = {i: _MrtOp * i for i in range(1, 17)}
_MRT_RES_OP_TYPES: dict[int, type] = {i: _MrtResOp * i for i in range(1, 17)}
_SEQ_INT_32 = (ctypes.c_int * 32)(*range(32))
_SEQ_INT_CACHE: dict[int, ctypes.Array] = {}


def _arr_type(cache: dict[int, type], elem_t, n: int):
    k = n if n > 0 else 1
    t = cache.get(k)
    if t is None:
        t = elem_t * k
        cache[k] = t
    return t


def _seq_int_arr(n: int):
    if n <= 32:
        return _SEQ_INT_32
    arr = _SEQ_INT_CACHE.get(n)
    if arr is None:
        arr = (ctypes.c_int * n)(*range(n))
        _SEQ_INT_CACHE[n] = arr
    return arr


def _get_gpu_sec_pair():
    pair = getattr(_dispatch_stats, "gpu_sec_pair", None)
    if pair is None:
        d = ctypes.c_double(0.0)
        pair = (d, ctypes.byref(d))
        _dispatch_stats.gpu_sec_pair = pair
    else:
        pair[0].value = 0.0
    return pair


def _get_lib() -> ctypes.CDLL:
    global _lib
    if _lib is not None:
        return _lib
    with _lib_lock:
        if _lib is not None:
            return _lib
        path = _maybe_compile()
        lib = ctypes.CDLL(path)

        lib.mrt_device.restype       = ctypes.c_void_p
        lib.mrt_device_name.restype  = ctypes.c_char_p
        lib.mrt_device_recommended_max_working_set_size.restype = ctypes.c_uint64
        lib.mrt_device_current_allocated_size.restype = ctypes.c_uint64
        lib.mrt_live_buffer_bytes.restype = ctypes.c_uint64
        lib.mrt_pool_clear.argtypes  = []
        lib.mrt_pool_clear.restype   = None
        lib.ezg_metal_pool_clear.argtypes = []
        lib.ezg_metal_pool_clear.restype  = None
        lib.mrt_pool_bytes.restype   = ctypes.c_uint64
        lib.mrt_pool_count.restype   = ctypes.c_uint64
        lib.mrt_pool_stats.argtypes  = [
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.mrt_pool_stats.restype   = None
        lib.mrt_pool_configure.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        lib.mrt_pool_configure.restype  = None
        lib.mrt_error.restype        = ctypes.c_char_p
        lib.mrt_release.argtypes     = [ctypes.c_void_p]
        lib.mrt_release.restype      = None
        lib.mrt_library.argtypes     = [ctypes.c_void_p, ctypes.c_char_p]
        lib.mrt_library.restype      = ctypes.c_void_p
        lib.mrt_pipeline.argtypes    = [ctypes.c_void_p, ctypes.c_char_p]
        lib.mrt_pipeline.restype     = ctypes.c_void_p
        lib.mrt_pipeline_ex.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
        lib.mrt_pipeline_ex.restype  = ctypes.c_void_p
        lib.mrt_pipeline_fc.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ]
        lib.mrt_pipeline_fc.restype  = ctypes.c_void_p
        lib.mrt_pipeline_fc_ex.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.c_int,
        ]
        lib.mrt_pipeline_fc_ex.restype = ctypes.c_void_p
        lib.mrt_pipeline_thread_execution_width.argtypes = [ctypes.c_void_p]
        lib.mrt_pipeline_thread_execution_width.restype = ctypes.c_size_t
        lib.mrt_pipeline_max_total_threads_per_threadgroup.argtypes = [ctypes.c_void_p]
        lib.mrt_pipeline_max_total_threads_per_threadgroup.restype = ctypes.c_size_t
        lib.mrt_pipeline_static_threadgroup_memory_length.argtypes = [ctypes.c_void_p]
        lib.mrt_pipeline_static_threadgroup_memory_length.restype = ctypes.c_size_t
        lib.mrt_buffer.argtypes      = [ctypes.c_void_p, ctypes.c_size_t]
        lib.mrt_buffer.restype       = ctypes.c_void_p
        lib.mrt_buffer_opts.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        lib.mrt_buffer_opts.restype  = ctypes.c_void_p
        lib.mrt_blit_copy.argtypes   = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        lib.mrt_blit_copy.restype    = ctypes.c_int
        lib.mrt_blit_fill.argtypes   = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint8]
        lib.mrt_blit_fill.restype    = ctypes.c_int
        lib.mrt_contents.argtypes    = [ctypes.c_void_p]
        lib.mrt_contents.restype     = ctypes.c_void_p
        lib.mrt_length.argtypes      = [ctypes.c_void_p]
        lib.mrt_length.restype       = ctypes.c_size_t
        lib.mrt_gpu_address.argtypes = [ctypes.c_void_p]
        lib.mrt_gpu_address.restype  = ctypes.c_uint64
        lib.mrt_queue.argtypes       = [ctypes.c_void_p]
        lib.mrt_queue.restype        = ctypes.c_void_p

        lib.mrt_dispatch_full.argtypes = [
            ctypes.c_void_p,                          # queue
            ctypes.c_void_p,                          # pipe
            ctypes.c_size_t,                          # count (groups or total_threads)
            ctypes.c_size_t,                          # tpb
            ctypes.c_int,                             # by_threads
            ctypes.POINTER(ctypes.c_void_p),          # bufs
            ctypes.POINTER(ctypes.c_int),             # buf_idxs
            ctypes.POINTER(ctypes.c_long),            # buf_offsets (nullable)
            ctypes.c_int,                             # nbufs
            ctypes.POINTER(ctypes.c_void_p),          # res (nullable)
            ctypes.c_int,                             # nres
            ctypes.c_void_p,                          # inline_bytes (nullable)
            ctypes.c_size_t,                          # inline_len
            ctypes.c_int,                             # inline_idx
            ctypes.c_void_p,                          # scal slab (nullable)
            ctypes.POINTER(ctypes.c_int),             # scal_idxs
            ctypes.POINTER(ctypes.c_long),            # scal_offsets
            ctypes.c_int,                             # nscal
            ctypes.c_size_t,                          # tg_bytes
            ctypes.POINTER(ctypes.c_double),          # gpu_seconds
        ]
        lib.mrt_dispatch_full.restype = ctypes.c_int

        lib.mrt_dispatch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_long),
            ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ]
        lib.mrt_dispatch.restype = ctypes.c_int

        lib.mrt_dispatch_threads.argtypes = lib.mrt_dispatch.argtypes
        lib.mrt_dispatch_threads.restype = ctypes.c_int

        lib.mrt_dispatch_ex.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_long),
            ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ]
        lib.mrt_dispatch_ex.restype = ctypes.c_int

        lib.mrt_dispatch_res.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_long), ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_int,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_long),
            ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ]
        lib.mrt_dispatch_res.restype = ctypes.c_int

        lib.mrt_submit_res.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_long), ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_int,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_long),
            ctypes.c_int,
        ]
        lib.mrt_submit_res.restype = ctypes.c_void_p

        lib.mrt_submit_batch_res.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(_MrtResOp), ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_int,
        ]
        lib.mrt_submit_batch_res.restype = ctypes.c_void_p

        lib.mrt_submit_batch.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(_MrtOp), ctypes.c_int, ctypes.c_int,
        ]
        lib.mrt_submit_batch.restype = ctypes.c_void_p

        lib.mrt_wait_cb.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
        lib.mrt_wait_cb.restype = ctypes.c_int

        lib.mrt_dispatch_batch.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(_MrtOp), ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.mrt_dispatch_batch.restype = ctypes.c_int

        lib.mrt_dispatch_slices.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_long), ctypes.POINTER(ctypes.c_long),
            ctypes.POINTER(ctypes.c_long), ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ]
        lib.mrt_dispatch_slices.restype = ctypes.c_int

        _lib = lib
        return _lib


# ---------------------------------------------------------------------------
# Device / queue singletons
# ---------------------------------------------------------------------------

_dev: int | None   = None
_queue: int | None = None
_dev_lock = threading.Lock()
_dispatch_stats = threading.local()


def _get_device() -> int:
    global _dev, _queue
    if _dev is not None:
        return _dev
    with _dev_lock:
        if _dev is not None:
            return _dev
        lib = _get_lib()
        d = lib.mrt_device()
        if not d:
            raise RuntimeError("No Metal device: " + (lib.mrt_error() or b"").decode())
        q = lib.mrt_queue(d)
        if not q:
            raise RuntimeError("No Metal queue: " + (lib.mrt_error() or b"").decode())
        _dev, _queue = d, q
        return _dev


def _get_queue() -> int:
    _get_device()
    return _queue  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Pipeline cache
# ---------------------------------------------------------------------------

_pipe_cache: dict = {}   # sha256_bytes -> (lib_ptr, {(fn_name, fc, tg_mult) -> pipe_ptr})
_pipe_lock = threading.Lock()


def _get_pipeline(src: str, fn_name: str,
                  fc: tuple[tuple[int, int], ...] | None = None,
                  tg_mult_of_tew: bool = False) -> int:
    key = hashlib.sha256(src.encode()).digest()
    pkey = (fn_name, fc, bool(tg_mult_of_tew))
    with _pipe_lock:
        if key not in _pipe_cache:
            lib = _get_lib()
            dev = _get_device()
            lib_ptr = lib.mrt_library(dev, src.encode())
            if not lib_ptr:
                raise RuntimeError("MSL compile error:\n" + lib.mrt_error().decode())
            _pipe_cache[key] = (lib_ptr, {})
        lib_ptr, pipes = _pipe_cache[key]
        if pkey not in pipes:
            lib = _get_lib()
            if fc:
                nconst = len(fc)
                c_idxs = (ctypes.c_int * nconst)(*(int(i) for i, _v in fc))
                c_vals = (ctypes.c_int64 * nconst)(*(int(v) for _i, v in fc))
                pp = lib.mrt_pipeline_fc_ex(
                    lib_ptr, fn_name.encode(), c_vals, c_idxs, nconst,
                    1 if tg_mult_of_tew else 0,
                )
            else:
                pp = lib.mrt_pipeline_fc_ex(
                    lib_ptr, fn_name.encode(), None, None, 0,
                    1 if tg_mult_of_tew else 0,
                )
            if not pp:
                raise RuntimeError(
                    f"Pipeline '{fn_name}' failed: " + lib.mrt_error().decode()
                )
            pipes[pkey] = pp
        return pipes[pkey]


# ---------------------------------------------------------------------------
# dtype helpers
# ---------------------------------------------------------------------------

_DTYPE_MSL = {
    np.dtype("uint64"):  "ulong",
    np.dtype("int64"):   "long",
    np.dtype("int32"):   "int",
    np.dtype("uint32"):  "uint",
    np.dtype("float32"): "float",
    np.dtype("float64"): "double",
    np.dtype("bool"):    "bool",
    np.dtype("uint8"):   "uchar",
    np.dtype("int8"):    "char",
    np.dtype("uint16"):  "ushort",
    np.dtype("int16"):   "short",
}

# struct.pack format for each MSL scalar type
_MSL_FMT = {
    "ulong":  "Q",   # uint64
    "long":   "q",   # int64
    "int":    "i",   # int32
    "uint":   "I",   # uint32
    "float":  "f",   # float32
    "double": "d",   # float64
    "bool":   "?",
    "uchar":  "B",
    "char":   "b",
    "ushort": "H",
    "short":  "h",
}


def msl_type_of(dtype) -> str:
    t = _DTYPE_MSL.get(np.dtype(dtype))
    if t is None:
        raise TypeError(f"No MSL type for dtype {dtype!r}")
    return t


# ---------------------------------------------------------------------------
# MetalArray
# ---------------------------------------------------------------------------

from ._backend import GpuArray


class _MetalBufferOwner:
    """Owns a retained MTLBuffer pointer so a zero-copy NumPy view can outlive MetalArray."""

    __slots__ = ("_ptr", "_lib")

    def __init__(self, ptr: int, lib: ctypes.CDLL):
        self._ptr = ptr
        self._lib = lib

    def __del__(self):
        ptr = self._ptr
        if ptr and self._lib:
            self._ptr = None
            self._lib.mrt_release(ptr)


class _OwnedMetalView:
    """Exposes a sole-owned MTLBuffer directly to NumPy via __array_interface__."""

    __slots__ = ("_owner", "__array_interface__")

    def __init__(self, owner: _MetalBufferOwner, data_ptr: int, shape: tuple[int, ...], dtype: np.dtype):
        self._owner = owner
        self.__array_interface__ = {
            "shape": shape,
            "typestr": dtype.str,
            "data": (int(data_ptr), False),
            "version": 3,
        }


class MetalArray(GpuArray):
    """A Metal buffer (shared, private, or zero-copy slice view).

    On Apple Silicon unified memory, shared buffers are directly visible to both
    CPU and GPU. ``take_host()`` transfers ownership of a non-retained shared
    buffer straight into a NumPy array with zero copy; ``copy_to_host()``
    returns an independent copy. Private buffers skip CPU page-table mapping and
    zero-fill overhead for GPU-only scratch arrays.
    """

    def __init__(self, shape, dtype, src: np.ndarray | None = None,
                 storage_mode: int = STORAGE_SHARED, zero: bool = True,
                 zero_init: bool | None = None,
                 _parent: "MetalArray | None" = None, _offset: int = 0):
        if zero_init is not None:
            zero = bool(zero_init)
        self.shape   = (shape,) if isinstance(shape, int) else tuple(int(s) for s in shape)
        if any(s < 0 for s in self.shape):
            raise ValueError(f"negative dimension in shape {self.shape!r}")
        self.dtype   = np.dtype(dtype)
        self.ndim    = len(self.shape)
        self.nbytes  = math.prod(self.shape) * self.dtype.itemsize
        self.storage_mode = int(storage_mode)
        self._parent = _parent
        self._offset = int(_offset)
        if _parent is not None:
            self._ptr      = _parent._ptr
            self._lib      = _parent._lib
            self._owner    = _parent._owner
            self._contents = _parent._contents
            self.storage_mode = _parent.storage_mode
            return
        lib = _get_lib()
        dev = _get_device()
        is_private = self.storage_mode in (STORAGE_PRIVATE, STORAGE_PRIVATE_UNTRACKED)
        ptr = lib.mrt_buffer_opts(dev, max(self.nbytes, 1), self.storage_mode)
        if not ptr:
            raise MemoryError("mrt_buffer_opts failed: " + lib.mrt_error().decode())
        self._ptr      = ptr
        self._lib      = lib
        self._owner: _MetalBufferOwner | None = _MetalBufferOwner(ptr, lib)
        self._contents = 0 if is_private else int(lib.mrt_contents(ptr))
        if src is not None:
            if isinstance(src, np.ndarray) and src.dtype == self.dtype and src.flags.c_contiguous:
                arr = src
            else:
                arr = np.ascontiguousarray(src, self.dtype)
            assert arr.nbytes == self.nbytes, f"{arr.nbytes} != {self.nbytes}"
            if self.nbytes:
                if is_private:
                    staging = MetalArray(self.shape, self.dtype, src=arr, storage_mode=STORAGE_SHARED)
                    try:
                        rc = lib.mrt_blit_copy(_get_queue(), staging._ptr, self._ptr, self.nbytes)
                    finally:
                        staging.release()
                    if rc:
                        raise RuntimeError("mrt_blit_copy failed: " + lib.mrt_error().decode())
                else:
                    ctypes.memmove(self._contents, arr.ctypes.data, self.nbytes)
        elif zero and self.nbytes:
            if is_private:
                rc = lib.mrt_blit_fill(_get_queue(), self._ptr, self.nbytes, 0)
                if rc:
                    raise RuntimeError("mrt_blit_fill failed: " + lib.mrt_error().decode())
            else:
                ctypes.memset(self._contents, 0, self.nbytes)

    @property
    def is_private(self) -> bool:
        return self.storage_mode in (STORAGE_PRIVATE, STORAGE_PRIVATE_UNTRACKED)

    @property
    def gpu_address(self) -> int:
        if not self._ptr:
            return 0
        return int(self._lib.mrt_gpu_address(self._ptr)) + self._offset

    def slice_view(self, offset_bytes: int, shape, dtype=None) -> "MetalArray":
        """Create a zero-copy MetalArray view at a byte offset within this buffer."""
        owner = self._parent if self._parent is not None else self
        return MetalArray(shape, self.dtype if dtype is None else dtype,
                          _parent=owner, _offset=self._offset + int(offset_bytes))

    def __len__(self) -> int:
        return self.shape[0] if self.shape else 0

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(self.shape[0])
            if step != 1:
                raise IndexError("MetalArray slicing requires step 1")
            row_elems = int(np.prod(self.shape[1:])) if self.ndim > 1 else 1
            new_shape = (stop - start,) + self.shape[1:]
            new_off = self._offset + start * row_elems * self.dtype.itemsize
            owner = self._parent if self._parent is not None else self
            return MetalArray(new_shape, self.dtype, _parent=owner, _offset=new_off)
        raise IndexError(f"unsupported MetalArray index {key!r}")

    def zero(self) -> None:
        """Zero-fill this buffer in place."""
        if not self.nbytes:
            return
        if self.is_private:
            if self._offset != 0:
                raise RuntimeError("cannot zero private sub-slice")
            rc = self._lib.mrt_blit_fill(_get_queue(), self._ptr, self.nbytes, 0)
            if rc:
                raise RuntimeError("mrt_blit_fill failed: " + self._lib.mrt_error().decode())
        else:
            ctypes.memset(self._contents + self._offset, 0, self.nbytes)

    def copy_from(self, arr: np.ndarray) -> None:
        """Overwrite the buffer's contents from a host array of the same shape and dtype."""
        if not (isinstance(arr, np.ndarray) and arr.dtype == self.dtype and arr.flags.c_contiguous):
            arr = np.ascontiguousarray(arr, self.dtype)
        if arr.nbytes != self.nbytes:
            raise ValueError(f"expected {self.nbytes} bytes, got {arr.nbytes}")
        if not self.nbytes:
            return
        if self.is_private:
            staging = MetalArray(self.shape, self.dtype, src=arr, storage_mode=STORAGE_SHARED)
            try:
                rc = self._lib.mrt_blit_copy(_get_queue(), staging._ptr, self._ptr, self.nbytes)
            finally:
                staging.release()
            if rc:
                raise RuntimeError("mrt_blit_copy failed: " + self._lib.mrt_error().decode())
        else:
            ctypes.memmove(self._contents + self._offset, arr.ctypes.data, self.nbytes)

    def copy_to_device(self, arr: np.ndarray) -> None:
        self.copy_from(arr)

    def copy_to_host(self) -> np.ndarray:
        out = np.empty(self.shape, self.dtype)
        if not self.nbytes:
            return out
        if self.is_private:
            staging = MetalArray(self.shape, self.dtype, storage_mode=STORAGE_SHARED, zero=False)
            try:
                rc = self._lib.mrt_blit_copy(_get_queue(), self._ptr, staging._ptr, self.nbytes)
                if rc:
                    raise RuntimeError("mrt_blit_copy failed: " + self._lib.mrt_error().decode())
                ctypes.memmove(out.ctypes.data, staging._contents, self.nbytes)
            finally:
                staging.release()
        else:
            ctypes.memmove(out.ctypes.data, self._contents + self._offset, self.nbytes)
        return out

    def take_host(self) -> np.ndarray:
        """Transfer ownership of a sole-owned shared buffer into a zero-copy NumPy array."""
        if self.is_private or self._parent is not None or self._owner is None or self.nbytes == 0:
            return self.copy_to_host()
        data_ptr = self._contents + self._offset
        owner = self._owner
        self._owner = None
        self._ptr = None
        self._contents = 0
        view = _OwnedMetalView(owner, data_ptr, self.shape, self.dtype)
        return np.asarray(view)

    def _owned_view(self) -> np.ndarray:
        """Return a zero-copy NumPy view that retains this shared buffer's owner safely."""
        if self.is_private:
            raise RuntimeError("cannot map a StorageModePrivate MetalArray on CPU")
        if self.nbytes == 0 or self._owner is None:
            return np.empty(self.shape, self.dtype)
        view = _OwnedMetalView(self._owner, self._contents + self._offset, self.shape, self.dtype)
        return np.asarray(view)

    def _mapped_view(self) -> np.ndarray:
        """Return an internal NumPy view over this shared buffer's owned storage."""
        if self.is_private:
            raise RuntimeError("cannot map a StorageModePrivate MetalArray on CPU")
        if self.nbytes == 0:
            return np.empty(self.shape, self.dtype)
        raw_type = ctypes.c_ubyte * self.nbytes
        raw = np.ctypeslib.as_array(raw_type.from_address(self._contents + self._offset))
        return raw.view(self.dtype).reshape(self.shape)

    def release(self) -> None:
        self._ptr = None
        self._owner = None
        self._parent = None
        self._contents = 0

    def __del__(self):
        self._ptr = None
        self._owner = None
        self._parent = None
        self._contents = 0

    def __repr__(self) -> str:
        return f"MetalArray(shape={self.shape}, dtype={self.dtype})"


# ---------------------------------------------------------------------------
# Signature tuple: (name, kind, msl_type, struct_fmt)
# kind = 'array' | 'scalar' | 'bytes'
# ---------------------------------------------------------------------------

SigEntry = tuple  # (name:str, kind:str, msl_type:str, struct_fmt:str)


# ---------------------------------------------------------------------------
# Kernel launcher
# ---------------------------------------------------------------------------

def _as_inline_bytes(inline_bytes):
    if inline_bytes is None:
        return None, 0, None
    t = type(inline_bytes)
    if t is bytes:
        n = len(inline_bytes)
        if n == 0:
            return None, 0, None
        return ctypes.cast(ctypes.c_char_p(inline_bytes), ctypes.c_void_p), n, inline_bytes
    if isinstance(inline_bytes, np.ndarray):
        arr = inline_bytes if inline_bytes.flags.c_contiguous else np.ascontiguousarray(inline_bytes)
        return ctypes.c_void_p(arr.ctypes.data), arr.nbytes, arr
    if t is bytearray:
        n = len(inline_bytes)
        if n == 0:
            return None, 0, None
        buf = _arr_type(_UBYTE_TYPES, ctypes.c_ubyte, n).from_buffer(inline_bytes)
        return ctypes.c_void_p(ctypes.addressof(buf)), n, (buf, inline_bytes)
    mv = memoryview(inline_bytes)
    n = mv.nbytes
    if n == 0:
        return None, 0, None
    if mv.readonly or not mv.c_contiguous:
        b = mv.tobytes()
        return ctypes.cast(ctypes.c_char_p(b), ctypes.c_void_p), n, b
    buf = _arr_type(_UBYTE_TYPES, ctypes.c_ubyte, n).from_buffer(mv)
    return ctypes.c_void_p(ctypes.addressof(buf)), n, (buf, mv)


def _pack_kernel_args(args, sig):
    if len(args) != len(sig):
        raise TypeError(f"expected {len(sig)} args, got {len(args)}")

    arr_ptrs   = []
    arr_idxs   = []
    arr_offs   = []
    has_off    = False
    scal_data  = bytearray()
    scal_idxs  = []
    scal_offs  = []
    inline_ptr = None
    inline_len = 0
    inline_idx = -1
    inline_keep = None

    for pos, (arg, (name, kind, mtype, fmt)) in enumerate(zip(args, sig)):
        if kind == "array":
            if type(arg) is not MetalArray and not isinstance(arg, MetalArray):
                raise TypeError(
                    f"arg {name!r} (pos {pos}): expected MetalArray, got {type(arg).__name__}"
                )
            arr_ptrs.append(arg._ptr)
            arr_idxs.append(pos)
            off = arg._offset
            arr_offs.append(off)
            if off:
                has_off = True
        elif kind == "bytes":
            inline_ptr, inline_len, inline_keep = _as_inline_bytes(arg)
            inline_idx = pos
        else:
            cur = len(scal_data)
            pad = (-cur) % 8
            if pad:
                scal_data.extend(b"\x00" * pad)
            off = len(scal_data)
            scal_idxs.append(pos)
            scal_offs.append(off)
            val = arg
            if fmt == "Q":
                scal_data.extend(struct.pack("Q", int(val) & 0xFFFFFFFFFFFFFFFF))
            elif fmt == "q":
                scal_data.extend(struct.pack("q", int(val)))
            elif fmt == "i":
                scal_data.extend(struct.pack("i", int(val)))
            elif fmt == "I":
                scal_data.extend(struct.pack("I", int(val)))
            elif fmt == "f":
                scal_data.extend(struct.pack("f", float(val)))
            elif fmt == "d":
                scal_data.extend(struct.pack("d", float(val)))
            else:
                scal_data.extend(struct.pack("q", int(val)))

    return (arr_ptrs, arr_idxs, arr_offs, has_off,
            scal_data, scal_idxs, scal_offs,
            inline_ptr, inline_len, inline_idx, inline_keep)


class _MetalLauncher:
    """Returned by MetalKernel[blocks, tpb]; callable with positional args."""

    __slots__ = ("_pipe", "_count", "_tpb", "_sig", "_by_threads", "_resources", "_tg_bytes", "_kernel")

    def __init__(self, pipe: int, count: int, tpb: int, sig: list[SigEntry],
                 by_threads: bool = False, resources: list[MetalArray] | None = None,
                 tg_bytes: int = 0, _kernel: "MetalKernel | None" = None):
        self._pipe       = pipe
        self._count      = count
        self._tpb        = tpb
        self._sig        = sig
        self._by_threads = by_threads
        self._resources  = resources
        self._tg_bytes   = int(tg_bytes)
        self._kernel     = _kernel

    def with_resources(self, resources: list[MetalArray] | None) -> "_MetalLauncher":
        return _MetalLauncher(self._pipe, self._count, self._tpb, self._sig,
                              by_threads=self._by_threads, resources=resources,
                              tg_bytes=self._tg_bytes, _kernel=self._kernel)

    def __call__(self, *args, repeat: int = 1):
        _dispatch_stats.gpu_seconds = None
        repeat = int(repeat)
        if repeat <= 0:
            _dispatch_stats.gpu_seconds = 0.0
            return
        kern = self._kernel
        if kern is not None and kern._sig_fast and self._resources is None and repeat == 1:
            kern._dispatch_fast(self._pipe, self._count, self._tpb, self._by_threads, self._tg_bytes, args)
            return
        lib = _get_lib()
        q = _get_queue()
        nres = len(self._resources) if self._resources else 0
        c_res = _arr_type(_VOID_P_TYPES, ctypes.c_void_p, nres)(*(r._ptr for r in self._resources)) if nres else None

        if kern is not None and kern._sig_fast:
            c_bufs, c_bidxs, c_boffs, nbufs, inline_ptr, inline_len, inline_idx, inline_keep = (
                kern._pack_fast(args, size_t_offs=(repeat > 1))
            )
            if repeat > 1:
                c_ops = _arr_type(_MRT_OP_TYPES, _MrtOp, 1)()
                slot = c_ops[0]
                slot.pipe = self._pipe
                slot.count = self._count
                slot.tpb = self._tpb
                slot.by_threads = 1 if self._by_threads else 0
                slot.bufs = c_bufs
                slot.buf_offsets = c_boffs
                slot.buf_idxs = c_bidxs
                slot.nbufs = nbufs
                slot.res = c_res
                slot.nres = nres
                slot.inline_bytes = inline_ptr
                slot.inline_len = inline_len
                slot.inline_idx = inline_idx
                slot.tg_bytes = self._tg_bytes
                slot.repeat = repeat
                gsec, gsec_ref = _get_gpu_sec_pair()
                rc = lib.mrt_dispatch_batch(q, c_ops, 1, 1, gsec_ref)
                _ = (args, self._resources, inline_keep, c_bufs, c_boffs, c_res)
                if rc:
                    kind = "threads" if self._by_threads else "groups"
                    raise RuntimeError(
                        f"Metal dispatch failed for {self._pipe!r} "
                        f"({kind}={self._count}, tpb={self._tpb}, repeat={repeat}): " + lib.mrt_error().decode()
                    )
                _dispatch_stats.gpu_seconds = gsec.value or None
                return
            gsec, gsec_ref = _get_gpu_sec_pair()
            rc = lib.mrt_dispatch_full(
                q, self._pipe,
                self._count, self._tpb, 1 if self._by_threads else 0,
                c_bufs, c_bidxs, c_boffs, nbufs,
                c_res, nres,
                inline_ptr, inline_len, inline_idx,
                None, None, None, 0,
                self._tg_bytes,
                gsec_ref,
            )
            _ = (args, self._resources, inline_keep)
            if rc:
                kind = "threads" if self._by_threads else "groups"
                raise RuntimeError(
                    f"Metal dispatch failed for {self._pipe!r} "
                    f"({kind}={self._count}, tpb={self._tpb}): " + lib.mrt_error().decode()
                )
            _dispatch_stats.gpu_seconds = gsec.value or None
            return

        (arr_ptrs, arr_idxs, arr_offs, has_off,
         scal_data, scal_idxs, scal_offs,
         inline_ptr, inline_len, inline_idx, inline_keep) = _pack_kernel_args(args, self._sig)

        if repeat > 1:
            keep = [args, self._resources, inline_keep, c_res]
            if scal_idxs:
                slab = MetalArray((len(scal_data),), np.uint8,
                                  src=np.frombuffer(bytes(scal_data), dtype=np.uint8))
                keep.append(slab)
                for sidx, soff in zip(scal_idxs, scal_offs):
                    arr_ptrs.append(slab._ptr)
                    arr_idxs.append(sidx)
                    arr_offs.append(soff)
                    has_off = True
            nbufs = len(arr_ptrs)
            c_bufs = _arr_type(_VOID_P_TYPES, ctypes.c_void_p, nbufs)(*arr_ptrs)
            c_bidxs = _arr_type(_INT_TYPES, ctypes.c_int, nbufs)(*arr_idxs)
            c_boffs = _arr_type(_SIZE_T_TYPES, ctypes.c_size_t, nbufs)(*arr_offs) if has_off else None
            keep.extend((c_bufs, c_bidxs, c_boffs))
            c_ops = _arr_type(_MRT_OP_TYPES, _MrtOp, 1)()
            slot = c_ops[0]
            slot.pipe = self._pipe
            slot.count = self._count
            slot.tpb = self._tpb
            slot.by_threads = 1 if self._by_threads else 0
            slot.bufs = c_bufs
            slot.buf_offsets = c_boffs
            slot.buf_idxs = c_bidxs
            slot.nbufs = nbufs
            slot.res = c_res
            slot.nres = nres
            slot.inline_bytes = inline_ptr
            slot.inline_len = inline_len
            slot.inline_idx = inline_idx
            slot.tg_bytes = self._tg_bytes
            slot.repeat = repeat
            gsec, gsec_ref = _get_gpu_sec_pair()
            rc = lib.mrt_dispatch_batch(q, c_ops, 1, 1, gsec_ref)
            _ = keep
            if rc:
                kind = "threads" if self._by_threads else "groups"
                raise RuntimeError(
                    f"Metal dispatch failed for {self._pipe!r} "
                    f"({kind}={self._count}, tpb={self._tpb}, repeat={repeat}): " + lib.mrt_error().decode()
                )
            _dispatch_stats.gpu_seconds = gsec.value or None
            return

        nbufs = len(arr_ptrs)
        nscal = len(scal_idxs)
        c_bufs  = _arr_type(_VOID_P_TYPES, ctypes.c_void_p, nbufs)(*arr_ptrs)
        c_bidxs = _arr_type(_INT_TYPES, ctypes.c_int, nbufs)(*arr_idxs)
        c_boffs = _arr_type(_LONG_TYPES, ctypes.c_long, nbufs)(*arr_offs) if has_off else None

        scal_ptr = None
        c_sidxs = None
        c_soffs = None
        if nscal:
            c_sidxs = _arr_type(_INT_TYPES, ctypes.c_int, nscal)(*scal_idxs)
            c_soffs = _arr_type(_LONG_TYPES, ctypes.c_long, nscal)(*scal_offs)
            dev = _get_device()
            scal_ptr = lib.mrt_buffer(dev, len(scal_data))
            if not scal_ptr:
                raise MemoryError("scalar slab alloc failed")
            ctypes.memmove(lib.mrt_contents(scal_ptr), bytes(scal_data), len(scal_data))

        gsec, gsec_ref = _get_gpu_sec_pair()
        try:
            rc = lib.mrt_dispatch_full(
                q, self._pipe,
                self._count, self._tpb, 1 if self._by_threads else 0,
                c_bufs, c_bidxs, c_boffs, nbufs,
                c_res, nres,
                inline_ptr, inline_len, inline_idx,
                scal_ptr, c_sidxs, c_soffs, nscal,
                self._tg_bytes,
                gsec_ref,
            )
        finally:
            if scal_ptr:
                lib.mrt_release(scal_ptr)
        _ = inline_keep
        if rc:
            kind = "threads" if self._by_threads else "groups"
            raise RuntimeError(
                f"Metal dispatch failed for {self._pipe!r} "
                f"({kind}={self._count}, tpb={self._tpb}): " + lib.mrt_error().decode()
            )
        _dispatch_stats.gpu_seconds = gsec.value or None


# ---------------------------------------------------------------------------
# Batched / async command-buffer dispatch
# ---------------------------------------------------------------------------

def _build_batch_ops(ops):
    """Build C _MrtOp array from a list of op dicts.

    Supports both:
      - High-level: kernel (MetalKernel), args (tuple), blocks|groups|threads (int), tpb (int),
        repeat (int=1), fc (optional), resources (optional), tg_bytes (int=0).
      - Low-level: pipe (int), arrays (list[MetalArray]), blocks|groups|threads (int), tpb (int),
        inline_bytes (optional), inline_idx (int=-1), repeat (int=1), resources (optional), tg_bytes (int=0).
    """
    nops = len(ops)
    c_ops = _arr_type(_MRT_OP_TYPES, _MrtOp, nops)()
    keep = []

    for k, op in enumerate(ops):
        threads_v = op.get("threads")
        by_threads = threads_v is not None
        count = int(threads_v if by_threads else op.get("blocks", op.get("groups", 0)))
        tpb = int(op["tpb"])
        repeat = int(op.get("repeat", 1))
        resources = op.get("resources")
        tg_bytes = int(op.get("tg_bytes", 0))

        kern = op.get("kernel")
        if kern is None and "pipe" in op:
            pipe = op["pipe"]
            arrays = op.get("arrays", ())
            nbufs = len(arrays)
            c_bufs = _arr_type(_VOID_P_TYPES, ctypes.c_void_p, nbufs)(*(a._ptr for a in arrays))
            c_bidxs = _seq_int_arr(nbufs)
            c_boffs = None
            for a in arrays:
                if a._offset:
                    c_boffs = _arr_type(_SIZE_T_TYPES, ctypes.c_size_t, nbufs)(*(x._offset for x in arrays))
                    break
            inline_idx = int(op.get("inline_idx", -1))
            if inline_idx >= 0:
                inline_ptr, inline_len, inline_keep = _as_inline_bytes(op.get("inline_bytes"))
            else:
                inline_ptr, inline_len, inline_keep = None, 0, None
            keep.append(arrays)
        else:
            fc = op.get("fc")
            pipe = kern._compile(fc)
            args = op["args"]
            if kern._sig_fast:
                c_bufs, c_bidxs, c_boffs, nbufs, inline_ptr, inline_len, inline_idx, inline_keep = (
                    kern._pack_fast(args, size_t_offs=True)
                )
            else:
                (arr_ptrs, arr_idxs, arr_offs, has_off,
                 scal_data, scal_idxs, scal_offs,
                 inline_ptr, inline_len, inline_idx, inline_keep) = _pack_kernel_args(args, kern._sig)
                if scal_idxs:
                    slab = MetalArray((len(scal_data),), np.uint8,
                                      src=np.frombuffer(bytes(scal_data), dtype=np.uint8))
                    keep.append(slab)
                    for sidx, soff in zip(scal_idxs, scal_offs):
                        arr_ptrs.append(slab._ptr)
                        arr_idxs.append(sidx)
                        arr_offs.append(soff)
                        has_off = True
                nbufs = len(arr_ptrs)
                c_bufs = _arr_type(_VOID_P_TYPES, ctypes.c_void_p, nbufs)(*arr_ptrs)
                c_bidxs = _arr_type(_INT_TYPES, ctypes.c_int, nbufs)(*arr_idxs)
                c_boffs = _arr_type(_SIZE_T_TYPES, ctypes.c_size_t, nbufs)(*arr_offs) if has_off else None
            keep.append(args)

        if resources:
            nres = len(resources)
            c_res = _arr_type(_VOID_P_TYPES, ctypes.c_void_p, nres)(*(r._ptr for r in resources))
        else:
            nres = 0
            c_res = None

        keep.append((resources, c_bufs, c_bidxs, c_boffs, c_res, inline_keep))
        slot = c_ops[k]
        slot.pipe = pipe
        slot.count = count
        slot.tpb = tpb
        slot.by_threads = 1 if by_threads else 0
        slot.bufs = c_bufs
        slot.buf_offsets = c_boffs
        slot.buf_idxs = c_bidxs
        slot.nbufs = nbufs
        slot.res = c_res
        slot.nres = nres
        slot.inline_bytes = inline_ptr
        slot.inline_len = inline_len
        slot.inline_idx = inline_idx
        slot.tg_bytes = tg_bytes
        slot.repeat = repeat

    return c_ops, nops, keep


def submit_batch(ops, single_encoder: bool = True):
    """Encode and commit a batch of compute ops asynchronously; returns (cb_handle, keep)."""
    lib = _get_lib()
    c_ops, nops, keep = _build_batch_ops(ops)
    cb = lib.mrt_submit_batch(_get_queue(), c_ops, nops, 1 if single_encoder else 0)
    if not cb:
        raise RuntimeError("Metal batch submit failed: " + (lib.mrt_error() or b"").decode())
    return int(cb), keep


def wait_cb(cb: int, _keep=None) -> float | None:
    """Wait for an asynchronous command buffer from submit_batch() and return GPU seconds."""
    _dispatch_stats.gpu_seconds = None
    lib = _get_lib()
    gsec, gsec_ref = _get_gpu_sec_pair()
    rc = lib.mrt_wait_cb(ctypes.c_void_p(cb), gsec_ref)
    _ = _keep
    if rc:
        raise RuntimeError("Metal command buffer failed: " + (lib.mrt_error() or b"").decode())
    val = gsec.value or None
    _dispatch_stats.gpu_seconds = val
    return val


def dispatch_batch(ops, single_encoder: bool = True) -> float | None:
    """Encode, commit, and synchronously wait for a batch of compute ops in one MTLCommandBuffer."""
    _dispatch_stats.gpu_seconds = None
    lib = _get_lib()
    c_ops, nops, _keep = _build_batch_ops(ops)
    gsec, gsec_ref = _get_gpu_sec_pair()
    rc = lib.mrt_dispatch_batch(_get_queue(), c_ops, nops, 1 if single_encoder else 0, gsec_ref)
    if rc:
        raise RuntimeError("Metal batch dispatch failed: " + (lib.mrt_error() or b"").decode())
    val = gsec.value or None
    _dispatch_stats.gpu_seconds = val
    return val


def dispatch_seq(calls: list[tuple]) -> float | None:
    """Dispatch multiple MetalKernel calls sequentially in one command buffer & serial encoder.

    Each call is ``(kernel, blocks, tpb, args)``, ``(kernel, blocks, tpb, args, fc)``,
    or ``(kernel, blocks, tpb, args, fc, tg_bytes)``.
    """
    if not calls:
        _dispatch_stats.gpu_seconds = None
        return None
    ops = []
    for call in calls:
        kernel, blocks, tpb, args = call[0], call[1], call[2], call[3]
        fc = call[4] if len(call) > 4 else None
        tg_bytes = int(call[5]) if len(call) > 5 else 0
        ops.append({
            "kernel": kernel,
            "blocks": int(blocks),
            "tpb": int(tpb),
            "args": args,
            "fc": fc,
            "tg_bytes": tg_bytes,
            "repeat": 1,
        })
    return dispatch_batch(ops, single_encoder=True)


def dispatch_sequence(steps: list[tuple]) -> float | None:
    """Alias for dispatch_seq (Track 18 species-centred tile batching)."""
    return dispatch_seq(steps)


def _pack_res(resources):
    if not resources:
        return None, 0
    ptrs = [r._ptr for r in resources if r is not None and r._ptr]
    nres = len(ptrs)
    if nres == 0:
        return None, 0
    return _arr_type(_VOID_P_TYPES, ctypes.c_void_p, nres)(*ptrs), nres


def _pack_bufs(arrays):
    nbufs = len(arrays)
    c_bufs = _arr_type(_VOID_P_TYPES, ctypes.c_void_p, nbufs)(*(a._ptr for a in arrays))
    c_idxs = _seq_int_arr(nbufs)
    c_offs = None
    for a in arrays:
        if a._offset:
            c_offs = _arr_type(_LONG_TYPES, ctypes.c_long, nbufs)(*(x._offset for x in arrays))
            break
    return c_bufs, c_idxs, c_offs, nbufs


def submit_res(kernel: "MetalKernel", blocks: int, tpb: int, arrays, resources=None) -> int:
    """Asynchronously submit a buffer-only compute kernel with read-only indirect resources."""
    pipe = kernel._compile()
    lib = _get_lib()
    c_bufs, c_idxs, c_offs, nbufs = _pack_bufs(arrays)
    c_res, nres = _pack_res(resources)
    cb = lib.mrt_submit_res(
        _get_queue(), pipe, int(blocks), int(tpb),
        c_bufs, c_idxs, c_offs, nbufs,
        c_res, nres,
        None, None, None, 0,
    )
    if not cb:
        raise RuntimeError("Metal submit failed: " + (lib.mrt_error() or b"").decode())
    return int(cb)


def submit_batch_res(ops, resources=None) -> int:
    """Asynchronously submit a batch of buffer-only compute ops in one command buffer/encoder.
    Each op is `(kernel, blocks, tpb, arrays)` or `(kernel, blocks, tpb, arrays, repeat)`.
    """
    lib = _get_lib()
    nops = len(ops)
    c_ops = _arr_type(_MRT_RES_OP_TYPES, _MrtResOp, nops)()
    keep = []
    for k, entry in enumerate(ops):
        if len(entry) == 4:
            kernel, blocks, tpb, arrays = entry
            repeat = 1
        else:
            kernel, blocks, tpb, arrays, repeat = entry
        pipe = kernel._compile()
        c_bufs, c_idxs, c_offs, nbufs = _pack_bufs(arrays)
        keep.append((c_bufs, c_idxs, c_offs))
        slot = c_ops[k]
        slot.pipe = pipe
        slot.groups = int(blocks)
        slot.tpb = int(tpb)
        slot.bufs = c_bufs
        slot.buf_offsets = c_offs
        slot.buf_idxs = c_idxs
        slot.nbufs = nbufs
        slot.repeat = int(repeat)
    c_res, nres = _pack_res(resources)
    cb = lib.mrt_submit_batch_res(_get_queue(), c_ops, nops, c_res, nres)
    if not cb:
        raise RuntimeError("Metal batch submit failed: " + (lib.mrt_error() or b"").decode())
    return int(cb)


class PreparedResDispatch:
    """Pre-packed ctypes dispatch handle for repeated buffer-only launches with zero per-call allocation."""

    __slots__ = (
        "_lib", "_queue", "_pipe", "_blocks", "_tpb",
        "_c_bufs", "_c_idxs", "_c_offs", "_nbufs", "_c_res", "_nres",
        "_arrays", "_resources",
    )

    def __init__(self, kernel: "MetalKernel", blocks: int, tpb: int, arrays, resources=None):
        self._pipe = kernel._compile()
        self._lib = _get_lib()
        self._queue = _get_queue()
        self._blocks = int(blocks)
        self._tpb = int(tpb)
        self._arrays = tuple(arrays)
        self._resources = tuple(resources) if resources is not None else None
        self._c_bufs, self._c_idxs, self._c_offs, self._nbufs = _pack_bufs(self._arrays)
        self._c_res, self._nres = _pack_res(self._resources)

    def update_resources(self, resources) -> None:
        self._resources = tuple(resources) if resources is not None else None
        self._c_res, self._nres = _pack_res(self._resources)

    def submit(self) -> int:
        cb = self._lib.mrt_submit_res(
            self._queue, self._pipe, self._blocks, self._tpb,
            self._c_bufs, self._c_idxs, self._c_offs, self._nbufs,
            self._c_res, self._nres,
            None, None, None, 0,
        )
        if not cb:
            raise RuntimeError("Metal submit failed: " + (self._lib.mrt_error() or b"").decode())
        return int(cb)

    def dispatch(self) -> float | None:
        return wait_cb(self.submit())


# ---------------------------------------------------------------------------
# MetalKernel
# ---------------------------------------------------------------------------

class MetalKernel:
    """A compiled Metal compute kernel.  Usage: kernel[blocks, tpb](*args)."""

    def __init__(self, msl_src: str, fn_name: str, sig: list[SigEntry],
                 default_fc: tuple[tuple[int, int], ...] | None = None,
                 fc: tuple[tuple[int, int], ...] | None = None,
                 function_constants: tuple[tuple[int, int], ...] | None = None,
                 tg_mult_of_tew: bool = False):
        self._src            = msl_src
        self._fn_name        = fn_name
        self._sig            = sig
        eff_fc = fc if fc is not None else (function_constants if function_constants is not None else default_fc)
        self._default_fc     = tuple((int(i), int(v)) for i, v in eff_fc) if eff_fc else None
        self._tg_mult_of_tew = bool(tg_mult_of_tew)
        self._pipe: int | None = None
        self._fc_pipes: dict = {}

        # Pre-analyze signature once so hot launches avoid per-arg kind dispatch and index array allocation
        self._sig_len = len(sig)
        arr_pos = []
        bytes_positions = []
        has_scalars = False
        for pos, entry in enumerate(sig):
            kind = entry[1]
            if kind == "array":
                arr_pos.append(pos)
            elif kind == "bytes":
                bytes_positions.append(pos)
            else:
                has_scalars = True
        self._sig_fast = (not has_scalars) and (len(bytes_positions) <= 1)
        self._arr_pos = tuple(arr_pos)
        self._nbufs = len(arr_pos)
        self._bytes_pos = bytes_positions[0] if len(bytes_positions) == 1 else -1
        if self._nbufs <= 32 and self._arr_pos == tuple(range(self._nbufs)):
            self._c_arr_idxs = _SEQ_INT_32
        else:
            self._c_arr_idxs = _arr_type(_INT_TYPES, ctypes.c_int, self._nbufs)(*self._arr_pos)
        self._c_bufs_t = _arr_type(_VOID_P_TYPES, ctypes.c_void_p, self._nbufs)
        self._c_offs_sz_t = _arr_type(_SIZE_T_TYPES, ctypes.c_size_t, self._nbufs)
        self._c_offs_l_t = _arr_type(_LONG_TYPES, ctypes.c_long, self._nbufs)

    def _pack_fast(self, args, size_t_offs: bool = False):
        if len(args) != self._sig_len:
            raise TypeError(f"expected {self._sig_len} args, got {len(args)}")
        c_bufs = self._c_bufs_t()
        has_off = False
        for j, pos in enumerate(self._arr_pos):
            a = args[pos]
            if type(a) is not MetalArray and not isinstance(a, MetalArray):
                raise TypeError(
                    f"arg {self._sig[pos][0]!r} (pos {pos}): expected MetalArray, got {type(a).__name__}"
                )
            c_bufs[j] = a._ptr
            if a._offset:
                has_off = True
        if has_off:
            ot = self._c_offs_sz_t if size_t_offs else self._c_offs_l_t
            c_boffs = ot(*(args[pos]._offset for pos in self._arr_pos))
        else:
            c_boffs = None
        bpos = self._bytes_pos
        if bpos >= 0:
            inline_ptr, inline_len, inline_keep = _as_inline_bytes(args[bpos])
        else:
            inline_ptr, inline_len, inline_keep = None, 0, None
        return c_bufs, self._c_arr_idxs, c_boffs, self._nbufs, inline_ptr, inline_len, bpos, inline_keep

    def _dispatch_fast(self, pipe: int, count: int, tpb: int, by_threads: bool, tg_bytes: int, args) -> None:
        _dispatch_stats.gpu_seconds = None
        if count <= 0:
            return
        lib = _get_lib()
        c_bufs, c_bidxs, c_boffs, nbufs, inline_ptr, inline_len, inline_idx, inline_keep = (
            self._pack_fast(args, size_t_offs=False)
        )
        gsec, gsec_ref = _get_gpu_sec_pair()
        rc = lib.mrt_dispatch_full(
            _get_queue(), pipe,
            count, tpb, 1 if by_threads else 0,
            c_bufs, c_bidxs, c_boffs, nbufs,
            None, 0,
            inline_ptr, inline_len, inline_idx,
            None, None, None, 0,
            tg_bytes,
            gsec_ref,
        )
        _ = (args, inline_keep)
        if rc:
            kind = "threads" if by_threads else "groups"
            raise RuntimeError(
                f"Metal dispatch failed for {pipe!r} "
                f"({kind}={count}, tpb={tpb}): " + lib.mrt_error().decode()
            )
        _dispatch_stats.gpu_seconds = gsec.value or None

    def _compile(self, fc: tuple[tuple[int, int], ...] | None = None) -> int:
        if fc is None:
            fc = self._default_fc
        if fc is None:
            if self._pipe is None:
                self._pipe = _get_pipeline(self._src, self._fn_name,
                                           tg_mult_of_tew=self._tg_mult_of_tew)
            return self._pipe
        pp = self._fc_pipes.get(fc)
        if pp is None:
            pp = _get_pipeline(self._src, self._fn_name, fc=fc,
                               tg_mult_of_tew=self._tg_mult_of_tew)
            self._fc_pipes[fc] = pp
        if fc == self._default_fc:
            self._pipe = pp
        return pp

    def pipeline(self, fc: tuple[tuple[int, int], ...] | None = None) -> int:
        return self._compile(fc=fc)

    @property
    def pipeline_info(self) -> dict:
        """Return limits reported by this kernel's compiled Metal pipeline."""
        return pipeline_info(self._compile())

    def specialize(self, fc: tuple[tuple[int, int], ...] | None,
                   blocks: int | None = None, tpb: int | None = None, *,
                   by_threads: bool = False,
                   resources: list[MetalArray] | None = None,
                   tg_bytes: int = 0):
        if blocks is None and tpb is None:
            return MetalKernel(self._src, self._fn_name, self._sig,
                               fc=fc, tg_mult_of_tew=self._tg_mult_of_tew)
        return _MetalLauncher(self._compile(fc), int(blocks), int(tpb), self._sig,
                              by_threads=by_threads, resources=resources, tg_bytes=tg_bytes,
                              _kernel=self)

    def dispatch_inline(self, blocks: int, tpb: int, arrays: list[MetalArray],
                        inline_bytes=None, inline_idx: int = -1,
                        fc: tuple[tuple[int, int], ...] | None = None,
                        tg_bytes: int = 0) -> None:
        """Dispatch with MetalArray buffers at indices 0..len(arrays)-1 and optional inline setBytes."""
        _dispatch_stats.gpu_seconds = None
        if blocks <= 0:
            return
        lib = _get_lib()
        pipe = self._compile(fc=fc)
        nbufs = len(arrays)
        c_bufs = _arr_type(_VOID_P_TYPES, ctypes.c_void_p, nbufs)(*(a._ptr for a in arrays))
        c_bidxs = _seq_int_arr(nbufs)
        c_boffs = None
        for a in arrays:
            if a._offset:
                c_boffs = _arr_type(_LONG_TYPES, ctypes.c_long, nbufs)(*(x._offset for x in arrays))
                break
        if inline_bytes is not None and inline_idx >= 0:
            ib_ptr, ib_len, ib_keep = _as_inline_bytes(inline_bytes)
        else:
            ib_ptr, ib_len, ib_keep = None, 0, None
        gsec, gsec_ref = _get_gpu_sec_pair()
        rc = lib.mrt_dispatch_full(
            _get_queue(), pipe, int(blocks), int(tpb), 0,
            c_bufs, c_bidxs, c_boffs, nbufs,
            None, 0,
            ib_ptr, ib_len, int(inline_idx),
            None, None, None, 0,
            int(tg_bytes),
            gsec_ref,
        )
        _ = (arrays, ib_keep)
        if rc:
            raise RuntimeError(
                f"Metal dispatch_inline failed for {self._fn_name!r} "
                f"(groups={blocks}, tpb={tpb}): " + (lib.mrt_error() or b"").decode()
            )
        _dispatch_stats.gpu_seconds = gsec.value or None

    def dispatch_threads(self, total_threads: int, tpb: int,
                         fc: tuple[tuple[int, int], ...] | None = None,
                         resources: list[MetalArray] | None = None) -> _MetalLauncher:
        return _MetalLauncher(self._compile(fc), int(total_threads), int(tpb), self._sig,
                              by_threads=True, resources=resources, _kernel=self)

    def dispatch_res(self, blocks: int, tpb: int, resources: list[MetalArray],
                     fc: tuple[tuple[int, int], ...] | None = None) -> _MetalLauncher:
        return _MetalLauncher(self._compile(fc), int(blocks), int(tpb), self._sig,
                              by_threads=False, resources=resources, _kernel=self)

    def dispatch_slices(self, tpb: int, arrays: list[tuple[int, MetalArray]],
                        kt_buf: MetalArray, kt_idx: int, slice_idx: int,
                        kt_offsets: np.ndarray, slice_offs: np.ndarray, slice_counts: np.ndarray,
                        concurrent: bool = True, inline_bytes=None, inline_idx: int = -1,
                        repeat: int = 1):
        """Dispatch multiple parameter-set slices inside one Metal command encoder."""
        _dispatch_stats.gpu_seconds = None
        pipe = self._compile()
        lib = _get_lib()
        nbufs = len(arrays)
        c_bufs = _arr_type(_VOID_P_TYPES, ctypes.c_void_p, nbufs)(*(arr._ptr for _idx, arr in arrays))
        c_bidxs = _arr_type(_INT_TYPES, ctypes.c_int, nbufs)(*(int(idx) for idx, _arr in arrays))
        if inline_bytes is not None and inline_idx >= 0:
            ib_ptr, ib_len, ib_keep = _as_inline_bytes(inline_bytes)
        else:
            ib_ptr, ib_len, ib_keep = None, 0, None
        ko = kt_offsets if (isinstance(kt_offsets, np.ndarray) and kt_offsets.dtype == np.int64 and kt_offsets.flags.c_contiguous) else np.ascontiguousarray(kt_offsets, dtype=np.int64)
        so = slice_offs if (isinstance(slice_offs, np.ndarray) and slice_offs.dtype == np.int64 and slice_offs.flags.c_contiguous) else np.ascontiguousarray(slice_offs, dtype=np.int64)
        sc = slice_counts if (isinstance(slice_counts, np.ndarray) and slice_counts.dtype == np.int64 and slice_counts.flags.c_contiguous) else np.ascontiguousarray(slice_counts, dtype=np.int64)
        nslices = len(sc)
        gsec, gsec_ref = _get_gpu_sec_pair()
        rc = lib.mrt_dispatch_slices(
            _get_queue(), pipe, int(tpb),
            c_bufs, c_bidxs, nbufs,
            ib_ptr, ib_len, int(inline_idx),
            kt_buf._ptr, int(kt_idx), int(slice_idx),
            ko.ctypes.data_as(ctypes.POINTER(ctypes.c_long)),
            so.ctypes.data_as(ctypes.POINTER(ctypes.c_long)),
            sc.ctypes.data_as(ctypes.POINTER(ctypes.c_long)),
            nslices, 1 if concurrent else 0,
            int(repeat), gsec_ref,
        )
        _ = (arrays, ib_keep)
        if rc:
            raise RuntimeError(
                f"Metal slice dispatch failed for {self._fn_name!r} "
                f"(nslices={nslices}, tpb={tpb}): " + lib.mrt_error().decode()
            )
        _dispatch_stats.gpu_seconds = gsec.value or None

    def __getitem__(self, idx) -> _MetalLauncher:
        blocks, tpb = idx
        return _MetalLauncher(self._compile(), int(blocks), int(tpb), self._sig, _kernel=self)


# ---------------------------------------------------------------------------
# jit marker (mirrors cuda.jit)
# ---------------------------------------------------------------------------

class MetalDevFn:
    """Marker for a device function to be transpiled into MSL.

    `fn`  is the original Python function.
    `src` is its source text (set by make_walker/make_fval for exec-compiled fns).
    """

    def __init__(self, fn, src: str | None = None):
        self.fn  = fn
        self.src = src or getattr(fn, "__ezg_src__", None)
        self.env = getattr(fn, "__ezg_env__", None) or {}
        self.__name__ = getattr(fn, "__name__", "<MetalDevFn>")

    @property
    def constants(self) -> dict:
        """The values in the environment that are not the device functions themselves."""
        return {k: v for k, v in self.env.items() if k not in ("init", "walk", "walker", "fval")}

    def __call__(self, *args, **kwargs):
        return self.fn(*args, **kwargs)


# ---------------------------------------------------------------------------
# Public API shims
# ---------------------------------------------------------------------------

def is_available() -> bool:
    try:
        _get_device()
        return True
    except Exception:
        return False


def device_name() -> str:
    try:
        return _get_lib().mrt_device_name().decode()
    except Exception:
        return "unknown"


def device_info() -> dict:
    """Return Metal device memory limits and this runtime's live buffer bytes."""
    lib = _get_lib()
    _get_device()
    return {
        "name": device_name(),
        "recommended_max_working_set_size": int(lib.mrt_device_recommended_max_working_set_size()),
        "current_allocated_size": int(lib.mrt_device_current_allocated_size()),
        "live_buffer_bytes": int(lib.mrt_live_buffer_bytes()),
    }


def release_pool() -> None:
    """Release all cached MTLBuffers held by the Metal runtime buffer pool."""
    if _lib is None:
        return
    _lib.mrt_pool_clear()


def ezg_metal_pool_clear() -> None:
    """Alias for release_pool() matching the C symbol ezg_metal_pool_clear."""
    release_pool()


def pool_stats() -> dict:
    """Return current Metal buffer pool occupancy, hit/miss/eviction counts, and byte budgets."""
    lib = _get_lib()
    b = ctypes.c_uint64(0)
    c = ctypes.c_uint64(0)
    h = ctypes.c_uint64(0)
    m = ctypes.c_uint64(0)
    e = ctypes.c_uint64(0)
    mb = ctypes.c_uint64(0)
    ms = ctypes.c_uint64(0)
    lib.mrt_pool_stats(
        ctypes.byref(b), ctypes.byref(c), ctypes.byref(h), ctypes.byref(m),
        ctypes.byref(e), ctypes.byref(mb), ctypes.byref(ms),
    )
    return {
        "pooled_bytes": int(b.value),
        "pooled_count": int(c.value),
        "hits": int(h.value),
        "misses": int(m.value),
        "evictions": int(e.value),
        "max_bytes": int(mb.value),
        "max_single_bytes": int(ms.value),
    }


def configure_pool(max_bytes: int, max_single_bytes: int | None = None) -> None:
    """Update the Metal buffer pool hard byte limits (evicting any excess immediately)."""
    lib = _get_lib()
    max_b = max(int(max_bytes), 0)
    max_s = max_b if max_single_bytes is None else max(int(max_single_bytes), 0)
    lib.mrt_pool_configure(ctypes.c_uint64(max_b), ctypes.c_uint64(max_s))


def pipeline_info(pipe: int) -> dict:
    """Return execution limits for one compiled compute pipeline."""
    lib = _get_lib()
    return {
        "thread_execution_width": int(lib.mrt_pipeline_thread_execution_width(pipe)),
        "max_total_threads_per_threadgroup": int(lib.mrt_pipeline_max_total_threads_per_threadgroup(pipe)),
        "static_threadgroup_memory_length": int(lib.mrt_pipeline_static_threadgroup_memory_length(pipe)),
    }


def last_dispatch_gpu_seconds() -> float | None:
    """The calling thread's last GPU duration in seconds, or None if unavailable."""
    return getattr(_dispatch_stats, "gpu_seconds", None)


def to_device(arr: np.ndarray, storage_mode: int = STORAGE_SHARED) -> MetalArray:
    arr = np.ascontiguousarray(arr)
    return MetalArray(arr.shape, arr.dtype, src=arr, storage_mode=storage_mode)


def device_array(shape, dtype, storage_mode: int = STORAGE_SHARED,
                 zero: bool = True, zero_init: bool | None = None) -> MetalArray:
    return MetalArray(shape, dtype, storage_mode=storage_mode, zero=zero, zero_init=zero_init)


def synchronize():
    pass   # dispatch is synchronous; nothing to do


class _CtxInfo:
    def get_memory_info(self):
        try:
            info = device_info()
            rec = int(info.get("recommended_max_working_set_size", 0))
            if rec > 0:
                used = max(int(info.get("current_allocated_size", 0)),
                           int(info.get("live_buffer_bytes", 0)))
                return max(rec - used, 0), rec
        except Exception:
            pass
        try:
            import psutil
            vm = psutil.virtual_memory()
            return vm.available // 2, vm.total
        except Exception:
            return 2 * 2**30, 8 * 2**30


def current_context():
    return _CtxInfo()
