"""The network-free engine on an AMD GPU: the calls LazyGpuEngine's Metal path makes, on HIP.

`lazy_model.LazyGpuEngine._segment_metal` and the kernels of `_metal_nf` are written for Metal's shared memory, where a
host view of a buffer is the buffer. This module gives that code the same calls on a card with its own memory:
  - `Array`: device memory, and a host copy once the host has asked for a view;
  - `kernel(k)`: a `_metal_nf` kernel converted to HIP C++ (`_hip_msl`), compiled per set of function constants;
  - `submit_res` / `submit_batch_res` / `PreparedResDispatch` / `wait_cb`: launches.
The graph store's engines (gstore, din, trace) use it the same way, through `dispatch_batch`.
So Metal and HIP run one host path and one kernel source, and GPU = CPU walker for walker (tests/test_hip_nf.py).

What is copied, and when. Up, at a submit: what the host wrote since the last one, of the arrays that submit uses. The
host says so: `rows_to_write(r0, r1)` (a table's new tail), `slots_to_write(idx)` (patched hash slots, sent as index and
row pairs that a small kernel writes in place), `wrote(array)` (a view it kept), or `_mapped_view()` (a view it may
write: the whole array). Down, at the wait: the arrays the kernels may write, if they have a host copy: those marked
`eager` at once, the others when the host next asks for them. The dictionary of a large model grows at every launch and
is hundreds of MB, so sending only the new rows is what makes the engine worth running on such a card.

A write that is not declared would leave the GPU with old data. EZG_HIP_VERIFY=1 looks for that: at every submit each
array that is thought equal on both sides is compared, and a host copy that is out of date is filled with a pattern
that must still be there when it is refreshed (slow; the tests run with it).
"""
import os
import re
import time

import numpy as np

from .._hip_msl import WAVE_FLAGS, msl_kernel_to_hip, require_wave32, writable_buffers

STORAGE_PRIVATE = 2                    # _metal's value: device only, never a host view

VERIFY = os.environ.get("EZG_HIP_VERIFY", "0") not in ("0", "")
POISON = 0xA5
MERGE_BYTES = 256 * 1024               # written rows closer than this go up in one copy (a copy costs ~10 us)
MAX_RUNS = 4096                        # more pieces than this: the whole array
SCATTER_MAX = 0.25                     # patched slots above this share of the table go up as rows, not by the kernel

STATS = {"launches": 0, "up_bytes": 0, "down_bytes": 0, "whole": 0, "partial": 0, "scatters": 0, "deferred": 0,
         "compared": 0}
SOURCES = []                           # every HIP source compiled here (tests audit them)

_BE = None
_MODULES = {}                          # (arch, HIP source) -> (module, {kernel name: function})
_KERNELS = {}                          # (Metal source, kernel name, constants) -> Kernel


def _backend():
    global _BE
    if _BE is None:
        from .._hip import HipBackend
        _BE = HipBackend()
    return _BE


def check_device(what="the network-free GPU engine"):
    """Raise unless there is an AMD GPU that can run these kernels."""
    from .._backend import no_gpu_error
    from .._hip import HipBackend
    if not HipBackend.is_available():
        raise no_gpu_error()
    require_wave32(_backend().arch, what)


# ------------------------------------------------------------------------------------------------- arrays
class Array:
    """Device memory with an optional host copy; the members of _metal.MetalArray that the nf host code uses."""

    def __init__(self, shape, dtype, zero=True, storage_mode=0):
        self.shape = (int(shape),) if np.isscalar(shape) else tuple(int(v) for v in shape)
        self.dtype = np.dtype(dtype)
        self.size = int(np.prod(self.shape))
        self.nbytes = self.size * self.dtype.itemsize
        self.private = storage_mode == STORAGE_PRIVATE
        self.eager = False                 # copy back at every wait, for a host that reads a view it kept
        self._rt = _backend().rt
        self._buf = self._rt.empty((max(self.nbytes, 1),), np.uint8)
        self._host = None
        self._whole = False                # the host wrote anywhere
        self._runs, self._idx = [], []     # ... or these row ranges / these rows
        self._stale = False                # the device's copy is newer than the host's
        self._busy = False                 # a launch that has not been waited for may write it
        self._blank = True                 # nothing was ever written to the device's memory
        if zero:
            self.zero()

    @property
    def gpu_address(self):
        return int(self._buf.ptr.value)

    def __len__(self):
        return self.shape[0]

    # -- the host's side
    def _settle(self):
        """Wait for a launch that was given up on (an error between submit and wait) before touching the memory."""
        if self._busy:
            self._rt.sync()
            self._busy = False

    def _clean(self):
        self._whole, self._runs, self._idx = False, [], []

    def _view(self):
        """The host copy, up to date."""
        if self.private:
            raise RuntimeError("no host view of a device-only array")
        if self._host is None:
            self._host = self._rt.host_array(self.shape, self.dtype)
            self._stale = VERIFY or not self._blank      # verify compares whole arrays: start equal, garbage included
            if VERIFY:
                self._host.view(np.uint8).reshape(-1)[:] = POISON
        if self._stale:
            self._settle()
            if VERIFY and not (self._host.view(np.uint8).reshape(-1) == POISON).all():
                raise RuntimeError("EZG_HIP_VERIFY: the host wrote an out-of-date copy of %r" % self)
            self._down()
        return self._host

    def _mapped_view(self):
        """The host copy, to read or write: all of it goes up at the next submit."""
        v = self._view()
        self._whole = True
        return v

    def rows_to_write(self, r0, r1):
        v = self._view()
        self._runs.append((int(r0), int(r1)))
        return v[r0:r1]

    def slots_to_write(self, idx):
        v = self._view()
        self._idx.append(np.array(idx, np.int64))
        return v

    def zero(self):
        self._settle()
        self._rt.zero(self._buf)
        self._blank = False
        if self._host is not None:
            self._host.fill(0)
        self._stale = False
        self._clean()

    def copy_from(self, arr):
        a = np.ascontiguousarray(arr, self.dtype)
        if a.nbytes != self.nbytes:
            raise ValueError("expected %d bytes, got %d" % (self.nbytes, a.nbytes))
        if self._host is not None:                       # up at the next submit, with whatever the host writes on top
            self._host[...] = a.reshape(self.shape)
            self._stale, self._whole = False, True
        elif self.nbytes:
            self._settle()
            self._rt.upload(self._buf, 0, a.ctypes.data, self.nbytes)
            self._blank = False
            STATS["up_bytes"] += self.nbytes

    def copy_to_host(self):
        if self._host is not None:
            return self._view().copy()
        self._settle()
        out = np.empty(self.shape, self.dtype)
        self._rt.download(self._buf, out.ctypes.data, self.nbytes)
        STATS["down_bytes"] += self.nbytes
        return out

    def release(self):
        if self._buf is not None:
            self._settle()
            self._buf.free()
            self._buf = self._host = None                # page-locked memory goes with the host's last view of it
            self._clean()

    def __del__(self):
        try:
            self.release()
        except Exception:
            pass

    def __repr__(self):
        return "nf._hip_nf.Array(%s, %s)" % (self.shape, self.dtype)

    # -- copies
    def _down(self):
        if self.nbytes:
            self._rt.download(self._buf, self._host.ctypes.data, self.nbytes)
            STATS["down_bytes"] += self.nbytes
        self._stale = False

    def _pieces(self):
        """Row ranges to send, near ones joined; None: the whole array."""
        if self._whole:
            return None
        n, rb = self.shape[0], self.nbytes // max(self.shape[0], 1)
        gap = MERGE_BYTES // max(rb, 1)
        out = []
        for r0, r1 in sorted(self._runs):
            if r1 <= r0:
                continue
            if r0 < 0 or r1 > n:
                raise IndexError("rows %d..%d of %r" % (r0, r1, self))
            if out and r0 <= out[-1][1] + gap:
                out[-1][1] = max(out[-1][1], r1)
            else:
                out.append([r0, r1])
        return out if len(out) <= MAX_RUNS else None

    def _sync_up(self):
        """Send what the host wrote."""
        if self._host is None or self._stale or not self.nbytes:
            return
        if self._whole or self._runs or self._idx:
            self._settle()
            rows = None
            if self._idx and not self._whole:
                rows = np.unique(np.concatenate(self._idx))
                if len(rows) > SCATTER_MAX * self.shape[0] or (self.nbytes // self.shape[0]) % 4:
                    cut = np.flatnonzero(np.diff(rows) != 1) + 1
                    self._runs.extend((int(r[0]), int(r[-1]) + 1) for r in np.split(rows, cut) if len(r))
                    rows = None
            pieces = self._pieces()
            if pieces is None:
                self._rt.upload(self._buf, 0, self._host.ctypes.data, self.nbytes)
                STATS["whole"] += 1
                STATS["up_bytes"] += self.nbytes
            else:
                rb = self.nbytes // self.shape[0]
                for r0, r1 in pieces:
                    self._rt.upload(self._buf, r0 * rb, self._host.ctypes.data + r0 * rb, (r1 - r0) * rb)
                    STATS["up_bytes"] += (r1 - r0) * rb
                STATS["partial"] += bool(pieces)
                if rows is not None and len(rows):
                    _scatter(self, rows)
            self._clean()
        if VERIFY:
            dev = np.empty(self.shape, self.dtype)
            self._rt.download(self._buf, dev.ctypes.data, self.nbytes)
            STATS["compared"] += 1
            if not np.array_equal(dev.view(np.uint8), self._host.view(np.uint8)):
                raise RuntimeError("EZG_HIP_VERIFY: the GPU's copy of %r is not what the host wrote" % self)

    def _launched(self):
        """After the wait for a launch that may have written it."""
        self._busy = self._blank = False
        if self._host is None:
            return
        self._stale = True
        if self.eager:
            self._down()
            return
        STATS["deferred"] += 1
        if VERIFY:
            self._host.view(np.uint8).reshape(-1)[:] = POISON


def wrote(*arrays):
    """The host wrote these arrays through views it kept."""
    for a in arrays:
        a._stale, a._whole = False, True


def device_array(shape, dtype, zero=True, storage_mode=0):
    return Array(shape, dtype, zero=zero, storage_mode=storage_mode)


def to_device(arr):
    a = np.ascontiguousarray(arr)
    d = Array(a.shape, a.dtype, zero=False)
    d.copy_from(a)
    return d


SCATTER_SRC = r"""
extern "C" __global__ void ezg_scatter_rows(unsigned int* dst, const long long* idx, const unsigned int* rows,
                                            long long n, int w) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n * w) return;
    long long i = t / w;
    int k = (int)(t - i * w);
    dst[idx[i] * w + k] = rows[t];
}
"""
_STAGE = {}                            # the scatter kernel's index and row buffers, grown as needed


def _scatter(a, idx):
    """Write rows idx of a's host copy in place on the device. The launch is on the default stream, as every copy and
    every kernel here: a later copy into the staging buffers waits for it, and the next kernel runs after it."""
    n0 = a.shape[0]
    if idx[0] < 0 or idx[-1] >= n0:
        raise IndexError("slot %d of %r" % (idx[0] if idx[0] < 0 else idx[-1], a))
    rb = a.nbytes // n0
    rows = np.ascontiguousarray(a._host.reshape(n0, -1).view(np.uint8).reshape(n0, rb)[idx])
    rt = a._rt
    for key, arr in (("idx", idx), ("rows", rows)):
        d = _STAGE.get(key)
        if d is None or d.nbytes < arr.nbytes:
            if d is not None:
                rt.sync()
                d.free()
            d = _STAGE[key] = rt.empty((max(int(arr.nbytes * 1.5), 4096),), np.uint8)
        rt.upload(d, 0, arr.ctypes.data, arr.nbytes)
    n, w, tpb = len(idx), rb // 4, 256
    rt.launch(_function(SCATTER_SRC, "ezg_scatter_rows"), ((n * w + tpb - 1) // tpb,), (tpb,),
              [a._buf, _STAGE["idx"], _STAGE["rows"], np.int64(n), np.int32(w)])
    STATS["scatters"] += 1
    STATS["up_bytes"] += idx.nbytes + rows.nbytes


# ------------------------------------------------------------------------------------------------- kernels
def _function(src, name):
    be = _backend()
    hit = _MODULES.get((be.arch, src))
    if hit is None:
        mod = be.rt.compile(src, ["--offload-arch=" + be.arch] + WAVE_FLAGS, name="ezg_nf_%s.hip" % name)
        hit = _MODULES[be.arch, src] = (mod, {})
        SOURCES.append(src)
    mod, fns = hit
    if name not in fns:
        fns[name] = mod.function(name)
    return fns[name]


class Kernel:
    """A `_metal_nf` kernel on HIP, for one set of function constants; compiled at its first launch."""

    def __init__(self, src, name, sig, constants=()):
        self.msl, self.name, self.sig = src, name, sig
        self.constants = tuple((int(i), int(v)) for i, v in constants)
        self.writes = writable_buffers(src, name)
        self._fn = None

    def source(self):
        """Its HIP C++. Pure Python: runs without a GPU."""
        src, names = msl_kernel_to_hip(self.msl, self.constants, struct_buffers=True)
        if self.name not in names:
            raise KeyError("kernel %s is not in the source (%s)" % (self.name, names))
        return src

    def specialize(self, constants):
        key = (self.msl, self.name, tuple(constants))
        if key not in _KERNELS:
            _KERNELS[key] = Kernel(self.msl, self.name, self.sig, constants)
        return _KERNELS[key]

    def function(self):
        if self._fn is None:
            self._fn = _function(self.source(), self.name)
        return self._fn

    def pipeline(self):
        """What dispatch_batch's "pipe" takes: this kernel, compiled."""
        self.function()
        return self

    def __getitem__(self, grid):
        blocks, tpb = grid
        return lambda *arrays: wait_cb(submit_res(self, blocks, tpb, arrays))


def kernel(k):
    """The HIP kernel of a `_metal.MetalKernel` (which holds its Metal source, compiled only on a Mac), with the function
    constants it was specialised for."""
    key = (k._src, k._fn_name, tuple(k._default_fc or ()))
    if key not in _KERNELS:
        _KERNELS[key] = Kernel(k._src, k._fn_name, k._sig, key[2])
    return _KERNELS[key]


# ------------------------------------------------------------------------------------------------- launches
def submit_batch_res(ops, resources=()):
    """Launch (kernel, blocks, threads per block, arrays) in order, after sending what the host wrote to any array they
    use: the arguments, and `resources`, the tables the kernels reach through the pointer table. Returns what wait_cb
    takes."""
    ops = list(ops)
    fns = [k.function() for k, _b, _t, _a in ops]               # compile first: an error leaves nothing half launched
    seen, written = set(), {}
    for a in [a for op in ops for a in op[3] if a is not None] + [a for a in resources or () if a is not None]:
        if id(a) not in seen:
            seen.add(id(a))
            a._sync_up()
    rt = _backend().rt
    for fn, (k, blocks, tpb, arrays) in zip(fns, ops):
        if len(arrays) != len(k.sig) or any(a is None for a in arrays):
            raise TypeError("%s takes %d arrays" % (k.name, len(k.sig)))
        for i in k.writes:
            arrays[i]._busy = True
            written[id(arrays[i])] = arrays[i]
        if blocks > 0:
            rt.launch(fn, (int(blocks),), (int(tpb),), [a._buf for a in arrays])
            STATS["launches"] += 1
    return tuple(written.values())


def submit_res(k, blocks, tpb, arrays, resources=()):
    return submit_batch_res([(k, blocks, tpb, tuple(arrays))], resources)


def wait_cb(written):
    """Wait for the launches; no GPU time is reported (None)."""
    _backend().rt.sync()
    for a in written:
        a._launched()


def dispatch_batch(ops, single_encoder=True):
    """_metal.dispatch_batch for gstore's launches: {"pipe": kernel.pipeline(), "blocks", "tpb", "arrays", "repeat"} in
    order, then wait. No GPU time is reported (None)."""
    wait_cb(submit_batch_res([(op["pipe"], op["blocks"], op["tpb"], tuple(op["arrays"]))
                              for op in ops for _ in range(int(op.get("repeat", 1)))]))


class PreparedResDispatch:
    """The same launch again and again."""

    def __init__(self, k, blocks, tpb, arrays, resources=()):
        self.op, self.resources = (k, blocks, tpb, tuple(arrays)), resources

    def update_resources(self, resources):
        self.resources = resources

    def submit(self):
        return submit_batch_res([self.op], self.resources)
