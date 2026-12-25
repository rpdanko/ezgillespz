"""WarpLatticeEngine on an AMD GPU: the Metal warp kernel's source converted to HIP (`_hip_msl`), and its launches.

The kernel is `_metal_rdme.build_metal_warp_kernel`'s text (built, not compiled, without an Apple GPU), so Metal and HIP
run one kernel; the clock is a native double. GPU = CPU walker for walker, as on CUDA (tests/test_hip_rdme.py).
"""
import struct
import time

import numpy as np

from .. import species_kernel as sk

I32, I64, U64 = np.int32, np.int64, np.uint64


def warp_source(eng, cnt):
    """(HIP source, entry name) of the warp kernel of `eng` with counts `cnt`. Pure Python: runs without a GPU."""
    from .._hip_msl import msl_kernel_to_hip
    from ._metal_rdme import build_metal_warp_kernel
    if sk.CLOCK == "libm":
        raise NotImplementedError("the RDME warp engine on HIP has the integer clock only; unset RK_CLOCK=libm")
    src, names = msl_kernel_to_hip(build_metal_warp_kernel(eng, cnt)._src)
    return src, names[0]


def build(be, eng, cnt, cache):
    """The compiled kernel with its lattice tables on the device; `cache` keeps one per (source, tables)."""
    from .._hip_msl import WAVE_FLAGS, require_wave32
    require_wave32(be.arch, "the RDME warp engine")
    src, name = warp_source(eng, cnt)
    NB = np.ascontiguousarray(eng.NB, dtype=I32)
    DEG = np.ascontiguousarray(eng.DEG, dtype=I64 if eng.masked else I32)
    key = ("hip-lanes", be.arch, src, NB.tobytes(), DEG.tobytes())
    if key not in cache:
        mod = be.rt.compile(src, ["--offload-arch=" + be.arch] + WAVE_FLAGS, name="ezg_rdme_warp.hip")
        cache[key] = ("hip", be, mod, mod.function(name), be.rt.to_device(NB), be.rt.to_device(DEG))
    return cache[key]


def run_warp(eng, built, X, Sd, n, times, chunks):
    """(snapshots, events, largest totals, seeds, seconds); snapshots None if a 16-bit count would have overflowed."""
    _tag, be, _mod, fn, dNB, dDEG = built
    rt, V, S = be.rt, eng.lat.V, eng.S
    tpb = max(32, (int(eng.tpb) + 31) // 32 * 32)              # whole waves: a walker's group never spans two
    blocks = (eng.G * n + tpb - 1) // tpb
    buf = []

    def dev(a):
        buf.append(rt.to_device(a))
        return buf[-1]

    try:
        dXS, dS = dev(X), dev(np.asarray(Sd, U64))
        dEV, dMX, dFL = dev(np.zeros(n, I64)), dev(np.zeros(n, U64)), dev(np.zeros(n, I64))
        dTR = rt.empty((n, max(1, eng.ntr)), U64)              # written by the first launch (init = 1)
        buf.append(dTR)
        out, t_prev, sec, first = [], 0.0, 0.0, 1
        for t in times:
            span, t_prev = float(t) - t_prev, float(t)
            rt.sync()
            t0 = time.perf_counter()
            for _ in range(chunks):                            # struct RdmeWarpScl {ulong tau_bits; int init; uint nwalkers;}
                rt.launch(fn, (blocks,), (tpb,), [dXS, dTR, dS, dEV, dMX, dFL, dNB, dDEG,
                                                  struct.pack("<diI", span / chunks, first, n)])
                first = 0
            rt.sync()
            sec += time.perf_counter() - t0
            if dFL.get().any():
                return None, None, None, None, sec
            out.append(dXS.get().reshape(n, V, S).astype(I32))
        return out, dEV.get(), dMX.get(), dS.get(), sec
    finally:
        rt.sync()
        for d in buf:
            d.free()
