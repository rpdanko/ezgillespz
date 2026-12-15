"""Small LLVM intrinsics used by Numba CPU kernels.

These keep exact integer SSA arithmetic while letting LLVM select the native
high-half multiply instruction (MULX/MUL on x86-64, UMULH on AArch64) and the
population-count instruction.

Kernels take them through cpu_intrinsics(), which compiles each one once and
checks it against the portable helper (species_kernel._mulhi, _popc) on edge
cases and random inputs; one that fails to build or to agree is replaced by the
portable helper, so a Numba/llvmlite version these were not written against
costs speed, never correctness. EZG_NATIVE=0 uses the portable helpers.
"""
import os

import numpy as np

try:
    from numba import types
    from numba.extending import intrinsic
    from llvmlite import ir
except Exception:                                   # pragma: no cover - depends on the installation
    intrinsic = None

if intrinsic is not None:
    @intrinsic
    def umul64hi(typingctx, a, b):
        if not isinstance(a, types.Integer) or not isinstance(b, types.Integer):
            return None
        sig = types.uint64(a, b)

        def codegen(context, builder, signature, args):
            av, bv = args
            i64, i128 = ir.IntType(64), ir.IntType(128)
            # Inputs are uint64 in the SSA kernels.  Zero-extension makes the
            # unsigned semantics explicit even if a caller's Numba type is signed.
            if av.type != i64:
                av = builder.zext(av, i64)
            if bv.type != i64:
                bv = builder.zext(bv, i64)
            prod = builder.mul(builder.zext(av, i128), builder.zext(bv, i128))
            hi = builder.lshr(prod, ir.Constant(i128, 64))
            return builder.trunc(hi, i64)

        return sig, codegen

    @intrinsic
    def popcount64(typingctx, x):
        if not isinstance(x, types.Integer):
            return None
        sig = types.uint64(x)

        def codegen(context, builder, signature, args):
            v = args[0]
            i64 = ir.IntType(64)
            if v.type != i64:
                v = builder.zext(v, i64)
            fn = builder.module.declare_intrinsic("llvm.ctpop", [i64])
            return builder.call(fn, [v])

        return sig, codegen
else:                                               # pragma: no cover
    umul64hi = popcount64 = None

ENABLED = os.environ.get("EZG_NATIVE", "1").strip().lower() not in ("0", "off", "no", "false")
_CHECKED = None


def _agrees(fn, ref, nargs):
    import numba as nb
    edge = np.array([0, 1, 2, 3, (1 << 32) - 1, 1 << 32, (1 << 32) + 1, (1 << 63) - 1, 1 << 63, (1 << 64) - 1],
                    dtype=np.uint64)
    rng = np.random.default_rng(12345)
    rnd = rng.integers(0, np.iinfo(np.uint64).max, 4000, dtype=np.uint64, endpoint=True)
    rnd >>= rng.integers(0, 64, 4000).astype(np.uint64)                    # every magnitude
    a = np.concatenate([np.repeat(edge, len(edge)), rnd])
    b = np.concatenate([np.tile(edge, len(edge)), rnd[::-1].copy()])
    if nargs == 1:
        def body(a, b, out):
            for i in range(a.shape[0]):
                out[i] = fn(a[i])
    else:
        def body(a, b, out):
            for i in range(a.shape[0]):
                out[i] = fn(a[i], b[i])
    out = np.zeros(len(a), np.uint64)
    nb.njit(body)(a, b, out)
    want = np.array([ref(*((int(x),) if nargs == 1 else (int(x), int(y)))) for x, y in zip(a, b)], dtype=np.uint64)
    return bool(np.array_equal(out, want))


def cpu_intrinsics():
    """(popc, mulhi) for the CPU kernel builders: popcount64 and umul64hi where they compile and agree with the
    portable helpers, None (= "use the portable helper") otherwise. Checked once per process."""
    global _CHECKED
    if _CHECKED is None:
        got = [None, None]
        if ENABLED:
            for slot, fn, ref, k in ((0, popcount64, lambda x: bin(x).count("1"), 1),
                                     (1, umul64hi, lambda x, y: (x * y) >> 64, 2)):
                try:
                    if fn is not None and _agrees(fn, ref, k):
                        got[slot] = fn
                except Exception:
                    pass
        _CHECKED = tuple(got)
    return _CHECKED
