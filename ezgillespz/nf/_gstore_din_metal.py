"""Apple Metal backend for exact online Dynamic Influence Networks (DIN) on `ezgillespz.nf.gstore`.

Builds on `_gstore_metal.emit_msl` (COOP=0, non-compact) by injecting `F64_MATH_MSL`
(`f64_from_u64`, `f64_sub`, `f64_div`, `f64_add`, `f64_neg`) for 0-ULP bit-exact
IEEE-754 float64 DIN accumulation matching CPU and CUDA across all three DIN measures
(`relative`, `flux`, `bounded`).
"""

from __future__ import annotations

import threading

from ezgillespz import _metal
from ezgillespz.nf import _f64_msl
from ezgillespz.nf import _gstore_metal as _gm

_WALK_DIN_SIG = [
    ("state",      "array", "uchar", "B"),
    ("tbl",        "array", "uchar", "B"),
    ("prm",        "array", "uchar", "B"),
    ("pre",        "array", "ulong", "Q"),
    ("n_fired",    "array", "long",  "q"),
    ("n_activate", "array", "long",  "q"),
    ("din",        "array", "ulong", "Q"),
    ("din_abs",    "array", "ulong", "Q"),
    ("din_prm",    "array", "ulong", "Q"),
]

_DIN_KERNELS: dict = {}
_DIN_SPEC_CACHE: dict = {}
_DIN_LOCK = threading.Lock()


def emit_din_msl(bud: int, jmax: int) -> str:
    """Emit MSL for `k_init` and `k_walk_din` (bit-exact DIN accumulation)."""
    src = _gm.emit_msl((0, 0, 0, 0, 0), bud, jmax, compact=0, lanes=1)

    anchor_math = "static inline bool f64_ge(f64_t a, f64_t b) { return f64_le(b, a); }"
    assert anchor_math in src, "F64_CLOCK_MSL anchor not found"
    src = src.replace(anchor_math, anchor_math + "\n" + _f64_msl.F64_MATH_MSL, 1)

    old_sig = (
        "kernel void k_walk(\n"
        "    device uchar* state [[buffer(0)]],\n"
        "    constant uchar* tbl [[buffer(1)]],\n"
        "    constant GStoreParams& prm [[buffer(2)]],\n"
        "#if HAS_PARAMS\n"                              # gstore_params' table: never present here (params=0),
        "    const device uchar* ptbl [[buffer(3)]],\n"   # and this kernel uses buffer 3 itself
        "#endif\n"
        "    uint gid [[thread_position_in_grid]])"
    )
    new_sig = (
        "kernel void k_walk_din(\n"
        "    device uchar* state [[buffer(0)]],\n"
        "    constant uchar* tbl [[buffer(1)]],\n"
        "    constant GStoreParams& prm [[buffer(2)]],\n"
        "    device ulong* pre [[buffer(3)]],\n"
        "    device long* n_fired [[buffer(4)]],\n"
        "    device long* n_activate [[buffer(5)]],\n"
        "    device ulong* din [[buffer(6)]],\n"
        "    device ulong* din_abs [[buffer(7)]],\n"
        "    constant ulong* din_prm [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]])"
    )
    assert old_sig in src, "k_walk signature not found in COOP=0 MSL"
    src = src.replace(old_sig, new_sig, 1)

    old_rsel = (
        "        if (R_KIND_PTR[r] == 1) {\n"
        "            int p = R_PAT_PTR[r * 2];\n"
        "            ulong n = (ulong)(long)NIMG[p];"
    )
    new_rsel = (
        "        {\n"
        "            long pre_off = (long)i * (long)R;\n"
        "            for (int q = 0; q < R; ++q) {\n"
        "                pre[pre_off + (long)q] = CUM[q];\n"
        "            }\n"
        "        }\n"
        "        if (R_KIND_PTR[r] == 1) {\n"
        "            int p = R_PAT_PTR[r * 2];\n"
        "            ulong n = (ulong)(long)NIMG[p];"
    )
    assert old_rsel in src, "rule selection block not found in COOP=0 MSL"
    src = src.replace(old_rsel, new_rsel, 1)

    old_tail = (
        "        if (tail_update(ctx, i, r, nd, nt) != 0) {\n"
        "            ev = OVERFLOW_FLAG;\n"
        "            break;\n"
        "        }\n"
        "        ev += 1L;"
    )
    new_tail = (
        "        if (tail_update(ctx, i, r, nd, nt) != 0) {\n"
        "            ev = OVERFLOW_FLAG;\n"
        "            break;\n"
        "        }\n"
        "        {\n"
        "            long mode = (long)din_prm[0];\n"
        "            long roff = (long)i * (long)R;\n"
        "            n_fired[roff + (long)r] += 1L;\n"
        "            long dbase = ((long)i * (long)R + (long)r) * (long)R;\n"
        "            for (int r2 = 0; r2 < R; ++r2) {\n"
        "                ulong pre_u = pre[roff + (long)r2];\n"
        "                ulong post_u = CUM[r2];\n"
        "                if (post_u != pre_u) {\n"
        "                    long idx = dbase + (long)r2;\n"
        "                    if (pre_u == 0UL) {\n"
        "                        n_activate[idx] += 1L;\n"
        "                    }\n"
        "                    f64_t a_pre = f64_from_u64(pre_u);\n"
        "                    f64_t a_post = f64_from_u64(post_u);\n"
        "                    f64_t da = f64_sub(a_post, a_pre);\n"
        "                    if (mode == 0L) {\n"
        "                        if (pre_u != 0UL) {\n"
        "                            f64_t rel = f64_div(da, a_pre);\n"
        "                            din[idx] = f64_add(din[idx], rel);\n"
        "                            f64_t abs_rel = (post_u > pre_u) ? rel : f64_neg(rel);\n"
        "                            din_abs[idx] = f64_add(din_abs[idx], abs_rel);\n"
        "                        }\n"
        "                    } else if (mode == 1L) {\n"
        "                        din[idx] = f64_add(din[idx], da);\n"
        "                        f64_t abs_da = (post_u > pre_u) ? da : f64_neg(da);\n"
        "                        din_abs[idx] = f64_add(din_abs[idx], abs_da);\n"
        "                    } else {\n"
        "                        f64_t denom = (post_u > pre_u) ? a_post : a_pre;\n"
        "                        f64_t rel = f64_div(da, denom);\n"
        "                        din[idx] = f64_add(din[idx], rel);\n"
        "                        f64_t abs_rel = (post_u > pre_u) ? rel : f64_neg(rel);\n"
        "                        din_abs[idx] = f64_add(din_abs[idx], abs_rel);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        ev += 1L;"
    )
    assert old_tail in src, "tail_update block not found in COOP=0 MSL"
    src = src.replace(old_tail, new_tail, 1)
    return src


def metal_din_kernels(bud: int, jmax: int, gm=None):
    """Compile and cache `(k_init, k_walk_din)` specialized for `gm`."""
    base_key = (int(bud), int(jmax))
    base = _DIN_KERNELS.get(base_key)
    if base is None:
        with _DIN_LOCK:
            base = _DIN_KERNELS.get(base_key)
            if base is None:
                src = emit_din_msl(base_key[0], base_key[1])
                k_init = _metal.MetalKernel(src, "k_init", _gm._INIT_SIG)
                k_walk = _metal.MetalKernel(src, "k_walk_din", _WALK_DIN_SIG)
                base = (k_init, k_walk)
                _DIN_KERNELS[base_key] = base

    k_init_b, k_walk_b = base
    if gm is None:
        fc = ((0, 0), (1, 0), (2, 0), (3, 0), (4, 1))
    else:
        fc_nc = int(gm.NC) if 1 <= int(gm.NC) <= 8 else 0
        fc_p = int(gm.P) if 1 <= int(gm.P) <= 8 else 0
        fc_r = int(gm.R) if 1 <= int(gm.R) <= 8 else 0
        fc_nb = int(gm.NB) if 1 <= int(gm.NB) <= 4 else 0
        fc_ctx = 1 if int(gm.tab["x_ptr"][-1]) > 0 else 0
        fc = ((0, fc_nc), (1, fc_p), (2, fc_r), (3, fc_nb), (4, fc_ctx))

    spec_key = (base_key, fc)
    spec = _DIN_SPEC_CACHE.get(spec_key)
    if spec is None:
        with _DIN_LOCK:
            spec = _DIN_SPEC_CACHE.get(spec_key)
            if spec is None:
                spec = (k_init_b.specialize(fc), k_walk_b.specialize(fc))
                _DIN_SPEC_CACHE[spec_key] = spec
    return spec
