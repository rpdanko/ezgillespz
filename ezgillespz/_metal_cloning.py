"""Native Apple Metal kernels and batched runner for ezgillespz.cloning and ezgillespz.cloning_control.

All propagation kernels use exact 0-ULP Soft-FP64 clocks (F64_CLOCK_MSL) and exact IEEE-754 Soft-FP64
reweighting / dlog (F64_MATH_MSL, no FMA), and all 7 resampling/combine kernels run entirely on the GPU
in exact 64-bit integer arithmetic with batched single-encoder dispatch across cloning intervals.
"""
from __future__ import annotations

import struct
import time

import numpy as np

from . import _metal
from . import species_kernel as sk
from ._py2msl import agx_clock_msl_helpers, agx_nlog_msl_helpers
from .nf import _f64_msl

CH_M = 256  # threadgroup chunk size for Metal max-reduction and inclusive scan (exact & associative)
_BATCH_INTERVALS = 64  # intervals per command buffer batch

_RESAMPLE_CACHE: dict[str, tuple] = {}
_KERNEL_CACHE: dict[tuple, _metal.MetalKernel] = {}
_LN_BUF_CACHE: dict[int, _metal.MetalArray] = {}


def _f32_msl(val) -> str:
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return "as_type<float>(0x%08Xu)" % bits


def _f64_u64(val) -> int:
    return struct.unpack("<Q", struct.pack("<d", float(val)))[0]


def _get_ln_buf(LN: np.ndarray) -> _metal.MetalArray:
    key = id(LN)
    buf = _LN_BUF_CACHE.get(key)
    if buf is None:
        buf = _metal.to_device(np.ascontiguousarray(LN, dtype=np.int64))
        _LN_BUF_CACHE[key] = buf
    return buf


def _term_msl(model, q: int) -> str:
    parts, prev, m = ["%dUL" % int(model.K[q])], -1, 0
    for s in model.reactants[q]:
        m = m + 1 if s == prev else 0
        prev = s
        parts.append("(ulong)(long)x%d" % s if m == 0 else "((ulong)(long)x%d - %dUL)" % (s, m))
    return " * ".join(parts)


def _wait_dt_helper(invs_lit: str, fn_name: str = "_cl_wait_dt") -> list[str]:
    if sk.CLOCK != "libm":
        return [
            agx_nlog_msl_helpers(),
            f"static inline float {fn_name}(ulong z1, ulong tot) {{\n"
            "    float nlog_v = _nlog_rawE(z1 >> 40) * 9.313225746154785e-10f;\n"
            f"    return nlog_v / (_u64_to_f32_lt62(tot) * {invs_lit});\n"
            "}\n",
        ]
    return [
        f"static inline float {fn_name}(ulong z1, ulong tot) {{\n"
        "    float u = ((float)(z1 >> 40) + 0.5f) * 5.9604644775390625e-8f;\n"
        "    float nlog_v = -metal::log(u);\n"
        f"    return nlog_v / (_u64_to_f32_lt62(tot) * {invs_lit});\n"
        "}\n",
    ]


# ----------------------------------------------------------------------------- resampling & combine MSL
def _resample_msl(ETAB: np.ndarray, HINV: int, LN2_64: int) -> str:
    etab_str = ", ".join(f"{int(v)}UL" for v in ETAB)
    return f"""#include <metal_stdlib>
#pragma clang fp contract(off)
using namespace metal;

{_f64_msl.F64_CLOCK_MSL}
{_f64_msl.F64_MATH_MSL}

constant ulong _CL_ETAB[64] = {{{etab_str}}};
constant ulong _CL_HINV   = {int(HINV)}UL;
constant ulong _CL_LN2_64 = {int(LN2_64)}UL;
constant ulong _CL_ONE62  = (1UL << 62);
constant ulong _CL_MASK57 = ((1UL << 57) - 1UL);
constant ulong _CL_MASK51 = ((1UL << 51) - 1UL);
constant long  _CL_NEG    = -(1L << 62);
constant uint  _CL_CH     = {CH_M}U;

static inline ulong _cl_mulq62(ulong a, ulong b) {{
    return (metal::mulhi(a, b) << 2) | ((a * b) >> 62);
}}

static inline ulong _cl_round_shift(ulong m, long sh) {{
    if (sh > 63L) return 0UL;
    if (sh <= 0L) return m << (ulong)(-sh);
    return (m >> (ulong)sh) + ((m >> (ulong)(sh - 1L)) & 1UL);
}}

static inline ulong _cl_iexp(long d, long B, long dmax) {{
    if (d >= dmax) return 0UL;
    ulong q = metal::mulhi((ulong)d << 26, _CL_HINV);
    ulong n = q >> 57;
    ulong f = q & _CL_MASK57;
    ulong j = f >> 51;
    ulong g = f & _CL_MASK51;
    ulong t = metal::mulhi(g << 5, _CL_LN2_64);
    ulong a = _CL_ONE62 - t / 7UL;
    a = _CL_ONE62 - _cl_mulq62(t, a) / 6UL;
    a = _CL_ONE62 - _cl_mulq62(t, a) / 5UL;
    a = _CL_ONE62 - _cl_mulq62(t, a) / 4UL;
    a = _CL_ONE62 - _cl_mulq62(t, a) / 3UL;
    a = _CL_ONE62 - _cl_mulq62(t, a) / 2UL;
    ulong p = _CL_ONE62 - _cl_mulq62(t, a);
    ulong m = _cl_mulq62(_CL_ETAB[j], p);
    return _cl_round_shift(m, 62L - B + (long)n);
}}

static inline ulong _cl_div128(ulong hi, ulong lo, ulong N) {{
    ulong a = (hi << 32) | (lo >> 32);
    ulong q1 = a / N;
    ulong r1 = a - q1 * N;
    ulong b = (r1 << 32) | (lo & 0xFFFFFFFFUL);
    ulong q0 = b / N;
    return (q1 << 32) | q0;
}}

static inline ulong _cl_target(ulong j, ulong S, ulong z, ulong N) {{
    ulong lo = j * S;
    ulong hi = metal::mulhi(j, S);
    ulong lo2 = lo + metal::mulhi(z, S);
    if (lo2 < lo) hi += 1UL;
    return _cl_div128(hi, lo2, N);
}}

struct LogwScl {{
    ulong s_bits;
    uint Nc;
    uint nch;
}};

kernel void k_logw(
    const device long* SG [[buffer(0)]],
    device long* L [[buffer(1)]],
    device long* CMAX [[buffer(2)]],
    constant LogwScl& SC [[buffer(3)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {{
    threadgroup long sh[{CH_M}];
    uint r = b / SC.nch;
    uint ch = b - r * SC.nch;
    uint i = ch * _CL_CH + tid;
    long v = _CL_NEG;
    if (i < SC.Nc) {{
        ulong idx = (ulong)r * (ulong)SC.Nc + (ulong)i;
        v = f64_to_i64(f64_mul(SC.s_bits, f64_from_i64(SG[idx])));
        L[idx] = v;
    }}
    sh[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = _CL_CH >> 1; st > 0U; st >>= 1) {{
        if (tid < st && sh[tid + st] > sh[tid]) {{
            sh[tid] = sh[tid + st];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    if (tid == 0U) {{
        CMAX[b] = sh[0];
    }}
}}

struct SetmaxScl {{
    uint R;
    uint nch;
    uint k;
    uint _pad;
}};

kernel void k_setmax(
    const device long* CMAX [[buffer(0)]],
    device long* LM [[buffer(1)]],
    device long* LMK [[buffer(2)]],
    constant SetmaxScl& SC [[buffer(3)]],
    uint r [[thread_position_in_grid]]
) {{
    if (r >= SC.R) return;
    ulong base = (ulong)r * (ulong)SC.nch;
    long m = CMAX[base];
    for (uint c = 1U; c < SC.nch; ++c) {{
        long v = CMAX[base + (ulong)c];
        if (v > m) m = v;
    }}
    LM[r] = m;
    LMK[(ulong)SC.k * (ulong)SC.R + (ulong)r] = m;
}}

struct WscanScl {{
    long B;
    long dmax;
    uint Nc;
    uint nch;
}};

kernel void k_wscan(
    const device long* L [[buffer(0)]],
    const device long* LM [[buffer(1)]],
    device ulong* G [[buffer(2)]],
    device ulong* CTOT [[buffer(3)]],
    constant WscanScl& SC [[buffer(4)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {{
    threadgroup ulong sh[{CH_M}];
    uint r = b / SC.nch;
    uint ch = b - r * SC.nch;
    uint i = ch * _CL_CH + tid;
    ulong w = 0UL;
    if (i < SC.Nc) {{
        ulong idx = (ulong)r * (ulong)SC.Nc + (ulong)i;
        w = _cl_iexp(LM[r] - L[idx], SC.B, SC.dmax);
    }}
    sh[tid] = w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = 1U; d < _CL_CH; d <<= 1) {{
        ulong v = (tid >= d) ? sh[tid - d] : 0UL;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sh[tid] += v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    if (i < SC.Nc) {{
        G[(ulong)r * (ulong)SC.Nc + (ulong)i] = sh[tid];
    }}
    if (tid == _CL_CH - 1U) {{
        CTOT[b] = sh[_CL_CH - 1U];
    }}
}}

kernel void k_offsets(
    const device ulong* CTOT [[buffer(0)]],
    device ulong* COFF [[buffer(1)]],
    device ulong* STOT [[buffer(2)]],
    device ulong* STK [[buffer(3)]],
    constant SetmaxScl& SC [[buffer(4)]],
    uint r [[thread_position_in_grid]]
) {{
    if (r >= SC.R) return;
    ulong base = (ulong)r * (ulong)SC.nch;
    ulong acc = 0UL;
    for (uint c = 0U; c < SC.nch; ++c) {{
        COFF[base + (ulong)c] = acc;
        acc += CTOT[base + (ulong)c];
    }}
    STOT[r] = acc;
    STK[(ulong)SC.k * (ulong)SC.R + (ulong)r] = acc;
}}

struct ParentScl {{
    uint W;
    uint Nc;
    uint nch;
    uint R;
    uint k;
    uint _pad;
}};

kernel void k_parent(
    const device ulong* G [[buffer(0)]],
    const device ulong* COFF [[buffer(1)]],
    const device ulong* STOT [[buffer(2)]],
    const device ulong* ZK [[buffer(3)]],
    device long* PAR [[buffer(4)]],
    constant ParentScl& SC [[buffer(5)]],
    uint c [[thread_position_in_grid]]
) {{
    if (c >= SC.W) return;
    uint r = c / SC.Nc;
    uint j = c - r * SC.Nc;
    ulong t = _cl_target((ulong)j, STOT[r], ZK[(ulong)SC.k * (ulong)SC.R + (ulong)r], (ulong)SC.Nc);
    uint a = 0U;
    uint bb = SC.Nc - 1U;
    ulong o = (ulong)r * (ulong)SC.Nc;
    ulong coff_base = (ulong)r * (ulong)SC.nch;
    while (a < bb) {{
        uint mid = (a + bb) >> 1;
        if (G[o + (ulong)mid] + COFF[coff_base + (ulong)(mid / _CL_CH)] > t) {{
            bb = mid;
        }} else {{
            a = mid + 1U;
        }}
    }}
    PAR[c] = (long)(o + (ulong)a);
}}

struct GatherScl {{
    uint W;
    uint ns;
}};

kernel void k_gather(
    const device int* X [[buffer(0)]],
    device int* Xn [[buffer(1)]],
    const device long* PAR [[buffer(2)]],
    constant GatherScl& SC [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {{
    if (i >= SC.W) return;
    ulong p = (ulong)PAR[i];
    ulong dst = (ulong)i * (ulong)SC.ns;
    ulong src = p * (ulong)SC.ns;
    for (uint v = 0U; v < SC.ns; ++v) {{
        Xn[dst + v] = X[src + v];
    }}
}}

struct CombScl {{
    ulong s_bits;
    uint W;
    uint _pad;
}};

kernel void k_comb(
    const device long* SG [[buffer(0)]],
    const device long* LC [[buffer(1)]],
    device long* OUT [[buffer(2)]],
    constant CombScl& SC [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {{
    if (i >= SC.W) return;
    OUT[i] = f64_to_i64(f64_mul(SC.s_bits, f64_from_i64(SG[i]))) + LC[i];
}}
"""


def get_resample_kernels():
    from . import cloning as cl
    cached = _RESAMPLE_CACHE.get("rk")
    if cached is not None:
        return cached
    msl = _resample_msl(cl.ETAB, int(cl.HINV), int(cl.LN2_64))
    k_logw = _metal.MetalKernel(msl, "k_logw", [
        ("SG", "array", "long", None),
        ("L", "array", "long", None),
        ("CMAX", "array", "long", None),
        ("SC", "bytes", None, None),
    ])
    k_setmax = _metal.MetalKernel(msl, "k_setmax", [
        ("CMAX", "array", "long", None),
        ("LM", "array", "long", None),
        ("LMK", "array", "long", None),
        ("SC", "bytes", None, None),
    ])
    k_wscan = _metal.MetalKernel(msl, "k_wscan", [
        ("L", "array", "long", None),
        ("LM", "array", "long", None),
        ("G", "array", "ulong", None),
        ("CTOT", "array", "ulong", None),
        ("SC", "bytes", None, None),
    ])
    k_offsets = _metal.MetalKernel(msl, "k_offsets", [
        ("CTOT", "array", "ulong", None),
        ("COFF", "array", "ulong", None),
        ("STOT", "array", "ulong", None),
        ("STK", "array", "ulong", None),
        ("SC", "bytes", None, None),
    ])
    k_parent = _metal.MetalKernel(msl, "k_parent", [
        ("G", "array", "ulong", None),
        ("COFF", "array", "ulong", None),
        ("STOT", "array", "ulong", None),
        ("ZK", "array", "ulong", None),
        ("PAR", "array", "long", None),
        ("SC", "bytes", None, None),
    ])
    k_gather = _metal.MetalKernel(msl, "k_gather", [
        ("X", "array", "int", None),
        ("Xn", "array", "int", None),
        ("PAR", "array", "long", None),
        ("SC", "bytes", None, None),
    ])
    k_comb = _metal.MetalKernel(msl, "k_comb", [
        ("SG", "array", "long", None),
        ("LC", "array", "long", None),
        ("OUT", "array", "long", None),
        ("SC", "bytes", None, None),
    ])
    tup = (k_logw, k_setmax, k_wscan, k_offsets, k_parent, k_gather, k_comb)
    _RESAMPLE_CACHE["rk"] = tup
    return tup


# ----------------------------------------------------------------------------- EP / Current propagator MSL
def _ln_expr_msl(terms) -> str:
    return " + ".join("LN[x%d]" % s if m == 0 else "LN[x%d - %d]" % (s, m) for s, m in terms)


def _emit_tree_ep_msl(model, rev, C, lo, hi, ind, out, NLN: int):
    from . import cloning as cl
    pad = " " * ind
    if hi - lo == 1:
        j = lo
        fw = cl._ff_terms(model.reactants[j])
        rv = cl._ff_terms(model.reactants[int(rev[j])])
        c_lit = "%dL" % int(C[j])
        if fw:
            out.append(f"{pad}sg += {c_lit} + {_ln_expr_msl(fw)};")
        else:
            out.append(f"{pad}sg += {c_lit};")
        for p in range(model.sp[j], model.sp[j + 1]):
            out.append(f"{pad}x{int(model.si[p])} += {int(model.sv[p])};")
        grow = sorted({s for s, _m in rv})
        if grow:
            cond = " || ".join(f"x{s} >= {NLN}" for s in grow)
            out.append(f"{pad}if ({cond}) {{ ev = -1099511627776L; break; }}")
            out.append(f"{pad}sg -= ({_ln_expr_msl(rv)});")
        return
    mid = (lo + hi) // 2
    out.append(f"{pad}if (j < {mid}) {{")
    _emit_tree_ep_msl(model, rev, C, lo, mid, ind + 4, out, NLN)
    out.append(f"{pad}}} else {{")
    _emit_tree_ep_msl(model, rev, C, mid, hi, ind + 4, out, NLN)
    out.append(f"{pad}}}")


def _emit_tree_cur_msl(model, W, lo, hi, ind, out):
    pad = " " * ind
    if hi - lo == 1:
        j = lo
        if int(W[j]) != 0:
            out.append(f"{pad}sg += {int(W[j])}L;")
        for p in range(model.sp[j], model.sp[j + 1]):
            out.append(f"{pad}x{int(model.si[p])} += {int(model.sv[p])};")
        return
    mid = (lo + hi) // 2
    out.append(f"{pad}if (j < {mid}) {{")
    _emit_tree_cur_msl(model, W, lo, mid, ind + 4, out)
    out.append(f"{pad}}} else {{")
    _emit_tree_cur_msl(model, W, mid, hi, ind + 4, out)
    out.append(f"{pad}}}")


def build_ep_or_cur_kernel(model, ep: bool, rev, C_or_W, NLN: int) -> _metal.MetalKernel:
    key = ("metal-cl-ep" if ep else "metal-cl-cur", sk.CLOCK, int(model.scale_bits),
           model.K.tobytes(), bytes(np.asarray(C_or_W, np.int64).tobytes()),
           None if rev is None else bytes(np.asarray(rev, np.int64).tobytes()),
           int(model.ns), int(model.nr), model.sp.tobytes(), model.si.tobytes(), model.sv.tobytes(),
           tuple(tuple(r) for r in model.reactants))
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    ns, nr = int(model.ns), int(model.nr)
    invs_lit = _f32_msl(np.float32(2.0 ** -model.scale_bits))
    L = [
        "#include <metal_stdlib>",
        "#pragma clang fp contract(off)",
        "using namespace metal;",
        _f64_msl.F64_CLOCK_MSL,
        agx_clock_msl_helpers(u64_to_f32=True, fast_ticks=False),
    ] + _wait_dt_helper(invs_lit) + [
        "struct ClWalkScl {",
        "    ulong tau_bits;",
        "    uint nwalkers;",
        "    uint _pad;",
        "};",
        "",
        "kernel void kern_cl_walk(",
        "    device int* X [[buffer(0)]],",
        "    device ulong* S [[buffer(1)]],",
        "    device long* EV [[buffer(2)]],",
        "    device ulong* MX [[buffer(3)]],",
        "    device long* SG [[buffer(4)]],",
        "    const device long* LN [[buffer(5)]],",
        "    constant ClWalkScl& SC [[buffer(6)]],",
        "    uint i [[thread_position_in_grid]]",
        ") {",
        "    if (i >= SC.nwalkers) return;",
        "    ulong s = S[i];",
        "    f64_t tau_b = SC.tau_bits;",
    ]
    if ns > 0:
        L.append(f"    ulong xbase = (ulong)i * {ns}UL;")
        L += [f"    int x{k} = X[xbase + {k}UL];" for k in range(ns)]
    L += [
        "    f64_t t = 0UL;",
        "    long ev = 0L;",
        "    long sg = 0L;",
        "    ulong mx = 0UL;",
        "    while (true) {",
    ]
    for q in range(nr):
        L.append(f"        ulong c{q} = " + ("" if q == 0 else f"c{q - 1} + ") + _term_msl(model, q) + ";")
    L += [
        f"        ulong tot = c{nr - 1};",
        "        if (tot == 0UL) break;",
        "        if (tot >= 4611686018427387904UL) { ev = -1099511627776L; break; }",
        "        if (tot > mx) mx = tot;",
        "        s += 0x9E3779B97F4A7C15UL;",
        "        ulong z1 = s;",
        "        z1 = (z1 ^ (z1 >> 30)) * 0xBF58476D1CE4E5B9UL;",
        "        z1 = (z1 ^ (z1 >> 27)) * 0x94D049BB133111EBUL;",
        "        z1 ^= (z1 >> 31);",
        "        s += 0x9E3779B97F4A7C15UL;",
        "        ulong z2 = s;",
        "        z2 = (z2 ^ (z2 >> 30)) * 0xBF58476D1CE4E5B9UL;",
        "        z2 = (z2 ^ (z2 >> 27)) * 0x94D049BB133111EBUL;",
        "        z2 ^= (z2 >> 31);",
        "        float dt = _cl_wait_dt(z1, tot);",
        "        t = f64_add_pos_f32(t, dt);",
        "        if (f64_gt(t, tau_b)) break;",
        "        ulong r = metal::mulhi(z2, tot);",
        "        int j = 0;",
    ]
    for q in range(nr - 1):
        L.append(f"        j += (int)(r >= c{q});")
    if ep:
        _emit_tree_ep_msl(model, rev, C_or_W, 0, nr, 8, L, NLN)
    else:
        _emit_tree_cur_msl(model, C_or_W, 0, nr, 8, L)
    L += [
        "        ev += 1L;",
        "    }",
    ]
    if ns > 0:
        L += [f"    X[xbase + {k}UL] = x{k};" for k in range(ns)]
    L += [
        "    S[i] = s;",
        "    EV[i] += ev;",
        "    if (mx > MX[i]) MX[i] = mx;",
        "    SG[i] = sg;",
        "}",
    ]
    sig = [
        ("X", "array", "int", None),
        ("S", "array", "ulong", None),
        ("EV", "array", "long", None),
        ("MX", "array", "ulong", None),
        ("SG", "array", "long", None),
        ("LN", "array", "long", None),
        ("SC", "bytes", None, None),
    ]
    kern = _metal.MetalKernel("\n".join(L), "kern_cl_walk", sig)
    _KERNEL_CACHE[key] = kern
    return kern


def metal_propagate_ep(kern: _metal.MetalKernel, LN: np.ndarray, X: np.ndarray, S: np.ndarray,
                       tau: float, tpb: int) -> dict:
    n = len(X)
    if n == 0:
        return {"X": X.copy(), "S": S.copy(), "events": np.zeros(0, np.int64),
                "max_total": np.zeros(0, np.uint64), "sigma": np.zeros(0, np.int64)}
    dX = _metal.to_device(np.ascontiguousarray(X, dtype=np.int32))
    dS = _metal.to_device(np.ascontiguousarray(S, dtype=np.uint64))
    dEV = _metal.device_array(n, np.int64)
    dMX = _metal.device_array(n, np.uint64)
    dSG = _metal.device_array(n, np.int64)
    dLN = _get_ln_buf(LN)
    scl = struct.pack("<QII", _f64_u64(tau), int(n), 0)
    kern[(n + tpb - 1) // tpb, tpb](dX, dS, dEV, dMX, dSG, dLN, scl)
    _metal.synchronize()
    return {"X": dX.take_host(), "S": dS.take_host(), "events": dEV.take_host(),
            "max_total": dMX.take_host(), "sigma": dSG.take_host()}


def metal_run_ep(kern: _metal.MetalKernel, LN: np.ndarray, X0: np.ndarray, S: np.ndarray,
                 s: float, Nc: int, R: int, nint: int, dtau: float, B: int, dmax: int,
                 ZK: np.ndarray, tpb: int):
    W = R * Nc
    ns = X0.shape[1]
    k_logw, k_setmax, k_wscan, k_offsets, k_parent, k_gather, _k_comb = get_resample_kernels()
    nch = (Nc + CH_M - 1) // CH_M
    dLN = _get_ln_buf(LN)
    dX = _metal.to_device(X0)
    dXn = _metal.device_array(X0.shape, np.int32, zero=False)
    dS = _metal.to_device(S)
    dEV = _metal.device_array(W, np.int64)
    dMX = _metal.device_array(W, np.uint64)
    dSG = _metal.device_array(W, np.int64)
    dL = _metal.device_array(W, np.int64, zero=False)
    dG = _metal.device_array(W, np.uint64, zero=False)
    dCMAX = _metal.device_array(R * nch, np.int64, zero=False)
    dCTOT = _metal.device_array(R * nch, np.uint64, zero=False)
    dCOFF = _metal.device_array(R * nch, np.uint64, zero=False)
    dLM = _metal.device_array(R, np.int64, zero=False)
    dSTOT = _metal.device_array(R, np.uint64, zero=False)
    dLMK = _metal.device_array((max(nint, 1), R), np.int64)
    dSTK = _metal.device_array((max(nint, 1), R), np.uint64)
    dZK = _metal.to_device(np.ascontiguousarray(ZK, dtype=np.uint64))
    dPAR = _metal.device_array(W, np.int64, zero=False)

    bw = (W + tpb - 1) // tpb
    br = (R + 31) // 32
    walk_scl = struct.pack("<QII", _f64_u64(dtau), int(W), 0)
    logw_scl = struct.pack("<QII", _f64_u64(float(s)), int(Nc), int(nch))
    wscan_scl = struct.pack("<qqII", int(B), int(dmax), int(Nc), int(nch))
    gather_scl = struct.pack("<II", int(W), int(ns))

    for k0 in range(0, nint, _BATCH_INTERVALS):
        k1 = min(nint, k0 + _BATCH_INTERVALS)
        ops = []
        for k in range(k0, k1):
            sm_scl = struct.pack("<IIII", int(R), int(nch), int(k), 0)
            par_scl = struct.pack("<IIIIII", int(W), int(Nc), int(nch), int(R), int(k), 0)
            ops.append({"kernel": kern, "blocks": bw, "tpb": tpb,
                        "args": (dX, dS, dEV, dMX, dSG, dLN, walk_scl)})
            ops.append({"kernel": k_logw, "blocks": R * nch, "tpb": CH_M,
                        "args": (dSG, dL, dCMAX, logw_scl)})
            ops.append({"kernel": k_setmax, "blocks": br, "tpb": 32,
                        "args": (dCMAX, dLM, dLMK, sm_scl)})
            ops.append({"kernel": k_wscan, "blocks": R * nch, "tpb": CH_M,
                        "args": (dL, dLM, dG, dCTOT, wscan_scl)})
            ops.append({"kernel": k_offsets, "blocks": br, "tpb": 32,
                        "args": (dCTOT, dCOFF, dSTOT, dSTK, sm_scl)})
            ops.append({"kernel": k_parent, "blocks": bw, "tpb": tpb,
                        "args": (dG, dCOFF, dSTOT, dZK, dPAR, par_scl)})
            ops.append({"kernel": k_gather, "blocks": bw, "tpb": tpb,
                        "args": (dX, dXn, dPAR, gather_scl)})
            dX, dXn = dXn, dX
        _metal.dispatch_batch(ops, single_encoder=True)

    X = dX.take_host()
    EV = dEV.take_host()
    MX = dMX.take_host()
    LMK = dLMK.take_host()[:nint]
    STK = dSTK.take_host()[:nint]
    return X, EV, MX, LMK, STK


# ----------------------------------------------------------------------------- CloneControl propagator MSL
_CTL_HELPERS_MSL = f"""
static inline ulong _ctl_gmul(ulong a, ulong b) {{
    ulong g = (a * b) >> 24;
    if (g < 1UL) g = 1UL;
    if (g > 1073741823UL) g = 1073741823UL;
    return g;
}}

static inline ulong _ctl_cmul(ulong p, ulong g) {{
    ulong ph = p >> 32;
    ulong pl = p & 0xFFFFFFFFUL;
    ulong a = ph * g;
    ulong b = pl * g;
    ulong lo = (a << 32) + b;
    ulong c = (lo < b) ? 1UL : 0UL;
    ulong hi = (a >> 32) + c;
    if (hi >= 4194304UL) return 4611686018427387904UL;
    ulong q = (hi << 40) | (lo >> 24);
    if ((lo & 16777215UL) != 0UL) q += 1UL;
    return q;
}}

static __attribute__((noinline, const)) f64_t _ctl_dlog(f64_t r) {{
    long k = 0L;
    f64_t m = r;
    const f64_t C_BIG   = {_f64_msl.f64_bits(1.8446744073709552e19)};
    const f64_t C_SMALL = {_f64_msl.f64_bits(5.421010862427522e-20)};
    const f64_t C_SQ2   = {_f64_msl.f64_bits(1.4142135623730951)};
    const f64_t C_ISQ2  = {_f64_msl.f64_bits(0.7071067811865476)};
    const f64_t C_HALF  = {_f64_msl.f64_bits(0.5)};
    const f64_t C_ONE   = {_f64_msl.f64_bits(1.0)};
    const f64_t C_TWO   = {_f64_msl.f64_bits(2.0)};
    const f64_t C_LN2   = {_f64_msl.f64_bits(0.6931471805599453)};
    while (f64_gt(m, C_BIG)) {{
        m = f64_mul(m, C_SMALL);
        k += 64L;
    }}
    while (f64_lt(m, C_SMALL)) {{
        m = f64_mul(m, C_BIG);
        k -= 64L;
    }}
    while (f64_gt(m, C_SQ2)) {{
        m = f64_mul(m, C_HALF);
        k += 1L;
    }}
    while (f64_lt(m, C_ISQ2)) {{
        m = f64_mul(m, C_TWO);
        k -= 1L;
    }}
    f64_t u = f64_div(f64_sub(m, C_ONE), f64_add(m, C_ONE));
    f64_t u2 = f64_mul(u, u);
    f64_t t = u;
    f64_t acc = u;
    f64_t n = C_ONE;
    for (int it = 0; it < 13; ++it) {{
        t = f64_mul(t, u2);
        n = f64_add(n, C_TWO);
        acc = f64_add(acc, f64_div(t, n));
    }}
    return f64_add(f64_mul(C_TWO, acc), f64_mul(f64_from_i64(k), C_LN2));
}}
"""


def build_ctl_kernel(model, W, ctl, lay, tilt_rates: bool, twist: bool,
                     logw: str, hoist: bool) -> _metal.MetalKernel:
    from . import cloning_control as cc
    key = ("metal-cl-ctl", sk.CLOCK, int(model.scale_bits), model.K.tobytes(),
           bytes(np.asarray(W, np.int64).tobytes()),
           tuple((k, tuple(vs)) for k, vs in ctl.groups), tuple(ctl.NHk),
           bool(tilt_rates), bool(twist), str(logw), bool(hoist),
           int(model.ns), int(model.nr), model.sp.tobytes(), model.si.tobytes(), model.sv.tobytes(),
           tuple(tuple(r) for r in model.reactants))
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    ns, nr = int(model.ns), int(model.nr)
    OU, OD, OL, OT = int(lay["OU"]), int(lay["OD"]), int(lay["OL"]), int(lay["OT"])
    invs_lit = _f32_msl(np.float32(2.0 ** -model.scale_bits))
    invd_bits = _f64_msl.f64_bits(2.0 ** -model.scale_bits)
    q32f_bits = _f64_msl.f64_bits(float(1 << 32))
    rbig_bits = _f64_msl.f64_bits(2.0 ** 512)
    rsmall_bits = _f64_msl.f64_bits(2.0 ** -512)
    ln2c_bits = _f64_msl.f64_bits(cc.LN2)
    one_bits = _f64_msl.f64_bits(1.0)
    qcap = int(cc.LIMIT) // max(nr, 1)

    def gsum_msl(vs):
        return f"(long)x{vs[0]}" if len(vs) == 1 else "(" + " + ".join(f"(long)x{v}" for v in vs) + ")"

    def gidx_msl(o, k, vs):
        e = gsum_msl(vs)
        m = int(ctl.NHk[k] - 1)
        base = o + int(ctl.off[k])
        return f"CT[{base}L + (({e}) < {m}L ? ({e}) : {m}L)]"

    fac = []
    for j in range(nr):
        ch = {}
        for p in range(model.sp[j], model.sp[j + 1]):
            v, d = int(model.si[p]), int(model.sv[p])
            ch[v] = ch.get(v, 0) + d
        f = []
        for k, vs in ctl.groups:
            d = sum(ch.get(v, 0) for v in vs)
            if d == 0:
                continue
            f.append(f"(ulong){gidx_msl(OU if d == 1 else OD, k, vs)}")
        if tilt_rates:
            f.append(f"(ulong)CT[{OT + j}L]")
        if not f:
            g = f"{cc.GONE}UL"
        else:
            g = f[0]
            for x in f[1:]:
                g = f"_ctl_gmul({g}, {x})"
            if len(f) == 1:
                g = f"_ctl_gmul({g}, {cc.GONE}UL)"
        fac.append(g)

    psi_expr = " + ".join(gidx_msl(OL, k, vs) for k, vs in ctl.groups) or "0L"

    def emit_logwork(q, p, pad):
        out = [f"{pad}if ({q} != {p}) {{"]
        if logw == "event":
            out.append(f"{pad}    lc = f64_sub(lc, _ctl_dlog(f64_div(f64_from_u64({q}), f64_from_u64({p}))));")
        else:
            out += [
                f"{pad}    rn = f64_mul(rn, f64_from_u64({q}));",
                f"{pad}    rd = f64_mul(rd, f64_from_u64({p}));",
                f"{pad}    if (f64_gt(rn, {rbig_bits})) {{ rn = f64_mul(rn, {rsmall_bits}); rk += 512L; }}",
                f"{pad}    if (f64_gt(rd, {rbig_bits})) {{ rd = f64_mul(rd, {rsmall_bits}); rk -= 512L; }}",
            ]
        out.append(f"{pad}}}")
        return out

    def emit_tree_ctl(lo, hi, ind, out):
        pad = " " * ind
        if hi - lo == 1:
            j = lo
            if int(W[j]) != 0:
                out.append(f"{pad}sg += {int(W[j])}L;")
            if hoist:
                out.append(f"{pad}qs = q{j};")
                out.append(f"{pad}ps = p{j};")
            else:
                out += emit_logwork(f"q{j}", f"p{j}", pad)
            for p in range(model.sp[j], model.sp[j + 1]):
                out.append(f"{pad}x{int(model.si[p])} += {int(model.sv[p])};")
            return
        mid = (lo + hi) // 2
        out.append(f"{pad}if (j < {mid}) {{")
        emit_tree_ctl(lo, mid, ind + 4, out)
        out.append(f"{pad}}} else {{")
        emit_tree_ctl(mid, hi, ind + 4, out)
        out.append(f"{pad}}}")

    L = [
        "#include <metal_stdlib>",
        "#pragma clang fp contract(off)",
        "using namespace metal;",
        _f64_msl.F64_CLOCK_MSL,
        _f64_msl.F64_MATH_MSL,
        _CTL_HELPERS_MSL,
        agx_clock_msl_helpers(u64_to_f32=True, fast_ticks=False),
    ] + _wait_dt_helper(invs_lit) + [
        "struct CtlWalkScl {",
        "    ulong tau_bits;",
        "    uint nwalkers;",
        "    uint _pad;",
        "};",
        "",
        "kernel void kern_ctl_walk(",
        "    device int* X [[buffer(0)]],",
        "    device ulong* S [[buffer(1)]],",
        "    device long* EV [[buffer(2)]],",
        "    device ulong* MX [[buffer(3)]],",
        "    device long* SG [[buffer(4)]],",
        "    device long* LC [[buffer(5)]],",
        "    const device long* CT [[buffer(6)]],",
        "    constant CtlWalkScl& SC [[buffer(7)]],",
        "    uint i [[thread_position_in_grid]]",
        ") {",
        "    if (i >= SC.nwalkers) return;",
        "    ulong s = S[i];",
        "    f64_t tau_b = SC.tau_bits;",
    ]
    if ns > 0:
        L.append(f"    ulong xbase = (ulong)i * {ns}UL;")
        L += [f"    int x{k} = X[xbase + {k}UL];" for k in range(ns)]
    L += [
        "    f64_t t = 0UL;",
        "    long ev = 0L;",
        "    long sg = 0L;",
        "    f64_t lc = 0UL;",
    ]
    if logw == "interval":
        L += [f"    f64_t rn = {one_bits};", f"    f64_t rd = {one_bits};", "    long rk = 0L;"]
    if hoist:
        L += ["    ulong qs = 0UL;", "    ulong ps = 0UL;"]
    if twist:
        L.append(f"    long ps0 = {psi_expr};")
    L += [
        "    ulong mx = 0UL;",
        "    while (true) {",
        "        int ovf = 0;",
        "        ulong tp = 0UL;",
    ]
    for j in range(nr):
        L.append(f"        ulong p{j} = {_term_msl(model, j)};")
        L.append(f"        ulong q{j} = _ctl_cmul(p{j}, {fac[j]});")
        L.append(f"        if (q{j} > {qcap}UL) ovf = 1;")
        L.append(f"        tp += p{j};")
        L.append(f"        ulong c{j} = " + ("" if j == 0 else f"c{j - 1} + ") + f"q{j};")
    L += [
        f"        ulong tot = c{nr - 1};",
        "        if (tot == 0UL) break;",
        "        if (tot >= 4611686018427387904UL || tp >= 4611686018427387904UL || ovf != 0) { ev = -1099511627776L; break; }",
        "        if (tot > mx) mx = tot;",
        "        s += 0x9E3779B97F4A7C15UL;",
        "        ulong z1 = s;",
        "        z1 = (z1 ^ (z1 >> 30)) * 0xBF58476D1CE4E5B9UL;",
        "        z1 = (z1 ^ (z1 >> 27)) * 0x94D049BB133111EBUL;",
        "        z1 ^= (z1 >> 31);",
        "        s += 0x9E3779B97F4A7C15UL;",
        "        ulong z2 = s;",
        "        z2 = (z2 ^ (z2 >> 30)) * 0xBF58476D1CE4E5B9UL;",
        "        z2 = (z2 ^ (z2 >> 27)) * 0x94D049BB133111EBUL;",
        "        z2 ^= (z2 >> 31);",
        "        float dq = _cl_wait_dt(z1, tot);",
        "        f64_t tn = f64_add_pos_f32(t, dq);",
        f"        f64_t dl = f64_mul(f64_from_i64((long)tot - (long)tp), {invd_bits});",
        "        if (f64_gt(tn, tau_b)) {",
        "            lc = f64_add(lc, f64_mul(dl, f64_sub(tau_b, t)));",
        "            t = tn;",
        "            break;",
        "        }",
        "        lc = f64_add(lc, f64_mul(dl, f64_sub(tn, t)));",
        "        t = tn;",
        "        ulong r = metal::mulhi(z2, tot);",
        "        int j = 0;",
    ]
    for q in range(nr - 1):
        L.append(f"        j += (int)(r >= c{q});")
    emit_tree_ctl(0, nr, 8, L)
    if hoist:
        L += emit_logwork("qs", "ps", "        ")
    L += [
        "        ev += 1L;",
        "    }",
    ]
    if ns > 0:
        L += [f"    X[xbase + {k}UL] = x{k};" for k in range(ns)]
    if logw == "interval":
        L.append(f"    lc = f64_sub(lc, f64_add(_ctl_dlog(f64_div(rn, rd)), f64_mul(f64_from_i64(rk), {ln2c_bits})));")
    if twist:
        L.append(f"    long ps1 = {psi_expr};")
        L.append(f"    long lc_out = f64_to_i64(f64_mul(lc, {q32f_bits})) + ps1 - ps0;")
    else:
        L.append(f"    long lc_out = f64_to_i64(f64_mul(lc, {q32f_bits}));")
    L += [
        "    S[i] = s;",
        "    EV[i] += ev;",
        "    if (mx > MX[i]) MX[i] = mx;",
        "    SG[i] = sg;",
        "    LC[i] = lc_out;",
        "}",
    ]
    sig = [
        ("X", "array", "int", None),
        ("S", "array", "ulong", None),
        ("EV", "array", "long", None),
        ("MX", "array", "ulong", None),
        ("SG", "array", "long", None),
        ("LC", "array", "long", None),
        ("CT", "array", "long", None),
        ("SC", "bytes", None, None),
    ]
    kern = _metal.MetalKernel("\n".join(L), "kern_ctl_walk", sig)
    _KERNEL_CACHE[key] = kern
    return kern


def metal_propagate_ctl(kern: _metal.MetalKernel, dCT: _metal.MetalArray, X: np.ndarray, S: np.ndarray,
                        tau: float, tpb: int) -> dict:
    n = len(X)
    if n == 0:
        return {"X": X.copy(), "S": S.copy(), "events": np.zeros(0, np.int64),
                "max_total": np.zeros(0, np.uint64), "sigma": np.zeros(0, np.int64),
                "lc": np.zeros(0, np.int64)}
    dX = _metal.to_device(np.ascontiguousarray(X, dtype=np.int32))
    dS = _metal.to_device(np.ascontiguousarray(S, dtype=np.uint64))
    dEV = _metal.device_array(n, np.int64)
    dMX = _metal.device_array(n, np.uint64)
    dSG = _metal.device_array(n, np.int64)
    dLC = _metal.device_array(n, np.int64)
    scl = struct.pack("<QII", _f64_u64(tau), int(n), 0)
    kern[(n + tpb - 1) // tpb, tpb](dX, dS, dEV, dMX, dSG, dLC, dCT, scl)
    _metal.synchronize()
    return {"X": dX.take_host(), "S": dS.take_host(), "events": dEV.take_host(),
            "max_total": dMX.take_host(), "sigma": dSG.take_host(), "lc": dLC.take_host()}


def metal_run_ctl(kern: _metal.MetalKernel, dCT: _metal.MetalArray, X0: np.ndarray, S: np.ndarray,
                  s: float, Nc: int, R: int, nint: int, dtau: float, B: int, dmax: int,
                  ZK: np.ndarray, tpb: int):
    W = R * Nc
    ns = X0.shape[1]
    k_logw, k_setmax, k_wscan, k_offsets, k_parent, k_gather, k_comb = get_resample_kernels()
    nch = (Nc + CH_M - 1) // CH_M
    dX = _metal.to_device(X0)
    dXn = _metal.device_array(X0.shape, np.int32, zero=False)
    dS = _metal.to_device(S)
    dEV = _metal.device_array(W, np.int64)
    dMX = _metal.device_array(W, np.uint64)
    dSG = _metal.device_array(W, np.int64)
    dLC = _metal.device_array(W, np.int64)
    dSGc = _metal.device_array(W, np.int64, zero=False)
    dL = _metal.device_array(W, np.int64, zero=False)
    dG = _metal.device_array(W, np.uint64, zero=False)
    dCMAX = _metal.device_array(R * nch, np.int64, zero=False)
    dCTOT = _metal.device_array(R * nch, np.uint64, zero=False)
    dCOFF = _metal.device_array(R * nch, np.uint64, zero=False)
    dLM = _metal.device_array(R, np.int64, zero=False)
    dSTOT = _metal.device_array(R, np.uint64, zero=False)
    dLMK = _metal.device_array((max(nint, 1), R), np.int64)
    dSTK = _metal.device_array((max(nint, 1), R), np.uint64)
    dZK = _metal.to_device(np.ascontiguousarray(ZK, dtype=np.uint64))
    dPAR = _metal.device_array(W, np.int64, zero=False)

    bw = (W + tpb - 1) // tpb
    br = (R + 31) // 32
    walk_scl = struct.pack("<QII", _f64_u64(dtau), int(W), 0)
    comb_scl = struct.pack("<QII", _f64_u64(float(s)), int(W), 0)
    logw_scl = struct.pack("<QII", _f64_u64(1.0), int(Nc), int(nch))
    wscan_scl = struct.pack("<qqII", int(B), int(dmax), int(Nc), int(nch))
    gather_scl = struct.pack("<II", int(W), int(ns))

    for k0 in range(0, nint, _BATCH_INTERVALS):
        k1 = min(nint, k0 + _BATCH_INTERVALS)
        ops = []
        for k in range(k0, k1):
            sm_scl = struct.pack("<IIII", int(R), int(nch), int(k), 0)
            par_scl = struct.pack("<IIIIII", int(W), int(Nc), int(nch), int(R), int(k), 0)
            ops.append({"kernel": kern, "blocks": bw, "tpb": tpb,
                        "args": (dX, dS, dEV, dMX, dSG, dLC, dCT, walk_scl)})
            ops.append({"kernel": k_comb, "blocks": bw, "tpb": tpb,
                        "args": (dSG, dLC, dSGc, comb_scl)})
            ops.append({"kernel": k_logw, "blocks": R * nch, "tpb": CH_M,
                        "args": (dSGc, dL, dCMAX, logw_scl)})
            ops.append({"kernel": k_setmax, "blocks": br, "tpb": 32,
                        "args": (dCMAX, dLM, dLMK, sm_scl)})
            ops.append({"kernel": k_wscan, "blocks": R * nch, "tpb": CH_M,
                        "args": (dL, dLM, dG, dCTOT, wscan_scl)})
            ops.append({"kernel": k_offsets, "blocks": br, "tpb": 32,
                        "args": (dCTOT, dCOFF, dSTOT, dSTK, sm_scl)})
            ops.append({"kernel": k_parent, "blocks": bw, "tpb": tpb,
                        "args": (dG, dCOFF, dSTOT, dZK, dPAR, par_scl)})
            ops.append({"kernel": k_gather, "blocks": bw, "tpb": tpb,
                        "args": (dX, dXn, dPAR, gather_scl)})
            dX, dXn = dXn, dX
        _metal.dispatch_batch(ops, single_encoder=True)

    X = dX.take_host()
    EV = dEV.take_host()
    MX = dMX.take_host()
    LMK = dLMK.take_host()[:nint]
    STK = dSTK.take_host()[:nint]
    return X, EV, MX, LMK, STK
