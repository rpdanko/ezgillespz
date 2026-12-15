"""Native Apple Metal MSL generators and runners for ezgillespz.rdme (LatticeEngine & WarpLatticeEngine).

Both engines achieve 0-ULP bit-for-bit CPU == Metal == CUDA parity via exact 64-bit integer propensities,
exact Soft-FP64 clock accumulation (F64_CLOCK_MSL), exact 128-bit shifted-rate rounding (_rdme_krate),
and Apple Metal SIMD-group cooperative primitives (simd_shuffle, simd_shuffle_up, simd_ballot,
simdgroup_barrier) for WarpLatticeEngine (G in 4, 8, 16, 32 lanes per walker).
"""
from __future__ import annotations

import struct
import time

import numpy as np

from .. import _metal
from .. import species_kernel as sk
from .._py2msl import agx_clock_msl_helpers, agx_nlog_msl_helpers
from ..nf import _f64_msl

I32, I64, U64 = np.int32, np.int64, np.uint64
_DT = {"u16": np.uint16, "i32": I32}
_MSL_CNT = {"u16": "ushort", "i32": "int"}

_KERNEL_CACHE: dict[tuple, _metal.MetalKernel] = {}


def _f32_msl(val) -> str:
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return "as_type<float>(0x%08Xu)" % bits


def _f64_u64(val) -> int:
    return struct.unpack("<Q", struct.pack("<d", float(val)))[0]


def _wait_dt_helper(invs_lit: str) -> list[str]:
    if sk.CLOCK != "libm":
        return [
            agx_nlog_msl_helpers(),
            "static inline float _rdme_wait_dt(ulong z1, ulong tot) {\n"
            "    float nlog_v = _nlog_rawE(z1 >> 40) * 9.313225746154785e-10f;\n"
            f"    return nlog_v / (_u64_to_f32_lt62(tot) * {invs_lit});\n"
            "}\n",
        ]
    return [
        "static inline float _rdme_wait_dt(ulong z1, ulong tot) {\n"
        "    float u = ((float)(z1 >> 40) + 0.5f) * 5.9604644775390625e-8f;\n"
        "    float nlog_v = -metal::log(u);\n"
        f"    return nlog_v / (_u64_to_f32_lt62(tot) * {invs_lit});\n"
        "}\n",
    ]


_KRATE_MSL = """
static inline ulong _rdme_krate(ulong a, ulong k, uint sh) {
    if (sh == 0U) return a * k;
    ulong lo = a * k;
    ulong hi = metal::mulhi(a, k);
    ulong h = 1UL << (sh - 1U);
    ulong lo2 = lo + h;
    if (lo2 < lo) hi += 1UL;
    ulong out = (hi << (64U - sh)) | (lo2 >> sh);
    if (out == 0UL && a != 0UL) out = 1UL;
    return out;
}
"""


def _hfactor_msl(names: list[str], rs: list[int]) -> str:
    out, prev, m = [], None, 0
    for s in sorted(rs):
        m = m + 1 if s == prev else 0
        prev = s
        out.append(f"(ulong){names[s]}" if m == 0 else f"((ulong){names[s]} - {m}UL)")
    return " * ".join(out)


def _deg_msl(eng, s: int, dg: str) -> str:
    return dg if not eng.masked else f"(({dg} >> {4 * eng.hslot[s]}) & 15L)"


def _kterm_msl(eng, j: int, h: str) -> str:
    sh = eng.KS[j] if getattr(eng, "KS", None) else 0
    if sh == 0:
        return f"{int(eng.K[j])}UL" + (f" * {h}" if h else "")
    return f"_rdme_krate({h}, {int(eng.K[j])}UL, {int(sh)}U)"


def _hterm_msl(eng, s: int, x: str) -> str:
    sh = eng.KHS[s] if getattr(eng, "KHS", None) else 0
    if sh == 0:
        return f"{int(eng.KH[s])}UL * (ulong){x}"
    return f"_rdme_krate((ulong){x}, {int(eng.KH[s])}UL, {int(sh)}U)"


def _aprop_msl(eng, nm: list[str], dg: str) -> str:
    terms = []
    for j, (rs, _ps, _k) in enumerate(eng.reactions):
        terms.append(_kterm_msl(eng, j, _hfactor_msl(nm, rs)))
    for s in range(eng.S):
        if eng.KH[s] > 0:
            terms.append(f"{_hterm_msl(eng, s, nm[s])} * (ulong)({_deg_msl(eng, s, dg)})")
    return " + ".join(terms) if terms else "0UL"


def _emit_choice_msl(eng, o: list[str], xn: list[str]) -> list[int]:
    S, ND = eng.S, eng.ND
    o += ["        long w = -1L;", "        int sp = -1;", "        ulong c = 0UL;"]
    for j, (rs, _ps, _k) in enumerate(eng.reactions):
        prefix = f"ch{j - 1} + " if j else ""
        o.append(f"        ulong ch{j} = {prefix}{_kterm_msl(eng, j, _hfactor_msl(xn, rs))};")
    if eng.reactions:
        o.append(f"        c = ch{len(eng.reactions) - 1};")
    first = True
    for j, (rs, ps, _k) in enumerate(eng.reactions):
        kw = "if" if first else "} else if"
        o.append(f"        {kw} (r < ch{j}) {{")
        net = {}
        for s in rs:
            net[s] = net.get(s, 0) - 1
        for s in ps:
            net[s] = net.get(s, 0) + 1
        for s, d in sorted(net.items()):
            if d != 0:
                o.append(f"            x{s} += {d}L;")
        first = False
    hops = [s for s in range(S) if eng.KH[s] > 0]
    if hops:
        o.append("        } else {" if not first else "        {")
        o.append("            r -= c;")
        for s in hops:
            nb_idx = f"v * {ND}L + kk" if not eng.masked else f"(v * {eng.SH}L + {eng.hslot[s]}L) * {ND}L + kk"
            o += [
                "            if (sp < 0) {",
                f"                ulong hq = {_hterm_msl(eng, s, f'x{s}')};",
                f"                long nd_s = {_deg_msl(eng, s, 'dg')};",
                "                for (long kk = 0L; kk < nd_s; ++kk) {",
                "                    if (r < hq) {",
                f"                        w = (long)NB[{nb_idx}];",
                f"                        sp = {s};",
                f"                        x{s} -= 1L;",
                "                        break;",
                "                    }",
                "                    r -= hq;",
                "                }",
                "            }",
            ]
        o.append("        }")
    elif not first:
        o.append("        }")
    return hops


def _emit_overcount_msl(eng, o: list[str], hops: list[int], pad: str, lean: bool):
    if not lean:
        return
    conds = [f"x{s} > 65535L" for s in eng._rising()] + [f"(w >= 0L && y{s} > 65535L)" for s in hops]
    if conds:
        o.append(f"{pad}if ({' || '.join(conds)}) {{ fl = 1L; break; }}")


# ----------------------------------------------------------------------------- LatticeEngine (1 thread / walker)
def build_metal_lattice_kernel(eng, cnt: str) -> _metal.MetalKernel:
    key = ("metal-rdme-lat", sk.CLOCK, eng.layout, int(eng.bits), cnt, bool(eng.masked),
           int(eng.lat.V), int(eng.S), int(eng.B), int(eng.NG), int(eng.ND),
           tuple(eng.K), tuple(eng.KS), tuple(eng.KH), tuple(eng.KHS),
           tuple((tuple(rs), tuple(ps)) for rs, ps, _ in eng.reactions),
           tuple(sorted(eng.hslot.items())) if eng.masked else None)
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    S, V, B, NG = int(eng.S), int(eng.lat.V), int(eng.B), int(eng.NG)
    lean = (cnt == "u16")
    cols = (eng.layout == "cols")
    cnt_t = _MSL_CNT[cnt]
    deg_t = "long" if eng.masked else "int"
    invs_lit = _f32_msl(np.float32(2.0 ** -eng.bits))
    xn = [f"x{k}" for k in range(S)]
    yn = [f"y{k}" for k in range(S)]

    def X(q: str) -> str:
        if cols:
            return f"XS[(ulong)({q}) * nw + (ulong)i]"
        return f"XS[xbase + (ulong)({q})]"

    def TRr(q: str) -> str:
        if cols:
            return f"TR[(ulong)({q}) * nw + (ulong)i]"
        return f"TR[tbase + (ulong)({q})]"

    L = [
        "#include <metal_stdlib>",
        "#pragma clang fp contract(off)",
        "using namespace metal;",
        _f64_msl.F64_CLOCK_MSL,
        agx_clock_msl_helpers(u64_to_f32=True, fast_ticks=False),
    ] + _wait_dt_helper(invs_lit)
    if eng.shifted():
        L.append(_KRATE_MSL)
    L += [
        "struct RdmeScl {",
        "    ulong tau_bits;",
        "    int init;",
        "    uint nwalkers;",
        "};",
        "",
        "kernel void kern_rdme_lat(",
        f"    device {cnt_t}* XS [[buffer(0)]],",
        "    device ulong* TR [[buffer(1)]],",
        "    device ulong* S [[buffer(2)]],",
        "    device long* EV [[buffer(3)]],",
        "    device ulong* MX [[buffer(4)]],",
        "    device long* FL [[buffer(5)]],",
        "    const device int* NB [[buffer(6)]],",
        f"    const device {deg_t}* DEG [[buffer(7)]],",
        "    constant RdmeScl& SC [[buffer(8)]],",
        "    uint i [[thread_position_in_grid]]",
        ") {",
        "    if (i >= SC.nwalkers) return;",
        "    ulong nw = (ulong)SC.nwalkers;",
    ]
    if not cols:
        L.append(f"    ulong xbase = (ulong)i * {V * S}UL;")
        L.append(f"    ulong tbase = (ulong)i * {2 * NG}UL;")
    L += [
        "    ulong s = S[i];",
        "    f64_t tau_b = SC.tau_bits;",
        "    long fl = 0L;",
        "    if (SC.init != 0) {",
        f"        for (long p = 0L; p < {2 * NG}L; ++p) {TRr('p')} = 0UL;",
        f"        for (long v = 0L; v < {V}L; ++v) {{",
        "            long dg = (long)DEG[v];",
    ]
    L += [f"            long x{k} = (long){X(f'v * {S}L + {k}L')};" for k in range(S)]
    leaf_idx = f"{NG}L + v / {B}L"
    L += [
        f"            {TRr(leaf_idx)} += ({_aprop_msl(eng, xn, 'dg')});",
        "        }",
        f"        for (long p = {NG - 1}L; p >= 1L; --p) {{",
        f"            {TRr('p')} = {TRr('2L * p')} + {TRr('2L * p + 1L')};",
        "        }",
        "    }",
        "    f64_t t = 0UL;",
        "    long ev = 0L;",
        "    ulong mx = 0UL;",
        "    while (true) {",
        f"        ulong tot = {TRr('1L')};",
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
        "        float dt = _rdme_wait_dt(z1, tot);",
        "        t = f64_add_pos_f32(t, dt);",
        "        if (f64_gt(t, tau_b)) break;",
        "        ulong r = metal::mulhi(z2, tot);",
        "        long node = 1L;",
        f"        while (node < {NG}L) {{",
        f"            ulong l = {TRr('2L * node')};",
        "            ulong g = (r >= l) ? 1UL : 0UL;",
        "            r -= l * g;",
        "            node = 2L * node + (long)g;",
        "        }",
        f"        long v = (node - {NG}L) * {B}L;",
    ]
    L += [f"        long x{k} = 0L;" for k in range(S)]
    L += ["        long dg = 0L;", "        ulong a0 = 0UL;"]
    if B > 1:
        L += [
            f"        long last = v + {B - 1}L;",
            f"        if (last > {V - 1}L) last = {V - 1}L;",
            "        while (true) {",
            "            dg = (long)DEG[v];",
        ]
        L += [f"            x{k} = (long){X(f'v * {S}L + {k}L')};" for k in range(S)]
        L += [
            f"            a0 = {_aprop_msl(eng, xn, 'dg')};",
            "            if (r < a0 || v >= last) break;",
            "            r -= a0;",
            "            v += 1L;",
            "        }",
        ]
    else:
        L.append("        dg = (long)DEG[v];")
        L += [f"        x{k} = (long){X(f'v * {S}L + {k}L')};" for k in range(S)]
        L.append(f"        a0 = {_aprop_msl(eng, xn, 'dg')};")

    L.append(f"        long b = v * {S}L;")
    hops = _emit_choice_msl(eng, L, xn)
    L += [f"        long y{k} = 0L;" for k in range(S)]
    L += [
        "        long bw = 0L;",
        "        long dw = 0L;",
        "        ulong aw0 = 0UL;",
        "        if (w >= 0L) {",
        f"            bw = w * {S}L;",
        "            dw = (long)DEG[w];",
    ]
    L += [f"            y{k} = (long){X(f'bw + {k}L')};" for k in range(S)]
    L.append(f"            aw0 = {_aprop_msl(eng, yn, 'dw')};")
    for s in hops:
        L.append(f"            if (sp == {s}) y{s} += 1L;")
    L.append("        }")
    _emit_overcount_msl(eng, L, hops, "        ", lean)
    L += [f"        {X(f'b + {k}L')} = ({cnt_t})x{k};" for k in range(S)]
    L += [
        f"        ulong d = ({_aprop_msl(eng, xn, 'dg')}) - a0;",
        f"        node = {NG}L + v / {B}L;",
        "        while (node >= 1L) {",
        f"            {TRr('node')} += d;",
        "            node >>= 1;",
        "        }",
        "        if (w >= 0L) {",
    ]
    L += [f"            {X(f'bw + {k}L')} = ({cnt_t})y{k};" for k in range(S)]
    L += [
        f"            ulong d2 = ({_aprop_msl(eng, yn, 'dw')}) - aw0;",
        f"            node = {NG}L + w / {B}L;",
        "            while (node >= 1L) {",
        f"                {TRr('node')} += d2;",
        "                node >>= 1;",
        "            }",
        "        }",
        "        ev += 1L;",
        "    }",
        "    S[i] = s;",
        "    EV[i] += ev;",
        "    if (mx > MX[i]) MX[i] = mx;",
        "    if (fl > FL[i]) FL[i] = fl;",
        "}",
    ]
    sig = [
        ("XS", "array", cnt_t, None),
        ("TR", "array", "ulong", None),
        ("S", "array", "ulong", None),
        ("EV", "array", "long", None),
        ("MX", "array", "ulong", None),
        ("FL", "array", "long", None),
        ("NB", "array", "int", None),
        ("DEG", "array", deg_t, None),
        ("SC", "bytes", None, None),
    ]
    kern = _metal.MetalKernel("\n".join(L), "kern_rdme_lat", sig)
    _KERNEL_CACHE[key] = kern
    return kern


def metal_run_lattice(eng, kern: _metal.MetalKernel, dNB: _metal.MetalArray, dDEG: _metal.MetalArray,
                      X: np.ndarray, Sd: np.ndarray, n: int, times, chunks: int, cnt: str):
    V, S = eng.lat.V, eng.S
    cols = (eng.layout == "cols")
    dS = _metal.to_device(Sd)
    dEV = _metal.device_array(n, I64)
    dMX = _metal.device_array(n, U64)
    dFL = _metal.device_array(n, I64)
    dXS = _metal.to_device(np.ascontiguousarray(X.T) if cols else np.ascontiguousarray(X))
    tr_shape = (2 * eng.NG, n) if cols else (n, 2 * eng.NG)
    dTR = _metal.device_array(tr_shape, U64, storage_mode=_metal.STORAGE_PRIVATE, zero=False)
    FLv = dFL._mapped_view()
    XSv = dXS._mapped_view()

    blocks = (n + eng.tpb - 1) // eng.tpb
    out, t_prev, sec, first = [], 0.0, 0.0, True
    for t in times:
        span = float(t) - t_prev
        t_prev = float(t)
        tau_c = _f64_u64(span / chunks)
        t0 = time.perf_counter()
        if chunks == 1:
            scl = struct.pack("<QiI", tau_c, 1 if first else 0, int(n))
            first = False
            kern[blocks, eng.tpb](dXS, dTR, dS, dEV, dMX, dFL, dNB, dDEG, scl)
            _metal.synchronize()
        else:
            ops = []
            for _ in range(chunks):
                scl = struct.pack("<QiI", tau_c, 1 if first else 0, int(n))
                first = False
                ops.append({"kernel": kern, "blocks": blocks, "tpb": eng.tpb,
                            "args": (dXS, dTR, dS, dEV, dMX, dFL, dNB, dDEG, scl)})
            _metal.dispatch_batch(ops, single_encoder=True)
        sec += time.perf_counter() - t0
        if FLv.any():
            return None, None, None, None, sec
        snap = (XSv.T if cols else XSv).reshape(n, V, S).astype(I32, copy=True)
        out.append(snap)
    EV = dEV.take_host()
    MX = dMX.take_host()
    Sd_out = dS.take_host()
    return out, EV, MX, Sd_out, sec


# ----------------------------------------------------------------------------- WarpLatticeEngine (G lanes / walker)
def _simd_helpers_msl(G: int) -> str:
    gmask = (1 << G) - 1
    return f"""
static inline ulong _shfl_u64(ulong v, ushort lane) {{
    uint2 u = as_type<uint2>(v);
    u.x = simd_shuffle(u.x, lane);
    u.y = simd_shuffle(u.y, lane);
    return as_type<ulong>(u);
}}

static inline ulong _shfl_up_u64(ulong v, ushort delta) {{
    uint2 u = as_type<uint2>(v);
    u.x = simd_shuffle_up(u.x, delta);
    u.y = simd_shuffle_up(u.y, delta);
    return as_type<ulong>(u);
}}

static inline ulong _gscan_u64(ulong v, uint g) {{
    for (ushort off = 1U; off < {G}U; off <<= 1) {{
        ulong y = _shfl_up_u64(v, off);
        if (g >= (uint)off) v += y;
    }}
    return v;
}}

static inline uint _gbits(bool pred, uint base) {{
    ulong b = (ulong)(simd_vote::vote_t)simd_ballot(pred);
    return (uint)((b >> base) & 0x{gmask:X}UL);
}}
"""


def build_metal_warp_kernel(eng, cnt: str) -> _metal.MetalKernel:
    key = ("metal-rdme-warp", sk.CLOCK, int(eng.G), int(eng.A), int(eng.bits), cnt, bool(eng.masked),
           int(eng.lat.V), int(eng.S), int(eng.ND),
           tuple(eng.K), tuple(eng.KS), tuple(eng.KH), tuple(eng.KHS),
           tuple((tuple(rs), tuple(ps)) for rs, ps, _ in eng.reactions),
           tuple(sorted(eng.hslot.items())) if eng.masked else None)
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    S, V, ND, L_lv, G, A, u = int(eng.S), int(eng.lat.V), int(eng.ND), int(eng.levels), int(eng.G), int(eng.A), int(eng.u)
    offs, sizes = eng.offs, eng.sizes
    ntr = max(1, int(eng.ntr))
    lean = (cnt == "u16")
    cnt_t = _MSL_CNT[cnt]
    deg_t = "long" if eng.masked else "int"
    invs_lit = _f32_msl(np.float32(2.0 ** -eng.bits))
    xn = [f"x{k}" for k in range(S)]
    yn = [f"y{k}" for k in range(S)]

    def X(q: str) -> str:
        return f"XS[xbase + (ulong)({q})]"

    def TRr(q: str) -> str:
        return f"TR[tbase + (ulong)({q})]"

    def emit_entries(pad: str, k0_expr: str, leaf: bool) -> list[str]:
        out = [f"{pad}k0 = {k0_expr};"]
        for q in range(u):
            if leaf:
                zn = [f"z{q}_{s}" for s in range(S)]
                out.append(f"{pad}e{q} = 0UL;")
                out.append(f"{pad}if (k0 + {q}L < {V}L) {{")
                out.append(f"{pad}    long dq = (long)DEG[k0 + {q}L];")
                for s in range(S):
                    out.append(f"{pad}    long {zn[s]} = (long){X(f'(k0 + {q}L) * {S}L + {s}L')};")
                out.append(f"{pad}    e{q} = {_aprop_msl(eng, zn, 'dq')};")
                out.append(f"{pad}}}")
            else:
                out.append(f"{pad}e{q} = {TRr(f'k0 + {q}L')};")
            out.append(f"{pad}c{q} = " + (f"e0;" if q == 0 else f"c{q - 1} + e{q};"))
        out.append(f"{pad}incl = _gscan_u64(c{u - 1}, g);")
        return out

    def emit_choose(pad: str, first: bool) -> list[str]:
        out = [
            f"{pad}f = (uint)metal::popcount(_gbits(incl <= r, base));",
            f"{pad}ex = incl - c{u - 1};",
            f"{pad}rl = r - ex;",
            f"{pad}qs = 0U;",
        ]
        for q in range(u):
            out.append(f"{pad}if (c{q} <= rl) qs += 1U;")
        out.append(f"{pad}sub = ex;")
        for q in range(u):
            out.append(f"{pad}if (qs > {q}U) sub = ex + c{q};")
        out += [
            f"{pad}qsf = simd_shuffle(qs, (ushort)(base + f));",
            f"{pad}r -= _shfl_u64(sub, (ushort)(base + f));",
            f"{pad}p = " + (f"(long)(f * {u}U + qsf);" if first else f"p * {A}L + (long)(f * {u}U + qsf);"),
        ]
        return out

    def emit_path(pad: str, vox: str) -> list[str]:
        out = []
        for lv in range(1, L_lv):
            out.append(f"{pad}if (g == {(lv - 1) % G}U) {TRr(f'{int(offs[lv])}L + ({vox} / {A ** lv}L)')} += d;")
        return out

    L = [
        "#include <metal_stdlib>",
        "#pragma clang fp contract(off)",
        "using namespace metal;",
        _f64_msl.F64_CLOCK_MSL,
        agx_clock_msl_helpers(u64_to_f32=True, fast_ticks=False),
    ] + _wait_dt_helper(invs_lit)
    if eng.shifted():
        L.append(_KRATE_MSL)
    L.append(_simd_helpers_msl(G))
    L += [
        "struct RdmeWarpScl {",
        "    ulong tau_bits;",
        "    int init;",
        "    uint nwalkers;",
        "};",
        "",
        "kernel void kern_rdme_warp(",
        f"    device {cnt_t}* XS [[buffer(0)]],",
        "    device ulong* TR [[buffer(1)]],",
        "    device ulong* S [[buffer(2)]],",
        "    device long* EV [[buffer(3)]],",
        "    device ulong* MX [[buffer(4)]],",
        "    device long* FL [[buffer(5)]],",
        "    const device int* NB [[buffer(6)]],",
        f"    const device {deg_t}* DEG [[buffer(7)]],",
        "    constant RdmeWarpScl& SC [[buffer(8)]],",
        "    uint tid [[thread_position_in_grid]],",
        "    uint lane [[thread_index_in_simdgroup]]",
        ") {",
        f"    uint i = tid / {G}U;",
        f"    uint g = tid - i * {G}U;",
        "    uint base = lane - g;",
        "    if (i >= SC.nwalkers) return;",
        f"    ulong xbase = (ulong)i * {V * S}UL;",
        f"    ulong tbase = (ulong)i * {ntr}UL;",
        "    long fl = 0L;",
    ]
    if L_lv >= 2:
        L += [
            "    if (SC.init != 0) {",
            f"        for (long q = (long)g; q < {int(sizes[1])}L; q += {G}L) {{",
            "            ulong acc = 0UL;",
            f"            for (long cc = 0L; cc < {A}L; ++cc) {{",
            f"                long v = q * {A}L + cc;",
            f"                if (v < {V}L) {{",
            "                    long dg = (long)DEG[v];",
        ]
        L += [f"                    long x{k} = (long){X(f'v * {S}L + {k}L')};" for k in range(S)]
        L += [
            f"                    acc += ({_aprop_msl(eng, xn, 'dg')});",
            "                }",
            "            }",
            f"            {TRr(f'{int(offs[1])}L + q')} = acc;",
            "        }",
            "        simdgroup_barrier(mem_flags::mem_device);",
        ]
        for lv in range(2, L_lv):
            L += [
                f"        for (long q = (long)g; q < {int(sizes[lv])}L; q += {G}L) {{",
                "            ulong acc = 0UL;",
                f"            if (q * {A}L < {int(sizes[lv - 1])}L) {{",
                f"                for (long cc = 0L; cc < {A}L; ++cc) {{",
                f"                    acc += {TRr(f'{int(offs[lv - 1])}L + q * {A}L + cc')};",
                "                }",
                "            }",
                f"            {TRr(f'{int(offs[lv])}L + q')} = acc;",
                "        }",
                "        simdgroup_barrier(mem_flags::mem_device);",
            ]
        L.append("    }")

    L += [
        "    ulong s = S[i];",
        "    f64_t tau_b = SC.tau_bits;",
        "    f64_t t = 0UL;",
        "    long ev = 0L;",
        "    ulong mx = 0UL;",
        "    long k0 = 0L, p = 0L;",
        "    ulong incl = 0UL, ex = 0UL, rl = 0UL, sub = 0UL;",
        "    uint f = 0U, qs = 0U, qsf = 0U;",
    ]
    L += [f"    ulong e{q} = 0UL, c{q} = 0UL;" for q in range(u)]
    L.append("    while (true) {")
    top_k0 = f"{int(offs[L_lv - 1])}L + (long)g * {u}L" if L_lv >= 2 else f"(long)g * {u}L"
    L += emit_entries("        ", top_k0, L_lv == 1)
    L += [
        f"        ulong tot = _shfl_u64(incl, (ushort)(base + {G - 1}U));",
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
        "        float dt = _rdme_wait_dt(z1, tot);",
        "        t = f64_add_pos_f32(t, dt);",
        "        if (f64_gt(t, tau_b)) break;",
        "        ulong r = metal::mulhi(z2, tot);",
    ]
    L += emit_choose("        ", True)
    for lv in range(L_lv - 2, -1, -1):
        lv_k0 = f"{int(offs[lv])}L + p * {A}L + (long)g * {u}L" if lv >= 1 else f"p * {A}L + (long)g * {u}L"
        L += emit_entries("        ", lv_k0, lv == 0)
        L += emit_choose("        ", False)
    L += [
        "        long v = p;",
        f"        long b = v * {S}L;",
        "        long dg = (long)DEG[v];",
    ]
    L += [f"        long x{k} = (long){X(f'b + {k}L')};" for k in range(S)]
    L.append(f"        ulong a0 = {_aprop_msl(eng, xn, 'dg')};")
    hops = _emit_choice_msl(eng, L, xn)
    L += [f"        long y{k} = 0L;" for k in range(S)]
    L += [
        "        long bw = 0L;",
        "        long dw = 0L;",
        "        ulong aw0 = 0UL;",
        "        if (w >= 0L) {",
        f"            bw = w * {S}L;",
        "            dw = (long)DEG[w];",
    ]
    L += [f"            y{k} = (long){X(f'bw + {k}L')};" for k in range(S)]
    L.append(f"            aw0 = {_aprop_msl(eng, yn, 'dw')};")
    for s in hops:
        L.append(f"            if (sp == {s}) y{s} += 1L;")
    L.append("        }")
    _emit_overcount_msl(eng, L, hops, "        ", lean)
    L += [
        f"        ulong d = ({_aprop_msl(eng, xn, 'dg')}) - a0;",
        "        ulong dd2 = 0UL;",
        f"        if (w >= 0L) dd2 = ({_aprop_msl(eng, yn, 'dw')}) - aw0;",
        "        simdgroup_barrier(mem_flags::mem_device);",
        "        if (g == 0U) {",
    ]
    L += [f"            {X(f'b + {k}L')} = ({cnt_t})x{k};" for k in range(S)]
    L.append("            if (w >= 0L) {")
    L += [f"                {X(f'bw + {k}L')} = ({cnt_t})y{k};" for k in range(S)]
    L += ["            }", "        }"]
    L += emit_path("        ", "v")
    if L_lv >= 2:
        L += [
            "        if (w >= 0L) {",
            "            d = dd2;",
            "            simdgroup_barrier(mem_flags::mem_device);",
        ]
        L += emit_path("            ", "w")
        L.append("        }")
    L += [
        "        simdgroup_barrier(mem_flags::mem_device);",
        "        ev += 1L;",
        "    }",
        "    if (g == 0U) {",
        "        S[i] = s;",
        "        EV[i] += ev;",
        "        if (mx > MX[i]) MX[i] = mx;",
        "        if (fl > FL[i]) FL[i] = fl;",
        "    }",
        "}",
    ]
    sig = [
        ("XS", "array", cnt_t, None),
        ("TR", "array", "ulong", None),
        ("S", "array", "ulong", None),
        ("EV", "array", "long", None),
        ("MX", "array", "ulong", None),
        ("FL", "array", "long", None),
        ("NB", "array", "int", None),
        ("DEG", "array", deg_t, None),
        ("SC", "bytes", None, None),
    ]
    kern = _metal.MetalKernel("\n".join(L), "kern_rdme_warp", sig, tg_mult_of_tew=True)
    _KERNEL_CACHE[key] = kern
    return kern


def metal_run_warp(eng, kern: _metal.MetalKernel, dNB: _metal.MetalArray, dDEG: _metal.MetalArray,
                   X: np.ndarray, Sd: np.ndarray, n: int, times, chunks: int, cnt: str):
    V, S = eng.lat.V, eng.S
    dXS = _metal.to_device(np.ascontiguousarray(X))
    dTR = _metal.device_array((n, max(1, eng.ntr)), U64, storage_mode=_metal.STORAGE_PRIVATE, zero=False)
    dS = _metal.to_device(Sd)
    dEV = _metal.device_array(n, I64)
    dMX = _metal.device_array(n, U64)
    dFL = _metal.device_array(n, I64)
    FLv = dFL._mapped_view()
    XSv = dXS._mapped_view()

    tpb = max(32, ((int(eng.tpb) + 31) // 32) * 32)
    blocks = (eng.G * n + tpb - 1) // tpb
    out, t_prev, sec, first = [], 0.0, 0.0, True
    for t in times:
        span = float(t) - t_prev
        t_prev = float(t)
        tau_c = _f64_u64(span / chunks)
        t0 = time.perf_counter()
        if chunks == 1:
            scl = struct.pack("<QiI", tau_c, 1 if first else 0, int(n))
            first = False
            kern[blocks, tpb](dXS, dTR, dS, dEV, dMX, dFL, dNB, dDEG, scl)
            _metal.synchronize()
        else:
            ops = []
            for _ in range(chunks):
                scl = struct.pack("<QiI", tau_c, 1 if first else 0, int(n))
                first = False
                ops.append({"kernel": kern, "blocks": blocks, "tpb": tpb,
                            "args": (dXS, dTR, dS, dEV, dMX, dFL, dNB, dDEG, scl)})
            _metal.dispatch_batch(ops, single_encoder=True)
        sec += time.perf_counter() - t0
        if FLv.any():
            return None, None, None, None, sec
        out.append(XSv.reshape(n, V, S).astype(I32, copy=True))
    EV = dEV.take_host()
    MX = dMX.take_host()
    Sd_out = dS.take_host()
    return out, EV, MX, Sd_out, sec
