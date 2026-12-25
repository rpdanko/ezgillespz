"""
Score-carrying generated kernel (used by ezgillespz.we_score): the package's generated walker (codegen_kernel, stored
style) with P float64 score columns per walker. For parameter group g (reactions with groups[q] == g, theta_g = ln of
their shared rate constant, mass-action so each a_q is linear in it):

    SC[i, g] += N_g - (integral over the segment of a_g(X_s) ds)

N_g = firings of the group's reactions, a_g = their summed propensity at the simulated (rounded) constants. The draws,
clock, choice and update lines are codegen_kernel's own: the trajectory is that kernel's bit for bit. The integral
uses the walker's own float64 clock (t_new - t_old, cut at tau) times the group's integer propensity converted once
to float64; the 2^-bits factor (a power of two, exact) is applied at the end of each launch.

Refused: functional rate laws, guard. CUDA compiles without FMA / LTO (nofma) and Metal uses exact 0-ULP Soft-FP64
(no FMA) so GPU = CPU for SC too. AMD (HIP) is refused: the score has not been checked there.
"""
VERSION = "score_kernel 1.1 (23 Dec 2026): generated walker + per-group score columns; count wraps flagged, HIP refused"

import math, struct, time
import numpy as np

from . import _inputs
import numba as nb
from . import codegen_kernel as cg
from . import species_kernel as sk
from .species_kernel import seeds_for, _nlog

_CACHE = {}


def check_groups(model, groups):
    g = np.asarray(groups, dtype=np.int64).ravel()
    if g.shape != (model.nr,):
        raise ValueError("score groups: one entry per reaction (%d), got %d" % (model.nr, g.size))
    if (g < -1).any() or not (g >= 0).any():
        raise ValueError("score groups: parameter index >= 0 per reaction, or -1 (not a parameter); at least one")
    P = int(g.max()) + 1
    missing = sorted(set(range(P)) - set(g[g >= 0].tolist()))
    if missing:
        raise ValueError("score groups: parameter(s) %s have no reaction" % missing)
    if model.has_functions:
        raise NotImplementedError("score: functional rate laws are refused (a rate is then not linear in its constant)")
    for q in range(model.nr):
        if g[q] >= 0 and model.rfun[q] >= 0:
            raise NotImplementedError("score: reaction %d has a functional rate" % q)
    return g, P


def score_source(model, groups, plant=None):
    """The walker source with score lines. plant="flip0": group 0's score accumulated with the wrong sign (the
    check's planted fault)."""
    g, P = check_groups(model, groups)
    ns, nr = model.ns, model.nr
    L = ["def walker(X, i, s, tau, FT, SC):"]
    L += ["    x%d = X[i, %d]" % (k, k) for k in range(ns)]
    L += ["    t = T(0.0)", "    ev = 0", "    mx = UZERO"]
    L += ["    n%d = 0" % p for p in range(P)]
    L += ["    a%d = T(0.0)" % p for p in range(P)]
    L += ["    while True:"]
    for q in range(nr):
        L.append("        c%d = %s%s" % (q, "" if q == 0 else "c%d + " % (q - 1), cg._term(model, q)))
    L.append("        tot = c%d" % (nr - 1))
    L += ["        if tot == UZERO:", "            break",
          "        if tot >= LIMIT:", "            ev = OVERFLOW", "            break",
          "        if tot > mx:", "            mx = tot"]
    for name in ("z1", "z2"):
        L += ["        s = s + GAMMA", "        z = s", "        z = (z ^ (z >> S30)) * M1",
              "        z = (z ^ (z >> S27)) * M2", "        %s = z ^ (z >> S31)" % name]
    # group propensities (integer, exact: the running sums are < 2^62), then the holding interval's integral
    acc = []
    for p in range(P):
        qs = [q for q in range(nr) if g[q] == p]
        terms = ["(c%d - c%d)" % (q, q - 1) if q > 0 else "c0" for q in qs]
        acc.append("ag%d = %s" % (p, " + ".join(terms)))
    L += ["        told = t",
          "        t = t + T(nlog(z1 >> S40) / (F(tot) * INVS))",
          "        if t > tau:",
          "            dtt = tau - told"]
    L += ["            " + a for a in acc]
    L += ["            a%d = a%d + T(ag%d) * dtt" % (p, p, p) for p in range(P)]
    L += ["            break",
          "        dtt = t - told"]
    L += ["        " + a for a in acc]
    L += ["        a%d = a%d + T(ag%d) * dtt" % (p, p, p) for p in range(P)]
    L += ["        zl = z2 & M32", "        zh = z2 >> S32", "        tl = tot & M32", "        th = tot >> S32",
          "        ll = zl * tl", "        lh = zl * th", "        hl = zh * tl",
          "        r = zh * th + (lh >> S32) + (hl >> S32) + (((ll >> S32) + (lh & M32) + (hl & M32)) >> S32)",
          "        j = 0"]
    L += ["        j += int(r >= c%d)" % q for q in range(nr - 1)]
    _tree(model, g, 0, nr, 8, L)
    L += ["        ev += 1"]
    L += ["    X[i, %d] = x%d" % (k, k) for k in range(ns)]
    for p in range(P):
        sign = "-" if (plant == "flip0" and p == 0) else "+"
        L.append("    SC[i, %d] = SC[i, %d] %s (T(n%d) - a%d * INVS64)" % (p, p, sign, p, p))
    L += ["    return s, ev, mx"]
    return "\n".join(L)


def _tree(model, g, lo, hi, ind, out):
    """codegen_kernel._update_tree, plus the group's firing count at each leaf."""
    pad = " " * ind
    if hi - lo == 1:
        ups = ["x%d += %d" % (model.si[p], model.sv[p]) for p in range(model.sp[lo], model.sp[lo + 1])]
        if g[lo] >= 0:
            ups.append("n%d += 1" % g[lo])
        out += [pad + u for u in (ups or ["pass"])]
        return
    mid = (lo + hi) // 2
    out.append(pad + "if j < %d:" % mid)
    _tree(model, g, lo, mid, ind + 4, out)
    out.append(pad + "else:")
    _tree(model, g, mid, hi, ind + 4, out)


def make_walker(model, groups, nlog=None, plant=None):
    src = score_source(model, groups, plant)
    base = cg.make_walker(model, "stored", nlog=nlog)          # the generated kernel's environment (literals, constants)
    env = dict(base.__ezg_env__)
    env["INVS64"] = np.float64(2.0 ** -model.scale_bits)
    exec(src, env)
    fn = env["walker"]
    fn.__ezg_src__ = src
    fn.__ezg_env__ = {k: v for k, v in env.items() if k != "walker"}
    return fn


def _key(model, groups, backend, plant):
    return (backend, model.scale_bits, score_source(model, groups, plant), model.K.tobytes())


class CpuEngineGS:
    """Score-carrying generated kernel on the CPU (all threads)."""

    def __init__(self, model, groups, plant=None):
        self.m = model
        self.groups, self.P = check_groups(model, groups)
        self.FT = np.ascontiguousarray(model.FT)
        key = _key(model, self.groups, "cpu", plant)
        if key in _CACHE:
            self._run, self.compile_seconds = _CACHE[key], 0.0
            return
        t0 = time.perf_counter()
        w = nb.njit(error_model="numpy")(make_walker(model, self.groups, plant=plant))

        @nb.njit(parallel=True, error_model="numpy")
        def run(X, S, EV, MX, SC, tau, FT):
            for i in nb.prange(X.shape[0]):
                s, ev, mx = w(X, i, S[i], tau, FT, SC)
                S[i] = s
                EV[i] += ev
                if mx > MX[i]:
                    MX[i] = mx
        x = np.ascontiguousarray(np.tile(model.x0, (2, 1)), dtype=np.int32)
        cg._on_big_stack(lambda: run(x, seeds_for(2, 1), np.zeros(2, np.int64), np.zeros(2, np.uint64),
                                     np.zeros((2, self.P)), 0.0, self.FT))
        self._run = run
        self.compile_seconds = time.perf_counter() - t0
        _CACHE[key] = run

    @cg.flagged_segment
    def segment(self, X, seed, tau, chunks=1, count=False, SC=None):
        _inputs.segment_args(X, self.m.ns, tau, chunks)   # sweep 1 Dec F1: tau NaN hung, bad X / chunks ran silently
        X = np.ascontiguousarray(X, dtype=np.int32).copy(); n = len(X)
        SC = np.zeros((n, self.P)) if SC is None else np.ascontiguousarray(SC, dtype=np.float64).copy()
        S = seeds_for(n, seed); EV = np.zeros(n, np.int64); MX = np.zeros(n, np.uint64)
        t0 = time.perf_counter()
        for _ in range(chunks):
            self._run(X, S, EV, MX, SC, tau / chunks, self.FT)
        return {"X": X, "SC": SC, "events": EV, "max_total": MX, "seconds": time.perf_counter() - t0,
                "init_seconds": 0.0}


def _f32_msl(val):
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return "as_type<float>(0x%08Xu)" % bits


def _f64_bits_u64(val):
    return struct.unpack("<Q", struct.pack("<d", float(val)))[0]


def _term_msl(model, q):
    parts, prev, m = ["%dUL" % int(model.K[q])], -1, 0
    for s in model.reactants[q]:
        m = m + 1 if s == prev else 0
        prev = s
        parts.append("(ulong)(long)x%d" % s if m == 0 else "((ulong)(long)x%d - %dUL)" % (s, m))
    return " * ".join(parts)


def _tree_msl(model, g, lo, hi, ind, out):
    pad = " " * ind
    if hi - lo == 1:
        for p in range(model.sp[lo], model.sp[lo + 1]):
            out.append("%sx%d += %d;" % (pad, model.si[p], model.sv[p]))
        if g[lo] >= 0:
            out.append("%sn%d += 1L;" % (pad, int(g[lo])))
        return
    mid = (lo + hi) // 2
    out.append("%sif (j < %d) {" % (pad, mid))
    _tree_msl(model, g, lo, mid, ind + 4, out)
    out.append("%s} else {" % pad)
    _tree_msl(model, g, mid, hi, ind + 4, out)
    out.append("%s}" % pad)


def _metal_gs_msl(model, g, P, plant=None):
    """Direct Metal Shading Language kernel for GpuEngineGS with exact 0-ULP Soft-FP64 clock and scores (no FMA)."""
    from ._py2msl import agx_clock_msl_helpers, agx_nlog_msl_helpers
    from .nf import _f64_msl

    ns, nr = int(model.ns), int(model.nr)
    invs_lit = _f32_msl(np.float32(2.0 ** -model.scale_bits))
    invs64_bits = _f64_msl.f64_bits(2.0 ** -model.scale_bits)
    use_int_clock = (sk.CLOCK != "libm")

    L = [
        "#include <metal_stdlib>",
        "#pragma clang fp contract(off)",
        "using namespace metal;",
        _f64_msl.F64_CLOCK_MSL,
        _f64_msl.F64_MATH_MSL,
        """
static __attribute__((noinline, const)) f64_t _gs_acc_pos(f64_t acc, ulong ag, f64_t dtt) {
    f64_t a = f64_from_u64(ag);
    f64_t prod;
    uint ea = (uint)(a >> 52);
    uint eb = (uint)(dtt >> 52);
    if (ea - 1U < 2046U && eb - 1U < 2046U) {
        ulong ma = ((a & F64_MANT) | (1UL << 52)) << 11;
        ulong mb = ((dtt & F64_MANT) | (1UL << 52)) << 11;
        ulong hi = metal::mulhi(ma, mb);
        ulong lo = ma * mb;
        uint norm = (uint)(hi >> 63);
        int exp = (int)ea + (int)eb - 1023 + (int)norm;
        if (exp > 0 && exp < 2047) {
            uint sh = 10U + norm;
            ulong mant = hi >> sh;
            ulong rb = (hi >> (sh - 1U)) & 1UL;
            ulong sticky = (hi & ((1UL << (sh - 1U)) - 1UL)) | lo;
            if (rb != 0UL && (sticky != 0UL || (mant & 1UL) != 0UL)) {
                mant += 1UL;
                if (mant >= (1UL << 53)) { mant >>= 1; exp += 1; }
            }
            prod = (exp < 2047) ? (((ulong)(uint)exp << 52) | (mant & F64_MANT)) : f64_mul(a, dtt);
        } else {
            prod = f64_mul(a, dtt);
        }
    } else {
        prod = f64_mul(a, dtt);
    }
    if (acc == 0UL) return prod;
    if (prod == 0UL) return acc;
    ea = (uint)(acc >> 52);
    eb = (uint)(prod >> 52);
    if (ea - 1U < 2046U && eb - 1U < 2046U) {
        ulong ma = (acc & F64_MANT) | (1UL << 52);
        ulong mb = (prod & F64_MANT) | (1UL << 52);
        if (ea < eb) {
            uint te = ea; ea = eb; eb = te;
            ulong tm = ma; ma = mb; mb = tm;
        }
        uint diff = ea - eb;
        if (diff == 0U) {
            ulong s = ma + mb;
            ulong m = (s >> 1) + (s & ((s >> 1) & 1UL));
            ea += 1U;
            return (ea >= 2047U) ? F64_INF : (((ulong)ea << 52) | (m & F64_MANT));
        }
        if (diff >= 54U) return ((ulong)ea << 52) | (ma & F64_MANT);
        ulong shifted = mb >> diff;
        ulong rem = mb << (64U - diff);
        ulong s = ma + shifted;
        if (s >= (1UL << 53)) {
            ulong m = s >> 1;
            ea += 1U;
            if ((s & 1UL) != 0UL && (rem != 0UL || (m & 1UL) != 0UL)) {
                m += 1UL;
                if (m >= (1UL << 53)) { m >>= 1; ea += 1U; }
            }
            return (ea >= 2047U) ? F64_INF : (((ulong)ea << 52) | (m & F64_MANT));
        } else {
            if (rem > 0x8000000000000000UL || (rem == 0x8000000000000000UL && (s & 1UL) != 0UL)) {
                s += 1UL;
                if (s >= (1UL << 53)) { s >>= 1; ea += 1U; }
            }
            return (ea >= 2047U) ? F64_INF : (((ulong)ea << 52) | (s & F64_MANT));
        }
    }
    return f64_add(acc, prod);
}
""",
        agx_clock_msl_helpers(u64_to_f32=True, fast_ticks=False),
    ]
    if use_int_clock:
        L.append(agx_nlog_msl_helpers())
        L.append(
            "static inline float _gs_wait_dt(ulong z1, ulong tot) {\n"
            "    float nlog_v = _nlog_rawE(z1 >> 40) * 9.313225746154785e-10f;\n"
            f"    return nlog_v / (_u64_to_f32_lt62(tot) * {invs_lit});\n"
            "}\n"
        )
    else:
        L.append(
            "static inline float _gs_wait_dt(ulong z1, ulong tot) {\n"
            "    float u = ((float)(z1 >> 40) + 0.5f) * 5.9604644775390625e-8f;\n"
            "    float nlog_v = -metal::log(u);\n"
            f"    return nlog_v / (_u64_to_f32_lt62(tot) * {invs_lit});\n"
            "}\n"
        )
    L += [
        "struct GsScalars {",
        "    ulong tau_bits;",
        "    uint nwalkers;",
        "    uint _pad;",
        "};",
        "",
        "kernel void kern_gs(",
        "    device int* X [[buffer(0)]],",
        "    device ulong* S [[buffer(1)]],",
        "    device long* EV [[buffer(2)]],",
        "    device ulong* MX [[buffer(3)]],",
        "    device ulong* SC [[buffer(4)]],",
        "    constant GsScalars& SL [[buffer(5)]],",
        "    uint i [[thread_position_in_grid]]",
        ") {",
        "    if (i >= SL.nwalkers) return;",
        "    ulong s = S[i];",
        "    f64_t tau_b = SL.tau_bits;",
    ]
    if ns > 0:
        L.append("    ulong xbase = (ulong)i * %dUL;" % ns)
        L += ["    int x%d = X[xbase + %dUL];" % (k, k) for k in range(ns)]
    L += [
        "    f64_t t = 0UL;",
        "    long ev = 0L;",
        "    ulong mx = 0UL;",
    ]
    L += ["    long n%d = 0L;" % p for p in range(P)]
    L += ["    f64_t a%d = 0UL;" % p for p in range(P)]
    L.append("    while (true) {")
    for q in range(nr):
        L.append("        ulong c%d = %s%s;" % (q, "" if q == 0 else "c%d + " % (q - 1), _term_msl(model, q)))
    L += [
        "        ulong tot = c%d;" % (nr - 1),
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
        "        f64_t told = t;",
        "        float dt = _gs_wait_dt(z1, tot);",
        "        t = f64_add_pos_f32(t, dt);",
    ]
    acc = []
    for p in range(P):
        qs = [q for q in range(nr) if g[q] == p]
        terms = ["(c%d - c%d)" % (q, q - 1) if q > 0 else "c0" for q in qs]
        acc.append("ulong ag%d = %s;" % (p, " + ".join(terms)))
    L += [
        "        if (f64_gt(t, tau_b)) {",
        "            f64_t dtt = f64_sub(tau_b, told);",
    ]
    L += ["            " + a for a in acc]
    L += ["            if (ag%d != 0UL) a%d = _gs_acc_pos(a%d, ag%d, dtt);" % (p, p, p, p) for p in range(P)]
    L += [
        "            break;",
        "        }",
        "        f64_t dtt = f64_sub(t, told);",
    ]
    L += ["        " + a for a in acc]
    L += ["        if (ag%d != 0UL) a%d = _gs_acc_pos(a%d, ag%d, dtt);" % (p, p, p, p) for p in range(P)]
    L += [
        "        ulong r = metal::mulhi(z2, tot);",
        "        int j = 0;",
    ]
    for q in range(nr - 1):
        L.append("        j += (int)(r >= c%d);" % q)
    _tree_msl(model, g, 0, nr, 8, L)
    L += [
        "        ev += 1L;",
        "    }",
    ]
    if ns > 0:
        L += ["    X[xbase + %dUL] = x%d;" % (k, k) for k in range(ns)]
    L.append("    ulong scbase = (ulong)i * %dUL;" % P)
    for p in range(P):
        op = "f64_sub" if (plant == "flip0" and p == 0) else "f64_add"
        L.append(
            f"    SC[scbase + {p}UL] = {op}(SC[scbase + {p}UL], "
            f"f64_sub(f64_from_i64(n{p}), f64_mul(a{p}, {invs64_bits})));"
        )
    L += [
        "    S[i] = s;",
        "    EV[i] += ev;",
        "    if (mx > MX[i]) MX[i] = mx;",
        "}",
    ]
    return "\n".join(L)


class GpuEngineGS:
    """Score-carrying generated kernel on CUDA (nofma) and Metal (exact 0-ULP Soft-FP64, no FMA)."""

    def __init__(self, model, groups, tpb=128, backend=None, plant=None):
        from ._backend import GpuKernelSpec, KernelSpec, get_backend
        self.backend = backend or get_backend("auto")
        if self.backend is None:
            from ._backend import no_gpu_error
            raise no_gpu_error()
        from ._backend import refuse_hip
        refuse_hip(self.backend, "the score-carrying kernel")
        self.m, self.tpb = model, tpb
        self.groups, self.P = check_groups(model, groups)
        if self.backend.name == "metal":
            from . import _metal
            mkey = ("metal-gs", sk.CLOCK) + _key(model, self.groups, "metal", plant)
            if mkey in _CACHE:
                self._metal_kern, self.compile_seconds = _CACHE[mkey], 0.0
                self._kernels = None
                return
            t0 = time.perf_counter()
            msl = _metal_gs_msl(model, self.groups, self.P, plant=plant)
            sig = [
                ("X", "array", "int", None),
                ("S", "array", "ulong", None),
                ("EV", "array", "long", None),
                ("MX", "array", "ulong", None),
                ("SC", "array", "ulong", None),
                ("SL", "bytes", None, None),
            ]
            kern = _metal.MetalKernel(msl, "kern_gs", sig)
            self._metal_kern = kern
            self._kernels = None
            self.compile_seconds = time.perf_counter() - t0
            _CACHE[mkey] = kern
            return
        self._metal_kern = None
        key = _key(model, self.groups, self.backend.name, plant)
        if key in _CACHE:
            self._kernels, self.compile_seconds = _CACHE[key], 0.0
            return
        t0 = time.perf_counter()
        w = make_walker(model, self.groups, self.backend.device_function(_nlog), plant=plant)
        constants = {k: v for k, v in w.__ezg_env__.items() if k != "walker"}
        walk = KernelSpec(
            "kern", self.backend.device_function(w), scalars={"tau": np.float64},
            tables=[("FT", np.ascontiguousarray(model.FT))],
            arrays={"X": (np.int32, model.ns), "S": (np.uint64, None),
                    "EV": (np.int64, None), "MX": (np.uint64, None), "SC": (np.float64, self.P)},
            subs={"i": None, "s": "S"},
            writeback=[("set", "S", 0), ("add", "EV", 1), ("max", "MX", 2)],
            constants=constants, module_globals=dict(vars(cg)), nofma=True)
        self._kernels = self.backend.build(GpuKernelSpec(key, None, self.backend.finish_spec(walk)))
        self.compile_seconds = time.perf_counter() - t0
        _CACHE[key] = self._kernels

    @cg.flagged_segment
    def segment(self, X, seed, tau, chunks=1, count=False, SC=None):
        _inputs.segment_args(X, self.m.ns, tau, chunks)   # sweep 1 Dec F1: tau NaN hung, bad X / chunks ran silently
        be = self.backend
        n = len(X)
        SC = np.zeros((n, self.P), dtype=np.float64) if SC is None else np.ascontiguousarray(SC, dtype=np.float64)
        if n == 0:
            return {"X": np.ascontiguousarray(X, dtype=np.int32).copy(), "SC": SC.copy(),
                    "events": np.zeros(0, np.int64), "max_total": np.zeros(0, np.uint64),
                    "seconds": 0.0, "init_seconds": 0.0}
        if self._metal_kern is not None:
            from . import _metal
            dX = _metal.to_device(np.ascontiguousarray(X, dtype=np.int32))
            dS = _metal.to_device(seeds_for(n, seed))
            dEV = _metal.device_array(n, np.int64)
            dMX = _metal.device_array(n, np.uint64)
            dSC = _metal.to_device(np.ascontiguousarray(SC.view(np.uint64)))
            blocks = (n + self.tpb - 1) // self.tpb
            scl = struct.pack("<QII", _f64_bits_u64(float(tau) / chunks), int(n), 0)
            t0 = time.perf_counter()
            if chunks == 1:
                self._metal_kern[blocks, self.tpb](dX, dS, dEV, dMX, dSC, scl)
                _metal.synchronize()
            else:
                _metal.dispatch_batch([
                    {"kernel": self._metal_kern, "blocks": blocks, "tpb": self.tpb,
                     "args": (dX, dS, dEV, dMX, dSC, scl), "repeat": int(chunks)}
                ], single_encoder=True)
            dt = time.perf_counter() - t0
            return {"X": dX.take_host(), "SC": dSC.take_host().view(np.float64),
                    "events": dEV.take_host(), "max_total": dMX.take_host(),
                    "seconds": dt, "init_seconds": 0.0}
        dX = be.to_device(np.ascontiguousarray(X, dtype=np.int32))
        dS = be.to_device(seeds_for(n, seed))
        dEV = be.to_device(np.zeros(n, np.int64)); dMX = be.to_device(np.zeros(n, np.uint64))
        dSC = be.to_device(SC.copy())
        blocks = (n + self.tpb - 1) // self.tpb
        arrays = dict(X=dX, S=dS, EV=dEV, MX=dMX, SC=dSC)
        be.synchronize()
        t0 = time.perf_counter()
        for _ in range(chunks):
            self._kernels.launch_walk(blocks, self.tpb, arrays, {"tau": tau / chunks, "nwalkers": n})
        be.synchronize()
        dt = time.perf_counter() - t0
        return {"X": dX.copy_to_host(), "SC": dSC.copy_to_host(), "events": dEV.copy_to_host(),
                "max_total": dMX.copy_to_host(), "seconds": dt, "init_seconds": 0.0}
