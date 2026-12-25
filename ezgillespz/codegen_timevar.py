"""
Time-dependent rate constants in the generated-code kernel, exactly, by thinning folded into the reaction choice.

BioNetGen's time() rate laws are on the project's unsupported list (docs/KNOWN_ISSUES.md #13), and time-varying
inputs -- dosing schedules, periodic forcing, seasonal transmission, warm-up profiles -- are a feature every field
surveyed asks for. The exact algorithm is thinning (Lewis & Shedler
1979; Ogata 1981; for reaction networks Voliotis, Thomas, Grima & Barnes 2016, "Extrande"), and it costs almost
nothing here because it folds into the existing selection step:

  * a time-varying reaction q has a rate k_q(t) given as a table over a time grid (piecewise constant on the grid --
    any schedule, forcing or tabulated function), with a bound kmax_q >= k_q(t) for all t;
  * the walker draws its waiting time from the BOUND total  B(x) = sum_q kmax_q * h_q(x)  (h_q the reactant product),
    which depends on the state only, so between accepted events the bound process is an ordinary Poisson process;
  * it draws r uniform in [0, B) as now, computes the ACTUAL prefix sums  d_q = sum_{p<=q} k_p(t) h_p(x)  at the
    current time, and: if r >= d_last the event is a null event (the state does not change, time has advanced);
    otherwise reaction j is the first with r < d_j.  Because d_last <= B, this is precisely "a null reaction with
    propensity B - a0(x, t) placed last", and one draw serves acceptance and selection.  Exact for the tabulated rate
    law; the kernels' arithmetic stays 64-bit integer; GPU = CPU holds (the time bin is floor((t0 + t) / dt) in
    float64, identical on CPU and CUDA).

Null events are not counted in `events` (they do not change the law of the state; the lazy engine's docstring makes
the same point about its null reactions); their number is returned separately as `nulls`.

Cost per event: a second set of prefix sums for the time-varying reactions (constant-rate reactions share one
prefix), one table row read per event, one more comparison. Efficiency = mean acceptance = E[a0(x,t)] / E[B(x)];
a forcing that swings by a factor 2 wastes about a third of the draws on the varying reactions' share.

Use:
    from ezgillespz import codegen_timevar as tv
    sched = tv.Schedule(t_grid_edges, {q: k_q_values_per_bin, ...})     # bins [edge_i, edge_{i+1}), last bin extends
    eng = tv.CpuEngineGT(model, sched)  /  tv.GpuEngineGT(model, sched)
    out = eng.segment(X, seed, tau, t0=segment_start_time)
Scale: model.set_scale must hold the BOUND total (choose it with kmax in place of k; `prepare_bounded` does this).
The grid must be uniform; the walker's source is the "stored" style of codegen_kernel with a second set of prefix
sums.

Check: validation/codegen_timevar_check.py --
    a linear chain  0 -> A at k(t) = k0 (1 + 0.8 sin 2 pi t / P),  A -> B,  B -> 0,  from empty: both counts are
    Poisson at every time with means given by a piecewise-exact ODE solution on the same grid; 200,000 walkers,
    z-scores of means and variances at several times; CPU = GPU identity when a GPU is present.
Prototyped 7 October 2026: |z| <= 2.4 over 16 comparisons, 77 % of draws
accepted, GPU = CPU on the RTX 5060.
"""
import math, struct, time

import numpy as np
import numba as nb

from . import codegen_kernel as cg
from . import species_kernel as sk
from .species_kernel import seeds_for, _nlog
from . import _inputs

I32, I64, U64, F64 = np.int32, np.int64, np.uint64, np.float64


class Schedule:
    """Time-varying rate constants on one grid: edges (nbins + 1 increasing times); rates {reaction: (nbins,) array}.
    Before the first edge the first bin applies, after the last edge the last bin."""

    def __init__(self, edges, rates):
        self.edges = np.asarray(edges, F64)
        if len(self.edges) < 2 or not np.all(np.diff(self.edges) > 0):
            raise ValueError("edges must be at least two increasing times")
        d = np.diff(self.edges)
        if not np.allclose(d, d[0], rtol=1e-12, atol=0):
            raise ValueError("the schedule needs a uniform grid (bin = floor((t - t0) / dt))")
        self.dt, self.t_first, self.nbins = float(d[0]), float(self.edges[0]), len(d)
        self.rates = {int(q): np.asarray(v, F64) for q, v in rates.items()}
        for q, v in self.rates.items():
            if v.shape != (self.nbins,) or not (np.isfinite(v) & (v >= 0)).all():     # NaN too (sweep 29 Nov Q4)
                raise ValueError("reaction %d: need %d finite non-negative rates" % (q, self.nbins))
        self.kmax = {q: float(v.max()) for q, v in self.rates.items()}

    def value(self, q, t):
        b = np.clip(np.floor((np.asarray(t, F64) - self.t_first) / self.dt).astype(I64), 0, self.nbins - 1)
        return self.rates[q][b]


def _check_reactions(model, sched):
    """The schedule's keys must be reactions of the model (sweep 29 Nov Q5: key -1 drove the last reaction)."""
    bad = [q for q in sched.rates if not 0 <= q < model.nr]
    if bad:
        raise ValueError("schedule keyed by %s: reactions are numbered 0..%d" % (bad, model.nr - 1))


def _grid_key(sched):
    """The grid constants frozen into the walker (INVDT, TFIRST, NBM1): part of every cache key (sweep 29 Nov Q1)."""
    return (sched.dt, sched.t_first, sched.nbins)


def prepare_bounded(model, sched, target_events=2000.0, headroom_bits=6):
    """Segment length and fixed-point scale from a pilot with every time-varying rate at its bound (the bound total
    is what the clock sees). Returns tau; the model's scale is set."""
    import ezgillespz as gg
    _check_reactions(model, sched)
    saved = model.rates.copy()
    bits = getattr(model, "scale_bits", None)      # so a failing pilot is not hidden by the finally (sweep 29 Nov Q9)
    try:
        for q, kmax in sched.kmax.items():
            model.rates[q] = kmax
        tau = gg.prepare(model, target_events=target_events, headroom_bits=headroom_bits)
        bits = model.scale_bits
    finally:
        model.rates[:] = saved
        if bits is not None:
            model.set_scale(bits)
    return tau


def tables(model, sched):
    """KT (nbins, nr) uint64: fixed-point k_q(t) per bin for time-varying q, 0 elsewhere; KB (nr,) the bound constants."""
    _check_reactions(model, sched)
    bits = model.scale_bits
    KT = np.zeros((sched.nbins, model.nr), U64)
    KB = np.rint(model.rates * 2.0 ** bits).astype(U64)
    for q, v in sched.rates.items():
        k = np.rint(v * 2.0 ** bits)
        if (k[v > 0] < 1).any():
            raise ValueError("scale 2^%d cannot hold the smallest rate of reaction %d" % (bits, q))
        KT[:, q] = k.astype(U64)
        KB[q] = U64(int(np.rint(sched.kmax[q] * 2.0 ** bits)))
    return np.ascontiguousarray(KT), np.ascontiguousarray(KB)


# ----------------------------------------------------------------------------- source
def _term_h(model, q):
    """Source for the reactant product h_q(x) (falling factorial for repeated reactants), or '' for zero reactants."""
    parts, prev, m = [], -1, 0
    for s in model.reactants[q]:
        m = m + 1 if s == prev else 0
        prev = s
        parts.append("U(x%d)" % s if m == 0 else "(U(x%d) - U(%d))" % (s, m))
    return " * ".join(parts)


def walker_source(model, sched):
    """The generated walker with time-varying reactions: bound prefix sums for the clock and the draw, actual prefix
    sums at the current time for acceptance and selection."""
    if model.has_functions:
        raise ValueError("time-varying rates handle constant-rate networks plus the schedule (no functional rate laws)")
    nr, ns = model.nr, model.ns
    varying = sorted(sched.rates)
    L = ["def walker(X, i, s, tau, FT, KT, t0):"]
    L += ["    x%d = X[i, %d]" % (k, k) for k in range(ns)]
    L += ["    t = T(0.0)", "    ev = 0", "    nulls = 0", "    mx = UZERO", "    while True:"]
    # bound prefix sums c_q (KB: kmax for varying reactions, K otherwise)
    for q in range(nr):
        h = _term_h(model, q)
        term = "KB%d" % q + (" * " + h if h else "")
        L.append("        c%d = %s%s" % (q, "" if q == 0 else "c%d + " % (q - 1), term))
    L += ["        tot = c%d" % (nr - 1),
          "        if tot == UZERO:", "            break",
          "        if tot >= LIMIT:", "            ev = OVERFLOW", "            break",
          "        if tot > mx:", "            mx = tot"]
    for name in ("z1", "z2"):
        L += ["        s = s + GAMMA", "        z = s", "        z = (z ^ (z >> S30)) * M1",
              "        z = (z ^ (z >> S27)) * M2", "        %s = z ^ (z >> S31)" % name]
    L += ["        t = t + T(nlog(z1 >> S40) / (F(tot) * INVS))",
          "        if t > tau:", "            break",
          "        zl = z2 & M32", "        zh = z2 >> S32", "        tl = tot & M32", "        th = tot >> S32",
          "        ll = zl * tl", "        lh = zl * th", "        hl = zh * tl",
          "        r = zh * th + (lh >> S32) + (hl >> S32) + (((ll >> S32) + (lh & M32) + (hl & M32)) >> S32)",
          # the time bin, from the absolute time (float64 on CPU and CUDA alike)
          "        tb = int((t0 + t - TFIRST) * INVDT)",
          "        if tb < 0:", "            tb = 0",
          "        if tb > NBM1:", "            tb = NBM1"]
    # actual prefix sums d_q at this time: the varying reactions read the table; the rest reuse KB (= K)
    for q in range(nr):
        h = _term_h(model, q)
        kq = ("KT[tb, %d]" % q) if q in sched.rates else ("KB%d" % q)
        term = kq + (" * " + h if h else "")
        L.append("        d%d = %s%s" % (q, "" if q == 0 else "d%d + " % (q - 1), term))
    L += ["        if r >= d%d:" % (nr - 1), "            nulls += 1", "            continue",        # thinning: null event
          "        j = 0"]
    L += ["        j += int(r >= d%d)" % q for q in range(nr - 1)]
    cg._update_tree(model, 0, nr, 8, L)
    L += ["        ev += 1"]
    L += ["    X[i, %d] = x%d" % (k, k) for k in range(ns)]
    L += ["    return s, ev, mx, nulls"]
    return "\n".join(L)


def make_walker(model, sched, KB, nlog=None):
    env = {"math": math, "F": cg.F, "T": cg.T, "U": cg.U, "GAMMA": cg.GAMMA, "M1": cg.M1, "M2": cg.M2, "S30": cg.S30,
           "S27": cg.S27, "S31": cg.S31, "S32": cg.S32, "S40": cg.S40, "M32": cg.M32, "UZERO": cg.UZERO,
           "LIMIT": cg.LIMIT, "HALF": cg.HALF, "INV24": cg.INV24, "OVERFLOW": cg.OVERFLOW,
           "INVS": cg.F(2.0 ** -model.scale_bits), "FSCALE": float(model.fscale), "FLIM": 4.0e18,
           "NAN": math.nan, "INF": math.inf, "nlog": nlog if nlog is not None else nb.njit(_nlog),
           "INVDT": F64(1.0 / sched.dt), "TFIRST": F64(sched.t_first), "NBM1": int(sched.nbins - 1)}
    for q in range(model.nr):
        env["KB%d" % q] = cg.U(int(KB[q]))
    src = walker_source(model, sched)
    exec(src, env)
    fn = env["walker"]
    fn.__ezg_src__ = src
    fn.__ezg_env__ = {k: v for k, v in env.items() if k != "walker"}
    return fn


_CACHE = {}


def _t0_ok(t0):
    if not np.isfinite(t0):
        raise ValueError("segment: t0 must be a finite time, got %r" % (t0,))


class CpuEngineGT:
    def __init__(self, model, sched):
        self.m, self.sched = model, sched
        self.KT, self.KB = tables(model, sched)
        self.FT = np.ascontiguousarray(model.FT)
        key = ("cpu", model.scale_bits, walker_source(model, sched), self.KB.tobytes(), _grid_key(sched))
        if key in _CACHE:
            self._run = _CACHE[key]; return
        w = nb.njit(error_model="numpy")(make_walker(model, sched, self.KB))

        @nb.njit(parallel=True, error_model="numpy")
        def run(X, S, EV, MX, NU, tau, FT, KT, t0):
            for i in nb.prange(X.shape[0]):
                s, ev, mx, nu = w(X, i, S[i], tau, FT, KT, t0)
                S[i] = s
                EV[i] += ev
                NU[i] += nu
                if mx > MX[i]:
                    MX[i] = mx
        self._run = run
        x = np.ascontiguousarray(np.tile(model.x0, (2, 1)), dtype=I32)
        run(x, seeds_for(2, 1), np.zeros(2, I64), np.zeros(2, U64), np.zeros(2, I64), 0.0, self.FT, self.KT, 0.0)
        _CACHE[key] = run

    @cg.flagged_segment
    def segment(self, X, seed, tau, t0=0.0, chunks=1):
        _inputs.segment_args(X, self.m.ns, tau, chunks); _t0_ok(t0)
        X = np.ascontiguousarray(X, dtype=I32).copy(); n = len(X)
        S = seeds_for(n, seed); EV = np.zeros(n, I64); MX = np.zeros(n, U64); NU = np.zeros(n, I64)
        t_start = time.perf_counter()
        for c in range(chunks):
            self._run(X, S, EV, MX, NU, tau / chunks, self.FT, self.KT, float(t0) + c * tau / chunks)
        return {"X": X, "events": EV, "nulls": NU, "max_total": MX, "seconds": time.perf_counter() - t_start}


def _f32_msl(val):
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return "as_type<float>(0x%08Xu)" % bits


def _f64_bits_u64(val):
    return struct.unpack("<Q", struct.pack("<d", float(val)))[0]


def _term_h_msl(model, q):
    parts, prev, m = [], -1, 0
    for s in model.reactants[q]:
        m = m + 1 if s == prev else 0
        prev = s
        parts.append("(ulong)(long)x%d" % s if m == 0 else "((ulong)(long)x%d - %dUL)" % (s, m))
    return " * ".join(parts)


def _update_tree_msl(model, lo, hi, ind, out):
    pad = " " * ind
    if hi - lo == 1:
        for p in range(model.sp[lo], model.sp[lo + 1]):
            out.append("%sx%d += %d;" % (pad, model.si[p], model.sv[p]))
        return
    mid = (lo + hi) // 2
    out.append("%sif (j < %d) {" % (pad, mid))
    _update_tree_msl(model, lo, mid, ind + 4, out)
    out.append("%s} else {" % pad)
    _update_tree_msl(model, mid, hi, ind + 4, out)
    out.append("%s}" % pad)


def _metal_gt_msl(model, sched, KB):
    """Direct Metal Shading Language kernel for GpuEngineGT with exact IEEE-754 Soft-FP64 clock and bin index."""
    from ._py2msl import agx_clock_msl_helpers, agx_nlog_msl_helpers
    from .nf import _f64_msl

    if model.has_functions:
        raise ValueError("time-varying rates handle constant-rate networks plus the schedule (no functional rate laws)")
    nr, ns = int(model.nr), int(model.ns)
    varying = sorted(sched.rates)
    var_col = {q: idx for idx, q in enumerate(varying)}
    nvar = len(varying)
    invs_lit = _f32_msl(np.float32(2.0 ** -model.scale_bits))
    invdt_bits = _f64_msl.f64_bits(1.0 / sched.dt)
    tfirst_bits = _f64_msl.f64_bits(sched.t_first)
    nbm1 = int(sched.nbins - 1)
    use_int_clock = (sk.CLOCK != "libm")

    L = [
        "#include <metal_stdlib>",
        "#pragma clang fp contract(off)",
        "using namespace metal;",
        _f64_msl.F64_CLOCK_MSL,
        _f64_msl.F64_MATH_MSL,
        agx_clock_msl_helpers(u64_to_f32=True, fast_ticks=False),
    ]
    if use_int_clock:
        L.append(agx_nlog_msl_helpers())
        L.append(
            "static inline float _gt_wait_dt(ulong z1, ulong tot) {\n"
            "    float nlog_v = _nlog_rawE(z1 >> 40) * 9.313225746154785e-10f;\n"
            f"    return nlog_v / (_u64_to_f32_lt62(tot) * {invs_lit});\n"
            "}\n"
        )
    else:
        L.append(
            "static inline float _gt_wait_dt(ulong z1, ulong tot) {\n"
            "    float u = ((float)(z1 >> 40) + 0.5f) * 5.9604644775390625e-8f;\n"
            "    float nlog_v = -metal::log(u);\n"
            f"    return nlog_v / (_u64_to_f32_lt62(tot) * {invs_lit});\n"
            "}\n"
        )
    L += [
        "struct GtScalars {",
        "    ulong tau_bits;",
        "    ulong t0_bits;",
        "    uint nwalkers;",
        "    uint _pad;",
        "};",
        "",
        "kernel void kern_gt(",
        "    device int* X [[buffer(0)]],",
        "    device ulong* S [[buffer(1)]],",
        "    device long* EV [[buffer(2)]],",
        "    device ulong* MX [[buffer(3)]],",
        "    device long* NU [[buffer(4)]],",
        "    const device ulong* KT [[buffer(5)]],",
        "    constant GtScalars& SC [[buffer(6)]],",
        "    uint i [[thread_position_in_grid]]",
        ") {",
        "    if (i >= SC.nwalkers) return;",
        "    ulong s = S[i];",
        "    f64_t tau_b = SC.tau_bits;",
        "    f64_t t0_b = SC.t0_bits;",
    ]
    if ns > 0:
        L.append("    ulong xbase = (ulong)i * %dUL;" % ns)
        L += ["    int x%d = X[xbase + %dUL];" % (k, k) for k in range(ns)]
    L += [
        "    f64_t t = 0UL;",
        "    long ev = 0L;",
        "    long nulls = 0L;",
        "    ulong mx = 0UL;",
        "    while (true) {",
    ]
    for q in range(nr):
        h = _term_h_msl(model, q)
        term = ("%dUL" % int(KB[q])) + (" * " + h if h else "")
        L.append("        ulong c%d = %s%s;" % (q, "" if q == 0 else "c%d + " % (q - 1), term))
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
        "        float dt = _gt_wait_dt(z1, tot);",
        "        t = f64_add_pos_f32(t, dt);",
        "        if (f64_gt(t, tau_b)) break;",
        "        ulong r = metal::mulhi(z2, tot);",
        f"        f64_t t_abs = f64_sub(f64_add(t0_b, t), {tfirst_bits});",
        f"        long tb = f64_to_i64(f64_mul(t_abs, {invdt_bits}));",
        "        if (tb < 0L) tb = 0L;",
        f"        if (tb > {nbm1}L) tb = {nbm1}L;",
    ]
    if nvar > 0:
        L.append("        ulong kt_off = (ulong)tb * %dUL;" % nvar)
    for q in range(nr):
        h = _term_h_msl(model, q)
        kq = ("KT[kt_off + %dUL]" % var_col[q]) if q in var_col else ("%dUL" % int(KB[q]))
        term = kq + (" * " + h if h else "")
        L.append("        ulong d%d = %s%s;" % (q, "" if q == 0 else "d%d + " % (q - 1), term))
    L += [
        "        if (r >= d%d) { nulls += 1L; continue; }" % (nr - 1),
        "        int j = 0;",
    ]
    for q in range(nr - 1):
        L.append("        j += (int)(r >= d%d);" % q)
    _update_tree_msl(model, 0, nr, 8, L)
    L += [
        "        ev += 1L;",
        "    }",
    ]
    if ns > 0:
        L += ["    X[xbase + %dUL] = x%d;" % (k, k) for k in range(ns)]
    L += [
        "    S[i] = s;",
        "    EV[i] += ev;",
        "    if (mx > MX[i]) MX[i] = mx;",
        "    NU[i] += nulls;",
        "}",
    ]
    return "\n".join(L), varying


class GpuEngineGT:
    def __init__(self, model, sched, tpb=128, backend=None):
        from ._backend import GpuKernelSpec, KernelSpec, get_backend
        self.backend = backend or get_backend("auto")
        if self.backend is None:
            from ._backend import no_gpu_error
            raise no_gpu_error()
        from ._backend import refuse_hip
        refuse_hip(self.backend, "time-varying rates (GpuEngineGT)")
        self.m, self.sched, self.tpb = model, sched, tpb
        self.KT, self.KB = tables(model, sched)
        if self.backend.name == "metal":
            from . import _metal
            varying = sorted(sched.rates)
            kt_var = np.ascontiguousarray(self.KT[:, varying], dtype=U64) if varying else np.zeros((1,), dtype=U64)
            self._dKT = _metal.to_device(kt_var)
            mkey = ("metal-gt", model.scale_bits, sk.CLOCK, walker_source(model, sched),
                    self.KB.tobytes(), float(sched.dt), float(sched.t_first), int(sched.nbins))
            kern = _CACHE.get(mkey)
            if kern is None:
                msl, _ = _metal_gt_msl(model, sched, self.KB)
                sig = [
                    ("X", "array", "int", None),
                    ("S", "array", "ulong", None),
                    ("EV", "array", "long", None),
                    ("MX", "array", "ulong", None),
                    ("NU", "array", "long", None),
                    ("KT", "array", "ulong", None),
                    ("SC", "bytes", None, None),
                ]
                kern = _metal.MetalKernel(msl, "kern_gt", sig)
                _CACHE[mkey] = kern
            self._metal_kern = kern
            self._kernels = None
            return
        self._metal_kern = None
        key = (self.backend.name, model.scale_bits, walker_source(model, sched), self.KB.tobytes(), self.KT.tobytes(),
               _grid_key(sched))
        if key in _CACHE:
            self._kernels = _CACHE[key]; return
        w = make_walker(model, sched, self.KB, self.backend.device_function(_nlog))
        constants = {k: v for k, v in w.__ezg_env__.items() if k != "walker"}
        walk = KernelSpec(
            "kern", self.backend.device_function(w), scalars={"tau": np.float64, "t0": np.float64},
            tables=[("FT", np.ascontiguousarray(model.FT)), ("KT", self.KT)],
            arrays={"X": (I32, model.ns), "S": (U64, None), "EV": (I64, None), "MX": (U64, None), "NU": (I64, None)},
            subs={"i": None, "s": "S"},
            writeback=[("set", "S", 0), ("add", "EV", 1), ("max", "MX", 2), ("add", "NU", 3)],
            constants=constants, module_globals=dict(cg.__dict__))
        self._kernels = self.backend.build(GpuKernelSpec(key, None, self.backend.finish_spec(walk)))
        _CACHE[key] = self._kernels

    @cg.flagged_segment
    def segment(self, X, seed, tau, t0=0.0, chunks=1):
        _inputs.segment_args(X, self.m.ns, tau, chunks); _t0_ok(t0)
        be = self.backend
        n = len(X)
        if n == 0:
            return {"X": np.ascontiguousarray(X, dtype=I32).copy(), "events": np.zeros(0, I64),
                    "nulls": np.zeros(0, I64), "max_total": np.zeros(0, U64), "seconds": 0.0}
        if self._metal_kern is not None:
            from . import _metal
            dX = _metal.to_device(np.ascontiguousarray(X, dtype=I32))
            dS = _metal.to_device(seeds_for(n, seed))
            dEV = _metal.device_array(n, I64)
            dMX = _metal.device_array(n, U64)
            dNU = _metal.device_array(n, I64)
            blocks = (n + self.tpb - 1) // self.tpb
            tau_c = float(tau) / chunks
            tau_b = _f64_bits_u64(tau_c)
            ops = []
            for c in range(chunks):
                t0_b = _f64_bits_u64(float(t0) + c * tau_c)
                scl = struct.pack("<QQII", tau_b, t0_b, int(n), 0)
                ops.append({"kernel": self._metal_kern, "blocks": blocks, "tpb": self.tpb,
                            "args": (dX, dS, dEV, dMX, dNU, self._dKT, scl)})
            t_start = time.perf_counter()
            if chunks == 1:
                self._metal_kern[blocks, self.tpb](*ops[0]["args"])
                _metal.synchronize()
            else:
                _metal.dispatch_batch(ops, single_encoder=True)
            dt = time.perf_counter() - t_start
            return {"X": dX.take_host(), "events": dEV.take_host(), "nulls": dNU.take_host(),
                    "max_total": dMX.take_host(), "seconds": dt}
        dX = be.to_device(np.ascontiguousarray(X, dtype=I32))
        dS = be.to_device(seeds_for(n, seed)); dEV = be.to_device(np.zeros(n, I64)); dMX = be.to_device(np.zeros(n, U64))
        dNU = be.to_device(np.zeros(n, I64))
        blocks = (n + self.tpb - 1) // self.tpb
        arrays = dict(X=dX, S=dS, EV=dEV, MX=dMX, NU=dNU)
        be.synchronize(); t_start = time.perf_counter()
        for c in range(chunks):
            self._kernels.launch_walk(blocks, self.tpb, arrays, {"tau": tau / chunks, "t0": float(t0) + c * tau / chunks, "nwalkers": n})
        be.synchronize(); dt = time.perf_counter() - t_start
        return {"X": dX.copy_to_host(), "events": dEV.copy_to_host(), "nulls": dNU.copy_to_host(),
                "max_total": dMX.copy_to_host(), "seconds": dt}
