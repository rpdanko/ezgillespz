"""
Per-walker parameter sets for the generated-code kernel: every walker simulates the same network with its own rate
constants, in one launch.

Why. Likelihood-free inference (ABC-SMC, synthetic likelihood, neural posterior estimation), parameter sweeps,
sensitivity studies and population heterogeneity all need the same network run under many parameter vectors; the
field's budgets are 10^5-10^7 simulations per study. The generated kernel bakes
the rate constants in as literals, so a sweep means one compile and one launch per parameter set, and nothing fills
the GPU. Here the constants come from a table KT[parameter set, reaction] (fixed-point, at the model's scale), and
each walker carries the index of its row (PI[walker]). Walkers of different parameter sets run side by side; the
fixed-point scale is chosen once so that the fastest set fits.

Exactness and identity. The arithmetic is the literal kernel's: a propensity is K_j times the falling factorial of
the reactant counts, with K_j now read from the table instead of the instruction stream. For a table whose row equals
the model's own constants, this kernel gives exactly the walkers of codegen_kernel's (checked below, CPU and GPU);
for several rows, each row's walkers equal those of the literal kernel built for that row's constants, at the same
scale (also checked). GPU = CPU holds as for every kernel here (Metal keeps its integer clock).

Scale. `scale_for(model, rate_table, tau, ...)` runs the project's choose_scale pilot on the row with the largest
initial total rate; a walker whose total leaves the range is flagged OVERFLOW like any other, so a caller can lower
the scale and repeat (the ensemble's max_total says how close it came).

Use:
    from ezgillespz import codegen_params as cp
    KT = cp.rate_table(model, rates_per_set)        # (n_sets, nr) float rate constants -> uint64 fixed point
    eng = cp.CpuEngineGP(model, KT)  /  cp.GpuEngineGP(model, KT)
    out = eng.segment(X, PI, seed, tau)              # PI: (n,) int32 parameter-set index per walker
Constant-rate reactions only: the functional ones keep their model-level tables. The style is codegen_kernel's
(default "stored", as there). Optional ``gates={q: species_idx}`` replaces a mass-action reactant factor on
``species_idx`` (or multiplies reaction ``q``) with the 0/1 register presence gate ``x_<species_idx> > 0``.
On GPU (CUDA or Metal), ``reuse_workspace=True`` retains one exact-walker-count set of segment buffers until
``release()`` is called.

Check: validation/codegen_params_check.py (identity against codegen_kernel on exmisa and erk_activation, CPU and
GPU) and tests/test_codegen_features.py. Prototyped 7 October 2026: GPU = CPU
and identical to the literal kernel for every parameter set on the RTX 5060.
"""
import math, os, re, threading, time

import numpy as np
import numba as nb

from . import codegen_kernel as cg
from . import network as nbm
from .species_kernel import seeds_for, _nlog
from . import _inputs

I32, I64, U64 = np.int32, np.int64, np.uint64
REG_LOAD_MAX = 64          # up to this many reactions the constants are loaded into locals before the event loop


def _normalize_gates(model, gates):
    """Validate optional register presence gates ``{reaction_idx: species_idx}``."""
    if not gates:
        return None, ()
    out = {}
    for q0, s0 in gates.items():
        if isinstance(q0, bool) or isinstance(s0, bool):
            raise ValueError("gates must map integer reaction indices to integer species indices")
        try:
            q, s = int(q0), int(s0)
        except (TypeError, ValueError) as exc:
            raise ValueError("gates must map reaction_idx -> species_idx, got %r: %r" % (q0, s0)) from exc
        if not (0 <= q < model.nr):
            raise ValueError("gate reaction %d is out of range (0 .. %d)" % (q, model.nr - 1))
        if not (0 <= s < model.ns):
            raise ValueError("gate species %d is out of range (0 .. %d)" % (s, model.ns - 1))
        if model.reactants[q].count(s) > 1:
            raise ValueError("gate species %d appears more than once in reaction %d's reactants" % (s, q))
        out[q] = s
    return out, tuple(sorted(out.items()))


def _gated_term(model, q, gate_species):
    """Propensity expression for reaction q gated on ``x<gate_species> > 0`` instead of mass-action ``U(x_s)``."""
    head = "K%d" % q if model.rfun[q] < 0 else "kf%d" % model.rfun[q]
    parts, prev, m = [head], -1, 0
    for s in model.reactants[q]:
        if s == gate_species:
            continue
        m = m + 1 if s == prev else 0
        prev = s
        parts.append("U(x%d)" % s if m == 0 else "(U(x%d) - U(%d))" % (s, m))
    return "(%s if x%d > 0 else UZERO)" % (" * ".join(parts), gate_species)


def _apply_gates(model, src, style, gates):
    """Rewrite gated reaction terms in ``codegen_kernel.walker_source`` before ``K<q>`` substitution."""
    if not gates:
        return src
    lines = src.splitlines()
    if style == "stored":
        for q, gs in gates.items():
            prefix = "        c%d = %s" % (q, "" if q == 0 else "c%d + " % (q - 1))
            old_line = prefix + cg._term(model, q)
            new_line = prefix + _gated_term(model, q, gs)
            idx = lines.index(old_line)
            lines[idx] = new_line
        return "\n".join(lines)
    if style == "twopass":
        q_tot = 0
        q_c = 0
        for idx, line in enumerate(lines):
            if line.startswith("        tot += "):
                if q_tot in gates:
                    old_term = cg._term(model, q_tot)
                    assert line == "        tot += " + old_term
                    lines[idx] = "        tot += " + _gated_term(model, q_tot, gates[q_tot])
                q_tot += 1
            elif line.startswith("        c += "):
                if q_c in gates:
                    old_term = cg._term(model, q_c)
                    assert line == "        c += " + old_term
                    lines[idx] = "        c += " + _gated_term(model, q_c, gates[q_c])
                q_c += 1
        return "\n".join(lines)
    raise ValueError("unknown style %r" % style)


def rate_table(model, rates_per_set):
    """Fixed-point rate constants, one row per parameter set, at the model's current scale (model.set_scale first).
    rates_per_set: (n_sets, nr) rate constants in the model's units; zero where the reaction has a functional rate."""
    R = np.atleast_2d(np.asarray(rates_per_set, dtype=np.float64))
    if R.shape[1] != model.nr:
        raise ValueError("rate table has %d columns, the network %d reactions" % (R.shape[1], model.nr))
    if not (np.isfinite(R) & (R >= 0)).all():          # a negative or NaN rate wrapped to a huge uint64 (sweep 29 Nov Q4)
        raise ValueError("rate table: every rate constant must be finite and >= 0")
    K = np.rint(R * 2.0 ** model.scale_bits)
    if (K[R > 0] < 1).any():
        raise ValueError("fixed-point scale 2^%d cannot hold the smallest rate constant of the table" % model.scale_bits)
    return np.ascontiguousarray(K.astype(U64))


def scale_for(model, rates_per_set, tau, headroom_bits=6, gates=None):
    """Set the model's scale from a CPU pilot on the parameter set with the largest initial total rate, and return
    the rate table at that scale. The pilot is the project's choose_scale with the model's constants swapped in."""
    gates_map, _ = _normalize_gates(model, gates)
    R = np.atleast_2d(np.asarray(rates_per_set, dtype=np.float64))
    saved = model.rates.copy()
    bits = getattr(model, "scale_bits", None)      # so a failing pilot is not hidden by the finally (sweep 29 Nov Q9)
    try:
        best, best_a = 0, -1.0
        for p in range(len(R)):
            model.rates = R[p]
            a_vec = model.propensities(model.x0)[0]
            if gates_map:
                for q, s in gates_map.items():
                    xs = float(model.x0[s])
                    if s in model.reactants[q]:
                        a_vec[q] = (a_vec[q] / xs) if xs > 0.0 else 0.0
                    elif xs <= 0.0:
                        a_vec[q] = 0.0
            a = float(a_vec.sum())
            if a > best_a:
                best, best_a = p, a
        model.rates = R[best]
        if gates_map:
            class _Pilot:
                def __init__(self, m):
                    self.eng = CpuEngineGP(m, m.K[None, :], gates=gates_map)

                def segment(self, X, seed, tau_, chunks=1):
                    return self.eng.segment(X, np.zeros(len(X), I32), seed, tau_, chunks=chunks)

            nbm.choose_scale(model, tau, headroom_bits, _Pilot)
        else:
            nbm.choose_scale(model, tau, headroom_bits, lambda m: cg.CpuEngineG(m))
        bits = model.scale_bits
    finally:
        model.rates = saved
        if bits is not None:
            model.set_scale(bits)
    return rate_table(model, R)


# ----------------------------------------------------------------------------- source
def walker_source(model, style="stored", gates=None, native_mulhi=False):
    """codegen_kernel.walker_source with the rate constants read from KT[pi, q]. native_mulhi: calls mulhi() (the
    checked native CPU form, codegen_kernel's) instead of the inline portable product."""
    gates_map, _ = _normalize_gates(model, gates)
    src = _apply_gates(model, cg.walker_source(model, style, native_mulhi=native_mulhi), style, gates_map)
    head, body = src.split("\n", 1)
    assert head.startswith("def walker(X, i, s, tau, FT)"), head
    head = "def walker(X, i, s, tau, FT, KT, pi):"
    if model.nr <= REG_LOAD_MAX:
        loads = "\n".join("    k%d = KT[pi, %d]" % (q, q) for q in range(model.nr))
        body = re.sub(r"\bK(\d+)\b", r"k\1", body)
        # the loads go after the counts are read, before the event loop
        marker = "    t = T(0.0)"
        assert marker in body
        body = body.replace(marker, loads + "\n" + marker, 1)
    else:
        body = re.sub(r"\bK(\d+)\b", r"KT[pi, \1]", body)
    return head + "\n" + body


def make_walker(model, style="stored", nlog=None, gates=None, mulhi=None):
    env = {"math": math, "F": cg.F, "T": cg.T, "U": cg.U, "GAMMA": cg.GAMMA, "M1": cg.M1, "M2": cg.M2, "S30": cg.S30,
           "S27": cg.S27, "S31": cg.S31, "S32": cg.S32, "S40": cg.S40, "M32": cg.M32, "UZERO": cg.UZERO,
           "LIMIT": cg.LIMIT, "HALF": cg.HALF, "INV24": cg.INV24, "OVERFLOW": cg.OVERFLOW,
           "INVS": cg.F(2.0 ** -model.scale_bits), "FSCALE": float(model.fscale), "FLIM": 4.0e18,
           "NAN": math.nan, "INF": math.inf, "nlog": nlog if nlog is not None else nb.njit(_nlog)}
    src = walker_source(model, style, gates=gates, native_mulhi=mulhi is not None)
    if mulhi is not None:
        env["mulhi"] = mulhi
    exec(src, env)
    fn = env["walker"]
    fn.__ezg_src__ = src
    fn.__ezg_env__ = {k: v for k, v in env.items() if k not in ("walker", "mulhi")}
    return fn


_CACHE = {}


def _key(model, style, backend, gates_tuple=()):
    gates = dict(gates_tuple) if gates_tuple else None
    clk_sig = ()
    if backend == "metal":
        from . import species_kernel as sk
        clk_sig = (sk.CLOCK,)
    return (backend, model.scale_bits, walker_source(model, style, gates=gates), gates_tuple) + clk_sig


# ----------------------------------------------------------------------------- engines
def _check_pi(PI, n, n_sets):
    """PI: one index per walker (sweep 29 Nov Q2: a short PI was read past its end, a segfault on the CPU)."""
    A = np.asarray(PI)
    if A.shape != (n,):
        raise ValueError("PI must have one parameter-set index per walker: shape %s for %d walkers" % (A.shape, n))
    if A.size and (A.dtype.kind not in "iu"):
        raise ValueError("PI must hold integer parameter-set indices, got dtype %s" % A.dtype)
    return np.ascontiguousarray(A, I32)


class CpuEngineGP:
    def __init__(self, model, KT, style="auto", gates=None):
        """style "auto": CpuEngineG's own CPU choice (codegen_kernel._resolved_style) and the native mulhi, as the trunk
        engine is built - the same walkers as "stored", 1.2-2.7x faster on six benchmark models (6 Dec 2026).
        With gates, "auto" is "stored" (the gate rewrite is written for it)."""
        if style == "auto":
            style = cg._resolved_style(model, "auto", None, "cpu")[0] if gates is None else "stored"
        self.m, self.style = model, style
        self.gates, gates_tuple = _normalize_gates(model, gates)
        self.set_table(KT)
        self.FT = np.ascontiguousarray(model.FT)
        mulhi = cg.cpu_intrinsics()[1]
        key = _key(model, style, "cpu", gates_tuple) + (mulhi is not None,)
        if key in _CACHE:
            self._run = _CACHE[key]; return
        w = nb.njit(error_model="numpy")(make_walker(model, style, None, gates=self.gates, mulhi=mulhi))

        @nb.njit(parallel=True, error_model="numpy")
        def run(X, PI, S, EV, MX, tau, FT, KT):
            for i in nb.prange(X.shape[0]):
                s, ev, mx = w(X, i, S[i], tau, FT, KT, PI[i])
                S[i] = s
                EV[i] += ev
                if mx > MX[i]:
                    MX[i] = mx
        self._run = run
        x = np.ascontiguousarray(np.tile(model.x0, (2, 1)), dtype=I32)
        run(x, np.zeros(2, I32), seeds_for(2, 1), np.zeros(2, I64), np.zeros(2, U64), 0.0, self.FT, self.KT)
        _CACHE[key] = run

    def set_table(self, KT):
        KT = np.ascontiguousarray(KT, U64)
        if KT.ndim != 2 or KT.shape[1] != self.m.nr:
            raise ValueError("rate table must be (parameter sets, %d reactions)" % self.m.nr)
        self.KT = KT

    def run_inplace(self, X, PI, S, EV, MX, tau):
        """One pass on host arrays, advanced in place (the CPU path)."""
        _inputs.segment_args(X, self.m.ns, tau)
        n = len(X)
        PI = _check_pi(PI, n, len(self.KT))
        if PI.max(initial=0) >= len(self.KT) or PI.min(initial=0) < 0:   # sweep 1 Dec F5: as segment() (Q2), read past
            raise ValueError("a parameter-set index is outside the table")  # the table before
        for nm, A in (("S", S), ("EV", EV), ("MX", MX)):
            if np.shape(A) != (n,):
                raise ValueError("%s must have one entry per walker: shape %s for %d walkers" % (nm, np.shape(A), n))
        self._run(X, PI, S, EV, MX, tau, self.FT, self.KT)

    @cg.flagged_segment
    def segment(self, X, PI, seed, tau, chunks=1):
        _inputs.segment_args(X, self.m.ns, tau, chunks)
        X = np.ascontiguousarray(X, dtype=I32).copy(); n = len(X)
        PI = _check_pi(PI, len(X), len(self.KT))
        if PI.max(initial=0) >= len(self.KT) or PI.min(initial=0) < 0:
            raise ValueError("a parameter-set index is outside the table")
        S = seeds_for(n, seed); EV = np.zeros(n, I64); MX = np.zeros(n, U64)
        t0 = time.perf_counter()
        for _ in range(chunks):
            self._run(X, PI, S, EV, MX, tau / chunks, self.FT, self.KT)
        return {"X": X, "events": EV, "max_total": MX, "seconds": time.perf_counter() - t0}


# ----------------------------------------------------------------------------- Metal constant-slice helpers
@nb.njit
def _group_pi(PI, n_sets):
    """O(n + n_sets) stable counting-sort grouping of walker parameter-set indices PI.
    Returns (order[n], uniq_p[k], slice_offs[k], slice_cnts[k])."""
    n = len(PI)
    counts = np.zeros(n_sets, np.int64)
    for i in range(n):
        counts[PI[i]] += 1
    k = 0
    for p in range(n_sets):
        if counts[p] > 0:
            k += 1
    uniq_p = np.empty(k, np.int64)
    slice_offs = np.empty(k, np.int64)
    slice_cnts = np.empty(k, np.int64)
    pos = np.empty(n_sets, np.int64)
    off = 0
    idx = 0
    for p in range(n_sets):
        c = counts[p]
        if c > 0:
            uniq_p[idx] = p
            slice_offs[idx] = off
            slice_cnts[idx] = c
            pos[p] = off
            off += c
            idx += 1
    order = np.empty(n, np.int32)
    for i in range(n):
        p = PI[i]
        o = pos[p]
        order[o] = i
        pos[p] = o + 1
    return order, uniq_p, slice_offs, slice_cnts


@nb.njit
def _pi_check_and_counts(PI, n_sets):
    """Single-pass O(n) bounds check + histogram + contiguous-run count on PI.
    Returns (ok, n_uniq, n_runs, counts). When n_runs == n_uniq, PI is already grouped."""
    n = len(PI)
    counts = np.zeros(n_sets, np.int64)
    if n == 0:
        return True, 0, 0, counts
    prev = -1
    n_runs = 0
    for i in range(n):
        p = PI[i]
        if p < 0 or p >= n_sets:
            return False, 0, 0, counts
        counts[p] += 1
        if p != prev:
            n_runs += 1
            prev = p
    n_uniq = 0
    for p in range(n_sets):
        if counts[p] > 0:
            n_uniq += 1
    return True, n_uniq, n_runs, counts


@nb.njit
def _fill_order_from_counts(PI, counts, out_order):
    """Fill `out_order[:len(PI)]` in place using precomputed `counts` (O(n + n_sets), zero order alloc)."""
    n_sets = len(counts)
    pos = np.empty(n_sets, np.int64)
    off = 0
    for p in range(n_sets):
        c = counts[p]
        pos[p] = off
        off += c
    for i in range(len(PI)):
        p = PI[i]
        o = pos[p]
        out_order[o] = i
        pos[p] = o + 1


@nb.njit
def _fill_slices_from_counts(PI, counts, n_uniq, out_order):
    """Fill `out_order` and slice metadata in place using precomputed `counts`."""
    n_sets = len(counts)
    uniq_p = np.empty(n_uniq, np.int64)
    slice_offs = np.empty(n_uniq, np.int64)
    slice_cnts = np.empty(n_uniq, np.int64)
    pos = np.empty(n_sets, np.int64)
    off = 0
    idx = 0
    for p in range(n_sets):
        c = counts[p]
        if c > 0:
            uniq_p[idx] = p
            slice_offs[idx] = off
            slice_cnts[idx] = c
            pos[p] = off
            off += c
            idx += 1
    for i in range(len(PI)):
        p = PI[i]
        o = pos[p]
        out_order[o] = i
        pos[p] = o + 1
    return uniq_p, slice_offs, slice_cnts


def _pad_kt_256(KT):
    """Pad each row of KT (n_sets, nr) uint64 to a multiple of 32 uint64s (256 bytes) for Metal constant offset alignment."""
    n_sets, nr = KT.shape
    row_u64 = ((nr + 31) // 32) * 32
    padded = np.zeros((n_sets, row_u64), dtype=U64)
    padded[:, :nr] = KT
    return padded, row_u64 * 8


# ----------------------------------------------------------------------------- Metal direct MSL generators for GP
def _metal_gp_small_msl(model, gates=None, slice_mode=False, ordered_mode=False):
    """Direct Metal MSL for small non-functional GP networks (nr <= 32): packed int2 _NLOG_CN[64],
    Apple AGX bit-exact clock, deferred z2 SplitMix64, falling-factorial CSE, coalesced identical
    stoichiometries, branchless/binary-tree stoichiometry update, and constant-slice or register-preloaded KT."""
    ns, nr = int(model.ns), int(model.nr)
    gates_map = gates or {}

    ff2_use = {}
    for q in range(nr):
        gs = gates_map.get(q)
        rs = [s for s in model.reactants[q] if s != gs]
        for i in range(len(rs) - 1):
            if rs[i] == rs[i + 1]:
                ff2_use[rs[i]] = ff2_use.get(rs[i], 0) + 1
                break
    cse_species = sorted(s for s, cnt in ff2_use.items() if cnt >= 2)
    cse_set = set(cse_species)

    def msl_term(q):
        gs = gates_map.get(q)
        rs = [s for s in model.reactants[q] if s != gs]
        parts = [f"KT[{q}]" if slice_mode else f"k{q}"]
        i = 0
        while i < len(rs):
            s = rs[i]
            j = i
            while j < len(rs) and rs[j] == s:
                j += 1
            mult = j - i
            if mult >= 2 and s in cse_set:
                parts.append(f"ff2_{s}")
                for m in range(2, mult):
                    parts.append(f"(ulong)(uint)(x{s} - {m})")
            else:
                for m in range(mult):
                    parts.append(f"(ulong)(uint)(x{s})" if m == 0 else f"(ulong)(uint)(x{s} - {m})")
            i = j
        prod = "(" + " * ".join(parts) + ")"
        if gs is not None:
            return f"((x{gs} > 0) ? {prod} : 0UL)"
        return prod

    groups = cg._coalesce_stoich_groups(model)
    ng = len(groups)
    c_names = [f"c{gi}" for gi in range(ng)]
    st_decls, upd_lines = cg._emit_small_update_msl(ns, groups, c_names, "        ", x_is_long=False)

    lines = ["#include <metal_stdlib>\nusing namespace metal;\n", cg._metal_agx_clock_defs()]
    lines.extend(st_decls)
    if slice_mode:
        lines.append("""kernel void kern(
    device int* X [[buffer(0)]],
    device ulong* S [[buffer(1)]],
    device long* EV [[buffer(2)]],
    device ulong* MX [[buffer(3)]],
    device const int* ORDER [[buffer(4)]],
    constant ulong* KT [[buffer(5)]],
    constant uchar* tbl [[buffer(6)]],
    constant uchar* scl [[buffer(7)]],
    constant long* SLICE [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    (void)tbl;
    long _off = SLICE[0];
    long _cnt = SLICE[1];
    if ((long)gid >= _cnt) return;
    long _wid = (long)ORDER[_off + (long)gid];
    long tauticks = *(constant long*)(scl + 24UL);
    float clkscale_eff = *(constant float*)(scl + 32UL);""")
    elif ordered_mode:
        lines.append("""kernel void kern(
    device int* X [[buffer(0)]],
    device ulong* S [[buffer(1)]],
    device long* EV [[buffer(2)]],
    device ulong* MX [[buffer(3)]],
    device const int* PI [[buffer(4)]],
    device const ulong* KT [[buffer(5)]],
    device const int* ORDER [[buffer(6)]],
    constant uchar* tbl [[buffer(7)]],
    constant uchar* scl [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    (void)tbl;
    long nwalkers = *(constant long*)(scl + 8UL);
    if ((long)gid >= nwalkers) return;
    long _wid = (long)ORDER[gid];
    long tauticks = *(constant long*)(scl + 24UL);
    float clkscale_eff = *(constant float*)(scl + 32UL);""")
    else:
        lines.append("""kernel void kern(
    device int* X [[buffer(0)]],
    device ulong* S [[buffer(1)]],
    device long* EV [[buffer(2)]],
    device ulong* MX [[buffer(3)]],
    device const int* PI [[buffer(4)]],
    device const ulong* KT [[buffer(5)]],
    constant uchar* tbl [[buffer(6)]],
    constant uchar* scl [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    (void)tbl;
    long nwalkers = *(constant long*)(scl + 8UL);
    if ((long)gid >= nwalkers) return;
    long _wid = (long)gid;
    long tauticks = *(constant long*)(scl + 24UL);
    float clkscale_eff = *(constant float*)(scl + 32UL);""")
    lines.append(f"    long base = _wid * {ns}L;")
    for k in range(ns):
        lines.append(f"    int x{k} = X[base + {k}];")
    if not slice_mode:
        lines.append(f"    device const ulong* _kt = KT + (long)PI[_wid] * {nr}L;")
        for q in range(nr):
            lines.append(f"    ulong k{q} = _kt[{q}];")
    lines.append("    ulong s = S[_wid]; long t = 0L, ev = 0L; ulong mx = 0UL;")
    lines.append("    while (true) {")
    for s in cse_species:
        lines.append(f"        ulong ff2_{s} = (ulong)(uint)x{s} * (ulong)(uint)(x{s} - 1);")
    for gi, (_st, qs) in enumerate(groups):
        terms = " + ".join(msl_term(q) for q in qs)
        prev = "" if gi == 0 else f"c{gi - 1} + "
        lines.append(f"        ulong c{gi} = {prev}({terms});")
    lines.append(f"""        ulong tot = c{ng - 1};
        if (tot == 0UL) break;
        if (tot >= 0x4000000000000000UL) {{ ev = {int(cg.OVERFLOW)}L; break; }}
        if (tot > mx) mx = tot;
        s += 0x9E3779B97F4A7C15UL;
        ulong z = s;
        z = (z ^ (z >> 30UL)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27UL)) * 0x94D049BB133111EBUL;
        ulong z1 = z ^ (z >> 31UL);
        s += 0x9E3779B97F4A7C15UL;
        float _clkt = (_nlog_rawE(z1 >> 40UL) / _u64_to_f32_lt62(tot)) * clkscale_eff;
        t += _f32_clock_ticks(_clkt);
        if (t > tauticks) break;
        z = s;
        z = (z ^ (z >> 30UL)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27UL)) * 0x94D049BB133111EBUL;
        ulong z2 = z ^ (z >> 31UL);
        ulong r = mulhi(z2, tot);""")
    lines.extend(upd_lines)
    lines.append("        ev += 1L;")
    lines.append("    }")
    for k in range(ns):
        lines.append(f"    X[base + {k}] = x{k};")
    lines.append("    S[_wid] = s; EV[_wid] += ev; if (mx > MX[_wid]) MX[_wid] = mx;")
    lines.append("}\n")
    return "\n".join(lines)


def _metal_gp_small_fn_msl(model, gates=None, slice_mode=False, ordered_mode=False):
    """Direct Metal MSL for small functional GP networks (nr <= 32, has_functions): exact IEEE-754
    soft-FP64 out-of-table fallback, #pragma clang fp contract(off), constant-cache FT lookups,
    Apple AGX bit-exact clock, and branchless/packed or binary-tree stoichiometry."""
    import ast
    from ._py2msl import Transpiler, F64, I32 as MSL_I32, I64 as MSL_I64
    from .nf import _f64_msl

    ns, nr, nfn = int(model.ns), int(model.nr), int(model.nfn)
    fscale_bits = _f64_msl.f64_bits(float(model.fscale))
    flim_bits = _f64_msl.f64_bits(4.0e18)
    half_bits = _f64_msl.f64_bits(0.5)
    gates_map = gates or {}

    used_dmath = set()

    def _py_expr_to_msl(expr_py: str) -> list[str]:
        tree = ast.parse(expr_py)
        tp = Transpiler({"math": math, "F": cg.F, "T": cg.T, "NAN": math.nan, "INF": math.inf}, {},
                        float_type=F64, soft_f64=True)
        types = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                if node.id.startswith("_fo"):
                    types[node.id] = MSL_I64
                elif node.id.startswith("x"):
                    types[node.id] = MSL_I32
                elif node.id not in ("math", "float", "min", "max", "abs", "NAN", "INF"):
                    types[node.id] = F64
        out = []
        for stmt in tree.body:
            tp._emit_stmt(stmt, types, out, indent=0, declared=set(types.keys()))
        used_dmath.update(tp._soft_f64_dmath)
        return out

    def obs_int_msl(o):
        w = model.obs_w[o]
        terms = [f"(long)x{s}" if w[s] == 1 else f"({int(w[s])}L * (long)x{s})" for s in np.nonzero(w)[0]]
        return "(" + " + ".join(terms) + ")" if terms else "0L"

    def obs_src(o):
        return f"float(_fo{o})"

    def emit_fallback_fn(k, pad):
        py_lines = model.rate_code([k], obs_src)
        msl_lines = _py_expr_to_msl("\n".join(py_lines))
        vars_needed = {ln.split("=")[0].strip() for ln in msl_lines if ln.split("=")[0].strip().isidentifier()}
        used_obs = sorted({int(m.group(1)) for ln in py_lines for m in re.finditer(r"\b_fo(\d+)\b", ln)})
        out = [f"{pad}{{"]
        for o in used_obs:
            out.append(f"{pad}  long _fo{o} = {obs_int_msl(o)};")
        if vars_needed:
            out.append(pad + "  f64_t " + ", ".join(sorted(vars_needed)) + ";")
        out.extend(pad + "  " + ln for ln in msl_lines)
        out.append(f"{pad}  g{k} = f64_mul(g{k}, {fscale_bits});")
        out.append(f"{pad}  kf{k} = f64_ge(g{k}, {flim_bits}) ? 0x4000000000000000UL : (f64_gt(g{k}, 0UL) ? f64_to_u64(f64_add(g{k}, {half_bits})) : 0UL);")
        out.append(f"{pad}}}")
        return out

    all_tab = all(int(model.ft_obs[k]) >= 0 for k in range(nfn))
    obs_bounds = {}
    if all_tab:
        for k in range(nfn):
            o1, l1 = int(model.ft_obs[k]), int(model.ft_len[k])
            obs_bounds[o1] = min(obs_bounds.get(o1, l1), l1)
            if int(model.ft_obs2[k]) >= 0:
                o2, l2 = int(model.ft_obs2[k]), int(model.ft_len2[k])
                obs_bounds[o2] = min(obs_bounds.get(o2, l2), l2)

    def emit_all_fns(pad):
        out = []
        if all_tab and obs_bounds:
            obs_sorted = sorted(obs_bounds.keys())
            for o in obs_sorted:
                out.append(f"{pad}long _o{o} = {obs_int_msl(o)};")
            cond = " && ".join(f"((ulong)_o{o} < {obs_bounds[o]}UL)" for o in obs_sorted)
            out.append(f"{pad}if ({cond}) {{")
            for k in range(nfn):
                o1, off = int(model.ft_obs[k]), int(model.ft_off[k])
                if int(model.ft_obs2[k]) < 0:
                    out.append(f"{pad}    kf{k} = FT[{off}UL + (ulong)_o{o1}];")
                else:
                    o2, l2 = int(model.ft_obs2[k]), int(model.ft_len2[k])
                    out.append(f"{pad}    kf{k} = FT[{off}UL + (ulong)_o{o1} * {l2}UL + (ulong)_o{o2}];")
            out.append(f"{pad}}} else {{")
            p2 = pad + "    "
        else:
            p2 = pad

        for k in range(nfn):
            if int(model.ft_obs[k]) < 0:
                out.extend(emit_fallback_fn(k, p2))
            elif int(model.ft_obs2[k]) < 0:
                o1, l1, off = int(model.ft_obs[k]), int(model.ft_len[k]), int(model.ft_off[k])
                out.append(f"{p2}{{ long _q = {obs_int_msl(o1)}; if ((ulong)_q < {l1}UL) {{ kf{k} = FT[{off}UL + (ulong)_q]; }} else {{")
                out.extend(emit_fallback_fn(k, p2 + "    "))
                out.append(f"{p2}  }} }}")
            else:
                o1, o2 = int(model.ft_obs[k]), int(model.ft_obs2[k])
                l1, l2, off = int(model.ft_len[k]), int(model.ft_len2[k]), int(model.ft_off[k])
                out.append(f"{p2}{{ long _q = {obs_int_msl(o1)}; long _r = {obs_int_msl(o2)}; if (((ulong)_q < {l1}UL) && ((ulong)_r < {l2}UL)) {{")
                out.append(f"{p2}    kf{k} = FT[{off}UL + (ulong)_q * {l2}UL + (ulong)_r];")
                out.append(f"{p2}  }} else {{")
                out.extend(emit_fallback_fn(k, p2 + "    "))
                out.append(f"{p2}  }} }}")
        if all_tab and obs_bounds:
            out.append(f"{pad}}}")
        return out

    const_qs = [q for q in range(nr) if model.rfun[q] < 0]
    reg_preload = (not slice_mode) and (nr <= REG_LOAD_MAX)

    def msl_term(q):
        gs = gates_map.get(q)
        if model.rfun[q] < 0:
            head = f"KT[{q}]" if slice_mode else (f"k{q}" if reg_preload else f"_kt[{q}]")
        else:
            head = f"kf{model.rfun[q]}"
        parts = [head]
        prev, m = -1, 0
        for s in model.reactants[q]:
            if s == gs:
                continue
            m = m + 1 if s == prev else 0
            prev = s
            parts.append(f"(ulong)(uint)(x{s})" if m == 0 else f"(ulong)(uint)(x{s} - {m})")
        prod = "(" + " * ".join(parts) + ")"
        if gs is not None:
            return f"((x{gs} > 0) ? {prod} : 0UL)"
        return prod

    groups = cg._coalesce_stoich_groups(model)
    ng = len(groups)
    c_names = [f"c{gi}" for gi in range(ng)]
    st_decls, upd_lines = cg._emit_small_update_msl(ns, groups, c_names, "        ", x_is_long=False)

    fn_lines = emit_all_fns("        ")
    from ._py2msl import soft_f64_dmath_msl
    soft_f64_defs = _f64_msl.F64_CLOCK_MSL + "\n" + _f64_msl.F64_MATH_MSL + "\n" + soft_f64_dmath_msl(used_dmath)
    kf_or = " | ".join(f"kf{k}" for k in range(nfn))
    lines = [
        "#include <metal_stdlib>\n#pragma clang fp contract(off)\nusing namespace metal;\n",
        cg._metal_agx_clock_defs(),
        soft_f64_defs,
    ]
    lines.extend(st_decls)
    if slice_mode:
        lines.append("""kernel void kern(
    device int* X [[buffer(0)]],
    device ulong* S [[buffer(1)]],
    device long* EV [[buffer(2)]],
    device ulong* MX [[buffer(3)]],
    device const int* ORDER [[buffer(4)]],
    constant ulong* KT [[buffer(5)]],
    constant uchar* tbl [[buffer(6)]],
    constant uchar* scl [[buffer(7)]],
    constant long* SLICE [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    (void)KT;
    long _off = SLICE[0];
    long _cnt = SLICE[1];
    if ((long)gid >= _cnt) return;
    long _wid = (long)ORDER[_off + (long)gid];
    long tauticks = *(constant long*)(scl + 24UL);
    float clkscale_eff = *(constant float*)(scl + 32UL);
    constant ulong* FT = (constant ulong*)tbl;
    (void)FT;""")
    elif ordered_mode:
        lines.append("""kernel void kern(
    device int* X [[buffer(0)]],
    device ulong* S [[buffer(1)]],
    device long* EV [[buffer(2)]],
    device ulong* MX [[buffer(3)]],
    device const int* PI [[buffer(4)]],
    device const ulong* KT [[buffer(5)]],
    device const int* ORDER [[buffer(6)]],
    constant uchar* tbl [[buffer(7)]],
    constant uchar* scl [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    (void)PI; (void)KT;
    long nwalkers = *(constant long*)(scl + 8UL);
    if ((long)gid >= nwalkers) return;
    long _wid = (long)ORDER[gid];
    long tauticks = *(constant long*)(scl + 24UL);
    float clkscale_eff = *(constant float*)(scl + 32UL);
    constant ulong* FT = (constant ulong*)tbl;
    (void)FT;""")
    else:
        lines.append("""kernel void kern(
    device int* X [[buffer(0)]],
    device ulong* S [[buffer(1)]],
    device long* EV [[buffer(2)]],
    device ulong* MX [[buffer(3)]],
    device const int* PI [[buffer(4)]],
    device const ulong* KT [[buffer(5)]],
    constant uchar* tbl [[buffer(6)]],
    constant uchar* scl [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    (void)PI; (void)KT;
    long nwalkers = *(constant long*)(scl + 8UL);
    if ((long)gid >= nwalkers) return;
    long _wid = (long)gid;
    long tauticks = *(constant long*)(scl + 24UL);
    float clkscale_eff = *(constant float*)(scl + 32UL);
    constant ulong* FT = (constant ulong*)tbl;
    (void)FT;""")
    lines.append(f"    long base = _wid * {ns}L;")
    for k in range(ns):
        lines.append(f"    int x{k} = X[base + {k}];")
    if not slice_mode and const_qs:
        lines.append(f"    device const ulong* _kt = KT + (long)PI[_wid] * {nr}L;")
        if reg_preload:
            for q in const_qs:
                lines.append(f"    ulong k{q} = _kt[{q}];")
    lines.append("    ulong " + ", ".join(f"kf{k} = 0UL" for k in range(nfn)) + ";")
    lines.append("    ulong s = S[_wid]; long t = 0L, ev = 0L; ulong mx = 0UL;")
    lines.append("    while (true) {")
    lines.extend(fn_lines)
    lines.append(f"        if (({kf_or}) >= 0x4000000000000000UL) {{ ev = {int(cg.OVERFLOW)}L; break; }}")
    for gi, (_st, qs) in enumerate(groups):
        terms = " + ".join(msl_term(q) for q in qs)
        prev = "" if gi == 0 else f"c{gi - 1} + "
        lines.append(f"        ulong c{gi} = {prev}({terms});")
    lines.append(f"""        ulong tot = c{ng - 1};
        if (tot == 0UL) break;
        if (tot >= 0x4000000000000000UL) {{ ev = {int(cg.OVERFLOW)}L; break; }}
        if (tot > mx) mx = tot;
        s += 0x9E3779B97F4A7C15UL;
        ulong z = s;
        z = (z ^ (z >> 30UL)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27UL)) * 0x94D049BB133111EBUL;
        ulong z1 = z ^ (z >> 31UL);
        s += 0x9E3779B97F4A7C15UL;
        float _clkt = (_nlog_rawE(z1 >> 40UL) / _u64_to_f32_lt62(tot)) * clkscale_eff;
        t += _f32_clock_ticks(_clkt);
        if (t > tauticks) break;
        z = s;
        z = (z ^ (z >> 30UL)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27UL)) * 0x94D049BB133111EBUL;
        ulong z2 = z ^ (z >> 31UL);
        ulong r = mulhi(z2, tot);""")
    lines.extend(upd_lines)
    lines.append("        ev += 1L;")
    lines.append("    }")
    for k in range(ns):
        lines.append(f"    X[base + {k}] = x{k};")
    lines.append("    S[_wid] = s; EV[_wid] += ev; if (mx > MX[_wid]) MX[_wid] = mx;")
    lines.append("}\n")
    return "\n".join(lines)


def _metal_gp_block_incr_msl(model, slice_mode=False, ordered_mode=False):
    """Direct Metal MSL for medium/large non-functional GP networks (nr > 32): register-spill-free
    exact block-incremental propensity maintenance parameterized by per-slice `constant ulong* KT`
    (slice_mode=True) or per-walker `device const ulong* KT` row (slice_mode=False)."""
    ns, nr = int(model.ns), int(model.nr)
    max_ord = max((len(r) for r in model.reactants), default=0)

    deg_cnt = 0
    for rs in model.reactants:
        if len(rs) == 1:
            deg_cnt += 1
        elif len(rs) == 2 and rs[0] != rs[1]:
            deg_cnt += 2
    avg_deg = deg_cnt / max(ns, 1)

    block_shift, super_shift = cg._metal_block_incr_layout(nr, avg_deg)
    bs = 1 << block_shift
    nblocks = (nr + bs - 1) // bs
    nsuper = (nblocks + (1 << super_shift) - 1) >> super_shift if super_shift > 0 else 0
    if nsuper <= 1:
        super_shift = 0
        nsuper = 0
    unit_stoich = all(abs(int(v)) <= 1 for v in model.sv)
    skip_zero_partner = (avg_deg >= 8.0 and nr >= 1000)
    use_tbl_buf = nr > 400

    r0, r1, r2, sub1, sub2 = [], [], [], [], []
    sp_lin = [[] for _ in range(ns)]
    sp_gen = [[] for _ in range(ns)]

    for q in range(nr):
        rs = list(model.reactants[q])
        s_list, m_list = [], []
        prev, m = -1, 0
        for s in rs:
            m = m + 1 if s == prev else 0
            prev = s
            s_list.append(int(s))
            m_list.append(int(m))
        while len(s_list) < 3:
            s_list.append(ns)
            m_list.append(0)
        r0.append(s_list[0]); r1.append(s_list[1]); r2.append(s_list[2])
        sub1.append(m_list[1]); sub2.append(m_list[2])

        if len(rs) == 1:
            sp_lin[rs[0]].append((q, ns))
        elif len(rs) == 2 and rs[0] != rs[1]:
            s0, s1 = rs[0], rs[1]
            sp_lin[s0].append((q, s1))
            sp_lin[s1].append((q, s0))
        elif len(rs) > 0:
            for s in sorted(set(rs)):
                sp_gen[s].append(q)

    sd_ptr, sd_qp = [0], []
    gen_ptr, gen_q = [0], []
    for s in range(ns):
        for q, partner in sorted(sp_lin[s]):
            sd_qp.append(q | (partner << 16))
        sd_ptr.append(len(sd_qp))
        for q in sp_gen[s]:
            gen_q.append(q)
        gen_ptr.append(len(gen_q))

    has_gen = len(gen_q) > 0
    st_ptr, st_sv = [0], []
    for q in range(nr):
        net = {}
        for p in range(model.sp[q], model.sp[q + 1]):
            v = int(model.sv[p])
            if v != 0:
                s = int(model.si[p])
                net[s] = net.get(s, 0) + v
        for s, v in sorted(net.items()):
            if v != 0:
                st_sv.append(s | ((v & 0xFFFF) << 16))
        st_ptr.append(len(st_sv))

    pack_r = ns < 1023
    tables = {}
    if use_tbl_buf:
        if pack_r:
            tables["R_PACK"] = np.asarray([r0[q] | (r1[q] << 10) | (sub1[q] << 20) for q in range(nr)], np.uint32)
        else:
            tables["R0"] = np.asarray(r0, np.uint16)
            tables["R1"] = np.asarray(r1, np.uint16)
            tables["SUB1"] = np.asarray(sub1, np.uint8)
        if max_ord > 2:
            tables["R2"] = np.asarray(r2, np.uint16)
            tables["SUB2"] = np.asarray(sub2, np.uint8)
        tables["SD_PTR"] = np.asarray(sd_ptr, np.uint32)
        tables["SD_QP"] = np.asarray(sd_qp or [0], np.uint32)
        if has_gen:
            tables["GEN_PTR"] = np.asarray(gen_ptr, np.uint32)
            tables["GEN_Q"] = np.asarray(gen_q, np.uint16)
        tables["ST_PTR"] = np.asarray(st_ptr, np.uint32)
        tables["ST_SV"] = np.asarray(st_sv or [0], np.uint32)

        t_off, cur = {}, 0
        for nm, arr in tables.items():
            cur = ((cur + 7) // 8) * 8
            t_off[nm] = cur
            cur += arr.nbytes
        ctype = {np.dtype(np.uint64): "ulong", np.dtype(np.uint32): "uint",
                 np.dtype(np.uint16): "ushort", np.dtype(np.uint8): "uchar"}
        const_decls = ""
        tbl_binds = "\n".join(
            f"    constant {ctype[arr.dtype]}* {nm} = (constant {ctype[arr.dtype]}*)(tbl + {t_off[nm]}UL);"
            for nm, arr in tables.items()
        )
    else:
        parts = []
        if pack_r:
            parts.append(f"constant uint R_PACK[{nr}] = {{{', '.join(str(r0[q] | (r1[q] << 10) | (sub1[q] << 20)) for q in range(nr))}}};")
        else:
            parts.append(f"constant ushort R0[{nr}] = {{{', '.join(str(v) for v in r0)}}};")
            parts.append(f"constant ushort R1[{nr}] = {{{', '.join(str(v) for v in r1)}}};")
            parts.append(f"constant uchar SUB1[{nr}] = {{{', '.join(str(v) for v in sub1)}}};")
        if max_ord > 2:
            parts.append(f"constant ushort R2[{nr}] = {{{', '.join(str(v) for v in r2)}}};")
            parts.append(f"constant uchar SUB2[{nr}] = {{{', '.join(str(v) for v in sub2)}}};")
        parts.append(f"constant uint SD_PTR[{ns + 1}] = {{{', '.join(str(v) for v in sd_ptr)}}};")
        parts.append(f"constant uint SD_QP[{max(len(sd_qp), 1)}] = {{{', '.join(str(v) for v in (sd_qp or [0]))}}};")
        if has_gen:
            parts.append(f"constant uint GEN_PTR[{ns + 1}] = {{{', '.join(str(v) for v in gen_ptr)}}};")
            parts.append(f"constant ushort GEN_Q[{len(gen_q)}] = {{{', '.join(str(v) for v in gen_q)}}};")
        parts.append(f"constant uint ST_PTR[{nr + 1}] = {{{', '.join(str(v) for v in st_ptr)}}};")
        parts.append(f"constant uint ST_SV[{max(len(st_sv), 1)}] = {{{', '.join(str(v) for v in (st_sv or [0]))}}};")
        const_decls = "\n".join(parts)
        tbl_binds = "    (void)tbl;"

    if pack_r:
        def term_code(var, qexpr, rp="_rp"):
            tail = f" * (ulong)(uint)(x[R2[{qexpr}]] - (int)SUB2[{qexpr}])" if max_ord > 2 else ""
            return f"uint {rp} = R_PACK[{qexpr}]; ulong {var} = kt[{qexpr}] * (ulong)(uint)x[{rp} & 1023u] * (ulong)(uint)(x[({rp} >> 10) & 1023u] - (int)({rp} >> 20)){tail};"
    else:
        def term_code(var, qexpr, rp="_rp"):
            tail = f" * (ulong)(uint)(x[R2[{qexpr}]] - (int)SUB2[{qexpr}])" if max_ord > 2 else ""
            return f"ulong {var} = kt[{qexpr}] * (ulong)(uint)x[R0[{qexpr}]] * (ulong)(uint)(x[R1[{qexpr}]] - (int)SUB1[{qexpr}]){tail};"

    sb_decl = f"    ulong SB[{nsuper}];\n    for (uint i = 0u; i < {nsuper}u; i++) SB[i] = 0UL;" if nsuper else ""
    sb_init_add = f"        SB[q >> {block_shift + super_shift}u] += aq;" if nsuper else ""
    sb_upd_add = f"                SB[q >> {block_shift + super_shift}u] += diff;" if nsuper else ""
    sb_gen_add = f"                    SB[gq >> {block_shift + super_shift}u] += gdiff;" if nsuper else ""

    if nsuper:
        sb_step = 1 << super_shift
        bscan = f"""        uint sb = 0u;
        while (sb + 1u < {nsuper}u) {{
            ulong v = SB[sb];
            if (r < v) break;
            r -= v;
            sb++;
        }}
        uint b = sb << {super_shift}u;
        uint bend = min(b + {sb_step}u, {nblocks}u) - 1u;
        while (b < bend) {{
            ulong v = B[b];
            if (r < v) break;
            r -= v;
            b++;
        }}"""
    else:
        bscan = f"""        uint b = 0u;
        while (b + 1u < {nblocks}u) {{
            ulong v = B[b];
            if (r < v) break;
            r -= v;
            b++;
        }}"""

    if unit_stoich:
        dv_setup = "            ulong neg = (ulong)(long)(dv >> 31);"
        apply_dv = lambda expr: f"((({expr}) ^ neg) - neg)"
    else:
        dv_setup = "            ulong udv = (ulong)(long)dv;"
        apply_dv = lambda expr: f"(({expr}) * udv)"

    if skip_zero_partner:
        sd_body = f"""                uint qp = SD_QP[p];
                int xp = x[qp >> 16];
                if (xp != 0) {{
                    uint q = qp & 0xFFFFu;
                    ulong diff = {apply_dv("kt[q] * (ulong)(uint)xp")};
                    B[q >> {block_shift}u] += diff;
{sb_upd_add}
                    dsum += diff;
                }}"""
    else:
        sd_body = f"""                uint qp = SD_QP[p];
                uint q = qp & 0xFFFFu;
                ulong diff = {apply_dv("kt[q] * (ulong)(uint)x[qp >> 16]")};
                B[q >> {block_shift}u] += diff;
{sb_upd_add}
                dsum += diff;"""

    gen_block = ""
    if has_gen:
        gen_block = f"""            uint gp0 = GEN_PTR[sp], gp1 = GEN_PTR[sp + 1u];
            if (gp0 < gp1) {{
                for (uint gp = gp0; gp < gp1; gp++) {{
                    uint gq = GEN_Q[gp];
                    x[sp] = x_old;
                    {{ {term_code("_oa", "gq", "_rp1")}
                    x[sp] = x_new;
                    {term_code("_na", "gq", "_rp2")}
                    ulong gdiff = _na - _oa;
                    B[gq >> {block_shift}u] += gdiff;
{sb_gen_add}
                    tot += gdiff; }}
                }}
            }}"""

    if slice_mode:
        sig_hdr = """kernel void kern(
    device int* X [[buffer(0)]],
    device ulong* S [[buffer(1)]],
    device long* EV [[buffer(2)]],
    device ulong* MX [[buffer(3)]],
    device const int* ORDER [[buffer(4)]],
    constant ulong* KT [[buffer(5)]],
    constant uchar* tbl [[buffer(6)]],
    constant uchar* scl [[buffer(7)]],
    constant long* SLICE [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    long _off = SLICE[0];
    long _cnt = SLICE[1];
    if ((long)gid >= _cnt) return;
    long _wid = (long)ORDER[_off + (long)gid];
    long tauticks = *(constant long*)(scl + 24UL);
    float clkscale_eff = *(constant float*)(scl + 32UL);
    constant ulong* kt = KT;"""
    elif ordered_mode:
        sig_hdr = f"""kernel void kern(
    device int* X [[buffer(0)]],
    device ulong* S [[buffer(1)]],
    device long* EV [[buffer(2)]],
    device ulong* MX [[buffer(3)]],
    device const int* PI [[buffer(4)]],
    device const ulong* KT [[buffer(5)]],
    device const int* ORDER [[buffer(6)]],
    constant uchar* tbl [[buffer(7)]],
    constant uchar* scl [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{{
    long nwalkers = *(constant long*)(scl + 8UL);
    if ((long)gid >= nwalkers) return;
    long _wid = (long)ORDER[gid];
    long tauticks = *(constant long*)(scl + 24UL);
    float clkscale_eff = *(constant float*)(scl + 32UL);
    device const ulong* kt = KT + (long)PI[_wid] * {nr}L;"""
    else:
        sig_hdr = f"""kernel void kern(
    device int* X [[buffer(0)]],
    device ulong* S [[buffer(1)]],
    device long* EV [[buffer(2)]],
    device ulong* MX [[buffer(3)]],
    device const int* PI [[buffer(4)]],
    device const ulong* KT [[buffer(5)]],
    constant uchar* tbl [[buffer(6)]],
    constant uchar* scl [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{{
    long nwalkers = *(constant long*)(scl + 8UL);
    if ((long)gid >= nwalkers) return;
    long _wid = (long)gid;
    long tauticks = *(constant long*)(scl + 24UL);
    float clkscale_eff = *(constant float*)(scl + 32UL);
    device const ulong* kt = KT + (long)PI[_wid] * {nr}L;"""

    msl = f"""#include <metal_stdlib>
using namespace metal;
{cg._metal_agx_clock_defs()}
{const_decls}

{sig_hdr}
{tbl_binds}
    long base = _wid * {ns}L;
    int x[{ns + 1}];
    for (uint k = 0u; k < {ns}u; k++) x[k] = X[base + (long)k];
    x[{ns}] = 1;
    ulong B[{nblocks}];
    for (uint i = 0u; i < {nblocks}u; i++) B[i] = 0UL;
{sb_decl}
    ulong tot = 0UL;
    for (uint q = 0u; q < {nr}u; q++) {{
        {term_code("aq", "q")}
        B[q >> {block_shift}u] += aq;
{sb_init_add}
        tot += aq;
    }}
    ulong s = S[_wid];
    long t = 0L, ev = 0L;
    ulong mx = 0UL;
    while (true) {{
        if (tot == 0UL) break;
        if (tot >= 0x4000000000000000UL) {{ ev = {int(cg.OVERFLOW)}L; break; }}
        if (tot > mx) mx = tot;
        s += 0x9E3779B97F4A7C15UL;
        ulong z = s;
        z = (z ^ (z >> 30UL)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27UL)) * 0x94D049BB133111EBUL;
        ulong z1 = z ^ (z >> 31UL);
        s += 0x9E3779B97F4A7C15UL;
        float _clkt = (_nlog_rawE(z1 >> 40UL) / _u64_to_f32_lt62(tot)) * clkscale_eff;
        t += _f32_clock_ticks(_clkt);
        if (t > tauticks) break;
        z = s;
        z = (z ^ (z >> 30UL)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27UL)) * 0x94D049BB133111EBUL;
        ulong z2 = z ^ (z >> 31UL);
        ulong r = mulhi(z2, tot);
{bscan}
        uint j = b << {block_shift}u;
        uint jend = min(j + {bs}u, {nr}u) - 1u;
        while (j < jend) {{
            {term_code("aq", "j")}
            if (r < aq) break;
            r -= aq;
            j++;
        }}
        uint sp0 = ST_PTR[j], sp1 = ST_PTR[j + 1u];
        for (uint k = sp0; k < sp1; k++) {{
            uint sv = ST_SV[k];
            uint sp = sv & 0xFFFFu;
            int dv = (int)(short)(sv >> 16);
            int x_old = x[sp];
            int x_new = x_old + dv;
            x[sp] = x_new;
{dv_setup}
            uint dp0 = SD_PTR[sp], dp1 = SD_PTR[sp + 1u];
            ulong dsum = 0UL;
            for (uint p = dp0; p < dp1; p++) {{
{sd_body}
            }}
            tot += dsum;
{gen_block}
        }}
        ev += 1L;
    }}
    for (uint k = 0u; k < {ns}u; k++) X[base + (long)k] = x[k];
    S[_wid] = s; EV[_wid] += ev; if (mx > MX[_wid]) MX[_wid] = mx;
}}
"""
    return msl, tables


def _metal_gp_block_incr_fn_msl(model, slice_mode=False, ordered_mode=False):
    """Direct Metal MSL for medium/large functional GP networks (nr > 64 or ns > 64, has_functions):
    exact block-incremental propensity maintenance with per-walker/per-slice KT, incremental 64-bit
    `long` observable tracking, exact IEEE-754 Soft-FP64 fallback, and #pragma clang fp contract(off)."""
    import ast
    from ._py2msl import Transpiler, F64, I64 as MSL_I64
    from .nf import _f64_msl

    ns, nr, nfn = int(model.ns), int(model.nr), int(model.nfn)
    nobs = len(model.obs_w)
    max_ord = max((len(r) for r in model.reactants), default=0)

    deg_cnt = 0
    for q, rs in enumerate(model.reactants):
        if int(model.rfun[q]) < 0:
            if len(rs) == 1:
                deg_cnt += 1
            elif len(rs) == 2 and rs[0] != rs[1]:
                deg_cnt += 2
    avg_deg = deg_cnt / max(ns, 1)

    block_shift, super_shift = cg._metal_block_incr_layout(nr, avg_deg)
    bs = 1 << block_shift
    nblocks = (nr + bs - 1) // bs
    nsuper = (nblocks + (1 << super_shift) - 1) >> super_shift if super_shift > 0 else 0
    if nsuper <= 1:
        super_shift = 0
        nsuper = 0
    unit_stoich = all(abs(int(v)) <= 1 for v in model.sv)
    skip_zero_partner = (avg_deg >= 8.0 and nr >= 1000)

    r0, r1, r2, sub1, sub2 = [], [], [], [], []
    sp_lin = [[] for _ in range(ns)]
    sp_gen = [[] for _ in range(ns)]
    fn_rx = [[] for _ in range(nfn)]
    rfun_arr = [int(model.rfun[q]) for q in range(nr)]

    for q in range(nr):
        rs = list(model.reactants[q])
        s_list, m_list = [], []
        prev, m = -1, 0
        for s in rs:
            m = m + 1 if s == prev else 0
            prev = s
            s_list.append(int(s))
            m_list.append(int(m))
        while len(s_list) < 3:
            s_list.append(ns)
            m_list.append(0)
        r0.append(s_list[0]); r1.append(s_list[1]); r2.append(s_list[2])
        sub1.append(m_list[1]); sub2.append(m_list[2])

        fk = rfun_arr[q]
        if fk >= 0:
            fn_rx[fk].append(q)
            for s in sorted(set(rs)):
                sp_gen[s].append(q)
            continue

        if len(rs) == 1:
            sp_lin[rs[0]].append((q, ns))
        elif len(rs) == 2 and rs[0] != rs[1]:
            s0, s1 = rs[0], rs[1]
            sp_lin[s0].append((q, s1))
            sp_lin[s1].append((q, s0))
        elif len(rs) > 0:
            for s in sorted(set(rs)):
                sp_gen[s].append(q)

    sd_ptr, sd_qp = [0], []
    gen_ptr, gen_q = [0], []
    for s in range(ns):
        for q, partner in sorted(sp_lin[s]):
            sd_qp.append(q | (partner << 16))
        sd_ptr.append(len(sd_qp))
        for q in sp_gen[s]:
            gen_q.append(q)
        gen_ptr.append(len(gen_q))

    has_gen = len(gen_q) > 0
    fn_ptr, fn_q = [0], []
    for fk in range(nfn):
        fn_q.extend(fn_rx[fk])
        fn_ptr.append(len(fn_q))

    st_ptr, st_sv = [0], []
    for q in range(nr):
        net = {}
        for p in range(model.sp[q], model.sp[q + 1]):
            v = int(model.sv[p])
            if v != 0:
                s = int(model.si[p])
                net[s] = net.get(s, 0) + v
        for s, v in sorted(net.items()):
            if v != 0:
                st_sv.append(s | ((v & 0xFFFF) << 16))
        st_ptr.append(len(st_sv))

    obs_ptr, obs_o, obs_wt = [0], [], []
    obs_init_ptr, obs_init_s, obs_init_w = [0], [], []
    for o in range(nobs):
        w = model.obs_w[o]
        for s in np.nonzero(w)[0]:
            obs_init_s.append(int(s))
            obs_init_w.append(int(w[s]))
        obs_init_ptr.append(len(obs_init_s))
    for s in range(ns):
        for o in range(nobs):
            wv = int(model.obs_w[o][s])
            if wv != 0:
                obs_o.append(o)
                obs_wt.append(wv)
        obs_ptr.append(len(obs_o))
    has_obs = len(obs_o) > 0

    pack_r = ns < 1023
    tables = {
        "FT": np.ascontiguousarray(model.FT, np.uint64),
        "RFUN": np.asarray(rfun_arr, np.int16),
    }
    if pack_r:
        tables["R_PACK"] = np.asarray([r0[q] | (r1[q] << 10) | (sub1[q] << 20) for q in range(nr)], np.uint32)
    else:
        tables["R0"] = np.asarray(r0, np.uint16)
        tables["R1"] = np.asarray(r1, np.uint16)
        tables["SUB1"] = np.asarray(sub1, np.uint8)
    if max_ord > 2:
        tables["R2"] = np.asarray(r2, np.uint16)
        tables["SUB2"] = np.asarray(sub2, np.uint8)
    tables["SD_PTR"] = np.asarray(sd_ptr, np.uint32)
    tables["SD_QP"] = np.asarray(sd_qp or [0], np.uint32)
    if has_gen:
        tables["GEN_PTR"] = np.asarray(gen_ptr, np.uint32)
        tables["GEN_Q"] = np.asarray(gen_q, np.uint16)
    tables["FN_PTR"] = np.asarray(fn_ptr, np.uint32)
    tables["FN_Q"] = np.asarray(fn_q or [0], np.uint16)
    tables["ST_PTR"] = np.asarray(st_ptr, np.uint32)
    tables["ST_SV"] = np.asarray(st_sv or [0], np.uint32)
    if has_obs:
        tables["OBS_PTR"] = np.asarray(obs_ptr, np.uint32)
        tables["OBS_O"] = np.asarray(obs_o, np.uint16)
        tables["OBS_W"] = np.asarray(obs_wt, np.int64)
        tables["OBS_IPTR"] = np.asarray(obs_init_ptr, np.uint32)
        tables["OBS_IS"] = np.asarray(obs_init_s, np.uint16)
        tables["OBS_IW"] = np.asarray(obs_init_w, np.int64)

    t_off, cur = {}, 0
    for nm, arr in tables.items():
        cur = ((cur + 7) // 8) * 8
        t_off[nm] = cur
        cur += arr.nbytes
    tbl_as = "constant" if cur <= 65536 else "const device"
    ctype = {np.dtype(np.uint64): "ulong", np.dtype(np.int64): "long", np.dtype(np.uint32): "uint",
             np.dtype(np.uint16): "ushort", np.dtype(np.int16): "short", np.dtype(np.uint8): "uchar"}
    tbl_binds = "\n".join(
        f"    {tbl_as} {ctype[arr.dtype]}* {nm} = ({tbl_as} {ctype[arr.dtype]}*)(tbl + {t_off[nm]}UL);"
        for nm, arr in tables.items()
    )

    fscale_bits = _f64_msl.f64_bits(float(model.fscale))
    flim_bits = _f64_msl.f64_bits(4.0e18)
    half_bits = _f64_msl.f64_bits(0.5)

    used_dmath = set()

    def _py_expr_to_msl(expr_py: str) -> list[str]:
        tree = ast.parse(expr_py)
        tp = Transpiler({"math": math, "F": cg.F, "T": cg.T, "NAN": math.nan, "INF": math.inf}, {},
                        float_type=F64, soft_f64=True)
        types = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                if node.id.startswith("_o"):
                    types[node.id] = MSL_I64
                elif node.id not in ("math", "float", "min", "max", "abs", "NAN", "INF"):
                    types[node.id] = F64
        out = []
        for stmt in tree.body:
            tp._emit_stmt(stmt, types, out, indent=0, declared=set(types.keys()))
        used_dmath.update(tp._soft_f64_dmath)
        return out

    def obs_src(o):
        return f"float(_o{o})"

    def emit_fallback_fn(k, dst_var, pad):
        py_lines = model.rate_code([k], obs_src)
        msl_lines = _py_expr_to_msl("\n".join(py_lines))
        vars_needed = {ln.split("=")[0].strip() for ln in msl_lines if ln.split("=")[0].strip().isidentifier()}
        used_obs = sorted({int(m.group(1)) for ln in py_lines for m in re.finditer(r"\b_o(\d+)\b", ln)})
        out = [f"{pad}{{"]
        for o in used_obs:
            out.append(f"{pad}  long _o{o} = _obs[{o}];")
        if vars_needed:
            out.append(pad + "  f64_t " + ", ".join(sorted(vars_needed)) + ";")
        out.extend(pad + "  " + ln for ln in msl_lines)
        out.append(f"{pad}  g{k} = f64_mul(g{k}, {fscale_bits});")
        out.append(f"{pad}  {dst_var} = f64_ge(g{k}, {flim_bits}) ? 0x4000000000000000UL : (f64_gt(g{k}, 0UL) ? f64_to_u64(f64_add(g{k}, {half_bits})) : 0UL);")
        out.append(f"{pad}}}")
        return out

    def emit_eval_fns(dst_arr, pad):
        out = []
        for k in range(nfn):
            dst = f"{dst_arr}[{k}]"
            if int(model.ft_obs[k]) < 0:
                out.extend(emit_fallback_fn(k, dst, pad))
            elif int(model.ft_obs2[k]) < 0:
                o1, l1, off = int(model.ft_obs[k]), int(model.ft_len[k]), int(model.ft_off[k])
                out.append(f"{pad}{{ long _q = _obs[{o1}]; if ((ulong)_q < {l1}UL) {{ {dst} = FT[{off}UL + (ulong)_q]; }} else {{")
                out.extend(emit_fallback_fn(k, dst, pad + "    "))
                out.append(f"{pad}  }} }}")
            else:
                o1, o2 = int(model.ft_obs[k]), int(model.ft_obs2[k])
                l1, l2, off = int(model.ft_len[k]), int(model.ft_len2[k]), int(model.ft_off[k])
                out.append(f"{pad}{{ long _q = _obs[{o1}]; long _r = _obs[{o2}]; if (((ulong)_q < {l1}UL) && ((ulong)_r < {l2}UL)) {{")
                out.append(f"{pad}    {dst} = FT[{off}UL + (ulong)_q * {l2}UL + (ulong)_r];")
                out.append(f"{pad}  }} else {{")
                out.extend(emit_fallback_fn(k, dst, pad + "    "))
                out.append(f"{pad}  }} }}")
        return "\n".join(out)

    if pack_r:
        def ff_code(var, qexpr, rp="_rp"):
            tail = f" * (ulong)(uint)(x[R2[{qexpr}]] - (int)SUB2[{qexpr}])" if max_ord > 2 else ""
            return f"uint {rp} = R_PACK[{qexpr}]; ulong {var} = (ulong)(uint)x[{rp} & 1023u] * (ulong)(uint)(x[({rp} >> 10) & 1023u] - (int)({rp} >> 20)){tail};"
    else:
        def ff_code(var, qexpr, rp="_rp"):
            tail = f" * (ulong)(uint)(x[R2[{qexpr}]] - (int)SUB2[{qexpr}])" if max_ord > 2 else ""
            return f"ulong {var} = (ulong)(uint)x[R0[{qexpr}]] * (ulong)(uint)(x[R1[{qexpr}]] - (int)SUB1[{qexpr}]){tail};"

    def term_code(var, qexpr, rp="_rp"):
        return (f"{ff_code(var + '_ff', qexpr, rp)} "
                f"int {var}_fk = (int)RFUN[{qexpr}]; "
                f"ulong {var} = (({var}_fk < 0) ? kt[{qexpr}] : kf[{var}_fk]) * {var}_ff;")

    sb_decl = f"    ulong SB[{nsuper}];\n    for (uint i = 0u; i < {nsuper}u; i++) SB[i] = 0UL;" if nsuper else ""
    sb_init_add = f"        SB[q >> {block_shift + super_shift}u] += aq;" if nsuper else ""
    sb_upd_add = f"                SB[q >> {block_shift + super_shift}u] += diff;" if nsuper else ""
    sb_gen_add = f"                    SB[gq >> {block_shift + super_shift}u] += gdiff;" if nsuper else ""
    sb_fn_add = f"                    SB[fq >> {block_shift + super_shift}u] += fdiff;" if nsuper else ""

    if nsuper:
        sb_step = 1 << super_shift
        bscan = f"""        uint sb = 0u;
        while (sb + 1u < {nsuper}u) {{
            ulong v = SB[sb];
            if (r < v) break;
            r -= v;
            sb++;
        }}
        uint b = sb << {super_shift}u;
        uint bend = min(b + {sb_step}u, {nblocks}u) - 1u;
        while (b < bend) {{
            ulong v = B[b];
            if (r < v) break;
            r -= v;
            b++;
        }}"""
    else:
        bscan = f"""        uint b = 0u;
        while (b + 1u < {nblocks}u) {{
            ulong v = B[b];
            if (r < v) break;
            r -= v;
            b++;
        }}"""

    if unit_stoich:
        dv_setup = "            ulong neg = (ulong)(long)(dv >> 31);"
        apply_dv = lambda expr: f"((({expr}) ^ neg) - neg)"
    else:
        dv_setup = "            ulong udv = (ulong)(long)dv;"
        apply_dv = lambda expr: f"(({expr}) * udv)"

    if skip_zero_partner:
        sd_body = f"""                uint qp = SD_QP[p];
                int xp = x[qp >> 16];
                if (xp != 0) {{
                    uint q = qp & 0xFFFFu;
                    ulong diff = {apply_dv("kt[q] * (ulong)(uint)xp")};
                    B[q >> {block_shift}u] += diff;
{sb_upd_add}
                    dsum += diff;
                }}"""
    else:
        sd_body = f"""                uint qp = SD_QP[p];
                uint q = qp & 0xFFFFu;
                ulong diff = {apply_dv("kt[q] * (ulong)(uint)x[qp >> 16]")};
                B[q >> {block_shift}u] += diff;
{sb_upd_add}
                dsum += diff;"""

    gen_block = ""
    if has_gen:
        gen_block = f"""            uint gp0 = GEN_PTR[sp], gp1 = GEN_PTR[sp + 1u];
            if (gp0 < gp1) {{
                for (uint gp = gp0; gp < gp1; gp++) {{
                    uint gq = GEN_Q[gp];
                    x[sp] = x_old;
                    {{ {term_code("_oa", "gq", "_rp1")}
                    x[sp] = x_new;
                    {term_code("_na", "gq", "_rp2")}
                    ulong gdiff = _na - _oa;
                    B[gq >> {block_shift}u] += gdiff;
{sb_gen_add}
                    tot += gdiff; }}
                }}
            }}"""

    if slice_mode:
        sig_hdr = f"""kernel void kern(
    device int* X [[buffer(0)]],
    device ulong* S [[buffer(1)]],
    device long* EV [[buffer(2)]],
    device ulong* MX [[buffer(3)]],
    device const int* ORDER [[buffer(4)]],
    constant ulong* KT [[buffer(5)]],
    {tbl_as} uchar* tbl [[buffer(6)]],
    constant uchar* scl [[buffer(7)]],
    constant long* SLICE [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{{
    long _off = SLICE[0];
    long _cnt = SLICE[1];
    if ((long)gid >= _cnt) return;
    long _wid = (long)ORDER[_off + (long)gid];
    long tauticks = *(constant long*)(scl + 24UL);
    float clkscale_eff = *(constant float*)(scl + 32UL);
    constant ulong* kt = KT;"""
    elif ordered_mode:
        sig_hdr = f"""kernel void kern(
    device int* X [[buffer(0)]],
    device ulong* S [[buffer(1)]],
    device long* EV [[buffer(2)]],
    device ulong* MX [[buffer(3)]],
    device const int* PI [[buffer(4)]],
    device const ulong* KT [[buffer(5)]],
    device const int* ORDER [[buffer(6)]],
    {tbl_as} uchar* tbl [[buffer(7)]],
    constant uchar* scl [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{{
    long nwalkers = *(constant long*)(scl + 8UL);
    if ((long)gid >= nwalkers) return;
    long _wid = (long)ORDER[gid];
    long tauticks = *(constant long*)(scl + 24UL);
    float clkscale_eff = *(constant float*)(scl + 32UL);
    device const ulong* kt = KT + (long)PI[_wid] * {nr}L;"""
    else:
        sig_hdr = f"""kernel void kern(
    device int* X [[buffer(0)]],
    device ulong* S [[buffer(1)]],
    device long* EV [[buffer(2)]],
    device ulong* MX [[buffer(3)]],
    device const int* PI [[buffer(4)]],
    device const ulong* KT [[buffer(5)]],
    {tbl_as} uchar* tbl [[buffer(6)]],
    constant uchar* scl [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{{
    long nwalkers = *(constant long*)(scl + 8UL);
    if ((long)gid >= nwalkers) return;
    long _wid = (long)gid;
    long tauticks = *(constant long*)(scl + 24UL);
    float clkscale_eff = *(constant float*)(scl + 32UL);
    device const ulong* kt = KT + (long)PI[_wid] * {nr}L;"""

    if has_obs:
        obs_init_code = f"""    long _obs[{max(nobs, 1)}];
    for (uint o = 0u; o < {nobs}u; o++) {{
        long _acc = 0L;
        for (uint p = OBS_IPTR[o], pe = OBS_IPTR[o + 1u]; p < pe; p++) _acc += (long)x[OBS_IS[p]] * OBS_IW[p];
        _obs[o] = _acc;
    }}"""
        obs_upd_code = """            for (uint op = OBS_PTR[sp], ope = OBS_PTR[sp + 1u]; op < ope; op++) {
                _obs[OBS_O[op]] += (long)dv * OBS_W[op];
                obs_dirty = true;
            }"""
    else:
        obs_init_code = f"    long _obs[{max(nobs, 1)}]; _obs[0] = 0L; (void)_obs;"
        obs_upd_code = ""

    fn_recompute_all = emit_eval_fns("nkf", "            ")
    fn_init_eval = emit_eval_fns("kf", "    ")
    kf_or_init = " | ".join(f"kf[{k}]" for k in range(nfn))
    kf_or_step = " | ".join(f"nkf[{k}]" for k in range(nfn))
    from ._py2msl import soft_f64_dmath_msl
    soft_f64_defs = _f64_msl.F64_CLOCK_MSL + "\n" + _f64_msl.F64_MATH_MSL + "\n" + soft_f64_dmath_msl(used_dmath)

    msl = f"""#include <metal_stdlib>
#pragma clang fp contract(off)
using namespace metal;
{cg._metal_agx_clock_defs()}
{soft_f64_defs}

{sig_hdr}
{tbl_binds}
    long base = _wid * {ns}L;
    int x[{ns + 1}];
    for (uint k = 0u; k < {ns}u; k++) x[k] = X[base + (long)k];
    x[{ns}] = 1;
{obs_init_code}
    ulong kf[{nfn}];
{fn_init_eval}
    ulong B[{nblocks}];
    for (uint i = 0u; i < {nblocks}u; i++) B[i] = 0UL;
{sb_decl}
    ulong tot = 0UL;
    bool kf_ovf = (({kf_or_init}) >= 0x4000000000000000UL);
    if (!kf_ovf) {{
        for (uint q = 0u; q < {nr}u; q++) {{
            {term_code("aq", "q")}
            B[q >> {block_shift}u] += aq;
{sb_init_add}
            tot += aq;
        }}
    }}
    ulong s = S[_wid];
    long t = 0L, ev = 0L;
    ulong mx = 0UL;
    while (true) {{
        if (kf_ovf) {{ ev = {int(cg.OVERFLOW)}L; break; }}
        if (tot == 0UL) break;
        if (tot >= 0x4000000000000000UL) {{ ev = {int(cg.OVERFLOW)}L; break; }}
        if (tot > mx) mx = tot;
        s += 0x9E3779B97F4A7C15UL;
        ulong z = s;
        z = (z ^ (z >> 30UL)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27UL)) * 0x94D049BB133111EBUL;
        ulong z1 = z ^ (z >> 31UL);
        s += 0x9E3779B97F4A7C15UL;
        float _clkt = (_nlog_rawE(z1 >> 40UL) / _u64_to_f32_lt62(tot)) * clkscale_eff;
        t += _f32_clock_ticks(_clkt);
        if (t > tauticks) break;
        z = s;
        z = (z ^ (z >> 30UL)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27UL)) * 0x94D049BB133111EBUL;
        ulong z2 = z ^ (z >> 31UL);
        ulong r = mulhi(z2, tot);
{bscan}
        uint j = b << {block_shift}u;
        uint jend = min(j + {bs}u, {nr}u) - 1u;
        while (j < jend) {{
            {term_code("aq", "j")}
            if (r < aq) break;
            r -= aq;
            j++;
        }}
        uint sp0 = ST_PTR[j], sp1 = ST_PTR[j + 1u];
        bool obs_dirty = false;
        for (uint k = sp0; k < sp1; k++) {{
            uint sv = ST_SV[k];
            uint sp = sv & 0xFFFFu;
            int dv = (int)(short)(sv >> 16);
            int x_old = x[sp];
            int x_new = x_old + dv;
            x[sp] = x_new;
{obs_upd_code}
{dv_setup}
            uint dp0 = SD_PTR[sp], dp1 = SD_PTR[sp + 1u];
            ulong dsum = 0UL;
            for (uint p = dp0; p < dp1; p++) {{
{sd_body}
            }}
            tot += dsum;
{gen_block}
        }}
        if (obs_dirty) {{
            ulong nkf[{nfn}];
{fn_recompute_all}
            if (({kf_or_step}) >= 0x4000000000000000UL) {{
                kf_ovf = true;
            }} else {{
                for (uint fk = 0u; fk < {nfn}u; fk++) {{
                    ulong nv = nkf[fk];
                    ulong ov = kf[fk];
                    if (nv != ov) {{
                        ulong dkf = nv - ov;
                        kf[fk] = nv;
                        for (uint fp = FN_PTR[fk], fpe = FN_PTR[fk + 1u]; fp < fpe; fp++) {{
                            uint fq = FN_Q[fp];
                            {ff_code("_ff", "fq", "_frp")}
                            ulong fdiff = dkf * _ff;
                            B[fq >> {block_shift}u] += fdiff;
{sb_fn_add}
                            tot += fdiff;
                        }}
                    }}
                }}
            }}
        }}
        ev += 1L;
    }}
    for (uint k = 0u; k < {ns}u; k++) X[base + (long)k] = x[k];
    S[_wid] = s; EV[_wid] += ev; if (mx > MX[_wid]) MX[_wid] = mx;
}}
"""
    return msl, tables


def _build_metal_gp_pair(backend, model, gates=None, slice_mode=False, ordered_mode=False):
    """Build a direct Metal _MetalPair (or slice bundle) for GP kernels when applicable."""
    from . import species_kernel as sk
    from ._backend import _MetalPair
    if sk.CLOCK != "int" or model.nr < 1:
        return None
    if slice_mode and model.nr > 8192:
        return None
    tables = {}
    if model.has_functions:
        if model.nfn >= 1:
            if (not gates) and (model.ns > 64 or model.nr > 64) and cg._can_use_metal_block_incr_fn(model):
                try:
                    msl, tables = _metal_gp_block_incr_fn_msl(model, slice_mode=slice_mode, ordered_mode=ordered_mode)
                except Exception:
                    return None
            elif model.ns <= 64 and model.nr <= 128:
                try:
                    msl = _metal_gp_small_fn_msl(model, gates=gates, slice_mode=slice_mode, ordered_mode=ordered_mode)
                    tables = {"FT": np.ascontiguousarray(model.FT, np.uint64)}
                except Exception:
                    return None
            else:
                return None
        else:
            return None
    elif model.nr <= 32:
        msl = _metal_gp_small_msl(model, gates=gates, slice_mode=slice_mode, ordered_mode=ordered_mode)
    elif not gates and cg._can_use_metal_block_incr(model):
        msl, tables = _metal_gp_block_incr_msl(model, slice_mode=slice_mode, ordered_mode=ordered_mode)
    else:
        return None

    scalars = {"tau": "float", "nwalkers": "long", "clkscale": "float", "tauticks": "long", "clkscale_eff": "float"}
    invs = float(cg.F(2.0 ** -model.scale_bits))
    if slice_mode:
        sig = [
            ("X", "array", "int", "i"),
            ("S", "array", "ulong", "Q"),
            ("EV", "array", "long", "q"),
            ("MX", "array", "ulong", "Q"),
            ("ORDER", "array", "int", "i"),
            ("KT", "array", "ulong", "Q"),
            ("tbl", "array", "uchar", "B"),
            ("scl", "bytes", "uchar", "B"),
            ("SLICE", "bytes", "long", "q"),
        ]
        pair = _MetalPair(backend, msl, (None, None, []), ("kern", sig, ["X", "S", "EV", "MX", "ORDER", "KT"]),
                          tables, scalars, const_invs=invs)
        idx_map = {"X": 0, "S": 1, "EV": 2, "MX": 3, "ORDER": 4, "KT": 5, "tbl": 6, "scl": 7}
        return (pair, idx_map, 5, 8)
    if ordered_mode:
        sig = [
            ("X", "array", "int", "i"),
            ("S", "array", "ulong", "Q"),
            ("EV", "array", "long", "q"),
            ("MX", "array", "ulong", "Q"),
            ("PI", "array", "int", "i"),
            ("KT", "array", "ulong", "Q"),
            ("ORDER", "array", "int", "i"),
            ("tbl", "array", "uchar", "B"),
            ("scl", "bytes", "uchar", "B"),
        ]
        return _MetalPair(backend, msl, (None, None, []), ("kern", sig, ["X", "S", "EV", "MX", "PI", "KT", "ORDER"]),
                          tables, scalars, const_invs=invs)
    sig = [
        ("X", "array", "int", "i"),
        ("S", "array", "ulong", "Q"),
        ("EV", "array", "long", "q"),
        ("MX", "array", "ulong", "Q"),
        ("PI", "array", "int", "i"),
        ("KT", "array", "ulong", "Q"),
        ("tbl", "array", "uchar", "B"),
        ("scl", "bytes", "uchar", "B"),
    ]
    return _MetalPair(backend, msl, (None, None, []), ("kern", sig, ["X", "S", "EV", "MX", "PI", "KT"]),
                      tables, scalars, const_invs=invs)


def _build_metal_slice_kernel(backend, model, style, gates, key):
    """Build a Metal kernel whose KT is `constant ulong* KT` indexed at compile-time offsets KT[0..nr-1].
    Bound at a per-parameter-set 256-byte-aligned offset inside a concurrent Metal compute encoder, this
    lets Apple Silicon's preamble shader preload all rate constants into hardware uniform registers."""
    from ._backend import GpuKernelSpec, KernelSpec, _metal_compile, _MetalPair

    slice_key = key + ("metal-const-slice",)
    cached = _CACHE.get(slice_key)
    if cached is not None:
        return cached

    gates_map, _ = _normalize_gates(model, gates)
    src = _apply_gates(model, cg.walker_source(model, style), style, gates_map)
    head, body = src.split("\n", 1)
    assert head.startswith("def walker(X, i, s, tau, FT)"), head
    head = "def walker(X, i, s, tau, FT, KT):"
    body = re.sub(r"\bK(\d+)\b", r"KT[\1]", body)
    full_src = head + "\n" + body

    env = {"math": math, "F": cg.F, "T": cg.T, "U": cg.U, "GAMMA": cg.GAMMA, "M1": cg.M1, "M2": cg.M2, "S30": cg.S30,
           "S27": cg.S27, "S31": cg.S31, "S32": cg.S32, "S40": cg.S40, "M32": cg.M32, "UZERO": cg.UZERO,
           "LIMIT": cg.LIMIT, "HALF": cg.HALF, "INV24": cg.INV24, "OVERFLOW": cg.OVERFLOW,
           "INVS": cg.F(2.0 ** -model.scale_bits), "FSCALE": float(model.fscale), "FLIM": 4.0e18,
           "NAN": math.nan, "INF": math.inf, "nlog": backend.device_function(_nlog)}
    exec(full_src, env)
    fn = env["walker"]
    fn.__ezg_src__ = full_src
    fn.__ezg_env__ = {k: v for k, v in env.items() if k != "walker"}
    constants = {k: v for k, v in fn.__ezg_env__.items() if k != "walker"}

    arrays = {"X": (I32, model.ns), "S": (U64, None), "EV": (I64, None), "MX": (U64, None),
              "KT": (U64, 1), "ORDER": (I32, None)}
    walk = KernelSpec(
        "kern", backend.device_function(fn), scalars={"tau": np.float64},
        tables=[("FT", np.ascontiguousarray(model.FT))],
        arrays=arrays, subs={"i": None, "s": "S"},
        writeback=[("set", "S", 0), ("add", "EV", 1), ("max", "MX", 2)],
        constants=constants, module_globals=dict(cg.__dict__), nofma=bool(model.has_functions))
    spec = GpuKernelSpec(slice_key, None, backend.finish_spec(walk))
    msl, first, walk_meta, tables, scal_dict, const_invs = _metal_compile(spec)[:6]

    if not any(nm == "KT" for nm, *_ in walk_meta[1]):
        _CACHE[slice_key] = None
        return None

    # Strip any trailing Wave 4C sorted wrapper (slice kernel only compiles `kern`).
    kpos0 = msl.index("kernel void kern(")
    sorted_pos = msl.find("\nkernel void ", kpos0 + 1)
    if sorted_pos != -1:
        msl = msl[:sorted_pos] + "\n"

    # Upgrade KT to constant address space and add inline constant SLICE header {off, count}
    msl = msl.replace("device ulong* KT", "constant ulong* KT")
    m_scl = re.search(
        r"(?:constant\s+_Scalars&\s+_scl|(?:device|constant)\s+uchar\*\s+scl)\s+\[\[buffer\((\d+)\)\]\]",
        msl,
    )
    if m_scl is None:
        _CACHE[slice_key] = None
        return None
    next_idx = int(m_scl.group(1)) + 1
    idx_map = {nm: pos for pos, (nm, _kind, _mt, _fmt) in enumerate(walk_meta[1])}
    extra_params = []
    if "ORDER" not in idx_map:
        ord_idx = next_idx
        next_idx += 1
        idx_map["ORDER"] = ord_idx
        extra_params.append(f"device const int* ORDER [[buffer({ord_idx})]],")
    slice_idx = next_idx
    extra_params.append(f"constant long* SLICE [[buffer({slice_idx})]],")
    m_kt = re.search(r"constant ulong\* KT \[\[buffer\((\d+)\)\]\]", msl)
    if m_kt is None:
        _CACHE[slice_key] = None
        return None
    kt_idx = int(m_kt.group(1))
    msl = msl.replace(
        "uint gid [[thread_position_in_grid]])",
        "\n    ".join(extra_params) + "\n    uint gid [[thread_position_in_grid]])",
    )
    old_guard = re.search(r"    if \((?:\(long\))?gid >= .*? return;", msl).group(0)
    new_guard = (
        "    long _off = SLICE[0];\n"
        "    long _cnt = SLICE[1];\n"
        "    if ((long)gid >= _cnt) return;\n"
        "    long _wid = (long)ORDER[_off + (long)gid];"
    )
    msl = msl.replace(old_guard, new_guard, 1)
    kpos = msl.index("kernel void kern(")
    pre, post = msl[:kpos], msl[kpos:]
    gpos = post.index(new_guard) + len(new_guard)
    post_head, post_body = post[:gpos], post[gpos:]
    post_body = re.sub(r"\bgid\b", "_wid", post_body)
    msl = pre + post_head + post_body

    pair = _MetalPair(backend, msl, first, walk_meta, tables, scal_dict, const_invs=const_invs)
    bundle = (pair, idx_map, kt_idx, slice_idx)
    _CACHE[slice_key] = bundle
    return bundle


class GpuEngineGP:
    """The rate table KT is a device array passed at every launch, not compiled in: changing parameters (every
    iteration of a particle-MCMC run, say) costs one small upload, never a recompile.

    Supports both CUDA and Apple Metal backends. ``reuse_workspace=True`` retains one exact-walker-count set of
    device buffers between calls (and updates ``dKT`` in place when ``set_table`` keeps the same shape) until
    ``release()`` is called.

    On Apple Metal, ``metal_slice="auto"`` (default) automatically uses a concurrent multi-slice compute encoder
    (``MTLDispatchTypeConcurrent``) with 256-byte-aligned per-parameter-set ``constant ulong* KT`` offset binding
    whenever active parameter sets have enough walkers per set (``>= 32`` when ``nr > REG_LOAD_MAX``, ``>= 128``
    otherwise), allowing Apple Silicon's preamble shader to preload all rate constants into hardware uniform
    registers while preserving 100% walker-for-walker CPU parity.
    """

    def __init__(self, model, KT, style="auto", tpb=128, backend=None, reuse_workspace=False, gates=None,
                 metal_slice="auto"):
        """style "auto": on CUDA, GpuEngineG's own GPU choice (codegen_kernel._resolved_style, "blocked" above 32
        reactions) - the same walkers as "stored", 1.5-13.6x faster on six benchmark models at 64,000 walkers
        (6 Dec 2026). On Metal, or with gates, "auto" is "stored" (Metal's fast path and the gate
        rewrite are written for it)."""
        from ._backend import GpuKernelSpec, KernelSpec, get_backend
        self.backend = backend or get_backend("auto")
        if self.backend is None:
            from ._backend import no_gpu_error
            raise no_gpu_error()
        if self.backend.name not in ("cuda", "metal"):
            raise RuntimeError("GpuEngineGP supports CUDA and Metal backends only, got %r" % self.backend.name)
        if style == "auto":
            style = ("stored" if self.backend.name == "metal" or gates is not None
                     else cg._resolved_style(model, "auto", None, "gpu")[0])
        self.m, self.style, self.tpb = model, style, tpb
        self.metal_slice = metal_slice
        self._uses_kt = any(int(model.rfun[q]) < 0 for q in range(model.nr))
        self.gates, gates_tuple = _normalize_gates(model, gates)
        self._init_workspace(reuse_workspace)
        self.dKT = None
        self.dKT_pad = None
        self._kt_row_bytes = 0
        self._kt_pad_dirty = True
        self.set_table(KT)
        fast_metal = (self.backend.name == "metal" and style == "stored"
                      and os.environ.get("EZG_METAL_GP_FAST", "1") != "0")
        self._fast_metal = fast_metal
        key = _key(model, style, self.backend.name, gates_tuple) + ("KT-array",) + (
            (model.FT.tobytes(),) if model.has_functions else ()) + (("gp-fast",) if fast_metal else ())
        self._key = key
        self._metal_slice = None
        self._metal_slice_init = False
        self._metal_ord = None
        if key in _CACHE:
            self._kernels, self.compile_seconds = _CACHE[key], 0.0
        else:
            t0 = time.perf_counter()
            pair = _build_metal_gp_pair(self.backend, model, gates=self.gates, slice_mode=False) if fast_metal else None
            if pair is not None:
                self._kernels = pair
            else:
                w = make_walker(model, style, self.backend.device_function(_nlog), gates=self.gates)
                constants = {k: v for k, v in w.__ezg_env__.items() if k != "walker"}
                walk = KernelSpec(
                    "kern", self.backend.device_function(w), scalars={"tau": np.float64},
                    tables=[("FT", np.ascontiguousarray(model.FT))],
                    arrays={"X": (I32, model.ns), "S": (U64, None), "EV": (I64, None), "MX": (U64, None), "PI": (I32, None),
                            "KT": (U64, model.nr)},
                    subs={"i": None, "s": "S", "pi": "PI"},
                    writeback=[("set", "S", 0), ("add", "EV", 1), ("max", "MX", 2)],
                    constants=constants, module_globals=dict(cg.__dict__), nofma=bool(model.has_functions))
                self._kernels = self.backend.build(GpuKernelSpec(key, None, self.backend.finish_spec(walk)))
            self.compile_seconds = time.perf_counter() - t0
            _CACHE[key] = self._kernels

    def bytes_per_walker(self):
        extra = 4 if (self.backend.name == "metal" and self._uses_kt
                      and self.metal_slice is not False and self.m.nr <= 8192) else 0
        return self.m.ns * 4 + 28 + extra

    def _init_workspace(self, reuse_workspace):
        self.reuse_workspace = bool(reuse_workspace)
        self._workspace = None
        self._workspace_lock = threading.RLock()

    def release(self):
        """Drop the one retained segment workspace, if ``reuse_workspace=True``."""
        with self._workspace_lock:
            self._workspace = None

    @staticmethod
    def _copy_into(dst, src):
        src = np.ascontiguousarray(src)
        if hasattr(dst, "copy_to_device"):
            dst.copy_to_device(src)
        else:
            dst.copy_from(src)

    def _workspace_for(self, n, X, PI, seed, need_order=False):
        be = self.backend
        is_metal = (be.name == "metal")
        if self.reuse_workspace and self._workspace is not None and self._workspace["n"] == n:
            ws = self._workspace
            self._copy_into(ws["X"], X)
            if PI is not None:
                self._copy_into(ws["PI"], PI)
            if is_metal:
                ws["S"].copy_from(seeds_for(n, seed))
                ws["EV"].zero()
                ws["MX"].zero()
            else:
                self._copy_into(ws["S"], seeds_for(n, seed))
                self._copy_into(ws["EV"], ws["zero_EV"])
                self._copy_into(ws["MX"], ws["zero_MX"])
            if need_order and ws.get("ORDER") is None:
                if is_metal:
                    from . import _metal as _mt
                    ws["ORDER"] = _mt.device_array(n, I32, zero=False)
                else:
                    ws["ORDER"] = be.device_array(n, I32)
            return ws

        if is_metal:
            from . import _metal as _mt
            dS = _mt.device_array(n, U64, zero=False)
            dS.copy_from(seeds_for(n, seed))
            dPI = be.to_device(PI) if PI is not None else (_mt.device_array(n, I32, zero=False) if self.reuse_workspace else None)
            ws = {"n": n,
                  "X": be.to_device(X), "PI": dPI,
                  "S": dS, "EV": be.device_array(n, I64), "MX": be.device_array(n, U64),
                  "ORDER": _mt.device_array(n, I32, zero=False) if need_order else None}
        else:
            zero_EV = np.zeros(n, I64)
            zero_MX = np.zeros(n, U64)
            ws = {"n": n,
                  "X": be.to_device(X), "PI": be.to_device(PI), "S": be.to_device(seeds_for(n, seed)),
                  "EV": be.to_device(zero_EV), "MX": be.to_device(zero_MX),
                  "zero_EV": zero_EV, "zero_MX": zero_MX, "ORDER": None}
        if self.reuse_workspace:
            self._workspace = ws
        return ws

    def _ensure_kt_pad(self):
        if not self._kt_pad_dirty and self.dKT_pad is not None:
            return
        kt_pad, row_bytes = _pad_kt_256(self.KT)
        self._kt_row_bytes = row_bytes
        if self.reuse_workspace and self.dKT_pad is not None and self.dKT_pad.shape == kt_pad.shape:
            self.dKT_pad._mapped_view()[:, :self.m.nr] = self.KT
        else:
            self.dKT_pad = self.backend.to_device(kt_pad)
        self._kt_pad_dirty = False

    def set_table(self, KT):
        KT = np.ascontiguousarray(KT, U64)
        if KT.ndim != 2 or KT.shape[1] != self.m.nr:
            raise ValueError("rate table must be (parameter sets, %d reactions)" % self.m.nr)
        with self._workspace_lock:
            self.KT = KT
            if self.reuse_workspace and self.dKT is not None and self.dKT.shape == self.KT.shape:
                self._copy_into(self.dKT, self.KT)
            else:
                self.dKT = self.backend.to_device(self.KT)
            self._kt_pad_dirty = True

    def launch(self, dX, dPI, dS, dEV, dMX, tau, n):
        """One launch on device arrays (the caller owns them and synchronises)."""
        _inputs.segment_args(None, self.m.ns, tau)
        if n <= 0:
            return
        blocks = (n + self.tpb - 1) // self.tpb
        self._kernels.launch_walk(blocks, self.tpb, dict(X=dX, S=dS, EV=dEV, MX=dMX, PI=dPI, KT=self.dKT),
                                  {"tau": tau, "nwalkers": n})

    def _get_metal_slice(self):
        if self._metal_slice_init:
            return self._metal_slice
        self._metal_slice_init = True
        if self.backend.name != "metal" or not self._uses_kt or self.m.nr > 8192:
            self._metal_slice = None
            return None
        slice_key = self._key + ("metal-const-slice",)
        if slice_key in _CACHE:
            self._metal_slice = _CACHE[slice_key]
            return self._metal_slice
        s_bundle = _build_metal_gp_pair(self.backend, self.m, gates=self.gates, slice_mode=True) if self._fast_metal else None
        if s_bundle is None:
            s_bundle = _build_metal_slice_kernel(self.backend, self.m, self.style, self.gates, self._key)
        _CACHE[slice_key] = s_bundle
        self._metal_slice = s_bundle
        return s_bundle

    def _launch_slices(self, dX, dS, dEV, dMX, dORD, kt_offs, slice_offs, slice_cnts, tau, n, repeat=1):
        pair, idx_map, kt_idx, slice_idx = self._metal_slice
        tpb_s = int(self.tpb)
        arr_binds = [
            (idx_map["X"], dX),
            (idx_map["S"], dS),
            (idx_map["EV"], dEV),
            (idx_map["MX"], dMX),
            (idx_map["ORDER"], dORD),
            (idx_map["tbl"], pair.tbl),
        ]
        with pair._launch_lock:
            pair._write_scalars({"tau": tau, "nwalkers": n})
            pair.k_walk.dispatch_slices(tpb_s, arr_binds, self.dKT_pad, kt_idx, slice_idx,
                                        kt_offs, slice_offs, slice_cnts, concurrent=True,
                                        inline_bytes=pair._scalar_view, inline_idx=idx_map["scl"],
                                        repeat=repeat)

    def _get_metal_ord(self):
        if self._metal_ord is not None:
            return self._metal_ord
        ord_key = self._key + ("metal-ord",)
        cached = _CACHE.get(ord_key)
        if cached is not None:
            self._metal_ord = cached
            return cached
        pair = _build_metal_gp_pair(self.backend, self.m, gates=self.gates, slice_mode=False, ordered_mode=True)
        _CACHE[ord_key] = pair
        self._metal_ord = pair
        return pair

    @cg.flagged_segment
    def segment(self, X, PI, seed, tau, chunks=1):
        _inputs.segment_args(X, self.m.ns, tau, chunks)
        with self._workspace_lock:
            return self._segment(X, PI, seed, tau, chunks)

    def _segment(self, X, PI, seed, tau, chunks=1):
        be = self.backend
        X = np.ascontiguousarray(X, dtype=I32)
        n = len(X)
        PI = _check_pi(PI, n, len(self.KT))
        n_sets = len(self.KT)
        if be.name == "metal" and n > 0:
            ok_pi, n_uniq, n_runs, pi_counts = _pi_check_and_counts(PI, n_sets)
            if not ok_pi:
                raise ValueError("a parameter-set index is outside the table")
        else:
            if PI.max(initial=0) >= n_sets or PI.min(initial=0) < 0:
                raise ValueError("a parameter-set index is outside the table")
            n_uniq = n_runs = 0
            pi_counts = None
        if n == 0:
            return {"X": X.copy(), "events": np.zeros(0, I64), "max_total": np.zeros(0, U64), "seconds": 0.0}

        use_slice = False
        use_ord = False
        if be.name == "metal" and self._uses_kt and self.metal_slice is not False and self.m.nr <= 8192:
            mean_per_set = n / max(n_uniq, 1)
            if self.metal_slice is True:
                if self._get_metal_slice() is not None:
                    use_slice = True
            elif self._fast_metal:
                # Direct MSL GP kernels preload KT into registers/L1, so single-dispatch ordered_mode
                # beats multi-slice dispatch across n_sets >= 2, and plain_mode beats both when PI is
                # already grouped (n_uniq == 1 or n_runs == n_uniq) with zero ORDER copy/indirection.
                if n_uniq > 1 and n_runs > n_uniq and mean_per_set >= 2.0:
                    use_ord = (self._get_metal_ord() is not None)
            elif mean_per_set >= 128.0:
                if self._get_metal_slice() is not None:
                    use_slice = True

        take = lambda d: d.take_host() if (not self.reuse_workspace and hasattr(d, "take_host")) else d.copy_to_host()

        if use_slice:
            self._ensure_kt_pad()
            ws = self._workspace_for(n, X, None, seed, need_order=True)
            dX, dS, dEV, dMX, dORD = ws["X"], ws["S"], ws["EV"], ws["MX"], ws["ORDER"]
            ord_v = dORD._mapped_view()[:n]
            if n_sets == 1:
                ord_v[:] = np.arange(n, dtype=I32)
                uniq_p = np.array([0], dtype=I64)
                slice_offs = np.array([0], dtype=I64)
                slice_cnts = np.array([n], dtype=I64)
            else:
                uniq_p, slice_offs, slice_cnts = _fill_slices_from_counts(PI, pi_counts, n_uniq, ord_v)
            kt_offs = uniq_p * self._kt_row_bytes
            be.synchronize(); t0 = time.perf_counter()
            self._launch_slices(dX, dS, dEV, dMX, dORD, kt_offs, slice_offs, slice_cnts, tau / chunks, n, repeat=chunks)
            be.synchronize(); dt = time.perf_counter() - t0
            return {"X": take(dX), "events": take(dEV), "max_total": take(dMX), "seconds": dt}

        if use_ord:
            ws = self._workspace_for(n, X, PI, seed, need_order=True)
            dX, dPI, dS, dEV, dMX, dORD = ws["X"], ws["PI"], ws["S"], ws["EV"], ws["MX"], ws["ORDER"]
            _fill_order_from_counts(PI, pi_counts, dORD._mapped_view()[:n])
            blocks = (n + self.tpb - 1) // self.tpb
            be.synchronize(); t0 = time.perf_counter()
            self._metal_ord.launch_walk(
                blocks, self.tpb,
                dict(X=dX, S=dS, EV=dEV, MX=dMX, PI=dPI, KT=self.dKT, ORDER=dORD),
                {"tau": tau / chunks, "nwalkers": n}, repeat=chunks)
            be.synchronize(); dt = time.perf_counter() - t0
            return {"X": take(dX), "events": take(dEV), "max_total": take(dMX), "seconds": dt}

        ws = self._workspace_for(n, X, PI, seed, need_order=False)
        dX, dPI, dS, dEV, dMX = ws["X"], ws["PI"], ws["S"], ws["EV"], ws["MX"]
        be.synchronize(); t0 = time.perf_counter()
        if chunks > 1 and be.name == "metal":
            blocks = (n + self.tpb - 1) // self.tpb
            self._kernels.launch_walk(blocks, self.tpb, dict(X=dX, S=dS, EV=dEV, MX=dMX, PI=dPI, KT=self.dKT),
                                      {"tau": tau / chunks, "nwalkers": n}, repeat=chunks)
        else:
            for _ in range(chunks):
                self.launch(dX, dPI, dS, dEV, dMX, tau / chunks, n)
        be.synchronize(); dt = time.perf_counter() - t0
        return {"X": take(dX), "events": take(dEV), "max_total": take(dMX), "seconds": dt}
