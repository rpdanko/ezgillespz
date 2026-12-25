"""Exact rate constants by thinning, and an exactly uniform reaction choice, for the network kernels (an option).

The species-centred, compact, reaction-centred and generated kernels simulate each rate constant as K / 2^bits with
K = round(k 2^bits) (docs/KNOWN_ISSUES.md #34): a slow constant in a fast network can be off by 1e-4 or more, and no
identity check sees it. make_engine(..., thin=True) corrects it; make_engine(..., exact_choice=True) removes the
multiply-shift draw's own bias. Both are off by default, and with both off (or with thin=True on a model whose
constants all round within the tolerance) make_engine returns the trunk engine itself: same functions, same machine
code, same walkers.

THINNING. A reaction whose constant the scale rounds by more than tol (Plan) keeps its constant rounded UP,
Kup = ceil(k 2^bits) >= 1, in every table the kernel builds from model.K (group constants are sums of rounded-up
members); a firing chosen through it is kept with probability P / 2^64, P = floor(2^64 k 2^bits / Kup), by one more
64-bit random word (u < P); a rejected firing is a null event (the clock has advanced, no count changes). A chain with
rates A_j >= a_j whose j-firings are kept with probability a_j / A_j samples the chain with rates a_j exactly (the
jump chain's law is unchanged; the waiting time is the minimum of independent exponentials either way). The kept rate
is Kup h(x) (P / 2^64) / 2^bits = k h(x) (1 - e), 0 <= e < Kup / (2^64 k 2^bits): about 1e-19 of k. Integers only,
so GPU = CPU walker for walker. A rejection clears a flag and the rest of the iteration runs under `if thn_ok != 0:`
(not `continue`), so on the GPU a rejecting thread rejoins its warp inside the iteration.

FUNCTIONAL THINNING (compact kernel). Under thin=True on a model with functional rate laws, each functional group k
stores Kup = ceil(v) in FKS[i, 2*k] (0 if v <= 0; LIMIT if v >= FLIM) and P64 = floor(2^64 * v / Kup) in FKP[i, k]
(PNONE = 2^64 - 1 when v == Kup, skipping the null draw). Host-tabulated 1D/2D expressions precompute exact (FT, FT_P)
pairs in exact Fraction-equivalent integer arithmetic; >= 3 observable or out-of-table dynamic evaluations compute P64
via an exact hi/lo 32-bit split. Compact thinned runs also report per-walker rejected counts in out["nulls"].

EXACT CHOICE. r = floor(u tot / 2^64) picks reaction j with probability within tot / 2^64 of w_j / tot. With
exact_choice the draw is redone while u tot mod 2^64 < (2^64 - tot) mod tot (probability below tot / 2^64 < 2^-6 at
the engine's headroom): r is then exactly uniform on [0, tot). Applied to every multiply-shift draw of the choice (the
root of the tree / block descent, the draw inside a species' group, the zero-order group). It changes the walkers
that meet a redraw (same law, different trajectories) and costs up to 0.68x on the species-centred GPU kernel
(docs/RESULTS.md), so it stays an option.

HOW. Which reactions are thinned is a compile-time constant: module(kind, plan, exact) returns a patched copy of the
kernel module, made once per (kind, plan, exact) from the package source with the lines above inserted and nothing
else changed (every anchor must match exactly once, or RuntimeError), with ("thinning", tag) added to its GPU cache
key; tables TB (a bitmap over the reactions), TQ (thinned ids) and TP (acceptance thresholds) are module constants.
The generated kernel gets the same insertions in its generated source (walker_source). Runs on the CPU, CUDA and Metal
(Metal since commit 9251742, 28 Nov 2026; tests/test_thinning.py's GPU = CPU tests run on either GPU, and the CI gate
has no Mac). Not covered: walk3_grow (exact growth; it already thins by mass).

    import ezgillespz as gg
    m = gg.load_net("erk_activation"); tau = gg.prepare(m)
    eng = gg.make_engine(m, "compact", "gpu", thin=True)          # thin the constants rounded above m.rate_tol
    eng.plan                                                      # which reactions, rounding before -> after
"""
import copy, hashlib, math, re, sys, time, types, warnings
from fractions import Fraction
import numpy as np
import numba as nb

from . import bng_expr as bx, species_kernel as sk, compact_kernel as ck, network as nw, codegen_kernel as cg
from .species_kernel import seeds_for, U, F, T, GAMMA, M1, M2, S30, S27, S31, S32, S40, M32, UZERO, LIMIT, HALF, INV24, OVERFLOW, _nlog

TRUNK = {"species-centred": sk, "compact": ck, "reaction-centred": nw}
TWO64 = 1 << 64
PNONE = U(TWO64 - 1)
TWO32 = 4294967296.0
FN_FLIM = 4.0e18
UFLIM = U(4000000000000000000)
FN_SMALL_V = 1e-3


class FunctionalThinningWarning(UserWarning):
    """Emitted when host-tabulated functional rate entries have very small fixed-point values (0 < v < FN_SMALL_V),
    where Kup = 1 implies a high null-event probability if those states are visited."""


def _kup_p64_array(v):
    """Vectorized exact host (Kup, P64) arrays for float64 scaled functional values `v`."""
    n = len(v)
    ft_up = np.zeros(n, np.uint64)
    ft_p = np.zeros(n, np.uint64)
    ovf = v >= FN_FLIM
    ft_up[ovf] = LIMIT
    ok = (v > 0.0) & (~ovf)
    if not ok.any():
        return ft_up, ft_p
    v_ok = v[ok]
    kup_f = np.ceil(v_ok)
    ft_up[ok] = kup_f.astype(np.uint64)
    p_ok = np.empty(len(v_ok), np.uint64)
    exact_int = v_ok >= kup_f
    p_ok[exact_int] = PNONE
    frac = ~exact_int
    if frac.any():
        vf = v_ok[frac]
        kf = kup_f[frac].astype(np.int64)
        m, e = np.frexp(vf)
        M = (m * 9007199254740992.0).astype(np.int64)
        p_frac = np.empty(len(vf), np.uint64)
        pmax = TWO64 - 1
        for idx, (Mi, ei, ki) in enumerate(zip(M.tolist(), e.tolist(), kf.tolist())):
            sh = ei + 11
            if sh >= 0:
                p = (Mi << sh) // ki
            elif -sh > 53:
                p = 0
            else:
                p = Mi // (ki << (-sh))
            p_frac[idx] = pmax if p >= pmax else p
        p_ok[frac] = p_frac
    ft_p[ok] = p_ok
    return ft_up, ft_p


def _fn_table_sig(model):
    if not getattr(model, "has_functions", False):
        return None
    return (model.ft_obs.tobytes(), model.ft_off.tobytes(), model.ft_len.tobytes(),
            model.ft_obs2.tobytes(), model.ft_len2.tobytes())


def fn_thin_tables(model):
    """Build host-precomputed (FT_up, FT_P) uint64 tables matching model.FT's layout, plus rounding/null diagnostics.
    Every tabulated entry uses exact Fraction-equivalent integer arithmetic so P64 avoids 53-bit truncation at 2^64."""
    nfn = getattr(model, "nfn", 0)
    parts_up, parts_p, pos = [], [], 0
    rounding_plain = 0.0
    rounding_thinned = 0.0
    min_v = None
    small_count = 0
    max_null_prob = 0.0
    worst_expr = -1

    def _note_stats(v_arr, up_arr, p_arr, expr_idx, count_small=True):
        nonlocal rounding_plain, rounding_thinned, min_v, small_count, max_null_prob, worst_expr
        ok = (v_arr > 0.0) & (v_arr < FN_FLIM)
        if not ok.any():
            return
        vo = v_arr[ok]
        uo = up_arr[ok]
        po = p_arr[ok]
        # Plain nearest-integer rounding error: U(v + 0.5)
        k_plain = np.floor(vo + 0.5)
        rel_plain = float(np.max(np.abs(k_plain / vo - 1.0)))
        if rel_plain > rounding_plain:
            rounding_plain = rel_plain
        # Exact Fraction thinned error on the candidates with largest Kup / v (where 2^-64 * Kup / v is largest)
        with np.errstate(over="ignore", divide="ignore"):
            ratio = uo.astype(np.float64) / vo
        worst_idx = int(np.argmax(ratio))
        for cand in {worst_idx, int(np.argmin(vo))}:
            xv = float(vo[cand])
            ku = int(uo[cand])
            pv = int(po[cand])
            eff = Fraction(ku) * Fraction(pv, TWO64)
            rel_t = float(abs(eff / Fraction(xv) - 1))
            if rel_t > rounding_thinned:
                rounding_thinned = rel_t
        mv = float(np.min(vo))
        if min_v is None or mv < min_v:
            min_v = mv
            worst_expr = expr_idx
        null_p = float(np.max(1.0 - vo / uo.astype(np.float64)))
        if null_p > max_null_prob:
            max_null_prob = null_p
        if count_small:
            small_count += int(np.sum(vo < FN_SMALL_V))

    for k in range(nfn):
        o1 = int(model.ft_obs[k])
        if o1 < 0:
            continue
        n1 = int(model.ft_len[k])
        o2 = int(model.ft_obs2[k])
        n2 = int(model.ft_len2[k]) if o2 >= 0 else 1
        if pos != int(model.ft_off[k]):
            raise RuntimeError("thinning: functional table offset mismatch at expression %d (%d != %d)"
                               % (k, pos, int(model.ft_off[k])))
        n = n1 * n2
        with np.errstate(all="ignore"):
            obs = [np.zeros(n) for _ in range(model.nobs)]
            obs[o1] = np.repeat(np.arange(n1, dtype=np.float64), n2)
            if o2 >= 0:
                obs[o2] = np.tile(np.arange(n2, dtype=np.float64), n1)
            fun = []
            for ast_node in model.fun_ast:
                fun.append(np.broadcast_to(np.asarray(bx.evaluate(ast_node, obs, fun), dtype=np.float64), (n,)))
            v = np.broadcast_to(np.asarray(bx.evaluate(model.rate_fn[k], obs, fun), dtype=np.float64), (n,)) * model.fscale
        up, pp = _kup_p64_array(v)
        _note_stats(v, up, pp, k, count_small=True)
        parts_up.append(up)
        parts_p.append(pp)
        pos += n

    # Also include initial-state evaluations so untabulated (>= 3 observables / use_tables=False) models get diagnostics.
    if nfn > 0:
        fv0 = model.function_values(model.x0)
        for k in range(nfn):
            if int(model.ft_obs[k]) >= 0:
                continue
            v0 = np.asarray(fv0[k], dtype=np.float64) * model.fscale
            up0, pp0 = _kup_p64_array(v0)
            _note_stats(v0, up0, pp0, k, count_small=True)

    FT_up = np.concatenate(parts_up) if parts_up else np.zeros(1, np.uint64)
    FT_P = np.concatenate(parts_p) if parts_p else np.zeros(1, np.uint64)
    diag = {
        "fn_rounding_plain": rounding_plain,
        "fn_rounding_thinned": rounding_thinned,
        "fn_min_v": min_v,
        "fn_small_count": small_count,
        "fn_max_null_prob": max_null_prob,
        "fn_worst_expr": worst_expr,
    }
    return FT_up, FT_P, diag


class Plan:
    """Which reactions are thinned at the model's current scale: thin = {q: (Kup, P)}; the largest relative rounding
    of a constant before (rounding_plain) and after (rounding_thinned). For models with functional rate laws (compact
    kernel), thin_fn=True enables exact per-group (Kup, P64) thinning via host-precomputed FT/FT_P and dynamic FKP."""

    def __init__(self, model, tol, fn=True):
        self.bits, self.tol, self.thin = int(model.scale_bits), float(tol), {}
        self.rounding_plain, self.rounding_thinned = 0.0, 0.0
        for q in range(model.nr):
            if model.rfun[q] >= 0 or not model.rates[q] > 0:
                continue
            exact = Fraction(float(model.rates[q])) * (1 << self.bits)       # k 2^bits, exactly (k as the double it is)
            K = int(model.K[q])
            rel = abs(Fraction(K) / exact - 1)
            self.rounding_plain = max(self.rounding_plain, float(rel))
            if rel <= self.tol:
                continue
            Kup = max(1, math.ceil(exact))
            P = (exact * TWO64 / Kup).__floor__()
            if P >= TWO64 - 1:                                              # Kup == k 2^bits: nothing to correct
                continue
            self.thin[q] = (Kup, int(P))
            eff = Fraction(Kup) * Fraction(int(P), TWO64)
            self.rounding_thinned = max(self.rounding_thinned, float(abs(eff / exact - 1)))
        self.fn_exprs = tuple(sorted({int(f) for f in getattr(model, "rfun", ()) if f >= 0}))
        self.thin_fn = bool(fn and self.fn_exprs and not math.isinf(self.tol))   # fn False: constants only (non-compact kinds)
        self.fn_rounding_plain = 0.0
        self.fn_rounding_thinned = 0.0
        self.fn_min_v = None
        self.fn_small_count = 0
        self.fn_max_null_prob = 0.0
        self.FT_up = None
        self.FT_P = None
        self._ft_sig = None
        if self.thin_fn:
            self.FT_up, self.FT_P, diag = fn_thin_tables(model)
            self.fn_rounding_plain = diag["fn_rounding_plain"]
            self.fn_rounding_thinned = diag["fn_rounding_thinned"]
            self.fn_min_v = diag["fn_min_v"]
            self.fn_small_count = diag["fn_small_count"]
            self.fn_max_null_prob = diag["fn_max_null_prob"]
            self._ft_sig = _fn_table_sig(model)
            if self.fn_small_count > 0:
                warnings.warn(
                    "%s: functional thinning at scale 2^%d sees %d entry/entries with 0 < v < %.1e "
                    "(min v = %.3e, up to %.4f%% null-event probability when Kup = 1); "
                    "if those states are visited frequently, consider a finer scale_bits."
                    % (getattr(model, "name", "model"), self.bits, self.fn_small_count,
                       FN_SMALL_V, self.fn_min_v, 100.0 * self.fn_max_null_prob),
                    FunctionalThinningWarning, stacklevel=3)
        self.key = (tuple(sorted(self.thin.items())), "fn", self.fn_exprs) if self.thin_fn else tuple(sorted(self.thin.items()))

    def __repr__(self):
        if self.thin_fn:
            return ("Plan(scale 2^%d, tol %g: %d reactions + %d functional expressions thinned; "
                    "largest rounding constant %.3g -> %.3g, functional %.3g -> %.3g)" % (
                        self.bits, self.tol, len(self.thin), len(self.fn_exprs),
                        self.rounding_plain, self.rounding_thinned,
                        self.fn_rounding_plain, self.fn_rounding_thinned))
        return "Plan(scale 2^%d, tol %g: %d reactions thinned; largest constant rounding %.3g plain -> %.3g thinned)" % (
            self.bits, self.tol, len(self.thin), self.rounding_plain, self.rounding_thinned)


def plan(model, tol=None, fn=True):
    """The thinning plan at the model's current scale; tol None: the model's rate_tol, else network.RATE_TOL (1e-6).
    fn False: no functional-rate thinning (its tables are not built); only the compact kernel thins functional groups."""
    if getattr(model, "scale_bits", None) is None:
        raise ValueError("set the fixed-point scale first (ezgillespz.prepare or model.set_scale)")
    if tol is None:
        tol = nw.RATE_TOL if model.rate_tol is None else float(model.rate_tol)
    return Plan(model, tol, fn)


def _check(model, pl):
    if pl.bits != model.scale_bits:
        raise ValueError("the plan was made at scale 2^%d, the model is at 2^%d: plan() again" % (pl.bits, model.scale_bits))
    if getattr(pl, "thin_fn", False) and pl._ft_sig != _fn_table_sig(model):
        raise ValueError("the model's functional lookup tables changed since plan() was created: plan() again")


def model_view(model, pl, thin_fn=True):
    """The model with the thinned reactions' constants rounded up (K, and FT/FT_P for functional rates; everything else shared)."""
    use_fn = bool(thin_fn and getattr(pl, "thin_fn", False))
    if not pl.thin and not use_fn:
        return model
    _check(model, pl)
    v = copy.copy(model)
    if pl.thin:
        K = np.array(model.K, dtype=np.uint64, copy=True)
        for q, (Kup, P) in pl.thin.items():
            K[q] = U(Kup)
        v.K = K
    if use_fn:
        v.FT = pl.FT_up
        v.FT_P = pl.FT_P
    return v


def tables(pl, nr):
    TB = np.zeros(max(1, (nr + 63) // 64), np.uint64)
    qs = sorted(pl.thin)
    for q in qs:
        TB[q >> 6] |= U(1) << U(q & 63)
    TQ = np.array(qs or [-1], np.int64)
    TP = np.array([pl.thin[q][1] for q in qs] or [0], np.uint64)
    return TB, TQ, TP


# ----------------------------------------------------------------------------- source patches (the three kernel modules)
def _mix(dst, pad):
    return [pad + "s = s + GAMMA", pad + "z = s", pad + "z = (z ^ (z >> S30)) * M1", pad + "z = (z ^ (z >> S27)) * M2",
            pad + "%s = z ^ (z >> S31)" % dst]


def _mulhi(zv, tv, pad):
    return [pad + "zl = %s & M32" % zv, pad + "zh = %s >> S32" % zv, pad + "tl = %s & M32" % tv, pad + "th = %s >> S32" % tv,
            pad + "ll = zl * tl", pad + "lh = zl * th", pad + "hl = zh * tl",
            pad + "r = zh * th + (lh >> S32) + (hl >> S32) + (((ll >> S32) + (lh & M32) + (hl & M32)) >> S32)"]


def _exact(z, t, r, pad, redraw):
    """Lines after `r = floor(z t / 2^64)`: redo the draw while z t mod 2^64 < (2^64 - t) mod t. `redraw` gives the
    lines that advance the stream into z and recompute r."""
    return [pad + "lmr_lo = %s * %s" % (z, t),
            pad + "if lmr_lo < %s:" % t,
            pad + "    lmr_th = (UZERO - %s) %% %s" % (t, t),
            pad + "    while lmr_lo < lmr_th:"] + redraw(pad + "        ") + [pad + "        lmr_lo = %s * %s" % (z, t)]


WRAP_MARK = "#THN_WRAP#"


def _accept(pad, draw):
    """Lines after the reaction j is chosen: a thinned reaction's firing is kept with probability TP / 2^64; a rejection
    clears thn_ok, and the rest of the iteration is wrapped in `if thn_ok != 0:` (_wrap)."""
    return [pad + "thn_ok = 1",
            pad + "if ((TB[j >> 6] >> U(j & 63)) & TU1) != UZERO:",
            pad + "    thn_e = 0",
            pad + "    while TQ[thn_e] != j:",
            pad + "        thn_e += 1"] + draw(pad + "    ") + [
            pad + "    if thn_z >= TP[thn_e]:", pad + "        thn_ok = 0", pad + WRAP_MARK]


def _wrap(src, end):
    """Replace the WRAP_MARK line by `if thn_ok != 0:` and indent every line after it, to the end of the loop body (the
    first non-blank, non-comment line indented less than the mark), by 4 spaces; that line must start with `end`."""
    L = src.split("\n")
    at = [k for k, l in enumerate(L) if l.strip() == WRAP_MARK]
    if len(at) != 1:
        raise RuntimeError("thinning: %d wrap marks" % len(at))
    k0 = at[0]
    pad = L[k0][:len(L[k0]) - len(L[k0].lstrip())]
    L[k0] = pad + "if thn_ok != 0:"
    k = k0 + 1
    while k < len(L):
        l = L[k]
        s = l.lstrip()
        if s and not s.startswith("#") and len(l) - len(s) < len(pad):
            break
        L[k] = ("    " + l) if s else l
        k += 1
    if k >= len(L) or not L[k].startswith(end):
        raise RuntimeError("thinning: the wrapped body ends at %r, expected %r" % (L[k] if k < len(L) else None, end))
    return "\n".join(L)


def _sub_once(text, old, new, what):
    # A whole-line anchor (ending in a newline) must also start at a line start, so its indentation is part of the
    # anchor. A fragment (no trailing newline) may match inside a line, as the init5/walk5 edits do.
    whole = old.endswith("\n")
    n = ("\n" + text).count("\n" + old) if whole else text.count(old)
    if n != 1:
        raise RuntimeError("thinning: anchor %r found %d times in %s (the kernel source changed?)" % (old.strip()[:60], n, what))
    return ("\n" + text).replace("\n" + old, "\n" + new)[1:] if whole else text.replace(old, new)


def _span(src, start, end):
    a = src.index(start)
    b = src.index(end, a + len(start))
    return a, b


def _patch_span(src, start, end, edits, what):
    a, b = _span(src, start, end)
    body = src[a:b]
    for old, new in edits:
        body = _sub_once(body, old, new, what)
    return src[:a] + body + src[b:]


def _key(src):
    """THIN_KEY in the GPU engine's own cache key: a patched kernel never shares a cache entry with the trunk's."""
    new, n = re.subn(r"self\.backend\.build\(GpuKernelSpec\(\n(\s+)\(", r"self.backend.build(GpuKernelSpec(\n\1(THIN_KEY,) + (", src)
    if n < 1:
        raise RuntimeError("thinning: no GpuKernelSpec key found")
    return new


def _redraw(z, r, t):
    return lambda p: [p + "s = s + GAMMA", p + "%s = mix(s)" % z, p + "%s = mulhi(%s, %s)" % (r, z, t)]


def _accept_compact(pad, thin_const, thin_fn):
    """Lines after the reaction j is chosen in compact_kernel.walk5: functional groups (thn_fk >= 0) thin via
    FKP[i, thn_fk] (skipping RNG draw when FKP == PNONE); constant reactions (thn_fk < 0) thin via TB/TQ/TP when
    thin_const is True. Rejections clear thn_ok and increment nul; the body runs under `if thn_ok != 0:`."""
    lines = [pad + "thn_ok = 1"]
    if thin_fn:
        lines += [
            pad + "if thn_fk >= 0:",
            pad + "    thn_p = FKP[i, thn_fk]",
            pad + "    if thn_p != PNONE:",
            pad + "        s = s + GAMMA",
            pad + "        thn_z = mix(s)",
            pad + "        if thn_z >= thn_p:",
            pad + "            thn_ok = 0",
            pad + "            nul += 1",
        ]
    if thin_const:
        if thin_fn:
            lines.append(pad + "else:")
            p2 = pad + "    "
        else:
            p2 = pad
        lines += [
            p2 + "if ((TB[j >> 6] >> U(j & 63)) & TU1) != UZERO:",
            p2 + "    thn_e = 0",
            p2 + "    while TQ[thn_e] != j:",
            p2 + "        thn_e += 1",
            p2 + "    s = s + GAMMA",
            p2 + "    thn_z = mix(s)",
            p2 + "    if thn_z >= TP[thn_e]:",
            p2 + "        thn_ok = 0",
            p2 + "        nul += 1",
        ]
    lines.append(pad + WRAP_MARK)
    return lines


# Edits to trunk compact_kernel.factor() for functional-rate thinning: each is anchored on trunk's own lines
# (_sub_once), so a trunk change to factor() carries into the thinned modules or fails loudly here, never dropped.
# factor() also returns the 64-bit acceptance threshold FKP[i, k] = P64 of the bound Kup = ceil(v) it returns.
_FACTOR_EDITS = (
    ("    def factor(i, k, OBS, fscale, grp_fn, grp_K, FT, ft_off, ft_len, ft_obs, ft_len2, ft_obs2):\n",
     "    def factor(i, k, OBS, FKP, fscale, grp_fn, grp_K, FT, FT_P, ft_off, ft_len, ft_obs, ft_len2, ft_obs2):\n"),
    ("        if f < 0 or not HASFN:\n            return grp_K[k]\n",
     "        if f < 0 or not HASFN:\n            FKP[i, k] = PNONE\n            return grp_K[k]\n"),
    ("                    return FT[ft_off[f] + q]\n",
     "                    idx = ft_off[f] + q\n                    FKP[i, k] = FT_P[idx]\n                    return FT[idx]\n"),
    ("                    return FT[ft_off[f] + q * ft_len2[f] + q2]\n",
     "                    idx = ft_off[f] + q * ft_len2[f] + q2\n                    FKP[i, k] = FT_P[idx]\n"
     "                    return FT[idx]\n"),
    ("        if not (v > 0.0):                                # zero, negative or undefined\n            return UZERO\n"
     "        if v >= FLIM:\n            return LIMIT\n        return U(v + 0.5)\n",
     "        if not (v > 0.0):                                # zero, negative or undefined\n"
     "            FKP[i, k] = UZERO\n            return UZERO\n"
     "        if v >= FLIM:\n            FKP[i, k] = UZERO\n            return LIMIT\n"
     "        kup_f = math.ceil(v)\n"
     "        kup = U(kup_f)\n"
     "        if v >= kup_f:\n"
     "            FKP[i, k] = PNONE\n"
     "        else:\n"
     "            r_thn = v / kup_f\n"
     "            if r_thn >= 1.0:\n"
     "                FKP[i, k] = PNONE\n"
     "            else:\n"
     "                s1_thn = r_thn * TWO32\n"
     "                hi_thn = math.floor(s1_thn)\n"
     "                lo_thn = math.floor((s1_thn - hi_thn) * TWO32)\n"
     "                FKP[i, k] = (U(hi_thn) << S32) | U(lo_thn)\n"
     "        return kup\n"),
    ("    factor = jit(factor)\n",
     "    if HASFN:\n        factor.__ezg_soft_f64__ = True\n    factor = jit(factor)\n"),
)


def patch_source(kind, thin, exact, thin_fn=False):
    """The kernel module's source with the insertions for `thin` (any constant reaction thinned), `thin_fn`
    (functional rate groups thinned on compact), and `exact`."""
    mod = TRUNK[kind]
    with open(mod.__file__, encoding="utf-8") as f:
        src = f.read().replace("\r\n", "\n")
    E = []
    if kind in ("species-centred", "compact"):
        if exact:
            E.append(("            s = s + GAMMA\n            r = mulhi(mix(s), tot)\n",
                      "\n".join(["            s = s + GAMMA", "            lmr_z = mix(s)", "            r = mulhi(lmr_z, tot)"]
                                + _exact("lmr_z", "tot", "r", "            ", _redraw("lmr_z", "r", "tot"))) + "\n"))
            zp = " " * (16 if kind == "species-centred" else 20)   # compact's Zc draw sits one level deeper (T-B1)
            E.append((zp + "r2 = mulhi(z3, Zc)\n",
                      "\n".join([zp + "r2 = mulhi(z3, Zc)"]
                                + _exact("z3", "Zc", "r2", zp, _redraw("z3", "r2", "Zc"))) + "\n"))
    if kind == "species-centred":
        if exact:
            E.append(("                r2 = mulhi(z3, Uc[leaf] + hx + bv)\n",
                      "\n".join(["                lmr_t = Uc[leaf] + hx + bv", "                r2 = mulhi(z3, lmr_t)"]
                                + _exact("z3", "lmr_t", "r2", "                ", _redraw("z3", "r2", "lmr_t"))) + "\n"))
        if thin:
            old = "            if j < 0:\n                ev = BADSEL\n                break\n"
            E.append((old, old + "\n".join(_accept("            ", lambda p: [p + "s = s + GAMMA", p + "thn_z = mix(s)"])) + "\n"))
        src = _patch_span(src, "    def walk3(i, X, P, B, W, s, tau,", "    def walk3_grow(", E, "species_kernel.walk3")
        tail = "        W[i, top] = tot"
    elif kind == "compact":
        any_thin = bool(thin or thin_fn)
        if thin_fn:
            # Edit factor() in place (anchored on trunk's lines) and wire FKP / FT_P through init5()
            src = _patch_span(src, "    def factor(", "    def init5(", list(_FACTOR_EDITS), "compact_kernel.factor")
            src = _patch_span(
                src, "    def init5(", "    def walk5(",
                [
                    ("def init5(i, G, BX, SID, S1, SLOT, P, GEN, OBS, FKS, n,",
                     "def init5(i, G, BX, SID, S1, SLOT, P, GEN, OBS, FKS, FKP, n,"),
                    ("sf_ptr, sf_idx, FT, ft_off, ft_len, ft_obs, ft_len2, ft_obs2, rnet):",
                     "sf_ptr, sf_idx, FT, FT_P, ft_off, ft_len, ft_obs, ft_len2, ft_obs2, rnet):"),
                    ("fk = factor(i, k, OBS, fscale, grp_fn, grp_K, FT, ft_off, ft_len, ft_obs, ft_len2, ft_obs2)",
                     "fk = factor(i, k, OBS, FKP, fscale, grp_fn, grp_K, FT, FT_P, ft_off, ft_len, ft_obs, ft_len2, ft_obs2)"),
                    ("if T(fk) * T(gs) >= FLIM:",
                     "if mulhi(fk, gs) != UZERO or fk * gs >= UFLIM:"),
                ],
                "compact_kernel.init5",
            )
            E.append(("def walk5(i, G, BX, SID, S1, SLOT, P, GEN, OBS, FKS, s,",
                      "def walk5(i, G, BX, SID, S1, SLOT, P, GEN, OBS, FKS, FKP, s,"))
            E.append(("sf_ptr, sf_idx, FT, ft_off, ft_len, ft_obs, ft_len2, ft_obs2, rnet):",
                      "sf_ptr, sf_idx, FT, FT_P, ft_off, ft_len, ft_obs, ft_len2, ft_obs2, rnet):"))
            E.append(("            j = -1\n", "            j = -1\n            thn_fk = -1\n"))
            E.append(("                        if r < v:\n                            for e in range(gp_ptr[k], gp_ptr[k + 1]):\n",
                      "                        if r < v:\n                            if grp_fn[k] >= 0:\n                                thn_fk = k\n                            for e in range(gp_ptr[k], gp_ptr[k + 1]):\n"))
            E.append(("fk = factor(i, k, OBS, fscale, grp_fn, grp_K, FT, ft_off, ft_len, ft_obs, ft_len2, ft_obs2)",
                      "fk = factor(i, k, OBS, FKP, fscale, grp_fn, grp_K, FT, FT_P, ft_off, ft_len, ft_obs, ft_len2, ft_obs2)"))
            E.append(("                        if T(fk) * T(gs) >= FLIM:\n",
                      "                        if mulhi(fk, gs) != UZERO or fk * gs >= UFLIM:\n"))
            E.append(("                            if fk >= LIMIT or T(fk) * T(gs) >= FLIM:\n",
                      "                            if fk >= LIMIT or mulhi(fk, gs) != UZERO or fk * gs >= UFLIM:\n"))
        if exact:
            E.append(("                            r2 = mulhi(z3, Uc[leaf] + hx + BX[i, 2 * sl])\n",
                      "\n".join(["                            lmr_t = Uc[leaf] + hx + BX[i, 2 * sl]", "                            r2 = mulhi(z3, lmr_t)"]
                                + _exact("z3", "lmr_t", "r2", "                            ", _redraw("z3", "r2", "lmr_t"))) + "\n"))
        if any_thin:
            E.append(("        ev = 0\n", "        ev = 0\n        nul = 0\n"))
            old = "            if j < 0:\n                ev = BADSEL\n                tot = UZERO\n                break\n"
            E.append((old, old + "\n".join(_accept_compact("            ", bool(thin), bool(thin_fn))) + "\n"))
            E.append(("        return s, ev, mx, tot, n", "        return s, ev, mx, tot, n, nul"))
        a, _ = _span(src, "    def walk5(", "\n")
        end = src[a:].index("\n    return ") + a
        body = src[a:end]
        for old, new in E:
            body = _sub_once(body, old, new, "compact_kernel.walk5")
        src = src[:a] + body + src[end:]
        tail = "        return s, ev, mx, tot, n, nul" if any_thin else "        return s, ev, mx, tot, n"
    elif kind == "reaction-centred":
        rline = "            r = mulhi(z2, tot)\n"
        if exact:
            E.append((rline, rline + "\n".join(_exact("z2", "tot", "r", "            ",
                                                       lambda p: _mix("z2", p) + _mulhi("z2", "tot", p))) + "\n"))
        if thin:
            old = "            j = g\n"
            E.append((old, old + "\n".join(_accept("            ", lambda p: _mix("thn_z", p))) + "\n"))
        src = _patch_span(src, "    def walk2(i, X, W, P, s, tau,", "\ndef cpu_kernels", E, "network.walk2")
        tail = "        W[i, top] = tot"
    else:
        raise ValueError("thinning covers 'species-centred', 'compact', 'reaction-centred' (and 'generated' via make_engine)")
    if thin or (kind == "compact" and thin_fn):
        src = _wrap(src, tail)
    return _key(src)


_MODULES = {}


def module(kind, pl, exact=False, force=False, nr=None):
    """The module the engine is built from: the trunk module itself when nothing is thinned and exact is off (unless
    force: the patched copy with nothing thinned, for the identity test), otherwise a patched copy (cached)."""
    thin = bool(pl.thin)
    thin_fn = bool(kind == "compact" and getattr(pl, "thin_fn", False))
    if not thin and not thin_fn and not exact and not force:
        return TRUNK[kind]
    nr = int(nr if nr is not None else (max(pl.thin) + 1 if pl.thin else 1))
    TB, TQ, TP = tables(pl, nr)
    key = (kind, pl.key, bool(thin_fn), bool(exact), bool(force), TB.tobytes())
    if key in _MODULES:
        return _MODULES[key]
    trunk = TRUNK[kind]
    thin_flag = bool(thin or force)
    src = patch_source(kind, thin_flag, exact, thin_fn=thin_fn)
    tag = hashlib.blake2b(repr(key).encode(), digest_size=6).hexdigest()
    name = "%s_thin_%s" % (trunk.__name__, tag)
    mod = types.ModuleType(name)
    mod.__file__ = trunk.__file__                       # paths relative to the module resolve as in the trunk
    mod.__package__ = trunk.__package__
    extra_globals = {"TB": TB, "TQ": TQ, "TP": TP, "TU1": U(1), "THIN_KEY": ("thinning", tag), "_SOURCE": src,
                     "THINNING": {"kind": kind, "plan": repr(pl), "thin_fn": thin_fn, "exact": bool(exact), "force": bool(force)}}
    if kind == "compact":
        extra_globals.update({
            "_THIN_FN": thin_fn,
            "_THIN_NULLS": bool(thin_flag or thin_fn),
            "PNONE": PNONE,
            "TWO32": TWO32,
            "S32": S32,
            "UFLIM": UFLIM,
        })
    mod.__dict__.update(extra_globals)
    sys.modules[name] = mod
    exec(compile(src, "<%s>" % name, "exec"), mod.__dict__)
    _MODULES[key] = mod
    return mod


# ----------------------------------------------------------------------------- the generated kernel
def walker_source(model, pl, exact_choice=False, style="stored", det=False):
    """codegen_kernel.walker_source with (a) the thinned reactions' constants rounded up (literals KUP<q>) and an
    acceptance after the choice, (b) optionally the exact draw. With nothing thinned and exact_choice False this IS
    codegen_kernel.walker_source. det: functional rates by nf.dmath, as in codegen_kernel.walker_source."""
    base = cg.walker_source(model, style, det=det)
    if not pl.thin and not exact_choice:
        return base
    if style != "stored":
        raise ValueError("thinning supports the generated kernel's 'stored' style")
    L = base.split("\n")
    for q in pl.thin:                                        # (a) constants: K<q> -> KUP<q> in the thinned reactions
        L = [l.replace("K%d * " % q, "KUP%d * " % q) if (" c%d = " % q in l) else l for l in L]
        L = [l if not l.rstrip().endswith("K%d" % q) or (" c%d = " % q not in l) else l[:len(l.rstrip()) - len("K%d" % q)] + "KUP%d" % q for l in L]
    i_r = next(k for k, l in enumerate(L) if l.strip().startswith("r = zh * th"))
    i_j0 = next(k for k, l in enumerate(L) if l.strip() == "j = 0")
    i_upd = max(k for k, l in enumerate(L) if l.strip().startswith("j += int(r >= c")) + 1 if model.nr > 1 else i_j0 + 1
    out = L[:i_r + 1]
    if exact_choice:                                         # (b) redo the draw while lo < (2^64 - tot) mod tot
        out += ["        lo = z2 * tot",
                "        if lo < tot:",
                "            thr = (UZERO - tot) % tot",
                "            while lo < thr:"]
        out += _mix("z2", "                ") + _mulhi("z2", "tot", "                ") + ["                lo = z2 * tot"]
    out += L[i_r + 1:i_upd]
    if not pl.thin:
        return "\n".join(out + L[i_upd:])
    qs = sorted(pl.thin)                                     # (a) acceptance of a thinned reaction's firing
    out.append("        pacc = PNONE")
    for n_, q in enumerate(qs):
        out.append("        %s j == %d:" % ("if" if n_ == 0 else "elif", q))
        out.append("            pacc = P%d" % q)
    out.append("        thn_ok = 1")
    out.append("        if pacc != PNONE:")
    out += _mix("z3", "            ")
    out += ["            if z3 >= pacc:", "                thn_ok = 0"]
    k = i_upd                                                # the rest of the loop body under `if thn_ok != 0:`
    while k < len(L) and not (L[k].strip() and len(L[k]) - len(L[k].lstrip()) < 8):
        k += 1
    if k >= len(L) or not L[k - 1].strip() == "ev += 1":
        raise RuntimeError("thinning: the generated loop body does not end with ev += 1")
    out.append("        if thn_ok != 0:")
    out += [("    " + l) if l.strip() else l for l in L[i_upd:k]]
    return "\n".join(out + L[k:])


def make_walker(model, pl, exact_choice=False, nlog=None, style="stored", det=False, djit=None, dkey="cpu"):
    env = {"math": math, "F": F, "T": T, "U": U, "GAMMA": GAMMA, "M1": M1, "M2": M2, "S30": S30, "S27": S27, "S31": S31,
           "S32": S32, "S40": S40, "M32": M32, "UZERO": UZERO, "LIMIT": LIMIT, "HALF": HALF, "INV24": INV24,
           "OVERFLOW": OVERFLOW, "INVS": F(2.0 ** -model.scale_bits), "FSCALE": float(model.fscale), "FLIM": 4.0e18,
           "NAN": math.nan, "INF": math.inf, "nlog": nlog if nlog is not None else nb.njit(_nlog), "PNONE": U(TWO64 - 1)}
    for q in range(model.nr):
        env["K%d" % q] = U(int(model.K[q]))
    for q, (Kup, P) in pl.thin.items():
        env["KUP%d" % q] = U(Kup)
        env["P%d" % q] = U(P)
    if det and model.has_functions:                          # nf.dmath compiled for the target (codegen_kernel.make_walker)
        from .nf import dmath
        env.update(dmath.compiled(djit if djit is not None else nb.njit(error_model="numpy"), dkey))
    src = walker_source(model, pl, exact_choice, style, det)
    exec(src, env)
    fn = env["walker"]
    fn.__ezg_src__ = src
    fn.__ezg_env__ = {k: v for k, v in env.items() if k != "walker"}
    return fn


_CACHE = {}


class CpuEngineGX(cg.CpuEngineG):
    """codegen_kernel.CpuEngineG with thinning (plan) and the exact choice."""

    def __init__(self, model, pl, exact_choice=False, style="stored"):
        _check(model, pl)
        self.m, self.style, self.plan, self.exact_choice = model, style, pl, exact_choice
        # The thinned walker is a patched source, not the one _simd.SimdWalker mirrors, so there is no SIMD kernel here.
        self.simd, self.simd_reason = None, "thinning"
        self.FT = np.ascontiguousarray(model.FT)
        key = ("cpu", walker_source(model, pl, exact_choice, style, True), model.K.tobytes(), pl.key)
        if key in _CACHE:
            self._run, self.compile_seconds = _CACHE[key], 0.0
            return
        t0 = time.perf_counter()
        w = nb.njit(error_model="numpy")(make_walker(model, pl, exact_choice, style=style, det=True))

        @nb.njit(parallel=True, error_model="numpy")
        def run(X, S, EV, MX, tau, FT):
            for i in nb.prange(X.shape[0]):
                s, ev, mx = w(X, i, S[i], tau, FT)
                S[i] = s
                EV[i] += ev
                if mx > MX[i]:
                    MX[i] = mx
        self._run = run
        x = np.ascontiguousarray(np.tile(model.x0, (2, 1)), dtype=np.int32)
        cg._on_big_stack(lambda: run(x, seeds_for(2, 1), np.zeros(2, np.int64), np.zeros(2, np.uint64), 0.0, self.FT))
        self.compile_seconds = time.perf_counter() - t0
        _CACHE[key] = run


class GpuEngineGX(cg.GpuEngineG):
    """codegen_kernel.GpuEngineG with thinning (plan) and the exact choice."""

    def __init__(self, model, pl, exact_choice=False, style="stored", tpb=128, backend=None,
                 reuse_workspace=False):
        from ._backend import GpuKernelSpec, KernelSpec, get_backend
        _check(model, pl)
        self.backend = backend or get_backend("auto")
        if self.backend is None:
            from ._backend import no_gpu_error
            raise no_gpu_error()
        self.m, self.style, self.tpb, self.plan, self.exact_choice = model, style, tpb, pl, exact_choice
        cg.GpuEngineG._init_workspace(self, reuse_workspace)
        det = self.backend.name != "metal"                  # Metal: float32 kernels, its translator keeps math.*
        src = walker_source(model, pl, exact_choice, style, det)
        key = (self.backend.name, style, model.scale_bits, src, model.K.tobytes(), pl.key)
        if key in _CACHE:
            self._kernels, self.compile_seconds = _CACHE[key], 0.0
            return
        t0 = time.perf_counter()
        w = make_walker(model, pl, exact_choice, self.backend.device_function(_nlog), style, det,
                        self.backend.device_function, self.backend.name)
        constants = {k: v for k, v in w.__ezg_env__.items() if k != "walker"}
        walk = KernelSpec(
            "kern", self.backend.device_function(w), scalars={"tau": np.float64},
            tables=[("FT", np.ascontiguousarray(model.FT))],
            arrays={"X": (np.int32, model.ns), "S": (np.uint64, None), "EV": (np.int64, None), "MX": (np.uint64, None)},
            subs={"i": None, "s": "S"}, writeback=[("set", "S", 0), ("add", "EV", 1), ("max", "MX", 2)],
            constants=constants, module_globals=dict(cg.__dict__), nofma=bool(model.has_functions))
        self._kernels = self.backend.build(GpuKernelSpec(key, None, self.backend.finish_spec(walk)))
        self.compile_seconds = time.perf_counter() - t0
        _CACHE[key] = self._kernels


# ----------------------------------------------------------------------------- engines
def make_engine(model, kind, backend=None, pl=None, exact_choice=False, force=False, capacity=None, **kw):
    """The engine of make_engine(..., thin=..., exact_choice=...): backend None for the CPU, else the GPU backend.
    pl None: nothing thinned."""
    pl = pl if pl is not None else Plan(model, float("inf"))
    _check(model, pl)
    if backend is not None and backend.name not in ("cuda", "metal"):
        raise ValueError("thinning and exact_choice run on the CPU, CUDA and Metal (unsupported backend %r)" % backend.name)
    if kind == "generated":
        if getattr(pl, "thin_fn", False):
            raise ValueError("generated kernel does not support thinning functional rate laws; "
                             "use kind='compact' or kind='auto' with thin=True")
        eng = GpuEngineGX(model, pl, exact_choice, backend=backend, **kw) if backend else CpuEngineGX(model, pl, exact_choice, **kw)
    else:
        if kind == "species-centred" and kw.get("guard"):
            # the guarded walker (_species_guard.walk3g) is not patched: it would run the rounded-up constants with no
            # acceptance step (sweep 28 Nov 2026, N1)
            raise ValueError("species-centred: guard=True cannot be combined with thin= or exact_choice=True "
                             "(the guarded walker has no thinning step); use guard=True with thin=False")
        if kind == "reaction-centred" and backend is None and "reuse_workspace" in kw:
            raise TypeError("reuse_workspace is a GPU engine option")
        mod = module(kind, pl, exact_choice, force, nr=model.nr)
        m = model_view(model, pl, thin_fn=(kind == "compact"))
        if kind == "species-centred":
            eng = mod.GpuEngine3(m, 6, backend=backend, **kw) if backend else mod.CpuEngine3(m, 6, **kw)
        elif kind == "compact":
            cap = capacity or ck.capacity_for(model.ns, model.ns)
            eng = mod.GpuEngine5(m, cap, backend=backend, **kw) if backend else mod.CpuEngine5(m, cap, **kw)
        elif kind == "reaction-centred":
            eng = mod.GpuEngine2(m, 6, backend=backend, **kw) if backend else mod.CpuEngine2(m, 6)
        else:
            raise ValueError(kind)
    eng.plan, eng.exact_choice = pl, bool(exact_choice)
    return eng


def exact_draw_reference(u_stream, tot):
    """Python reference of the exact draw: consumes u's until lo >= (2^64 - tot) mod tot; returns (r, used)."""
    thr = (TWO64 - tot) % tot
    for used, u in enumerate(u_stream, 1):
        lo = (u * tot) % TWO64
        if lo >= tot or lo >= thr:
            return (u * tot) >> 64, used
    raise RuntimeError("stream exhausted")
