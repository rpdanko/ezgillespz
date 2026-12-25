"""
gstore_params - per-walker parameter tables and exact Lewis-Shedler time-varying rates
(thinning) for the network-free graph store (`ezgillespz.nf.gstore`), on CPU, CUDA, and
Apple Metal, bit-for-bit identical across all three backends.

Features:
  1. Per-walker parameter tables (`GStoreParamEngine`):
     Run `n` walkers in a single CPU/GPU launch where walker `w` uses parameter set
     `PI[w]` (`0 <= PI[w] < K`) indexing `(K_TAB, SH_TAB, L_TAB)`. Supports single-launch
     sol-gel phase-diagram sweeps and in-place `set_rates()` updates without recompiling.
     When `K == 1` with `gm`'s default rates (and no schedule), trajectories are
     bit-for-bit identical to `gstore.Engine`.

  2. Exact piecewise-constant Lewis-Shedler thinning (`PiecewiseSchedule` / `piecewise_schedule`):
     Piecewise-constant time-varying rate schedules `k_r(t)` over strictly increasing
     breakpoints `T_BREAK[0..M-1]` with time-independent majorant rates `B_r >= max_m k_{r,m}`
     encoded in `(K_TAB, SH_TAB, L_TAB)` and exact 64-bit integer acceptance thresholds
     `THIN_THR[pi, m, r] = floor(2^64 * Fraction(k) / Fraction(B))`. Absolute time
     `t_abs = t0 + t` is compared against `T_BREAK[m]` in IEEE-754 float64 (hardware on
     CPU/CUDA with `kernel_nofma`, 0-ULP software float64 on Metal). Times `< T_BREAK[0]`
     are rejected explicitly (never silently clamped).

  3. Exact continuous-time Lewis-Shedler thinning (`ContinuousSchedule` / `continuous_schedule`):
     Evaluates `rate_fn(t_cand)` directly at every exact float64 candidate jump time
     `t_cand = t0 + t` against an explicitly supplied majorant `B >= sup_t k(t)` (never
     discretized onto a grid, never inferred from samples, and raising `ValueError`
     immediately if `rate_fn(t_cand)` ever falls outside `[0, B]`).

All compiled graph-store kernels are shared directly from `ezgillespz.nf.gstore` and
`ezgillespz.nf._gstore_metal` (single source of truth; zero duplicated walk/step/driver code).
"""

from __future__ import annotations

from fractions import Fraction
import math
import time

import numpy as np

from ezgillespz.nf import gstore as gs
from ezgillespz.nf import rbengine as rbe
from ezgillespz.nf import rule_kernel as rk
from ezgillespz.species_kernel import (
    _mix, U, F, T, GAMMA, UZERO, U1, LIMIT, OVERFLOW, BADSEL,
)

I64 = np.int64
I32 = np.int32
F64 = np.float64
TWO64 = 1 << 64
PNONE = gs.PNONE
C_THIN = gs.C_THIN
_UNSET = object()


# ---------------------------------------------------------------------------------------------------- schedules
class PiecewiseSchedule:
    """Exact piecewise-constant time-varying rate schedule over sorted breakpoints `T_BREAK[0..M-1]`.

    Segment `m` (`0 <= m < M - 1`) covers `[T_BREAK[m], T_BREAK[m + 1])`;
    segment `M - 1` covers `[T_BREAK[M - 1], +inf)`.
    Times strictly before `T_BREAK[0]` are invalid and raise `ValueError`.

    Specify either:
      - `rate_segments`: absolute rates per segment (list of M dicts/arrays, `(M, R)`, or `(K, M, R)`), or
      - `multipliers`: acceptance multipliers in `[0.0, 1.0]` relative to `rate_table` (`(M, R)` or `(K, M, R)`).
    """

    def __init__(self, breakpoints, rate_segments=None, *, multipliers=None):
        tb = np.asarray(breakpoints, dtype=F64)
        if tb.ndim != 1 or tb.size < 1 or not np.all(np.isfinite(tb)):
            raise ValueError("breakpoints must be a non-empty 1D array of finite times")
        if tb.size > 1 and not np.all(np.diff(tb) > 0.0):
            raise ValueError("breakpoints must be strictly increasing")
        if (rate_segments is None) == (multipliers is None):
            raise ValueError("provide exactly one of rate_segments or multipliers")
        self.breakpoints = np.ascontiguousarray(tb, dtype=F64)
        self.rate_segments = rate_segments
        self.multipliers = multipliers

    @property
    def n_segments(self) -> int:
        return int(self.breakpoints.size)


def piecewise_schedule(breakpoints, rate_segments=None, *, multipliers=None) -> PiecewiseSchedule:
    """Create an exact piecewise-constant time-varying schedule for `GStoreParamEngine` / `GStoreTimevarEngine`."""
    return PiecewiseSchedule(breakpoints, rate_segments=rate_segments, multipliers=multipliers)


class ContinuousSchedule:
    """Exact continuous-time Lewis-Shedler thinning schedule.

    `rate_fn(t)` is evaluated at every exact float64 candidate jump time `t_cand = t0 + t`
    and must return a length-`R` sequence, `(K, R)` array, `{rule_or_param: val}` dict, or
    list of `K` dicts.

    `majorant` is a REQUIRED proven upper bound `B >= sup_t rate_fn(t)` (same accepted formats
    as `rate_table`). At every candidate time (and at segment boundaries `t0` and `t0 + tau`),
    every rule rate is checked against `0 <= k_r(t) <= B_r`; any violation raises `ValueError`
    immediately (rates are never clamped and the majorant is never estimated from grid samples).
    """

    def __init__(self, rate_fn, majorant):
        if not callable(rate_fn):
            raise TypeError("rate_fn must be callable")
        if majorant is None:
            raise ValueError("ContinuousSchedule requires an explicit majorant upper bound B >= sup_t rate_fn(t)")
        self.rate_fn = rate_fn
        self.majorant = majorant


def continuous_schedule(rate_fn, majorant) -> ContinuousSchedule:
    """Create an exact continuous-time Lewis-Shedler thinning schedule with explicit majorant `B`."""
    return ContinuousSchedule(rate_fn, majorant)


def _absolute_rates(schedule) -> bool:
    """Whether the schedule states the rates themselves (the engine's rate table is then their majorant)."""
    return isinstance(schedule, ContinuousSchedule) or (
        isinstance(schedule, PiecewiseSchedule) and schedule.rate_segments is not None
    )


# ---------------------------------------------------------------------------------------------------- rate tables
def default_rates(gm: gs.GStoreModel) -> np.ndarray:
    """Raw rule rate constants `[float(r.k) for r in gm.rb]` of `GStoreModel` (shape `(R,)`)."""
    return np.array([float(r.k) for r in gm.rb], dtype=F64)


def _eval_xml_param_overrides(gm: gs.GStoreModel, overrides: dict, cache: dict) -> np.ndarray:
    """Re-evaluate rule rate constants from BioNetGen XML with overridden model parameters."""
    if not isinstance(gm.source, gs.XmlRules) or not getattr(gm.source, "path", None):
        raise ValueError("parameter-name overrides require a GStoreModel loaded from BioNetGen XML")
    if "model" not in cache:
        cache["model"] = rbe.Model(gm.source.path)
    m = cache["model"]
    unknown = [k for k in overrides if k not in m.params]
    if unknown:
        raise ValueError(
            "unknown rule or parameter name(s): %s (rules: %s; params: %s)"
            % (", ".join(unknown), ", ".join(gm.rule_names), ", ".join(sorted(m.params)))
        )
    if overrides and "unscaled" not in cache:
        # the rows below come from the XML file: a model whose rates were changed after reading would lose that change
        base = _eval_xml_param_overrides(gm, {}, cache)
        cache["unscaled"] = bool(np.allclose(base, default_rates(gm), rtol=1e-12, atol=0.0))
    if overrides and not cache["unscaled"]:
        raise ValueError(
            "parameter-name overrides read the XML file, but this model's rates differ from it (XmlRules.scaled?); "
            "override by rule name or pass the rates"
        )
    try:
        from ezgillespz import bng_expr as bx
    except ImportError:
        bx = None
    env = {}
    for k, v in m.params.items():
        if k in overrides:
            env[k] = float(overrides[k])
            continue
        try:
            env[k] = float(v)
        except (TypeError, ValueError):
            if bx is None:
                raise ValueError("parameter %s = %r needs bng_expr" % (k, v))
            t = bx.parse(str(v), lambda nm, called: ("num", float(env[nm])) if nm in env else None)
            if t[0] != "num":
                raise ValueError("cannot evaluate parameter %s = %r" % (k, v))
            env[k] = float(t[1])

    def number(text):
        try:
            return float(text)
        except (TypeError, ValueError):
            if str(text) in env:
                return env[str(text)]
            return float(bx.parse(str(text), lambda nm, c: ("num", env[nm]) if nm in env else None)[1])

    by_name = {r.name: number(r.k) if r.k is not None else 0.0 for r in m.rules}
    return np.array([by_name[rn] for rn in gm.rule_names], dtype=F64)


def _resolve_rate_row(gm: gs.GStoreModel, spec, cache: dict) -> np.ndarray:
    """Resolve one parameter-set specification (1D array or `{rule_or_param: val}` dict) to `float64[R]`."""
    if isinstance(spec, dict):
        rule_idx = {rn: idx for idx, rn in enumerate(gm.rule_names)}
        rule_ov = {k: float(v) for k, v in spec.items() if k in rule_idx}
        param_ov = {k: float(v) for k, v in spec.items() if k not in rule_idx}
        row = _eval_xml_param_overrides(gm, param_ov, cache) if param_ov else default_rates(gm)
        for k, v in rule_ov.items():
            row[rule_idx[k]] = v
        return row
    arr = np.asarray(spec, dtype=F64)
    if arr.ndim != 1 or arr.shape[0] != gm.R:
        raise ValueError("rate row must have length %d (number of rules), got shape %s" % (gm.R, arr.shape))
    return arr.copy()


def normalize_rate_table(gm: gs.GStoreModel, rate_table, cache: dict | None = None) -> np.ndarray:
    """Normalize `rate_table` into a contiguous `(K, R)` float64 array of non-negative finite rule rates."""
    if cache is None:
        cache = {}
    if rate_table is None:
        out = default_rates(gm)[None, :]
    elif isinstance(rate_table, dict):
        out = _resolve_rate_row(gm, rate_table, cache)[None, :]
    elif isinstance(rate_table, (list, tuple)) and len(rate_table) > 0 and isinstance(rate_table[0], dict):
        out = np.stack([_resolve_rate_row(gm, row, cache) for row in rate_table], axis=0)
    else:
        arr = np.atleast_2d(np.asarray(rate_table, dtype=F64))
        if arr.ndim != 2 or arr.shape[1] != gm.R:
            raise ValueError("rate_table must have shape (K, %d), got %s" % (gm.R, arr.shape))
        out = arr
    if out.shape[0] < 1:
        raise ValueError("rate_table must have at least one parameter set (K >= 1)")
    if not (np.isfinite(out) & (out >= 0.0)).all():
        raise ValueError("rate_table: all rate constants must be finite and >= 0")
    return np.ascontiguousarray(out, dtype=F64)


def _normalize_schedule_rates(gm: gs.GStoreModel, segs, M: int) -> np.ndarray:
    """Normalize `rate_segments` to `(K_s, M, R)` float64."""
    cache = {}
    if isinstance(segs, (list, tuple)):
        if len(segs) == M and (M > 0) and (isinstance(segs[0], dict) or np.ndim(segs[0]) == 1):
            rows = np.stack([_resolve_rate_row(gm, s, cache) for s in segs], axis=0)
            out = rows[None, :, :]
        elif len(segs) > 0 and isinstance(segs[0], (list, tuple)) and len(segs[0]) == M:
            out = np.stack(
                [np.stack([_resolve_rate_row(gm, s, cache) for s in k_segs], axis=0) for k_segs in segs],
                axis=0,
            )
        else:
            arr = np.asarray(segs, dtype=F64)
            if arr.ndim == 2:
                out = arr[None, :, :]
            elif arr.ndim == 3:
                out = arr
            else:
                raise ValueError("rate_segments must have shape (M, R) or (K, M, R), got %s" % (arr.shape,))
    else:
        arr = np.asarray(segs, dtype=F64)
        if arr.ndim == 2:
            out = arr[None, :, :]
        elif arr.ndim == 3:
            out = arr
        else:
            raise ValueError("rate_segments must have shape (M, R) or (K, M, R), got %s" % (arr.shape,))
    if out.shape[1] != M or out.shape[2] != gm.R:
        raise ValueError(
            "rate_segments shape %s does not match (K, M=%d, R=%d)" % (out.shape, M, gm.R)
        )
    if not (np.isfinite(out) & (out >= 0.0)).all():
        raise ValueError("rate_segments: all rates must be finite and >= 0")
    return np.ascontiguousarray(out, dtype=F64)


def _ratio_to_thin_thr(num: float, den: float) -> np.uint64:
    """Exact 64-bit integer acceptance threshold for probability `num / den` in `[0, 1]`."""
    if den <= 0.0 or num <= 0.0:
        return UZERO
    if num >= den:
        return PNONE
    q = int((Fraction(num) * TWO64) // Fraction(den))
    max_inner = TWO64 - 2
    if q < 1:
        q = 1
    elif q > max_inner:
        q = max_inner
    return U(q)


def _mult_to_thin_thr(mult: np.ndarray) -> np.ndarray:
    """Convert `(K, M, R)` acceptance multipliers in `[0.0, 1.0]` to exact `uint64` thresholds."""
    if not (np.isfinite(mult) & (mult >= 0.0) & (mult <= 1.0)).all():
        raise ValueError("schedule multipliers must be finite and in [0.0, 1.0]")
    K, M, R = mult.shape
    thr = np.empty((K, M, R), dtype=U)
    for p in range(K):
        for m in range(M):
            for r in range(R):
                thr[p, m, r] = _ratio_to_thin_thr(float(mult[p, m, r]), 1.0)
    return np.ascontiguousarray(thr, dtype=U)


def _rates_to_thin_thr(rates_3d: np.ndarray, B_raw: np.ndarray) -> np.ndarray:
    """Convert `(K, M, R)` rates and `(K, R)` majorants to exact `uint64` thresholds without float-ratio rounding."""
    K, M, R = rates_3d.shape
    thr = np.empty((K, M, R), dtype=U)
    for p in range(K):
        for r in range(R):
            b = float(B_raw[p, r])
            for m in range(M):
                v = float(rates_3d[p, m, r])
                if v < 0.0 or v > b or not math.isfinite(v):
                    raise ValueError(
                        "schedule rate %r at (param=%d, seg=%d, rule=%d) violates [0, majorant=%r]"
                        % (v, p, m, r, b)
                    )
                thr[p, m, r] = _ratio_to_thin_thr(v, b)
    return np.ascontiguousarray(thr, dtype=U)


def _choose_bits(gm: gs.GStoreModel, B_eff: np.ndarray, bits=None, rate_bound=None) -> int:
    """Choose a single global fixed-point `bits` across all `(K, R)` majorant rates.

    Matches `gm.bits` exactly whenever `max(B_eff / gm.k_eff) <= 1.0` and neither
    `bits` nor `rate_bound` is specified.
    """
    if bits is not None:
        return int(bits)
    if rate_bound is not None:
        return 62 - 16 - int(math.ceil(math.log2(max(float(rate_bound), 2.0))))
    max_ratio = 1.0
    for r in range(gm.R):
        ref = float(gm.k_eff[r])
        if ref > 0.0:
            rmax = float(B_eff[:, r].max())
            if rmax > ref:
                max_ratio = max(max_ratio, rmax / ref)
    if max_ratio <= 1.0:
        return int(gm.bits)
    return int(gm.bits) - int(math.ceil(math.log2(max_ratio)))


def build_fixed_point_tables(gm: gs.GStoreModel, B_raw: np.ndarray, bits: int):
    """Encode `(K, R)` majorant raw rates into `(K_TAB, SH_TAB, L_TAB)` at fixed-point scale `2^bits`.

    Zero rates are encoded as `(K=0, SH=0, L=2^64-1)`. Nonzero rates use `rule_kernel.rule_constants`,
    so `K == 1` with `gm`'s default rates and `gm.bits` reproduces `(gm.K, gm.SH, gm.L)` bit-for-bit.
    """
    K, R = B_raw.shape
    g_arr = np.asarray(gm.g, dtype=F64)
    k_eff = B_raw / g_arr[None, :]

    K_TAB = np.zeros((K, R), dtype=U)
    SH_TAB = np.zeros((K, R), dtype=I32)
    L_TAB = np.full((K, R), U(TWO64 - 1), dtype=U)

    nz = k_eff > 0.0
    if nz.any():
        k_nz, sh_nz, l_nz, _ = rk.rule_constants(k_eff[nz], int(bits))
        K_TAB[nz] = k_nz
        SH_TAB[nz] = sh_nz
        L_TAB[nz] = l_nz

    return (
        np.ascontiguousarray(K_TAB, dtype=U),
        np.ascontiguousarray(SH_TAB, dtype=I32),
        np.ascontiguousarray(L_TAB, dtype=U),
    )


def _resolve_device(device: str, schedule=None):
    d = (device or "auto").lower()
    if isinstance(schedule, ContinuousSchedule):
        if d in ("auto", "cpu"):
            return None
        raise ValueError(
            "ContinuousSchedule evaluates a Python rate_fn at every exact candidate time and requires "
            "device='cpu' (or 'auto'); got device=%r (use PiecewiseSchedule for GPU thinning)" % (device,)
        )
    if d == "auto":
        from ezgillespz._backend import CudaBackend, MetalBackend
        if CudaBackend.is_available():
            return "cuda"
        if MetalBackend.is_available():
            return "metal"
        return None
    return gs._resolve_gpu_backend(d)


# ---------------------------------------------------------------------------------------------------- continuous CPU thinning kernels
# Reuses gstore.py's exact graph-store helpers (`pair_exact`, `cxof`, `dirty`, `merge_uf`, `collect`,
# `note_visits`, `relabel`, `apply_ops`, `split_bfs`, `unsplit_null`, `split_relabel`, `tail`).
_CONT_KSRC = '''
def cpu_propose_one(i, s, t, tau, CUM, R, NB, invs):
    """Draw next majorant candidate event for walker `i`.
    Returns (status, s, t, tot, r): status 1=candidate, 0=done, OVERFLOW=overflow."""
    TOT = R + NB
    tot = CUM[i, TOT]
    if tot >= LIMIT:
        return I64(OVERFLOW), s, t, UZERO, I64(0)
    if tot == UZERO:
        return I64(0), s, t, tot, I64(0)
    s = s + GAMMA
    z1 = mix(s)
    t = t + T(nlog(z1 >> S40) / (F(tot) * invs))
    if t > tau:
        return I64(0), s, t, tot, I64(0)
    s = s + GAMMA
    rr = mulhi(mix(s), tot)
    b = 0
    while b < NB - 1:
        v = CUM[i, R + b]
        if rr < v:
            break
        rr -= v
        b += 1
    r = b * BLK
    rl = r + BLK - 1
    if rl > R - 1:
        rl = R - 1
    while r < rl:
        v = CUM[i, r]
        if rr < v:
            break
        rr -= v
        r += 1
    return I64(1), s, t, tot, I64(r)


def cpu_commit_one(i, s, r, PI, %(a)s):
    """Commit an accepted candidate event for rule `r` on walker `i`, using gstore's exact helpers.
    Returns (code, s, draws): C_EV, C_NULL, or OVERFLOW."""
    draws = I64(0)
    if r_kind[r] == 1:
        p = I64(r_pat[r, 0])
        n = U(I64(NIMG[i, p]))
        u = UZERO
        if n > U1:
            s = s + GAMMA
            u = mulhi(mix(s), n)
        SEL[i, 0] = IMG[i, I64(p_off[p]) + I64(u)]
        draws += 1
    else:
        p1 = I64(r_pat[r, 0])
        p2 = I64(r_pat[r, 1])
        n1 = U(I64(NIMG[i, p1]))
        n2 = U(I64(NIMG[i, p2]))
        j = I64(0)
        a = I64(-1)
        bb = I64(-1)
        acc = 0
        while j < JMAX:
            s = s + GAMMA
            a = I64(IMG[i, I64(p_off[p1]) + I64(mulhi(mix(s), n1))])
            s = s + GAMMA
            bb = I64(IMG[i, I64(p_off[p2]) + I64(mulhi(mix(s), n2))])
            j += 1
            if cxof(i, a // NC, CX, UPS) != cxof(i, bb // NC, CX, UPS):
                acc = 1
                break
        draws += 2 * j
        if acc == 0:
            s, a, bb = pair_exact(i, s, r, p1, p2, IMG, CX, CM, DD, UPS, NIMG, NC, P, p_off)
            draws += 2
        SEL[i, 0] = I32(a)
        SEL[i, 1] = I32(bb)
    nj = I64(j_ptr[r + 1] - j_ptr[r])
    for e in range(nj):
        q = I64(j_ptr[r]) + e
        ss = I64(SEL[i, I64(j_slot[q])])
        if j_end[q] == 1:
            ss = I64(PR[i, ss])
        JS[i, e] = I32(ss)
    nt = I64(0)
    for e in range(nj):
        m = I64(JS[i, e]) // NC
        dup = 0
        for q in range(nt):
            if I64(DIR[i, q]) == m:
                dup = 1
                break
        if dup == 0:
            DIR[i, nt] = I32(m)
            nt += 1
    nd = dirty(i, PR, DIR, NC, mtype, t_nc, nt)
    act = I64(r_act[r])
    if act == 1:
        bo = I64(o_ptr[r]) + I64(r_bop[r])
        ca = cxof(i, I64(JS[i, I64(o_a[bo])]) // NC, CX, UPS)
        cb = cxof(i, I64(JS[i, I64(o_b[bo])]) // NC, CX, UPS)
        if ca != cb:
            if UF == 1:
                merge_uf(i, ca, cb, CX, CS, CM, DD, UPS, P, R, r_pat, r_kind)
            else:
                small = ca
                big = cb
                if CS[i, ca] > CS[i, cb] or (CS[i, ca] == CS[i, cb] and ca < cb):
                    small = cb
                    big = ca
                m0 = I64(JS[i, I64(o_a[bo])]) // NC
                if I64(CX[i, m0]) != small:
                    m0 = I64(JS[i, I64(o_b[bo])]) // NC
                STM[i] = STM[i] + 2
                nsm = collect(i, m0, PR, CX, QQ, MKS, STM[i], NM, NC, mtype, t_nc, I64(0))
                if INSTR == 1:
                    note_visits(i, nsm, I64(0), VIS, VMX, VHI)
                relabel(i, I64(0), nsm, big, CX, CS, CM, MK, DD, QQ, UPS, P, R, r_pat, r_kind)
                NLF[i] = NLF[i] + 1
                LF[i, I64(NLF[i]) - 1] = I32(small)
    apply_ops(i, r, ST, PR, JS, o_ptr, o_code, o_a, o_b)
    if act == 2:
        bo = I64(o_ptr[r]) + I64(r_bop[r])
        ma = I64(JS[i, I64(o_a[bo])]) // NC
        mb = I64(JS[i, I64(o_b[bo])]) // NC
        STM[i] = STM[i] + 2
        w, nvis = split_bfs(i, ma, mb, PR, QQ, MKS, STM[i], NM, NC, mtype, t_nc)
        if INSTR == 1:
            note_visits(i, nvis, I64(1), VIS, VMX, VHI)
        if w == 0:
            if unsplit_null(i, r, PR, JS, o_ptr, o_a, o_b, r_bop, r_nprod) == 1:
                return C_NULL, s, draws
        else:
            split_relabel(i, w, CX, CS, CM, MK, DD, LF, NLF, QQ, UPS, NCP, NM, P, R, r_pat, r_kind)
    if tail(i, PI, r, nd, nt, ST, PR, CX, CS, CM, MK, IMG, IPOS, NIMG, DD, CUM, DIR, UPS, NMT,
            NM, NC, P, R, NB, mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q,
            r_pat, r_kind, r_K, r_sh, r_L, at_msk, an_msk, s_cls, s_rank, p_cls, p_off) != 0:
        return I64(OVERFLOW), s, draws
    return C_EV, s, draws
''' % {"a": gs._ARGS}

_CONT_KERNELS = {}


def _cpu_continuous_kernels(flags=(0, 0, 0, 0, 0)):
    k = ("cont", gs.NRT, gs.BUD) + tuple(flags)
    if k not in _CONT_KERNELS:
        import numba as nb
        jit = nb.njit(error_model="numpy", _nrt=gs.NRT)
        env = gs._env(jit, flags=flags, gpu=False, params=1, has_tv=0)
        if not flags[4]:
            exec(gs._render_ksrc(gs._KSRC_COOP_TMPL, params=1, has_tv=0), env)
            for fn in ("apply_ops", "unsplit_null", "split_relabel", "tail"):
                env[fn] = jit(env[fn])
        exec(_CONT_KSRC, env)
        _CONT_KERNELS[k] = (jit(env["cpu_propose_one"]), jit(env["cpu_commit_one"]))
    return _CONT_KERNELS[k]


# ---------------------------------------------------------------------------------------------------- engine
class GStoreParamEngine:
    """Network-free graph-store engine with per-walker parameter tables and optional exact
    Lewis-Shedler thinning for piecewise-constant or continuous time-varying rates.

    Parameters
    ----------
    gm : GStoreModel
        Compiled graph-store model.
    rate_table : array-like, dict, list[dict], or None
        `(K, R)` raw rule rate constants (or `{rule_or_param: val}` overrides).
        When `schedule` has absolute rates (`PiecewiseSchedule` with `rate_segments` or
        `ContinuousSchedule`) and `rate_table is None`, majorants are derived from the schedule.
    pi : array-like of int32, optional
        Per-walker parameter-set index (`0 <= pi[w] < K`). Defaults to `arange(K)` (if `n is None`)
        or `arange(n) % K`.
    n : int, optional
        Number of walkers. Inferred from `len(pi)` or `K` if omitted.
    seed : int
        Master RNG seed (`seeds_for(n, seed)`).
    device : str
        `'auto'`, `'cpu'`, `'gpu'`, `'cuda'`, or `'metal'`.
    tpb : int, optional
        GPU threads per block (default 32 on Metal, 128 on CUDA).
    variant : str, optional
        Graph-store variant (`'base'` on CPU, `'base+coop'` on GPU by default).
    schedule : PiecewiseSchedule or ContinuousSchedule, optional
        Exact time-varying Lewis-Shedler thinning schedule.
    bits : int, optional
        Override global fixed-point scale `2^bits`.
    rate_bound : float, optional
        Alternative to `bits`: upper bound on total rate per unit time.
    t0 : float, optional
        Initial simulation clock time (default `0.0`). Must satisfy `t0 >= schedule.breakpoints[0]`
        when a `PiecewiseSchedule` is active.
    """

    def __init__(
        self,
        gm: gs.GStoreModel,
        rate_table=None,
        pi=None,
        n=None,
        seed: int = 1,
        device: str = "auto",
        tpb=None,
        variant=None,
        schedule: PiecewiseSchedule | ContinuousSchedule | None = None,
        bits=None,
        rate_bound=None,
        t0: float = 0.0,
    ):
        t0_f = float(t0)
        if not math.isfinite(t0_f):
            raise ValueError("t0 must be finite, got %r" % (t0,))

        gpu_be = _resolve_device(device, schedule=schedule)
        is_gpu = gpu_be is not None
        if tpb is None:
            tpb = 32 if gpu_be == "metal" else 128
        tpb = int(tpb)
        if tpb < 1:
            raise ValueError("tpb must be >= 1, got %d" % tpb)
        if variant is None:
            variant = "base+coop" if is_gpu else "base"
        if variant not in gs.VARIANTS:
            raise ValueError("variant %r: one of %s" % (variant, ", ".join(sorted(gs.VARIANTS))))
        self.gm = gm
        self.device = device
        self.tpb = tpb
        self._gpu_backend = gpu_be
        self.variant = variant
        self.vflags = gs.VARIANTS[variant]
        if self.vflags[4] and is_gpu and self.tpb % 32:
            raise ValueError("coop: tpb must be a multiple of 32")

        # Resolve rate_table + schedule into (B_raw, T_BREAK, THIN_THR, has_tv, is_cont)
        B_raw, T_BREAK, THIN_THR, has_tv, is_cont = self._resolve_rates_and_schedule(
            rate_table, schedule, t_now=t0_f,
        )
        K = int(B_raw.shape[0])

        # Resolve n and PI
        if pi is None:
            if n is None:
                n = K
            n = int(n)
            if n < 0:
                raise ValueError("n must be >= 0, got %d" % n)
            pi_arr = (np.arange(n, dtype=I32) % I32(K)) if K > 1 else np.zeros(n, dtype=I32)
        else:
            pi_raw = np.asarray(pi)
            if pi_raw.ndim != 1:
                raise ValueError("pi must be 1D, got shape %s" % (pi_raw.shape,))
            if pi_raw.size and pi_raw.dtype.kind not in "iu":
                raise ValueError("pi must have integer dtype, got %s" % pi_raw.dtype)
            pi_arr = np.ascontiguousarray(pi_raw, dtype=I32)
            if n is None:
                n = int(pi_arr.size)
            else:
                n = int(n)
                if pi_arr.size != n:
                    raise ValueError("len(pi) = %d does not match n = %d" % (pi_arr.size, n))
            if pi_arr.size and (int(pi_arr.min()) < 0 or int(pi_arr.max()) >= K):
                raise ValueError("pi entries must be in [0, %d)" % K)

        self.n = n
        self.K = K
        self.has_tv = bool(has_tv)
        self.is_continuous = bool(is_cont)
        self.PI = pi_arr
        self.B_raw = B_raw
        self.T_BREAK = T_BREAK
        self.THIN_THR = THIN_THR
        self.M = int(T_BREAK.size)
        self.schedule = schedule
        self._xml_cache = {}

        # Fixed-point scale across all (K, R)
        g_arr = np.asarray(gm.g, dtype=F64)
        self.bits = _choose_bits(gm, B_raw / g_arr[None, :], bits=bits, rate_bound=rate_bound)
        self.invs = F(2.0 ** -self.bits)
        self.K_TAB, self.SH_TAB, self.L_TAB = build_fixed_point_tables(gm, B_raw, self.bits)

        NM, NC, P, R, NB = gm.NM, gm.NC, gm.P, gm.R, gm.NB
        self.t = t0_f
        self.kernel_seconds = 0.0
        self.gpu_seconds = 0.0
        self._static_names = [k.strip() for k in gs.STATIC.split(",")]
        self._static = self._build_static_tuple()
        self._dims = (I64(NM), I64(NC), I64(P), I64(R), I64(NB), self.invs)

        if gpu_be == "metal":
            self._init_metal(seed)
            return

        # Host state arrays (identical layout to gstore.Engine)
        self.ST = np.tile(gm.st0, (self.n, 1))
        self.PR = -np.ones((self.n, NM * NC), I32)
        self.CX = np.tile(np.arange(NM, dtype=I32), (self.n, 1))
        self.CS = np.ones((self.n, NM), I32)
        self.CM = np.zeros((self.n, NM * P), I32)
        self.MK = np.zeros((self.n, NM * P), I32)
        self.IMG = -np.ones((self.n, max(gm.NIMGS, 1)), I32)
        self.IPOS = -np.ones((self.n, max(gm.NIMGS, 1)), I32)
        self.NIMG = np.zeros((self.n, P), I32)
        self.DD = np.zeros((self.n, R), I64)
        self.CUM = np.zeros((self.n, R + NB + 1), U)
        self.LF = np.zeros((self.n, NM), I32)
        self.NLF = np.zeros(self.n, I32)
        self.QQ = np.zeros((self.n, NM), I32)
        self.MKS = np.zeros((self.n, NM), I64)
        self.STM = np.zeros(self.n, I64)
        self.DIR = np.zeros((self.n, gm.DMAX), I32)
        self.SEL = np.zeros((self.n, 2), I32)
        self.JS = np.zeros((self.n, gm.CMAX), I32)
        self.VIS = np.zeros(self.n, I64)
        self.VMX = np.zeros(self.n, I64)
        self.VHI = np.zeros((self.n, 32), I64)
        self.UPS = np.tile(np.arange(NM, dtype=I32), (self.n, 1))
        self.NCP = np.zeros(self.n, I64)
        self.NMT = np.zeros((self.n, 3), I64)
        self.S = rk.seeds_for(self.n, seed)
        self.EV = np.zeros(self.n, I64)
        self.MX = np.zeros(self.n, U)
        self.NUL = np.zeros(self.n, I64)
        self.DRW = np.zeros(self.n, I64)

        _, cpu_init, _ = gs.cpu_kernels(self.vflags, params=1, has_tv=int(self.has_tv))
        cpu_init(self.EV, self.PI, *self._st(), *self._dims, *self._static)

        if gpu_be == "cuda":
            from ezgillespz._cuda import cuda
            self._cuda = cuda
            self._d = {k: cuda.to_device(getattr(self, k)) for k in self.state_names()}
            self._dstatic_by_name = {
                nm: (cuda.to_device(a) if isinstance(a, np.ndarray) else a)
                for nm, a in zip(self._static_names, self._static)
            }
            self._dstatic = tuple(self._dstatic_by_name[nm] for nm in self._static_names)
            self._upload_cuda_ptables()

    def _build_static_tuple(self):
        """Build `gstore.STATIC` tuple with 1D flattened `(K_TAB, SH_TAB, L_TAB)` in `(r_K, r_sh, r_L)`."""
        overrides = {
            "r_K": np.ascontiguousarray(self.K_TAB.reshape(-1), dtype=U),
            "r_sh": np.ascontiguousarray(self.SH_TAB.reshape(-1), dtype=I32),
            "r_L": np.ascontiguousarray(self.L_TAB.reshape(-1), dtype=U),
        }
        return tuple(overrides.get(nm, self.gm.tab[nm]) for nm in self._static_names)

    def _resolve_rates_and_schedule(self, rate_table, schedule, *, t_now: float):
        gm = self.gm
        if schedule is None:
            B_raw = normalize_rate_table(gm, rate_table)
            K = B_raw.shape[0]
            T_BREAK = np.array([0.0], dtype=F64)
            THIN_THR = np.full((K, 1, gm.R), PNONE, dtype=U)
            return B_raw, T_BREAK, THIN_THR, False, False

        if isinstance(schedule, ContinuousSchedule):
            B_maj = normalize_rate_table(gm, schedule.majorant)
            if rate_table is None:
                B_raw = B_maj
            else:
                B_raw = normalize_rate_table(gm, rate_table)
                K = B_raw.shape[0]
                if B_maj.shape[0] == 1 and K > 1:
                    B_maj = np.broadcast_to(B_maj, (K, gm.R)).copy()
                elif B_maj.shape[0] != K:
                    raise ValueError(
                        "schedule majorant has K=%d parameter sets, rate_table has K=%d"
                        % (B_maj.shape[0], K)
                    )
                if (B_raw < B_maj).any():
                    raise ValueError("rate_table majorant must be >= ContinuousSchedule.majorant for every (param_set, rule)")
            K = B_raw.shape[0]
            T_BREAK = np.array([0.0], dtype=F64)
            THIN_THR = np.full((K, 1, gm.R), PNONE, dtype=U)
            return B_raw, T_BREAK, THIN_THR, False, True

        if not isinstance(schedule, PiecewiseSchedule):
            raise TypeError("schedule must be a PiecewiseSchedule or ContinuousSchedule")

        T_BREAK = schedule.breakpoints
        if t_now < float(T_BREAK[0]):
            raise ValueError(
                "simulation time t=%.17g is before schedule start breakpoint T_BREAK[0]=%.17g; "
                "start breakpoints at or before t0 or pass t0 >= breakpoints[0]"
                % (t_now, float(T_BREAK[0]))
            )
        M = int(T_BREAK.size)
        if schedule.multipliers is not None:
            B_raw = normalize_rate_table(gm, rate_table)
            K = B_raw.shape[0]
            mult = np.asarray(schedule.multipliers, dtype=F64)
            if mult.ndim == 2:
                if mult.shape != (M, gm.R):
                    raise ValueError("multipliers shape %s != (M=%d, R=%d)" % (mult.shape, M, gm.R))
                mult = np.broadcast_to(mult[None, :, :], (K, M, gm.R)).copy()
            elif mult.ndim == 3:
                if mult.shape != (K, M, gm.R):
                    raise ValueError("multipliers shape %s != (K=%d, M=%d, R=%d)" % (mult.shape, K, M, gm.R))
            else:
                raise ValueError("multipliers must be 2D or 3D, got shape %s" % (mult.shape,))
            THIN_THR = _mult_to_thin_thr(mult)
            return B_raw, T_BREAK, THIN_THR, True, False

        rates_3d = _normalize_schedule_rates(gm, schedule.rate_segments, M)
        K_s = rates_3d.shape[0]
        B_min = rates_3d.max(axis=1)
        if rate_table is None:
            B_raw = np.ascontiguousarray(B_min, dtype=F64)
            K = K_s
        else:
            B_raw = normalize_rate_table(gm, rate_table)
            K = B_raw.shape[0]
            if K_s == 1 and K > 1:
                rates_3d = np.broadcast_to(rates_3d, (K, M, gm.R)).copy()
                B_min = rates_3d.max(axis=1)
            elif K_s != K:
                raise ValueError("schedule has K=%d parameter sets, rate_table has K=%d" % (K_s, K))
            if (B_raw < B_min).any():
                raise ValueError("rate_table majorant must be >= max_t schedule rate for every (param_set, rule)")

        THIN_THR = _rates_to_thin_thr(rates_3d, B_raw)
        return B_raw, T_BREAK, THIN_THR, True, False

    def _validate_metal_tpb(self, pipe):
        info = self._metal.pipeline_info(pipe)
        max_tpb = int(info.get("max_total_threads_per_threadgroup", 1024))
        if self.tpb > max_tpb:
            raise ValueError("tpb=%d exceeds Metal pipeline max_total_threads_per_threadgroup=%d" % (self.tpb, max_tpb))

    def _init_metal(self, seed: int):
        from ezgillespz import _metal
        from ezgillespz.nf import _gstore_params_metal as gp_metal

        self._metal = _metal
        self._gp_metal = gp_metal
        self._m_compact = gp_metal.can_use_compact(self.gm)
        self._m_state, views, self._m_state_offs = gp_metal.alloc_packed_state(
            self.gm, self.n, zero=(not self._m_compact or self.n == 0)
        )
        for k, v in views.items():
            setattr(self, k, v)
        self.S[:] = rk.seeds_for(self.n, seed)
        if self._m_compact:
            self._m_cstate, self._m_cstate_offs = gp_metal.alloc_compact_private_state(self.gm, self.n)
        else:
            self._m_cstate, self._m_cstate_offs = None, None
        self._m_tbl, self._m_tbl_offs = gp_metal.pack_static_tables(self.gm)
        self._m_ptbl, self._m_ptbl_offs = gp_metal.pack_param_tables(
            self.PI, self.K_TAB, self.SH_TAB, self.L_TAB, self.T_BREAK, self.THIN_THR
        )
        self._m_prm = _metal.device_array(gp_metal._PARAM_STRUCT_BYTES, np.uint8, zero=False)
        self._m_prm_view = self._m_prm._mapped_view()
        self._m_run_cache = None

        state_offs = self._m_cstate_offs if self._m_compact else self._m_state_offs
        host_offs = self._m_state_offs if self._m_compact else None
        pbytes = gp_metal.pack_params(
            state_offs, self._m_tbl_offs, self._m_ptbl_offs,
            self.gm, self.n, 0.0, self.t, self.bits, self.invs, self.K, self.M,
            host_offs=host_offs,
        )
        self._m_prm_view[:] = np.frombuffer(pbytes, dtype=np.uint8)

        if self.n > 0:
            k_init, _, _, k_export = gp_metal.metal_kernels(
                self.vflags, gs.BUD, gs.JMAX, compact=int(self._m_compact),
                gm=self.gm, has_tv=int(self.has_tv),
            )
            self._validate_metal_tpb(k_init.pipeline())
            blocks = (self.n + self.tpb - 1) // self.tpb
            if self._m_compact:
                exp_blocks = (self.n * 32 + 127) // 128
                _metal.dispatch_batch([
                    {"pipe": k_init.pipeline(), "blocks": blocks, "tpb": self.tpb,
                     "arrays": (self._m_cstate, self._m_tbl, self._m_prm, self._m_ptbl, self._m_state)},
                    {"pipe": k_export.pipeline(), "blocks": exp_blocks, "tpb": 128,
                     "arrays": (self._m_cstate, self._m_state, self._m_prm)},
                ], single_encoder=True)
            else:
                k_init[blocks, self.tpb](
                    self._m_state, self._m_tbl, self._m_prm, self._m_ptbl, self._m_state
                )

    def _upload_cuda_ptables(self):
        cuda = self._cuda
        self._dPI = cuda.to_device(self.PI)
        self._dT_BREAK = cuda.to_device(self.T_BREAK)
        self._dTHIN_THR = cuda.to_device(self.THIN_THR.reshape(-1))
        self._dstatic_by_name["r_K"] = cuda.to_device(np.ascontiguousarray(self.K_TAB.reshape(-1), dtype=U))
        self._dstatic_by_name["r_sh"] = cuda.to_device(np.ascontiguousarray(self.SH_TAB.reshape(-1), dtype=I32))
        self._dstatic_by_name["r_L"] = cuda.to_device(np.ascontiguousarray(self.L_TAB.reshape(-1), dtype=U))
        self._dstatic = tuple(self._dstatic_by_name[nm] for nm in self._static_names)

    def set_rates(self, rate_table=_UNSET, pi=None, schedule=_UNSET):
        """Update rate table (and optionally `pi` and/or `schedule`) between runs without recompiling.

        - Omit `rate_table` to keep the current rate table (or derive from a newly supplied schedule).
        - Passing `rate_table=None` raises `ValueError`; pass `default_rates(gm)` to explicitly reset
          to the model's default rates.
        - Omit `schedule` to keep the active schedule; pass `schedule=None` to clear it.
        - Under a schedule of absolute rates (`rate_segments`, or continuous) the engine's table is the majorant, not
          a rate in force, so clearing it or replacing it by `multipliers` needs a `rate_table` in the same call.
        """
        if rate_table is None:
            raise ValueError(
                "rate_table=None is ambiguous; pass default_rates(gm) to reset to model defaults, "
                "or omit rate_table to keep current rates"
            )
        sched_eff = self.schedule if schedule is _UNSET else schedule
        if isinstance(sched_eff, ContinuousSchedule) and self._gpu_backend is not None:
            raise ValueError(
                "ContinuousSchedule requires a CPU engine (current engine backend is %r)"
                % (self._gpu_backend,)
            )
        if rate_table is _UNSET:
            if schedule is not _UNSET and _absolute_rates(self.schedule) and not _absolute_rates(sched_eff):
                raise ValueError(
                    "the active schedule gives absolute rates, so the stored table is its majorant (the peak rates); "
                    "pass rate_table with the rates to use from here on"
                )
            if schedule is not _UNSET and (
                isinstance(sched_eff, ContinuousSchedule)
                or (isinstance(sched_eff, PiecewiseSchedule) and sched_eff.rate_segments is not None)
            ):
                rt_eff = None
            else:
                rt_eff = self.B_raw
        else:
            rt_eff = rate_table

        B_raw, T_BREAK, THIN_THR, has_tv, is_cont = self._resolve_rates_and_schedule(
            rt_eff, sched_eff, t_now=float(self.t),
        )
        K = int(B_raw.shape[0])

        if pi is not None:
            pi_raw = np.asarray(pi)
            if pi_raw.shape != (self.n,):
                raise ValueError("pi must have shape (%d,), got %s" % (self.n, pi_raw.shape))
            if pi_raw.size and pi_raw.dtype.kind not in "iu":
                raise ValueError("pi must have integer dtype, got %s" % pi_raw.dtype)
            pi_arr = np.ascontiguousarray(pi_raw, dtype=I32)
        else:
            pi_arr = self.PI
        if pi_arr.size and (int(pi_arr.min()) < 0 or int(pi_arr.max()) >= K):
            raise ValueError("pi entries must be in [0, %d)" % K)

        K_TAB, SH_TAB, L_TAB = build_fixed_point_tables(self.gm, B_raw, self.bits)

        self.K = K
        self.PI = pi_arr
        self.B_raw = B_raw
        self.T_BREAK = T_BREAK
        self.THIN_THR = THIN_THR
        self.M = int(T_BREAK.size)
        self.schedule = sched_eff
        self.has_tv = bool(has_tv)
        self.is_continuous = bool(is_cont)
        self.K_TAB, self.SH_TAB, self.L_TAB = K_TAB, SH_TAB, L_TAB
        self._static = self._build_static_tuple()

        if self._gpu_backend == "metal":
            self._m_ptbl, self._m_ptbl_offs = self._gp_metal.pack_param_tables(
                self.PI, self.K_TAB, self.SH_TAB, self.L_TAB, self.T_BREAK, self.THIN_THR
            )
            self._gp_metal.update_params_ptbl(self._m_prm_view, self._m_ptbl_offs, self.K, self.M)
            self._m_run_cache = None
            if self.n > 0:
                _, _, k_recalc, k_export = self._gp_metal.metal_kernels(
                    self.vflags, gs.BUD, gs.JMAX, compact=int(self._m_compact),
                    gm=self.gm, has_tv=int(self.has_tv),
                )
                blocks = (self.n + self.tpb - 1) // self.tpb
                if self._m_compact:
                    exp_blocks = (self.n * 32 + 127) // 128
                    self._metal.dispatch_batch([
                        {"pipe": k_recalc.pipeline(), "blocks": blocks, "tpb": self.tpb,
                         "arrays": (self._m_cstate, self._m_tbl, self._m_prm, self._m_ptbl)},
                        {"pipe": k_export.pipeline(), "blocks": exp_blocks, "tpb": 128,
                         "arrays": (self._m_cstate, self._m_state, self._m_prm)},
                    ], single_encoder=True)
                else:
                    k_recalc[blocks, self.tpb](
                        self._m_state, self._m_tbl, self._m_prm, self._m_ptbl
                    )
            return

        if self._gpu_backend == "cuda":
            self._upload_cuda_ptables()
            if self.n > 0:
                _, k_recalc = gs.gpu_kernels(self.vflags, params=1, has_tv=int(self.has_tv))
                d = self._d
                blocks = (self.n + self.tpb - 1) // self.tpb
                k_recalc[blocks, self.tpb](
                    d["EV"], self._dPI,
                    d["NIMG"], d["DD"], d["CUM"],
                    I64(self.gm.P), I64(self.gm.R), I64(self.gm.NB),
                    self._dstatic_by_name["r_pat"], self._dstatic_by_name["r_kind"],
                    self._dstatic_by_name["r_K"], self._dstatic_by_name["r_sh"], self._dstatic_by_name["r_L"],
                )
                self._cuda.synchronize()
                d["EV"].copy_to_host(self.EV)
                d["CUM"].copy_to_host(self.CUM)
            return

        _, _, cpu_recalc = gs.cpu_kernels(self.vflags, params=1, has_tv=int(self.has_tv))
        cpu_recalc(
            self.EV, self.PI,
            self.NIMG, self.DD, self.CUM,
            I64(self.gm.P), I64(self.gm.R), I64(self.gm.NB),
            self.gm.tab["r_pat"], self.gm.tab["r_kind"],
            self.K_TAB.reshape(-1), self.SH_TAB.reshape(-1), self.L_TAB.reshape(-1),
        )

    def _eval_continuous_rates(self, t_val: float) -> np.ndarray:
        """Evaluate `ContinuousSchedule.rate_fn(t_val)` and strictly check `0 <= k <= B_raw` for every `(pi, r)`."""
        raw = self.schedule.rate_fn(float(t_val))
        rows = normalize_rate_table(self.gm, raw, cache=self._xml_cache)
        if rows.shape[0] == 1 and self.K > 1:
            rows = np.broadcast_to(rows, (self.K, self.gm.R))
        elif rows.shape[0] != self.K:
            raise ValueError(
                "ContinuousSchedule.rate_fn(%.17g) returned K=%d parameter sets, expected 1 or %d"
                % (t_val, rows.shape[0], self.K)
            )
        if (rows > self.B_raw).any():
            bad = np.argwhere(rows > self.B_raw)[0]
            p_i, r_i = int(bad[0]), int(bad[1])
            raise ValueError(
                "ContinuousSchedule.rate_fn(%.17g) = %.17g exceeded declared majorant B=%.17g "
                "at (param=%d, rule=%d %s); increase majorant"
                % (t_val, float(rows[p_i, r_i]), float(self.B_raw[p_i, r_i]),
                   p_i, r_i, self.gm.rule_names[r_i])
            )
        return rows

    def _run_continuous_chunk(self, h: float, t0_sim: float) -> None:
        """Advance all walkers by `h` under exact continuous-time Lewis-Shedler thinning."""
        # Validate boundaries t0 and t0 + h so zero-majorant active rules are caught even with 0 proposals
        self._eval_continuous_rates(t0_sim)
        self._eval_continuous_rates(t0_sim + h)
        if self.n == 0 or h == 0.0:
            return

        propose_one, commit_one = _cpu_continuous_kernels(self.vflags)
        st_args = self._st()
        R_i64 = I64(self.gm.R)
        NB_i64 = I64(self.gm.NB)
        tau_t = T(h)
        t0_t = T(t0_sim)

        for i in range(self.n):
            if self.EV[i] < 0:
                continue
            pi = int(self.PI[i])
            s = U(self.S[i])
            t = T(0.0)
            ev = 0
            mx = UZERO
            nulls = 0
            draws = 0
            fl = 0
            while True:
                status, s_raw, t, tot_raw, r = propose_one(i, s, t, tau_t, self.CUM, R_i64, NB_i64, self.invs)
                s = U(s_raw)
                tot = U(tot_raw)
                if tot > mx:
                    mx = tot
                if status == 0:
                    break
                if status < 0:
                    fl = int(status)
                    break
                t_cand = float(t0_t + t)
                rates = self._eval_continuous_rates(t_cand)
                k_cand = float(rates[pi, int(r)])
                b_maj = float(self.B_raw[pi, int(r)])
                thr = _ratio_to_thin_thr(k_cand, b_maj)
                accepted = True
                if thr == UZERO:
                    accepted = False
                elif thr != PNONE:
                    s = U((int(s) + int(GAMMA)) & (TWO64 - 1))
                    if _mix(s) >= thr:
                        accepted = False
                if not accepted:
                    nulls += 1
                    continue
                code, s_raw, dr = commit_one(i, s, I64(r), self.PI, *st_args, *self._dims, *self._static)
                s = U(s_raw)
                draws += int(dr)
                if code < 0:
                    fl = int(code)
                    break
                ev += 1
                if code == gs.C_NULL:
                    nulls += 1
            self.S[i] = s
            if fl < 0:
                self.EV[i] = fl
            else:
                self.EV[i] += ev
            if mx > self.MX[i]:
                self.MX[i] = mx
            self.NUL[i] += nulls
            self.DRW[i] += draws

    def run(self, tau, chunks: int = 1):
        """Advance every walker by `tau` (in `chunks` launches of `tau / chunks` each)."""
        from ezgillespz._inputs import segment_args
        segment_args(None, 0, tau, chunks)
        chunks = int(chunks)
        h = float(tau) / chunks

        if self.has_tv and float(self.t) < float(self.T_BREAK[0]):
            raise ValueError(
                "current simulation time t=%.17g is before schedule start breakpoint T_BREAK[0]=%.17g"
                % (float(self.t), float(self.T_BREAK[0]))
            )

        if self.is_continuous:
            for _ in range(chunks):
                t0_sim = float(self.t)
                t0_wall = time.perf_counter()
                self._run_continuous_chunk(h, t0_sim)
                self.kernel_seconds += time.perf_counter() - t0_wall
                self.t += h
            return

        if self._gpu_backend == "metal":
            t0_wall = time.perf_counter()
            if self.n > 0 and chunks > 0:
                lanes = self._gp_metal.choose_lanes(self.vflags, self.n, self.gm.NM)
                rkey = (lanes, gs.BUD, gs.JMAX, self._m_compact, int(self.has_tv))
                rc = self._m_run_cache
                if rc is None or rc[0] != rkey:
                    blocks = (self.n * lanes + self.tpb - 1) // self.tpb
                    _, k_walk, _, k_export = self._gp_metal.metal_kernels(
                        self.vflags, gs.BUD, gs.JMAX, compact=int(self._m_compact),
                        gm=self.gm, lanes=lanes, has_tv=int(self.has_tv),
                    )
                    walk_pipe = k_walk.pipeline()
                    self._validate_metal_tpb(walk_pipe)
                    exp_blocks = (self.n * 32 + 127) // 128 if self._m_compact else 0
                    exp_pipe = k_export.pipeline() if self._m_compact else None
                    rc = (rkey, blocks, walk_pipe, exp_pipe, exp_blocks)
                    self._m_run_cache = rc
                _, blocks, walk_pipe, exp_pipe, exp_blocks = rc
                st_buf = self._m_cstate if self._m_compact else self._m_state

                if not self.has_tv or chunks == 1:
                    self._gp_metal.update_params_tau_t0(self._m_prm_view, h, float(self.t))
                    ops = [
                        {"pipe": walk_pipe, "blocks": blocks, "tpb": self.tpb,
                         "arrays": (st_buf, self._m_tbl, self._m_prm, self._m_ptbl), "repeat": chunks},
                    ]
                    if self._m_compact:
                        ops.append(
                            {"pipe": exp_pipe, "blocks": exp_blocks, "tpb": 128,
                             "arrays": (self._m_cstate, self._m_state, self._m_prm)}
                        )
                    gs_sec = self._metal.dispatch_batch(ops, single_encoder=True)
                    if gs_sec is not None:
                        self.gpu_seconds += gs_sec
                    for _ in range(chunks):
                        self.t += h
                else:
                    # Update t0_bits identically to CPU/CUDA (`t0 = self.t; self.t += h`) per chunk
                    for c in range(chunks):
                        self._gp_metal.update_params_tau_t0(self._m_prm_view, h, float(self.t))
                        ops = [
                            {"pipe": walk_pipe, "blocks": blocks, "tpb": self.tpb,
                             "arrays": (st_buf, self._m_tbl, self._m_prm, self._m_ptbl)},
                        ]
                        if self._m_compact and c == chunks - 1:
                            ops.append(
                                {"pipe": exp_pipe, "blocks": exp_blocks, "tpb": 128,
                                 "arrays": (self._m_cstate, self._m_state, self._m_prm)}
                            )
                        gs_sec = self._metal.dispatch_batch(ops, single_encoder=True)
                        if gs_sec is not None:
                            self.gpu_seconds += gs_sec
                        self.t += h
            else:
                for _ in range(chunks):
                    self.t += h
            self.kernel_seconds += time.perf_counter() - t0_wall
            return

        thr_flat = self.THIN_THR.reshape(-1)
        for _ in range(chunks):
            t0_sim = T(self.t)
            t0_wall = time.perf_counter()
            if self._gpu_backend is None:
                cpu_walk, _, _ = gs.cpu_kernels(self.vflags, params=1, has_tv=int(self.has_tv))
                if self.has_tv:
                    cpu_walk(
                        self.S, self.EV, self.MX, self.NUL, self.DRW, T(h),
                        t0_sim, self.T_BREAK, thr_flat, I64(self.M), self.PI,
                        *self._st(), *self._dims, *self._static,
                    )
                else:
                    cpu_walk(
                        self.S, self.EV, self.MX, self.NUL, self.DRW, T(h),
                        self.PI, *self._st(), *self._dims, *self._static,
                    )
            else:
                if self.n > 0:
                    k_walk, _ = gs.gpu_kernels(self.vflags, params=1, has_tv=int(self.has_tv))
                    d = self._d
                    blocks = (self.n + self.tpb - 1) // self.tpb
                    st_dev = [d[x.strip()] for x in gs.STATE.split(",")]
                    if self.has_tv:
                        k_walk[blocks, self.tpb](
                            d["S"], d["EV"], d["MX"], d["NUL"], d["DRW"], T(h),
                            t0_sim, self._dT_BREAK, self._dTHIN_THR, I64(self.M), self._dPI,
                            *st_dev, *self._dims, *self._dstatic,
                        )
                    else:
                        k_walk[blocks, self.tpb](
                            d["S"], d["EV"], d["MX"], d["NUL"], d["DRW"], T(h),
                            self._dPI, *st_dev, *self._dims, *self._dstatic,
                        )
                    self._cuda.synchronize()
            self.kernel_seconds += time.perf_counter() - t0_wall
            self.t += h

        if self._gpu_backend == "cuda":
            for k in self.state_names():
                self._d[k].copy_to_host(getattr(self, k))

    # .................................................................... reads (matching gstore.Engine)
    def _st(self):
        return [getattr(self, k.strip()) for k in gs.STATE.split(",")]

    def state_names(self):
        return ("S", "EV", "MX", "NUL", "DRW") + tuple(x.strip() for x in gs.STATE.split(","))

    def semantic_names(self, labels=True):
        return tuple(x.strip() for x in (gs.SEMANTIC if labels else gs.SEMANTIC_NOLABEL).split(","))

    def images(self, w, p):
        o = self.gm.p_off_list[p]
        return self.IMG[w, o:o + int(self.NIMG[w, p])]

    def labels(self, w=0):
        lab = self.CX[w].astype(np.int64).copy()
        if self.vflags[2]:
            up = self.UPS[w].astype(np.int64)
            for _ in range(64):
                nxt = up[lab]
                if np.array_equal(nxt, lab):
                    break
                lab = nxt
        return lab

    def sizes(self, w=0):
        return np.bincount(self.labels(w), minlength=self.gm.NM)

    def _cs(self):
        if not self.vflags[2]:
            return self.CS
        return np.stack([self.sizes(w) for w in range(self.n)])

    def flags(self) -> int:
        return int((self.EV < 0).sum())

    def bonds(self) -> np.ndarray:
        return (self.PR >= 0).sum(axis=1) // 2

    def complexes(self) -> np.ndarray:
        return (self._cs() > 0).sum(axis=1)

    def largest(self) -> np.ndarray:
        return self._cs().max(axis=1)

    def null_events(self) -> np.ndarray:
        return self.NUL.copy()

    def events(self) -> np.ndarray:
        return self.EV.copy()

    def current_time(self) -> float:
        return float(self.t)

    def size_hist(self, smax: int) -> np.ndarray:
        out = np.zeros((self.n, smax + 1), I64)
        cs = self._cs()
        for w in range(self.n):
            c = cs[w][cs[w] > 0]
            out[w, :smax] = np.bincount(np.minimum(c, smax + 1), minlength=smax + 2)[1:smax + 1]
            out[w, smax] = int((c > smax).sum())
        return out


class GStoreTimevarEngine(GStoreParamEngine):
    """Convenience subclass of `GStoreParamEngine` with `schedule` as the second positional argument.
    `n` defaults to `len(pi)`, or to 1 without `pi`."""

    def __init__(
        self,
        gm: gs.GStoreModel,
        schedule: PiecewiseSchedule | ContinuousSchedule,
        n=None,
        *,
        rate_table=None,
        pi=None,
        seed: int = 1,
        device: str = "auto",
        tpb=None,
        variant=None,
        bits=None,
        rate_bound=None,
        t0: float = 0.0,
    ):
        if n is None and pi is None:
            n = 1
        super().__init__(
            gm,
            rate_table=rate_table,
            pi=pi,
            n=n,
            seed=seed,
            device=device,
            tpb=tpb,
            variant=variant,
            schedule=schedule,
            bits=bits,
            rate_bound=rate_bound,
            t0=t0,
        )
