"""Exact online Dynamic Influence Networks (DIN) on `ezgillespz.nf.lazy_model.LazyRuleModel`.

Instruments the compiled Numba `LazyCpuEngine` (`rules="incr", species="scan"`) walk kernel
directly so trajectories are **bit-identical** to `LazyCpuEngine` (same SplitMix64 RNG, same
exact integer `-ln` clock, same exact fixed-point integer propensities, and same on-demand
dictionary fills) while accumulating online DIN matrices across arbitrary `LazyRuleModel`
models (including synthesis, degradation, multi-molecule patterns, and functional rate laws).

Reference (DIN after Forbes et al. 2018):
    Forbes, A. G., Burks, A., Lee, K., Li, X., Boutillier, P., Krivine, J., & Fontana, W.
    (2018). "Dynamic Influence Networks for Rule-Based Models."
    *IEEE Transactions on Visualization and Computer Graphics*, 24(1), 184–194
    (arXiv:1711.00967).

Only ``"relative"`` is the paper's measure; ``"flux"`` and ``"bounded"`` are this module's own variants. The paper's
other published form, the probability DIN (pDIN: the change in a rule's firing probability a_s / sum a), is not
implemented. The paper averages each contribution over the firings of the source rule inside a time window
[t, t + tau] (it divides by #r). Here each run accumulates from its start to ``tau`` and returns ``din_mean`` divided by
the source rule's firings (``N_FIRED``), so it is that average over the one window [0, tau].

Supported measures (`measure` parameter):
  - ``"relative"`` (default; the paper's activity DIN, aDIN, per-event contribution):
      Accumulates ``(a_post - a_pre) / a_pre`` when ``a_pre > 0``, and tracks zero-to-positive
      activations explicitly in ``N_ACTIVATE[w, r1, r2]``.
  - ``"flux"`` (this module's variant, not in the paper: the unnormalised change):
      Accumulates exact physical propensity change ``a_post - a_pre`` (in s^-1).
  - ``"bounded"`` (this module's symmetric bounded variant, not in the paper):
      Accumulates ``(a_post - a_pre) / max(a_pre, a_post)`` in ``[-1, +1]``.
"""

from __future__ import annotations

import math
import time

import numpy as np

from ezgillespz.nf import kcache as _kcache
from ezgillespz.nf import lazy_model as _lm_mod
from ezgillespz.nf import rule_kernel as _rk
from ezgillespz.network import seeds_for

I64 = np.int64
I32 = np.int32

MEASURES = {"relative": 0, "flux": 1, "bounded": 2}

_LAZY_DIN_COMPILED: dict = {}


def _build_lazy_din_kernels(lm, hc: int):
    """Compile instrumented `(run_init, run_walk_din)` directly from `rule_kernel.module_text`."""
    base_txt = _rk.module_text("cpu", lm, "incr", "scan", 5, "net", "lean", hc, "aos", True, False)
    key = ("lazy_din", base_txt)
    if key in _LAZY_DIN_COMPILED:
        return _LAZY_DIN_COMPILED[key]

    txt = base_txt

    # 1. Extend `walk(` signature
    old_wdef = "def walk(i, SID, XC, SLOT, M, D, CUM, BM, s, n, tau, CNT, do_count, C, R, W, invs, hmask,"
    new_wdef = (
        "def walk(i, SID, XC, SLOT, M, D, CUM, BM, s, n, tau, CNT, do_count, C, R, W, invs, hmask, "
        "din_mode, PRE, N_FIRED, N_ACTIVATE, DIN, DIN_ABS,"
    )
    assert old_wdef in txt, "walk signature anchor not found in rule_kernel incr module_text"
    txt = txt.replace(old_wdef, new_wdef, 1)

    # 2. Snapshot pre-firing CUM[i, 0..R-1] right before pattern-sum updates
    old_snap = "        for e2 in range(dm_ptr[U(j)], dm_ptr[U(j + 1)]):"
    new_snap = (
        "        for q_din in range(R):\n"
        "            PRE[U(i), U(q_din)] = CUM[U(i), U(q_din)]\n"
        "        for e2 in range(dm_ptr[U(j)], dm_ptr[U(j + 1)]):"
    )
    assert old_snap in txt, "dm_ptr snapshot anchor not found in rule_kernel incr module_text"
    txt = txt.replace(old_snap, new_snap, 1)

    # 3. Accumulate DIN right after CUM updates, right before `ev += 1`
    old_ev = "        ev += 1\n        if eb > 0 and ev >= eb:"
    new_ev = (
        "        N_FIRED[i, r] = N_FIRED[i, r] + I64(1)\n"
        "        for r2 in range(R):\n"
        "            pre_u = PRE[U(i), U(r2)]\n"
        "            post_u = CUM[U(i), U(r2)]\n"
        "            if post_u != pre_u:\n"
        "                if pre_u == UZERO:\n"
        "                    N_ACTIVATE[i, r, r2] = N_ACTIVATE[i, r, r2] + I64(1)\n"
        "                a_pre = T(pre_u)\n"
        "                a_post = T(post_u)\n"
        "                da = a_post - a_pre\n"
        "                if din_mode == I64(0):\n"
        "                    if pre_u != UZERO:\n"
        "                        rel = da / a_pre\n"
        "                        DIN[i, r, r2] = DIN[i, r, r2] + rel\n"
        "                        abs_rel = rel if post_u > pre_u else -rel\n"
        "                        DIN_ABS[i, r, r2] = DIN_ABS[i, r, r2] + abs_rel\n"
        "                elif din_mode == I64(1):\n"
        "                    DIN[i, r, r2] = DIN[i, r, r2] + da\n"
        "                    abs_da = da if post_u > pre_u else -da\n"
        "                    DIN_ABS[i, r, r2] = DIN_ABS[i, r, r2] + abs_da\n"
        "                else:\n"
        "                    denom = a_post if post_u > pre_u else a_pre\n"
        "                    rel = da / denom\n"
        "                    DIN[i, r, r2] = DIN[i, r, r2] + rel\n"
        "                    abs_rel = rel if post_u > pre_u else -rel\n"
        "                    DIN_ABS[i, r, r2] = DIN_ABS[i, r, r2] + abs_rel\n"
        "        ev += 1\n"
        "        if eb > 0 and ev >= eb:"
    )
    assert old_ev in txt, "ev += 1 anchor not found in rule_kernel incr module_text"
    txt = txt.replace(old_ev, new_ev, 1)

    # 4. Extend `run_walk(` signature and call to `walk(`
    old_rdef = "def run_walk(SID, XC, SLOT, M, D, CUM, BM, N, S, EV, MX, TAU, KM, MF, CH, CNT, do_count, C, R, W, invs, hmask, "
    new_rdef = (
        "def run_walk(SID, XC, SLOT, M, D, CUM, BM, N, S, EV, MX, TAU, KM, MF, CH, CNT, do_count, C, R, W, invs, hmask, "
        "din_mode, PRE, N_FIRED, N_ACTIVATE, DIN, DIN_ABS, "
    )
    assert old_rdef in txt, "run_walk signature anchor not found"
    txt = txt.replace(old_rdef, new_rdef, 1)

    old_wcall = "walk(i, SID, XC, SLOT, M, D, CUM, BM, S[i], N[i], ti, CNT, do_count, C, R, W, invs, hmask, "
    new_wcall = (
        "walk(i, SID, XC, SLOT, M, D, CUM, BM, S[i], N[i], ti, CNT, do_count, C, R, W, invs, hmask, "
        "din_mode, PRE, N_FIRED, N_ACTIVATE, DIN, DIN_ABS, "
    )
    assert old_wcall in txt, "walk call anchor not found in run_walk"
    txt = txt.replace(old_wcall, new_wcall, 1)

    fn = getattr(lm, "fn", None) is not None
    mod = _kcache.module(txt, f"cpu_incr_scan_din{'_fn' if fn else ''}")
    pair = (mod.run_init, mod.run_walk)
    _LAZY_DIN_COMPILED[key] = pair
    return pair


def _normalize_din(arr: np.ndarray, n_fired: np.ndarray, normalize: str, scale: float = 1.0) -> np.ndarray:
    scaled = np.array(arr, dtype=np.float64, copy=True)
    if scale != 1.0:
        scaled *= scale
    if normalize == "none":
        return scaled
    if normalize == "hits":
        denom = n_fired.astype(np.float64)[:, :, None]
        out = np.zeros_like(scaled, dtype=np.float64)
        np.divide(scaled, denom, out=out, where=denom > 0.0)
        return out
    if normalize == "events":
        tot = n_fired.sum(axis=1, dtype=np.int64).astype(np.float64)[:, None, None]
        out = np.zeros_like(scaled, dtype=np.float64)
        np.divide(scaled, tot, out=out, where=tot > 0.0)
        return out
    raise ValueError(f"unknown normalize={normalize!r}; expected 'hits', 'events', or 'none'")


class LazyDinEngine:
    """Exact compiled CPU `LazyCpuEngine` with online Dynamic Influence Network (DIN) recording.

    Trajectories are bit-identical to `ezgillespz.nf.lazy_model.LazyCpuEngine(lm, C, rules="incr", species="scan")`
    for identical seeds, `tau`, and `chunks`.
    """

    def __init__(self, lm, C: int = 256, measure: str = "relative"):
        if measure not in MEASURES:
            raise ValueError(f"measure {measure!r}: one of {', '.join(sorted(MEASURES))}")
        self.lm = lm
        self.C = int(C)
        self.measure = measure
        self._mode = I64(MEASURES[measure])
        self.hc = 1 << max(4, int(math.ceil(math.log2(2 * self.C))))
        self._init, self._walk = _build_lazy_din_kernels(lm, self.hc)

    def start(self, n: int):
        """Return initial slot tables `(SID, XC, N)` for `n` walkers in the seed state."""
        x0 = self.lm.x0
        ids = sorted(x0, key=lambda s: -x0[s])
        if len(ids) > self.C:
            raise ValueError(f"{len(ids)} seed species do not fit C={self.C} slots")
        SID = np.zeros((n, self.C), I32)
        XC = np.zeros((n, self.C), np.uint32)
        SID[:, :len(ids)] = ids
        XC[:, :len(ids)] = [x0[s] for s in ids]
        return SID, XC, np.full(n, len(ids), I32)

    def segment(
        self,
        SID: np.ndarray,
        XC: np.ndarray,
        N: np.ndarray,
        seed: int,
        tau: float,
        chunks: int = 1,
        budget: int = 0,
    ) -> dict:
        """Run one exact segment of length `tau`, returning states plus DIN matrices."""
        _lm_mod._segment_checks(tau, chunks, budget)
        lm, C = self.lm, self.C
        SID = np.array(SID, I32, order="C")
        XC = np.array(XC, np.uint32, order="C")
        N = np.array(N, I32)
        _rk._sort_slots(SID, XC, N)
        n = len(N)
        SLOT = np.empty((n, self.hc), np.uint16)
        S = seeds_for(n, seed)
        EV = np.zeros(n, np.int64)
        MX = np.zeros(n, np.uint64)
        TAU = np.full(n, float(tau))
        KM = np.zeros(n, np.uint64)
        MF = np.zeros(n, np.int8)
        CN = np.zeros((1, 1), np.int32)
        CH = float(tau) / chunks * (1 + 1e-12)
        W = 1

        def setup():
            st = lm.static()
            R = lm.R
            M = np.empty((n, lm.P), np.int64)
            D = np.empty((n, R), np.int64)
            CUM = np.empty((n, max(_rk.cum_columns("incr", R), 1)), np.uint64)
            BM = np.zeros((1, 1), np.uint64)
            self._init(SID, XC, SLOT, M, D, BM, N, lm.ns, lm.P, R, W, 0, *st[6:12])
            pc = lm.fn_tables()
            return M, D, CUM, BM, pc, lm.shape_version

        M, D, CUM, BM, pc, shape_ver = setup()
        R = lm.R
        PRE = np.zeros((n, max(R, 1)), np.uint64)
        N_FIRED = np.zeros((n, R), I64)
        N_ACTIVATE = np.zeros((n, R, R), I64)
        DIN = np.zeros((n, R, R), np.float64)
        DIN_ABS = np.zeros((n, R, R), np.float64)

        t_kernel = 0.0
        dc = int(budget) << 1
        invs32 = np.float32(2.0 ** -lm.scale_bits)
        while True:
            st = lm.static()
            t0 = time.perf_counter()
            self._walk(
                SID, XC, SLOT, M, D, CUM, BM, N, S, EV, MX, TAU, KM, MF,
                CH, CN, dc, C, lm.R, W, invs32, len(st[12]) - 1,
                self._mode, PRE, N_FIRED, N_ACTIVATE, DIN, DIN_ABS,
                *st, *pc,
            )
            t_kernel += time.perf_counter() - t0
            flag = _rk.flag_of(EV)
            if flag is not None:
                break
            missed = MF == 1
            if missed.any():
                lm.fill(np.unique(KM[missed]))
                if lm.shape_version != shape_ver:
                    old_R = R
                    M, D, CUM, BM, pc, shape_ver = setup()
                    R = lm.R
                    if R != old_R:
                        PRE = np.zeros((n, max(R, 1)), np.uint64)
                        nf_new = np.zeros((n, R), I64)
                        nf_new[:, :old_R] = N_FIRED
                        N_FIRED = nf_new
                        na_new = np.zeros((n, R, R), I64)
                        na_new[:, :old_R, :old_R] = N_ACTIVATE
                        N_ACTIVATE = na_new
                        d_new = np.zeros((n, R, R), np.float64)
                        d_new[:, :old_R, :old_R] = DIN
                        DIN = d_new
                        da_new = np.zeros((n, R, R), np.float64)
                        da_new[:, :old_R, :old_R] = DIN_ABS
                        DIN_ABS = da_new
                continue
            if not ((EV >= 0) & (TAU > 0.0)).any():
                break

        scale = float(2.0 ** -lm.scale_bits) if self.measure == "flux" else 1.0
        din_hits = _normalize_din(DIN, N_FIRED, "hits", scale=scale)
        din_abs_hits = _normalize_din(DIN_ABS, N_FIRED, "hits", scale=scale)
        return {
            "SID": SID,
            "CNT": XC,
            "N": N,
            "events": EV,
            "max_total": MX,
            "flag": _rk.flag_of(EV),
            "N_FIRED": N_FIRED,
            "N_ACTIVATE": N_ACTIVATE,
            "DIN": DIN * scale,
            "DIN_ABS": DIN_ABS * scale,
            "din_mean": din_hits.mean(axis=0) if n > 0 else np.zeros((R, R), np.float64),
            "din_se": (din_hits.std(axis=0, ddof=1) / np.sqrt(float(n))) if n > 1 else np.zeros((R, R), np.float64),
            "din_abs_mean": din_abs_hits.mean(axis=0) if n > 0 else np.zeros((R, R), np.float64),
            "rule_names": list(lm.rule_names),
            "seconds": t_kernel,
        }
