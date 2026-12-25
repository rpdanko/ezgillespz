"""
Per-walker parameter sets for the compact species-centred kernel: every walker simulates the same network with its own
rate constants, in one launch.

Why. Likelihood-free inference (ABC-SMC, NPE, synthetic likelihood), parameter sweeps, and extrinsic cell-to-cell
heterogeneity run thousands of parameter vectors side by side. ``codegen_params.py`` does this for small networks by
baking the network into register variables, which spills registers and stalls compilation on larger networks
(100-5,000 species) where ``compact_kernel.py`` is the right engine. Here each walker carries an index ``PI[walker]``
into a fixed-point rate table ``KT[n_sets, nr]`` at a shared ``scale_bits``.

Layout 1 (per-set pre-expanded rate tables). The structural topology of the compact kernel (``su_ptr``, ``op``,
``ru_owner``, ``rc_owner``, bitmaps, stoichiometry, observables) stays 1-D/model-level and independent of ``KT``.
The 11 rate-dependent tables (``Zc``, ``Uc``, ``Hc``, ``su_K``, ``sh_K``, ``pK``, ``rK``, ``zK``, ``ru_delta``,
``rc_delta``, ``grp_K``) are pre-expanded along a leading parameter-set axis ``p in 0..n_sets-1``. Inside ``init5_cp``
and ``walk5_cp`` every rate lookup reads ``table[pi, idx]`` (zero extra indirection in the hot loop, bit-for-bit
identical arithmetic to ``compact_kernel.py``). Use ``table_bytes(model, n_sets)`` to size ``n_sets`` per batch within
host/GPU memory.

Exactness and identity. For any row ``p`` of ``KT``, every walker with ``PI[i] == p`` produces the exact same
trajectory bit-for-bit as ``compact_kernel`` built with ``model.rates = rates_per_set[p]`` at the same ``scale_bits``
and ``seed`` (CPU and GPU). Constant-rate reactions vary per set; functional rate expressions remain model-level
(matching ``codegen_params.py``).

Use:
    from ezgillespz import compact_params as ckp
    KT = ckp.scale_for(model, rates_per_set, tau)    # (n_sets, nr) uint64 at shared scale_bits
    nbytes = ckp.table_bytes(model, len(KT))         # Layout 1 host/device table bytes
    eng = ckp.CpuEngineCP(model, KT)                 # or ckp.GpuEngineCP(model, KT)
    out = eng.segment(X, PI, seed, tau)              # PI: (n_walkers,) int32 in [0, n_sets)
"""
import ast
import math
import time

import numba as nb
import numpy as np

from . import _inputs
from . import compact_kernel as ck
from . import network as nbm
from .species_kernel import (
    BADSEL,
    CMAX,
    COUNTOVER,
    F,
    GAMMA,
    LIMIT,
    OVERFLOW,
    S40,
    T,
    U,
    U1,
    UZERO,
    Layout3,
    _mix,
    _mulhi,
    _nlog,
    _popc,
    _Unsigned,
    cpu_intrinsics,
    make_nlog_clz,
    parallel_chunks,
    seeds_for,
)

I32 = np.int32
I64 = np.int64
U64 = np.uint64

BLK = ck.BLK
DIRECT = ck.DIRECT
FLIM = ck.FLIM
OVERCAP = ck.OVERCAP
AUTO_CORE_SLOTS = ck.AUTO_CORE_SLOTS
STATE = ck.STATE
LAYOUTS = ck.LAYOUTS
CapacityError = ck.CapacityError
flag_of = ck.flag_of
capacity_for = ck.capacity_for
fval_source = ck.fval_source
make_fval = ck.make_fval

_RATE_NAMES = (
    "Zc", "Uc", "Hc", "su_K", "sh_K", "pK", "rK", "zK", "ru_delta", "rc_delta", "grp_K",
)
_STRUCT_NAMES = (
    "su_ptr", "su_q", "sh_ptr", "sh_q", "op", "prs", "rq", "os_b", "os_r", "ow_m", "ow_r",
    "zq", "gq", "sg_ptr", "sg_idx", "rp", "ri", "sp", "si", "sv",
    "op_partner", "gc_one", "ru_ptr", "ru_owner", "rc_ptr", "rc_owner", "rc_odv",
)
_EXTRA_NAMES = (
    "so_ptr", "so_idx", "so_w", "ggrp", "gp_ptr", "gp_idx", "grp_fn", "sf_ptr", "sf_idx",
    "FT", "ft_off", "ft_len", "ft_obs", "ft_len2", "ft_obs2", "rnet",
)


# ----------------------------------------------------------------------------- rate table & scale helpers
def _validate_rates(model, rates_per_set):
    """Validate (n_sets, nr) float64 rate array: shape, finite >= 0, and 0 on functional-rate columns."""
    R = np.atleast_2d(np.asarray(rates_per_set, dtype=np.float64))
    if R.ndim != 2 or R.shape[1] != model.nr:
        raise ValueError("rate table has %s columns, the network %d reactions" % (
            R.shape[1] if R.ndim >= 2 else R.shape, model.nr))
    if R.shape[0] < 1:
        raise ValueError("rate table must have at least one parameter set")
    if not (np.isfinite(R) & (R >= 0.0)).all():
        raise ValueError("rate table: every rate constant must be finite and >= 0")
    if getattr(model, "has_functions", False):
        rfun = np.asarray(model.rfun)
        if (R[:, rfun >= 0] != 0.0).any():
            raise ValueError(
                "rate table: functional-rate reactions are model-level and must be 0 in rates_per_set"
            )
    return R


_LIMIT = 1 << 62


def _zero_order(model):
    """Reactions with no reactants: their constants are part of the total rate in every state."""
    return np.array([not model.reactants[j] for j in range(model.nr)], dtype=bool)


def _check_limits(model, K):
    """The kernels' limits on every row of a fixed-point table K (n_sets, nr), as network.set_scale applies them to
    one rate vector: each constant below 2^62, and the zero-order constants' sum below 2^62 (sweep 1 Dec K7)."""
    K = np.asarray(K)
    big = np.argwhere(K >= (2.0 ** 62 if K.dtype.kind == "f" else _LIMIT))
    if len(big):
        p, j = (int(v) for v in big[0])
        raise OverflowError("rate table row %d: the constant of reaction %d (%s) is at or above 2^62 on scale 2^%s, the "
                            "kernels' limit on the total rate: use a coarser scale (fewer bits)"
                            % (p, j + 1, model.reaction_text(j), getattr(model, "scale_bits", "?")))
    z0 = np.flatnonzero(_zero_order(model))
    if len(z0):
        for p in range(K.shape[0]):
            if sum(int(K[p, j]) for j in z0) >= _LIMIT:
                raise OverflowError("rate table row %d: the sum of the %d zero-order constants is at or above 2^62 on "
                                    "scale 2^%s, the kernels' limit on the total rate: use a coarser scale (fewer bits)"
                                    % (p, len(z0), getattr(model, "scale_bits", "?")))


def _check_row_rounding(model, R, K, rounding=None):
    """Flag the worst rounded constant over all rows as network.set_scale does for one vector (KNOWN_ISSUES #34): a
    RateRoundingWarning, or RateRoundingError under the model's rounding = "raise". The table is unchanged."""
    mode = rounding or getattr(model, "rounding", "warn")
    if mode not in ("warn", "raise", "ignore"):
        raise ValueError("rounding: 'warn', 'raise' or 'ignore'")
    tol = nbm.RATE_TOL if getattr(model, "rate_tol", None) is None else float(model.rate_tol)
    nz = R > 0.0
    if mode == "ignore" or not nz.any():
        return
    E = np.zeros_like(R)
    E[nz] = K[nz] / 2.0 ** model.scale_bits / R[nz] - 1.0
    p, j = np.unravel_index(int(np.argmax(np.abs(E))), E.shape)
    err = float(E[p, j])
    if not abs(err) > tol:
        return
    msg = ("rate table row %d: fixed-point scale 2^%d rounds the constant of reaction %d (%s), k = %.10g, to %d / 2^%d: "
           "relative error %+.3e (rate_tol %.0e). Every kernel simulates the rounded constant, exactly and identically "
           "on GPU and CPU. A finer scale (less headroom; each bit halves the error) or constants exact in binary avoid it"
           % (p, model.scale_bits, j + 1, model.reaction_text(j), R[p, j], int(K[p, j]), model.scale_bits, err, tol))
    if mode == "raise":
        raise nbm.RateRoundingError(msg)
    import warnings
    warnings.warn(msg, nbm.RateRoundingWarning, stacklevel=3)


def rate_table(model, rates_per_set, rounding=None):
    """Fixed-point rate constants ``(n_sets, nr) uint64`` at ``model.scale_bits`` (call ``model.set_scale`` or
    ``scale_for`` first). Refuses negative/NaN/Inf rates, non-zero functional columns, underflow (``K[R > 0] < 1``),
    a constant at or above 2^62 or zero-order constants summing past 2^62 in any row (OverflowError, as
    ``network.set_scale``), and flags the worst rounded constant over all rows under the model's ``rounding``
    (KNOWN_ISSUES #34)."""
    if getattr(model, "scale_bits", None) is None:
        raise ValueError("set the fixed-point scale first (ezgillespz.prepare, model.set_scale, or compact_params.scale_for)")
    R = _validate_rates(model, rates_per_set)
    K = np.rint(R * 2.0 ** model.scale_bits)
    if (K[R > 0.0] < 1.0).any():
        raise ValueError(
            "fixed-point scale 2^%d cannot hold the smallest rate constant of the table" % model.scale_bits
        )
    _check_limits(model, K)
    K = np.ascontiguousarray(K.astype(U64))
    _check_row_rounding(model, R, K, rounding)
    return K


def scale_for(model, rates_per_set, tau, headroom_bits=6, capacity=None):
    """Choose ``model.scale_bits`` via a compact-kernel CPU pilot on the parameter set with the largest initial total
    rate, and return ``KT = rate_table(model, rates_per_set)`` at that shared scale."""
    _inputs.segment_args(None, model.ns, tau)
    R = _validate_rates(model, rates_per_set)
    cap = _check_capacity(capacity, model.ns)
    saved = model.rates.copy()
    bits = getattr(model, "scale_bits", None)  # keep prior scale so a failing pilot is never hidden by finally
    try:
        best, best_a = 0, -1.0
        for p in range(len(R)):
            model.rates = R[p]
            a = float(model.propensities(model.x0)[0].sum())
            if a > best_a:
                best, best_a = p, a
        model.rates = R[best]
        nbm.choose_scale(model, tau, headroom_bits, lambda m: ck.CpuEngine5(m, cap), rounding="ignore")
        bits = model.scale_bits
        kmax = float(R.max())                         # the pilot capped the scale by its own row's largest constant only
        if kmax > 0:
            bits = min(bits, 61 - int(math.floor(math.log2(kmax))))
        z0 = _zero_order(model)
        while z0.any() and bits > nbm.SCALE_MIN and float(np.rint(R[:, z0] * 2.0 ** bits).sum(axis=1).max()) >= 2.0 ** 62:
            bits -= 1
    finally:
        model.rates = saved
        if bits is not None:
            model.set_scale(bits, rounding="ignore")  # the table's rows are flagged below, not the model's own rates
    return rate_table(model, R)


def _check_capacity(capacity, ns):
    if capacity is None:
        return ck.capacity_for(ns, ns)
    if isinstance(capacity, bool) or int(capacity) != capacity or int(capacity) < 1:
        raise ValueError("capacity must be a whole number >= 1, got %r" % (capacity,))
    return int(capacity)


def _check_kt(KT, model):
    nr = model.nr
    arr = np.asarray(KT)
    if arr.ndim != 2 or arr.shape[1] != nr:
        raise ValueError("rate table must be (parameter sets, %d reactions)" % nr)
    if arr.shape[0] < 1:
        raise ValueError("rate table must have at least one parameter set")
    if arr.dtype.kind not in "iu":
        raise ValueError("rate table KT must hold integer fixed-point constants, got dtype %s" % arr.dtype)
    if arr.dtype.kind == "i" and (arr < 0).any():
        raise ValueError("rate table KT must be non-negative")
    arr = np.ascontiguousarray(arr, U64)
    _check_limits(model, arr)
    return arr


def _check_pi(PI, n, n_sets):
    """Validate per-walker parameter-set indices PI: shape (n,), integer dtype, all in [0, n_sets)."""
    A = np.asarray(PI)
    if A.shape != (n,):
        raise ValueError("PI must have one parameter-set index per walker: shape %s for %d walkers" % (A.shape, n))
    if A.size:
        if A.dtype.kind not in "iu":
            raise ValueError("PI must hold integer parameter-set indices, got dtype %s" % A.dtype)
        if int(A.min()) < 0 or int(A.max()) >= n_sets:
            raise ValueError("a parameter-set index is outside the table")
    return np.ascontiguousarray(A, I32)


# ----------------------------------------------------------------------------- topology & Layout 1 rate expansion
class _ZeroKProxy:
    """Lightweight read-only proxy giving a zero K vector so topology and table_bytes work before set_scale."""

    def __init__(self, model):
        self._m = model
        self.K = np.zeros(model.nr, U64)

    def __getattr__(self, name):
        return getattr(self._m, name)


def _partner_delta_topology(model, L):
    """Build the rate-independent phase-2 partner-update topology for ``model`` and ``L``.

    Unlike single-set ``compact_kernel._reaction_partner_deltas``, every structurally reachable ``(reaction, owner)``
    pair is retained regardless of whether its delta happens to cancel or vanish for a particular parameter vector, so
    one fixed index topology serves every row of ``KT`` (and any future ``set_table(KT2)`` update).
    """
    ns, nr = model.ns, model.nr
    owners = ck._bit_rows(L.PRTB, ns)
    if not np.array_equal(np.array([len(r) for r in owners]), np.diff(np.asarray(L.tp, I64))):
        raise RuntimeError("partner table/layout mismatch")
    partners = ck._bit_rows(L.OWNB, ns)
    if not np.array_equal(np.array([len(r) for r in partners]), np.diff(np.asarray(L.op, I64))):
        raise RuntimeError("owner table/layout mismatch")

    idx_dtype = np.uint16 if ns <= np.iinfo(np.uint16).max else I32
    op_partner = np.concatenate(partners) if len(partners) else np.zeros(0, I64)

    # groups with exactly one reaction (purely structural; if a set's rate is 0, G[slot] == 0 so never selected)
    op, prs = np.asarray(L.op, I64), np.asarray(L.prs, I64)
    nsu, nsh = np.diff(np.asarray(L.su_ptr, I64)), np.diff(np.asarray(L.sh_ptr, I64))
    per_k = np.diff(prs)
    cum = np.concatenate(([0], np.cumsum(per_k)))
    npair = cum[op[1:]] - cum[op[:-1]]
    gc_one = np.full(ns, -1, I32)
    for c in np.nonzero(nsu + nsh + npair == 1)[0]:
        c = int(c)
        if nsu[c]:
            gc_one[c] = int(L.su_q[L.su_ptr[c]])
        elif nsh[c]:
            gc_one[c] = int(L.sh_q[L.sh_ptr[c]])
        else:
            k = int(op[c] + np.nonzero(per_k[op[c]:op[c + 1]])[0][0])
            gc_one[c] = int(L.rq[prs[k]])

    # net stoichiometry change of each species per reaction (last entry wins if repeated, matching compact_kernel)
    sp = np.asarray(model.sp, I64)
    qq = np.repeat(np.arange(nr, dtype=I64), np.diff(sp))
    cc = np.asarray(model.si[:sp[-1]], I64)
    dd = np.asarray(model.sv[:sp[-1]], I64)
    key = qq * ns + cc
    _, first_rev = np.unique(key[::-1], return_index=True)
    keep = np.sort(len(key) - 1 - first_rev)
    qq, cc, dd, key = qq[keep], cc[keep], dd[keep], key[keep]

    tp = np.asarray(L.tp, I64)
    cnt = tp[cc + 1] - tp[cc]
    pos = ck._ragged(tp[cc], cnt)
    owner_flat = np.concatenate(owners) if len(owners) else np.zeros(0, I64)
    tq = np.repeat(qq, cnt)
    to = owner_flat[pos]
    dd_u64 = np.repeat(dd, cnt).astype(U64)
    pair_idx = np.asarray(L.tq, I64)[pos] if len(pos) else np.zeros(0, I64)

    order = np.lexsort((to, tq))
    tq, to = tq[order], to[order]
    dd_u64, pair_idx = dd_u64[order], pair_idx[order]

    if len(tq):
        starts = np.concatenate(([0], np.nonzero((np.diff(tq) != 0) | (np.diff(to) != 0))[0] + 1))
        gq, go = tq[starts], to[starts]
    else:
        starts = np.zeros(0, I64)
        gq = go = np.zeros(0, I64)

    probe = gq * ns + go
    if len(key) and len(probe):
        at = np.minimum(np.searchsorted(key, probe), len(key) - 1)
        od = np.where(key[at] == probe, dd[at], 0)
    else:
        od = np.zeros(len(gq), I64)
    ch = od != 0
    u_sel = ~ch
    c_sel = ch

    uptr = np.concatenate(([0], np.cumsum(np.bincount(gq[u_sel], minlength=nr)))).astype(I32)
    cptr = np.concatenate(([0], np.cumsum(np.bincount(gq[c_sel], minlength=nr)))).astype(I32)
    uowner = go[u_sel]
    cowner = go[c_sel]
    codv = od[c_sel]

    nonempty = lambda a, dt: np.ascontiguousarray(a, dt) if len(a) else np.zeros(1, dt)
    struct = (
        nonempty(op_partner, idx_dtype),
        np.ascontiguousarray(gc_one, I32),
        np.ascontiguousarray(uptr, I32),
        nonempty(uowner, idx_dtype),
        np.ascontiguousarray(cptr, I32),
        nonempty(cowner, idx_dtype),
        nonempty(codv, I32),
    )
    meta = {
        "pair_idx": np.ascontiguousarray(pair_idx, I64),
        "dd_u64": np.ascontiguousarray(dd_u64, U64),
        "starts": np.ascontiguousarray(starts, I64),
        "u_sel": np.ascontiguousarray(u_sel, bool),
        "c_sel": np.ascontiguousarray(c_sel, bool),
        "n_ru": max(len(uowner), 1),
        "n_rc": max(len(cowner), 1),
    }
    return struct, meta


def _expand_rate_tables(L, delta_meta, KT, chunk_sets=256):
    """Expand ``KT (n_sets, nr) uint64`` into the 11 Layout 1 per-set rate tables in ``_RATE_NAMES`` order."""
    n_sets = int(KT.shape[0])
    ns = int(L.ns)

    # Zero-order reactions: zK (n_sets, max(nz, 1)), Zc (n_sets,)
    if L.nz > 0:
        zK = np.ascontiguousarray(KT[:, L.zq], U64)
        Zc = np.ascontiguousarray(zK.sum(axis=1, dtype=U64), U64)
    else:
        zK = np.zeros((n_sets, 1), U64)
        Zc = np.zeros(n_sets, U64)

    # Unimolecular: su_K, Uc
    has_uni = int(L.su_ptr[-1]) > 0
    Uc = np.zeros((n_sets, ns), U64)
    if has_uni:
        su_K = np.ascontiguousarray(KT[:, L.su_q], U64)
        nonempty_u = np.flatnonzero(np.diff(L.su_ptr) > 0)
        if len(nonempty_u):
            Uc[:, nonempty_u] = np.add.reduceat(su_K, L.su_ptr[nonempty_u], axis=1)
    else:
        su_K = np.zeros((n_sets, 1), U64)

    # Homodimer: sh_K, Hc
    has_homo = int(L.sh_ptr[-1]) > 0
    Hc = np.zeros((n_sets, ns), U64)
    if has_homo:
        sh_K = np.ascontiguousarray(KT[:, L.sh_q], U64)
        nonempty_h = np.flatnonzero(np.diff(L.sh_ptr) > 0)
        if len(nonempty_h):
            Hc[:, nonempty_h] = np.add.reduceat(sh_K, L.sh_ptr[nonempty_h], axis=1)
    else:
        sh_K = np.zeros((n_sets, 1), U64)

    # Heterodimer pairs: rK, pK
    has_pair = int(L.prs[-1]) > 0
    if has_pair:
        rK = np.ascontiguousarray(KT[:, L.rq], U64)
        pK = np.ascontiguousarray(np.add.reduceat(rK, L.prs[:-1], axis=1), U64)
    else:
        rK = np.zeros((n_sets, 1), U64)
        pK = np.zeros((n_sets, 1), U64)

    # Phase 2a / 2b partner deltas: ru_delta, rc_delta (mod 2^64)
    starts = delta_meta["starts"]
    u_sel = delta_meta["u_sel"]
    c_sel = delta_meta["c_sel"]
    n_ru = delta_meta["n_ru"]
    n_rc = delta_meta["n_rc"]
    ru_delta = np.zeros((n_sets, n_ru), U64)
    rc_delta = np.zeros((n_sets, n_rc), U64)
    if len(starts) > 0:
        pair_idx = delta_meta["pair_idx"]
        dd_u64 = delta_meta["dd_u64"]
        has_u = bool(u_sel.any())
        has_c = bool(c_sel.any())
        with np.errstate(over="ignore"):
            for p0 in range(0, n_sets, chunk_sets):
                p1 = min(p0 + chunk_sets, n_sets)
                tv = pK[p0:p1, pair_idx] * dd_u64[None, :]
                gd = np.add.reduceat(tv, starts, axis=1)
                if has_u:
                    ru_delta[p0:p1] = gd[:, u_sel]
                if has_c:
                    rc_delta[p0:p1] = gd[:, c_sel]

    # Separate-group constant rates (3+ reactants): grp_K
    grp_K = np.zeros((n_sets, max(L.ngrp, 1)), U64)
    if L.ngrp > 0:
        for k in range(L.ngrp):
            if L.grp_fn[k] < 0:
                gi = int(L.gp_idx[L.gp_ptr[k]])
                q = int(L.gq[gi])
                grp_K[:, k] = KT[:, q]

    return (
        np.ascontiguousarray(Zc, U64),
        np.ascontiguousarray(Uc, U64),
        np.ascontiguousarray(Hc, U64),
        np.ascontiguousarray(su_K, U64),
        np.ascontiguousarray(sh_K, U64),
        np.ascontiguousarray(pK, U64),
        np.ascontiguousarray(rK, U64),
        np.ascontiguousarray(zK, U64),
        np.ascontiguousarray(ru_delta, U64),
        np.ascontiguousarray(rc_delta, U64),
        np.ascontiguousarray(grp_K, U64),
    )


def table_bytes(model, n_sets):
    """Exact host/device memory in bytes for the Layout 1 per-set rate tables for ``n_sets`` parameter sets.

    Works both before and after ``model.set_scale()``. Callers can use this to size ``n_sets`` per batch safely
    within GPU VRAM.
    """
    if isinstance(n_sets, bool) or int(n_sets) != n_sets or int(n_sets) < 1:
        raise ValueError("n_sets must be a whole number >= 1, got %r" % (n_sets,))
    n_sets = int(n_sets)
    m_for_layout = model if getattr(model, "K", None) is not None else _ZeroKProxy(model)
    L = Layout3(m_for_layout, 6)
    _, delta_meta = _partner_delta_topology(model, L)
    n_u64_per_set = (
        1                            # Zc
        + int(L.ns)                  # Uc
        + int(L.ns)                  # Hc
        + len(L.su_K)                # su_K
        + len(L.sh_K)                # sh_K
        + len(L.pK)                  # pK
        + len(L.rK)                  # rK
        + len(L.zK)                  # zK
        + int(delta_meta["n_ru"])    # ru_delta
        + int(delta_meta["n_rc"])    # rc_delta
        + max(int(L.ngrp), 1)        # grp_K
    )
    return n_sets * n_u64_per_set * 8


# ----------------------------------------------------------------------------- kernel pieces (Layout 1)
def build5_cp(jit, popc=None, fval=None, mulhi=None, clz=None):
    if popc is None:
        popc = jit(_popc)
    if mulhi is None:
        mulhi = jit(_mulhi)
    mix = jit(_mix)
    nlog = jit(make_nlog_clz(clz) if clz is not None else _nlog)
    HASFN = fval is not None
    fval = jit(fval if fval is not None else make_fval(fval_source(None)))

    def scratch(i, pi, c, BX, SLOT, P, nwords, op, pK, op_partner, os_b, os_r, ow_m, ow_r):
        """B for species c from its present partners, under parameter set pi."""
        acc = UZERO
        if op[c + 1] - op[c] <= DIRECT:
            for k in range(op[c], op[c + 1]):
                pt = op_partner[k]
                sl1 = I64(SLOT[i, pt])
                if sl1 != 0:
                    acc += pK[pi, k] * BX[i, 2 * (sl1 - 1) + 1]
            return acc
        for sw in range((nwords + 63) >> 6):
            sb = os_b[c, sw]
            hs = sb & P[i, nwords + sw]
            while hs != UZERO:
                lbs = hs & (~hs + U1)
                bel = lbs - U1
                w = (sw << 6) + I64(popc(bel))
                e = os_r[c, sw] + I64(popc(sb & bel))
                hs ^= lbs
                mk = ow_m[e]
                m = mk & P[i, w]
                while m != UZERO:
                    lb = m & (~m + U1)
                    below = lb - U1
                    pt = (w << 6) + I64(popc(below))
                    k = ow_r[e] + I64(popc(mk & below))
                    sl = I64(SLOT[i, pt]) - 1
                    acc += pK[pi, k] * BX[i, 2 * sl + 1]
                    m ^= lb
        return acc
    scratch = jit(scratch)

    def mprod(i, q, BX, SLOT, rp, ri):
        """Product of the reactant counts of reaction q (falling factorial for repeated reactants)."""
        a = U1
        prev = -1
        m = 0
        for e in range(rp[q], rp[q + 1]):
            s = ri[e]
            if s == prev:
                m += 1
            else:
                m = 0
                prev = s
            sl = I64(SLOT[i, s])
            if sl == 0:
                return UZERO
            x = I64(BX[i, 2 * (sl - 1) + 1]) - m
            if x <= 0:
                return UZERO
            a = a * U(x)
        return a
    mprod = jit(mprod)

    def factor(i, pi, k, OBS, fscale, grp_fn, grp_K, FT, ft_off, ft_len, ft_obs, ft_len2, ft_obs2):
        """Fixed-point factor of group k under parameter set pi (functional expressions stay model-level)."""
        f = grp_fn[k]
        if f < 0 or not HASFN:
            return grp_K[pi, k]
        o = ft_obs[f]
        if o >= 0:
            q = OBS[i, o]
            if 0 <= q < ft_len[f]:
                o2 = ft_obs2[f]
                if o2 < 0:
                    return FT[ft_off[f] + q]
                q2 = OBS[i, o2]
                if 0 <= q2 < ft_len2[f]:
                    return FT[ft_off[f] + q * ft_len2[f] + q2]
        v = fval(f, OBS, i) * fscale
        if not (v > 0.0):
            return UZERO
        if v >= FLIM:
            return LIMIT
        return U(v + 0.5)
    factor = jit(factor)

    def init5_cp(i, pi, G, BX, SID, S1, SLOT, P, GEN, OBS, FKS, n, ns, nwords, nz, ngen, C,
                 Zc, Uc, Hc, su_K, sh_K, pK, rK, zK, ru_delta, rc_delta, grp_K,
                 su_ptr, su_q, sh_ptr, sh_q, op, prs, rq, os_b, os_r, ow_m, ow_r,
                 zq, gq, sg_ptr, sg_idx, rp, ri, sp, si, sv,
                 op_partner, gc_one, ru_ptr, ru_owner, rc_ptr, rc_owner, rc_odv,
                 nobs, ngrp, fscale, so_ptr, so_idx, so_w, ggrp, gp_ptr, gp_idx, grp_fn,
                 sf_ptr, sf_idx, FT, ft_off, ft_len, ft_obs, ft_len2, ft_obs2, rnet):
        """SID and the counts in BX are given for slots 0..n-1; everything else is built here for set pi."""
        nsw = (nwords + 63) >> 6
        for c in range(ns):
            SLOT[i, c] = 0
        for s in range(n):
            SLOT[i, SID[i, s]] = s + 1
        for w in range(nwords + nsw):
            P[i, w] = UZERO
        for s in range(n):
            c = SID[i, s]
            P[i, c >> 6] |= (U1 << U(c & 63))
        for w in range(nwords):
            if P[i, w] != UZERO:
                P[i, nwords + (w >> 6)] |= (U1 << U(w & 63))
        for b in range(C >> BLK):
            S1[i, b] = UZERO
        for s in range(n, C):
            G[i, s] = UZERO
            BX[i, 2 * s] = UZERO
            BX[i, 2 * s + 1] = UZERO
        tot = Zc[pi]
        for s in range(n):
            c = SID[i, s]
            x = BX[i, 2 * s + 1]
            b = scratch(i, pi, c, BX, SLOT, P, nwords, op, pK, op_partner, os_b, os_r, ow_m, ow_r)
            BX[i, 2 * s] = b
            g = x * (Uc[pi, c] + Hc[pi, c] * (x - U1) + b)
            G[i, s] = g
            S1[i, s >> BLK] += g
            tot += g
        for o in range(nobs):
            OBS[i, o] = 0
        if HASFN and nobs > 0:
            for s in range(n):
                c = SID[i, s]
                x = I64(BX[i, 2 * s + 1])
                for e in range(so_ptr[c], so_ptr[c + 1]):
                    OBS[i, so_idx[e]] += so_w[e] * x
        bad = 0
        for k in range(ngrp):
            fk = factor(i, pi, k, OBS, fscale, grp_fn, grp_K, FT, ft_off, ft_len, ft_obs, ft_len2, ft_obs2)
            if fk >= LIMIT:
                bad = 1
            FKS[i, 2 * k] = fk
            FKS[i, 2 * k + 1] = UZERO
        for gi in range(ngen):
            a = mprod(i, gq[gi], BX, SLOT, rp, ri)
            GEN[i, gi] = a
            FKS[i, 2 * ggrp[gi] + 1] += a
        for k in range(ngrp):
            fk = FKS[i, 2 * k]
            gs = FKS[i, 2 * k + 1]
            if T(fk) * T(gs) >= FLIM:
                bad = 1
            tot += fk * gs
        if bad == 1:
            tot = LIMIT
        return tot

    def walk5_cp(i, pi, G, BX, SID, S1, SLOT, P, GEN, OBS, FKS, s, tot, n, tau, CNT, do_count,
                 ns, nwords, nz, ngen, C, invs,
                 Zc, Uc, Hc, su_K, sh_K, pK, rK, zK, ru_delta, rc_delta, grp_K,
                 su_ptr, su_q, sh_ptr, sh_q, op, prs, rq, os_b, os_r, ow_m, ow_r,
                 zq, gq, sg_ptr, sg_idx, rp, ri, sp, si, sv,
                 op_partner, gc_one, ru_ptr, ru_owner, rc_ptr, rc_owner, rc_odv,
                 nobs, ngrp, fscale, so_ptr, so_idx, so_w, ggrp, gp_ptr, gp_idx, grp_fn,
                 sf_ptr, sf_idx, FT, ft_off, ft_len, ft_obs, ft_len2, ft_obs2, rnet):
        t = T(0.0)
        ev = 0
        mx = UZERO
        nsw = (nwords + 63) >> 6
        nb = C >> BLK
        Zc_p = Zc[pi]
        gsum = UZERO
        for k in range(ngrp):
            gsum += FKS[i, 2 * k] * FKS[i, 2 * k + 1]
        ovf = 0
        while True:
            if tot == UZERO:
                break
            if tot >= LIMIT:
                ev = OVERFLOW
                tot = UZERO
                break
            if tot > mx:
                mx = tot
            s = s + GAMMA
            z1 = mix(s)
            t = t + T(nlog(z1 >> S40) / (F(tot) * invs))
            if t > tau:
                break
            s = s + GAMMA
            r = mulhi(mix(s), tot)
            s = s + GAMMA
            # ---- pick the group, then the reaction inside it
            j = -1
            if r < Zc_p:
                if nz == 1:
                    j = zq[0]
                else:
                    z3 = mix(s)
                    r2 = mulhi(z3, Zc_p)
                    for e in range(nz):
                        if r2 < zK[pi, e]:
                            j = zq[e]
                            break
                        r2 -= zK[pi, e]
            else:
                r -= Zc_p
                ingen = 0
                if r < gsum:
                    ingen = 1
                    for k in range(ngrp):
                        fk = FKS[i, 2 * k]
                        v = fk * FKS[i, 2 * k + 1]
                        if r < v:
                            for e in range(gp_ptr[k], gp_ptr[k + 1]):
                                gi = gp_idx[e]
                                wq = fk * GEN[i, gi]
                                if r < wq:
                                    j = gq[gi]
                                    break
                                r -= wq
                            break
                        r -= v
                else:
                    r -= gsum
                if j < 0 and ingen == 0:
                    b = 0
                    while b < nb:
                        v = S1[i, b]
                        if r < v:
                            break
                        r -= v
                        b += 1
                    sl = b << BLK
                    end = sl + (1 << BLK)
                    if b >= nb:
                        end = sl
                    while sl < end:
                        v = G[i, sl]
                        if r < v:
                            break
                        r -= v
                        sl += 1
                    if sl < end:
                        leaf = SID[i, sl]
                        one = gc_one[leaf]
                        if one >= 0:
                            j = one
                        else:
                            z3 = mix(s)
                            xm = BX[i, 2 * sl + 1] - U1
                            u_leaf = Uc[pi, leaf]
                            hx = Hc[pi, leaf] * xm
                            r2 = mulhi(z3, u_leaf + hx + BX[i, 2 * sl])
                            if r2 < u_leaf:
                                for e in range(su_ptr[leaf], su_ptr[leaf + 1]):
                                    if r2 < su_K[pi, e]:
                                        j = su_q[e]
                                        break
                                    r2 -= su_K[pi, e]
                            else:
                                r2 -= u_leaf
                                if r2 < hx:
                                    for e in range(sh_ptr[leaf], sh_ptr[leaf + 1]):
                                        wq = sh_K[pi, e] * xm
                                        if r2 < wq:
                                            j = sh_q[e]
                                            break
                                        r2 -= wq
                                else:
                                    r2 -= hx
                                    if op[leaf + 1] - op[leaf] <= DIRECT:
                                        for k in range(op[leaf], op[leaf + 1]):
                                            pt = op_partner[k]
                                            psl = I64(SLOT[i, pt])
                                            if psl != 0:
                                                xp = BX[i, 2 * (psl - 1) + 1]
                                                wgt = pK[pi, k] * xp
                                                if r2 < wgt:
                                                    for e in range(prs[k], prs[k + 1]):
                                                        wq = rK[pi, e] * xp
                                                        if r2 < wq:
                                                            j = rq[e]
                                                            break
                                                        r2 -= wq
                                                    break
                                                r2 -= wgt
                                    else:
                                        done = 0
                                        sw = 0
                                        while sw < nsw and done == 0:
                                            sb = os_b[leaf, sw]
                                            hs = sb & P[i, nwords + sw]
                                            while hs != UZERO and done == 0:
                                                lbs = hs & (~hs + U1)
                                                bel = lbs - U1
                                                w = (sw << 6) + I64(popc(bel))
                                                e0 = os_r[leaf, sw] + I64(popc(sb & bel))
                                                hs ^= lbs
                                                mk = ow_m[e0]
                                                m = mk & P[i, w]
                                                while m != UZERO:
                                                    lb = m & (~m + U1)
                                                    below = lb - U1
                                                    pt = (w << 6) + I64(popc(below))
                                                    k = ow_r[e0] + I64(popc(mk & below))
                                                    xp = BX[i, 2 * (I64(SLOT[i, pt]) - 1) + 1]
                                                    wgt = pK[pi, k] * xp
                                                    if r2 < wgt:
                                                        for e in range(prs[k], prs[k + 1]):
                                                            wq = rK[pi, e] * xp
                                                            if r2 < wq:
                                                                j = rq[e]
                                                                break
                                                            r2 -= wq
                                                        done = 1
                                                        break
                                                    r2 -= wgt
                                                    m ^= lb
                                            sw += 1
            if j < 0:
                ev = BADSEL
                tot = UZERO
                break
            # ---- phase 1: counts; a slot for each species that appears; presence bits
            full = 0
            for p in range(sp[j], sp[j + 1]):
                c = si[p]
                sl = I64(SLOT[i, c])
                flip = 0
                if HASFN and nobs > 0:
                    for e in range(so_ptr[c], so_ptr[c + 1]):
                        OBS[i, so_idx[e]] += so_w[e] * sv[p]
                if sl == 0:
                    if n >= C:
                        full = 1
                        break
                    SID[i, n] = c
                    BX[i, 2 * n] = UZERO
                    BX[i, 2 * n + 1] = U(sv[p])
                    n += 1
                    SLOT[i, c] = n
                    flip = 1
                else:
                    after = I64(BX[i, 2 * (sl - 1) + 1]) + sv[p]
                    BX[i, 2 * (sl - 1) + 1] = U(after)
                    if after == 0:
                        flip = 1
                if flip == 1:
                    w = c >> 6
                    pold = P[i, w]
                    pnew = pold ^ (U1 << U(c & 63))
                    P[i, w] = pnew
                    if (pold == UZERO) != (pnew == UZERO):
                        P[i, nwords + (w >> 6)] ^= (U1 << U(w & 63))
            if full == 1:
                ev = OVERCAP
                tot = UZERO
                break
            # ---- phase 2a: unchanged owners
            for de in range(ru_ptr[j], ru_ptr[j + 1]):
                o = ru_owner[de]
                so1 = I64(SLOT[i, o])
                if so1 == 0:
                    continue
                so = so1 - 1
                xo = BX[i, 2 * so + 1]
                dB = ru_delta[pi, de]
                BX[i, 2 * so] += dB
                dG = xo * dB
                G[i, so] += dG
                S1[i, so >> BLK] += dG
                tot += dG
            # ---- phase 2b: owners whose own count also changed
            for de in range(rc_ptr[j], rc_ptr[j + 1]):
                o = rc_owner[de]
                so1 = I64(SLOT[i, o])
                if so1 == 0:
                    continue
                so = so1 - 1
                xo = BX[i, 2 * so + 1]
                if I64(xo) - rc_odv[de] == 0:
                    continue
                BX[i, 2 * so] += rc_delta[pi, de]
            # ---- phase 3: each changed species' own group
            for p in range(sp[j], sp[j + 1]):
                c = si[p]
                sl = I64(SLOT[i, c]) - 1
                x = BX[i, 2 * sl + 1]
                if x != UZERO:
                    if I64(x) - sv[p] == 0:
                        BX[i, 2 * sl] = scratch(i, pi, c, BX, SLOT, P, nwords, op, pK, op_partner, os_b, os_r, ow_m, ow_r)
                    a = x * (Uc[pi, c] + Hc[pi, c] * (x - U1) + BX[i, 2 * sl])
                else:
                    a = UZERO
                old = G[i, sl]
                if a != old:
                    d = a - old
                    G[i, sl] = a
                    S1[i, sl >> BLK] += d
                    tot += d
                for e in range(sg_ptr[c], sg_ptr[c + 1]):
                    gi = sg_idx[e]
                    a = mprod(i, gq[gi], BX, SLOT, rp, ri)
                    old = GEN[i, gi]
                    if a != old:
                        k = ggrp[gi]
                        d = a - old
                        GEN[i, gi] = a
                        gs = FKS[i, 2 * k + 1] + d
                        FKS[i, 2 * k + 1] = gs
                        fk = FKS[i, 2 * k]
                        d = fk * d
                        tot += d
                        gsum += d
                        if T(fk) * T(gs) >= FLIM:
                            ovf = 1
                if HASFN and nobs > 0 and rnet[j] != 0:
                    for e in range(sf_ptr[c], sf_ptr[c + 1]):
                        k = sf_idx[e]
                        fk = factor(i, pi, k, OBS, fscale, grp_fn, grp_K, FT, ft_off, ft_len, ft_obs, ft_len2, ft_obs2)
                        old = FKS[i, 2 * k]
                        if fk != old:
                            gs = FKS[i, 2 * k + 1]
                            FKS[i, 2 * k] = fk
                            d = (fk - old) * gs
                            tot += d
                            gsum += d
                            if fk >= LIMIT or T(fk) * T(gs) >= FLIM:
                                ovf = 1
            # ---- phase 4: free the slot of each species that ran out
            for p in range(sp[j], sp[j + 1]):
                c = si[p]
                sl = I64(SLOT[i, c]) - 1
                if BX[i, 2 * sl + 1] == UZERO:
                    last = n - 1
                    if sl != last:
                        cl = SID[i, last]
                        SID[i, sl] = cl
                        BX[i, 2 * sl] = BX[i, 2 * last]
                        BX[i, 2 * sl + 1] = BX[i, 2 * last + 1]
                        gl = G[i, last]
                        G[i, sl] = gl
                        G[i, last] = UZERO
                        if (sl >> BLK) != (last >> BLK):
                            S1[i, last >> BLK] -= gl
                            S1[i, sl >> BLK] += gl
                        SLOT[i, cl] = sl + 1
                    SLOT[i, c] = 0
                    n = last
            if do_count != 0:
                CNT[i, j] += 1
            ev += 1
            if ovf == 1:
                ev = OVERFLOW
                tot = UZERO
                break
        return s, ev, mx, tot, n

    return jit(init5_cp), jit(walk5_cp)


# ----------------------------------------------------------------------------- source variants & CPU compilation
_VARIANTS = {}
_VARIANT_SOURCE = {}
_COMPILED = {}


def _build5_cp_variant(layout=(), unsigned=False):
    """``build5_cp`` with named per-walker arrays transposed and/or unsigned indices."""
    layout = tuple(sorted(set(layout)))
    if not layout and not unsigned:
        return build5_cp
    key = (layout, bool(unsigned))
    if key not in _VARIANTS:
        unknown = set(layout) - set(STATE)
        if unknown:
            raise ValueError("not a per-walker array of the compact kernel: %s" % ", ".join(sorted(unknown)))
        src = globals().get("_SOURCE") or open(__file__, encoding="utf-8").read()
        fn = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "build5_cp"][0]
        t = ck._Transpose(layout)
        t.visit(fn)
        if t.bad:
            raise RuntimeError("cannot transpose: %s" % "; ".join(t.bad[:5]))
        if unsigned:
            _Unsigned().visit(fn)
        ns = dict(globals())
        fixed = ast.fix_missing_locations(ast.Module([fn], []))
        exec(compile(fixed, "<build5_cp %s%s>" % ("+".join(layout) or "rows", " unsigned" if unsigned else ""), "exec"), ns)
        _VARIANTS[key] = ns["build5_cp"]
        _VARIANT_SOURCE[key] = ast.unparse(fixed)
    return _VARIANTS[key]


def _variant_source(layout=(), unsigned=False):
    _build5_cp_variant(layout, unsigned)
    return _VARIANT_SOURCE[(tuple(sorted(set(layout))), bool(unsigned))]


def cpu_kernels5_cp(fsrc="", layout=(), unsigned=False):
    """Compiled CPU entry kernels for Layout 1 compact_params, cached by (fsrc, layout, unsigned)."""
    layout = tuple(sorted(set(layout)))
    key = ("cpu", fsrc, layout, bool(unsigned))
    if key not in _COMPILED:
        popc, mulhi = cpu_intrinsics()
        init5_cp, walk5_cp = _build5_cp_variant(layout, unsigned)(
            nb.njit(error_model="numpy"), popc, make_fval(fsrc) if fsrc else None, mulhi=mulhi
        )

        @nb.njit(parallel=True, error_model="numpy")
        def run_init(G, BX, SID, S1, SLOT, P, GEN, OBS, FKS, TOT, N, PI, ns, nwords, nz, ngen, C,
                     Zc, Uc, Hc, su_K, sh_K, pK, rK, zK, ru_delta, rc_delta, grp_K,
                     su_ptr, su_q, sh_ptr, sh_q, op, prs, rq, os_b, os_r, ow_m, ow_r,
                     zq, gq, sg_ptr, sg_idx, rp, ri, sp, si, sv,
                     op_partner, gc_one, ru_ptr, ru_owner, rc_ptr, rc_owner, rc_odv,
                     nobs, ngrp, fscale, so_ptr, so_idx, so_w, ggrp, gp_ptr, gp_idx, grp_fn,
                     sf_ptr, sf_idx, FT, ft_off, ft_len, ft_obs, ft_len2, ft_obs2, rnet):
            for i in nb.prange(N.shape[0]):
                TOT[i] = init5_cp(
                    i, PI[i], G, BX, SID, S1, SLOT, P, GEN, OBS, FKS, N[i], ns, nwords, nz, ngen, C,
                    Zc, Uc, Hc, su_K, sh_K, pK, rK, zK, ru_delta, rc_delta, grp_K,
                    su_ptr, su_q, sh_ptr, sh_q, op, prs, rq, os_b, os_r, ow_m, ow_r,
                    zq, gq, sg_ptr, sg_idx, rp, ri, sp, si, sv,
                    op_partner, gc_one, ru_ptr, ru_owner, rc_ptr, rc_owner, rc_odv,
                    nobs, ngrp, fscale, so_ptr, so_idx, so_w, ggrp, gp_ptr, gp_idx, grp_fn,
                    sf_ptr, sf_idx, FT, ft_off, ft_len, ft_obs, ft_len2, ft_obs2, rnet,
                )

        @nb.njit(parallel=True, error_model="numpy")
        def run_walk(G, BX, SID, S1, SLOT, P, GEN, OBS, FKS, TOT, N, PI, S, EV, MX, tau, CNT, do_count,
                     ns, nwords, nz, ngen, C, invs,
                     Zc, Uc, Hc, su_K, sh_K, pK, rK, zK, ru_delta, rc_delta, grp_K,
                     su_ptr, su_q, sh_ptr, sh_q, op, prs, rq, os_b, os_r, ow_m, ow_r,
                     zq, gq, sg_ptr, sg_idx, rp, ri, sp, si, sv,
                     op_partner, gc_one, ru_ptr, ru_owner, rc_ptr, rc_owner, rc_odv,
                     nobs, ngrp, fscale, so_ptr, so_idx, so_w, ggrp, gp_ptr, gp_idx, grp_fn,
                     sf_ptr, sf_idx, FT, ft_off, ft_len, ft_obs, ft_len2, ft_obs2, rnet):
            for i in nb.prange(N.shape[0]):
                s, ev, mx, tot, n = walk5_cp(
                    i, PI[i], G, BX, SID, S1, SLOT, P, GEN, OBS, FKS, S[i], TOT[i], N[i], tau, CNT, do_count,
                    ns, nwords, nz, ngen, C, invs,
                    Zc, Uc, Hc, su_K, sh_K, pK, rK, zK, ru_delta, rc_delta, grp_K,
                    su_ptr, su_q, sh_ptr, sh_q, op, prs, rq, os_b, os_r, ow_m, ow_r,
                    zq, gq, sg_ptr, sg_idx, rp, ri, sp, si, sv,
                    op_partner, gc_one, ru_ptr, ru_owner, rc_ptr, rc_owner, rc_odv,
                    nobs, ngrp, fscale, so_ptr, so_idx, so_w, ggrp, gp_ptr, gp_idx, grp_fn,
                    sf_ptr, sf_idx, FT, ft_off, ft_len, ft_obs, ft_len2, ft_obs2, rnet,
                )
                S[i] = s
                EV[i] += ev
                TOT[i] = tot
                N[i] = n
                if mx > MX[i]:
                    MX[i] = mx

        _COMPILED[key] = (run_init, run_walk)
    return _COMPILED[key]


# ----------------------------------------------------------------------------- shared host setup
class _CommonCP(ck.Common5):
    def _setup_cp(self, model, KT, capacity=None, layout="rows", unsigned=False, sort=False):
        if getattr(model, "scale_bits", None) is None:
            raise ValueError("set the fixed-point scale first (ezgillespz.prepare, model.set_scale, or compact_params.scale_for)")
        C = _check_capacity(capacity, model.ns)
        self.layout, self.tr = layout, set(ck.layout_arrays(layout))
        self.unsigned, self.sort = bool(unsigned), bool(sort)
        self.m = model
        self.L = Layout3(model, 6)
        blk = 1 << BLK
        self.C = max(blk, ((int(C) + blk - 1) // blk) * blk)
        self.slot_dtype = ck.slot_dtype_for(self.C)      # uint32 above 65,535 slots (KNOWN_ISSUES #69)
        self.invs = F(2.0 ** -model.scale_bits)
        L = self.L
        delta_struct, self._delta_meta = _partner_delta_topology(model, L)

        # Structural static tables matching _STRUCT_NAMES
        self._struct_tables = tuple(np.ascontiguousarray(a) for a in (
            L.su_ptr, L.su_q, L.sh_ptr, L.sh_q, L.op, L.prs, L.rq,
            L.os_b, L.os_r, L.ow_m, L.ow_r,
            L.zq, L.gq, L.sg_ptr, L.sg_idx,
            model.rp, model.ri, model.sp, model.si, model.sv,
        )) + delta_struct

        m = model
        tables = (
            (m.FT, m.ft_off, m.ft_len, m.ft_obs, m.ft_len2, m.ft_obs2)
            if getattr(m, "has_functions", False)
            else (
                np.zeros(1, U64), np.zeros(1, I64), np.zeros(1, I32),
                np.full(1, -1, I32), np.zeros(1, I32), np.full(1, -1, I32),
            )
        )
        self.fsrc = fval_source(model) if getattr(model, "has_functions", False) else ""
        # Expose self._static temporarily? No: compute _rnet directly from model.sp/si/sv and L.so_*
        rnet = self._rnet_cp()
        self._extra = tuple(np.ascontiguousarray(a) for a in (
            L.so_ptr, L.so_idx, L.so_w, L.ggrp, L.gp_ptr, L.gp_idx, L.grp_fn, L.sf_ptr, L.sf_idx,
        ) + tables + (rnet,))
        self._scal = (L.ns, L.nwords, L.nz, L.ngen, self.C)
        self.nobs, self.ngrp = L.nobs, L.ngrp
        self.fscale = float(getattr(model, "fscale", 1.0))
        self._set_host_table(KT)

    def _rnet_cp(self):
        L = self.L
        nr = int(self.m.nr)
        out = np.ones(max(nr, 1), I32)
        if not (self.fsrc and L.nobs > 0 and self.NETOBS) or nr == 0:
            return out
        sp, si, sv = (np.asarray(a, I64) for a in (self.m.sp, self.m.si, self.m.sv))
        so_ptr, so_idx, so_w = (np.asarray(a, I64) for a in (L.so_ptr, L.so_idx, L.so_w))
        q = np.arange(sp[0], sp[nr])
        rq = np.repeat(np.arange(nr), np.diff(sp[:nr + 1]))
        c = si[q]
        no = so_ptr[c + 1] - so_ptr[c]
        if no.sum() == 0:
            out[:] = 0
            return out
        tot = int(no.sum())
        start = np.repeat(so_ptr[c], no)
        off = np.arange(tot) - np.repeat(np.cumsum(no) - no, no)
        e = start + off
        key = np.repeat(rq, no) * I64(max(L.nobs, 1)) + so_idx[e]
        val = so_w[e] * np.repeat(sv[q], no)
        order = np.argsort(key, kind="stable")
        key, val = key[order], val[order]
        first = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
        net = np.add.reduceat(val, first)
        moved = key[first][net != 0] // I64(max(L.nobs, 1))
        out[:] = 0
        out[np.unique(moved)] = 1
        return out

    def _set_host_table(self, KT):
        self.KT = _check_kt(KT, self.m)
        self._rate_tables = _expand_rate_tables(self.L, self._delta_meta, self.KT)

    def rate_table_bytes(self):
        """Exact host/device bytes held by the current Layout 1 per-set rate tables."""
        return sum(int(a.nbytes) for a in self._rate_tables)

    def bytes_per_walker(self):
        return super().bytes_per_walker() + 4  # plus int32 PI[i]


# ----------------------------------------------------------------------------- CPU engine
class CpuEngineCP(_CommonCP):
    """Per-walker parameter-table compact engine on CPU (Numba parallel prange)."""

    def __init__(self, model, KT, capacity=None, unsigned=True, sort=False):
        self._setup_cp(model, KT, capacity=capacity, layout="rows", unsigned=unsigned, sort=sort)
        self._init, self._walk = cpu_kernels5_cp(self.fsrc, (), self.unsigned)

    def set_table(self, KT):
        """Replace the fixed-point rate table ``KT`` without recompiling the kernel."""
        self._set_host_table(KT)

    def alloc(self, SID, BX, SLOT, N, PI):
        L, C = self.L, self.C
        n = len(N)
        G = np.zeros((n, C), U64)
        S1 = np.zeros((n, C >> BLK), U64)
        P = np.zeros((n, L.nwords + L.nsw), U64)
        GEN = np.zeros((n, max(L.ngen, 1)), U64)
        OBS = np.zeros((n, max(L.nobs, 1)), I64)
        FKS = np.zeros((n, 2 * max(L.ngrp, 1)), U64)
        TOT = np.zeros(n, U64)
        self._init(
            G, BX, SID, S1, SLOT, P, GEN, OBS, FKS, TOT, N, PI,
            *self._scal, *self._rate_tables, *self._struct_tables,
            self.nobs, self.ngrp, self.fscale, *self._extra,
        )
        return G, S1, P, GEN, TOT, OBS, FKS

    def walk(self, st, PI, S, EV, MX, tau, CNT, count):
        G, BX, SID, S1, SLOT, P, GEN, TOT, N, OBS, FKS = st
        L = self.L
        with parallel_chunks(len(N)):
            self._walk(
                G, BX, SID, S1, SLOT, P, GEN, OBS, FKS, TOT, N, PI, S, EV, MX, tau, CNT, int(count),
                L.ns, L.nwords, L.nz, L.ngen, self.C, self.invs,
                *self._rate_tables, *self._struct_tables,
                self.nobs, self.ngrp, self.fscale, *self._extra,
            )

    def state(self, X, PI, rows=None):
        SID, CNT, N = self.pack(X, rows)
        return self.state_slots(SID, CNT, N, PI)

    def state_slots(self, SID, CNT, N, PI):
        SID = np.ascontiguousarray(SID, dtype=I32).copy()
        N = np.ascontiguousarray(N, dtype=I32).copy()
        PI = _check_pi(PI, len(N), len(self.KT))
        if self.sort:
            SID, CNT = ck.sort_slots(SID, np.ascontiguousarray(CNT, dtype=I32), N)
        BX = self._bx(CNT)
        SLOT = np.empty((len(N), self.L.ns), self.slot_dtype)
        G, S1, P, GEN, TOT, OBS, FKS = self.alloc(SID, BX, SLOT, N, PI)
        return [G, BX, SID, S1, SLOT, P, GEN, TOT, N, OBS, FKS]

    def consistent(self, st, PI):
        """Verify everything the kernel maintains against a fresh rebuild from slot counts and PI."""
        G, BX, SID, S1, SLOT, P, GEN, TOT, N, OBS, FKS = st
        PI = _check_pi(PI, len(N), len(self.KT))
        C = self.C
        mask = np.arange(C)[None, :] < N[:, None]
        X = self.unpack(SID, BX[:, 1::2].astype(I32), N)
        if not (BX[:, 1::2][mask] > 0).all():
            return False
        if (G[~mask] != 0).any():
            return False
        rr, ss = np.nonzero(mask)
        if not (SLOT[rr, SID[rr, ss]] == ss + 1).all() or (SLOT != 0).sum() != mask.sum():
            return False
        if not ((X > 0).sum(1) == N).all():
            return False
        SID2 = SID.copy()
        BX2 = BX.copy()
        BX2[:, 0::2] = 0
        G2, S12, P2, GEN2, TOT2, OBS2, FKS2 = self.alloc(SID2, BX2, SLOT.copy(), N.copy(), PI)
        return bool(
            (G == G2).all() and (S1 == S12).all() and (P == P2).all()
            and (GEN == GEN2).all() and (OBS == OBS2).all() and (FKS == FKS2).all()
            and (BX[:, 0::2][mask] == BX2[:, 0::2][mask]).all() and (TOT == TOT2).all()
        )

    def segment(self, X, PI, seed, tau, chunks=1, count=False, rows=None, dense_out=True):
        """Run every walker in ``X`` (or ``X[rows]``) with its parameter-set index ``PI[i]`` for time ``tau``."""
        _inputs.segment_args(X, self.m.ns, tau, chunks)
        if rows is None:
            PI = _check_pi(PI, len(X), len(self.KT))
        SID, CNT, N = self.pack(X, rows)
        PI = _check_pi(PI, len(N), len(self.KT))
        o = self.segment_slots(SID, CNT, N, PI, seed, tau, chunks, count, check=True)
        o["X"] = self.unpack(o["SID"], o["CNT"], o["N"]) if (dense_out and o["flag"] is None) else None
        return o

    def segment_slots(self, SID, CNT, N, PI, seed, tau, chunks=1, count=False, check=False):
        """One segment from slot tables plus per-walker parameter-set indices ``PI``."""
        _inputs.segment_args(None, self.m.ns, tau, chunks)
        m = self.m
        n = len(N)
        PI = _check_pi(PI, n, len(self.KT))
        t0 = time.perf_counter()
        st = self.state_slots(SID, CNT, N, PI)
        t_init = time.perf_counter() - t0
        S = seeds_for(n, seed)
        EV = np.zeros(n, I64)
        MX = np.zeros(n, U64)
        CN = np.zeros((n, m.nr) if count else (1, 1), I32)
        t0 = time.perf_counter()
        for _ in range(chunks):
            self.walk(st, PI, S, EV, MX, tau / chunks, CN, count)
        dt = time.perf_counter() - t0
        ck._count_wraps(st[1], st[8], EV)
        flag = flag_of(EV)
        return {
            "SID": st[2],
            "CNT": st[1][:, 1::2].astype(I32),
            "N": st[8],
            "events": EV,
            "max_total": MX,
            "counts": CN,
            "seconds": dt,
            "init_seconds": t_init,
            "flag": flag,
            "present_max": int(st[8].max()) if n else 0,
            "consistent": (self.consistent(st, PI) if flag is None else False) if check else None,
        }


# ----------------------------------------------------------------------------- GPU engine (CUDA and Metal)
class GpuEngineCP(_CommonCP):
    """Per-walker parameter-table compact engine on GPU (CUDA or Apple Metal via ``ezgillespz._backend``).

    On CUDA, ``set_table(KT)`` updates the 11 device rate tables in place with zero recompilation.
    ``reuse_workspace=True`` retains one exact-walker-count set of device buffers until ``release()`` is called.
    """

    def __init__(self, model, KT, capacity=None, tpb=128, layout="auto", unsigned=None, sort=False,
                 backend=None, reuse_workspace=False):
        from ._backend import get_backend

        self.backend = backend or get_backend("auto")
        if self.backend is None:
            raise RuntimeError("no GPU backend available")
        if self.backend.name not in ("cuda", "metal"):
            raise RuntimeError("GpuEngineCP supports CUDA and Metal backends only, got %r" % self.backend.name)
        is_cuda = (self.backend.name == "cuda")
        if unsigned is None:                # CUDA: by network size (species_kernel.auto_unsigned)
            from .species_kernel import auto_unsigned
            unsigned = auto_unsigned(model, "cuda" if is_cuda else "")
        cap = _check_capacity(capacity, model.ns)
        init_layout = layout
        if isinstance(layout, str) and layout == "auto":
            bsz = 1 << BLK
            slots = max(bsz, ((int(cap) + bsz - 1) // bsz) * bsz)
            init_layout = ("core" if slots <= AUTO_CORE_SLOTS else "scan") if is_cuda else "rows"
        self._setup_cp(model, KT, capacity=cap, layout=init_layout, unsigned=unsigned, sort=sort)
        self.tpb = int(tpb)
        self._counts = ck._slot_counts() if is_cuda else None
        self._build_gpu_kernels()
        self.reuse_workspace = bool(reuse_workspace)
        self._workspace = None

    def _build_gpu_kernels(self):
        from ._backend import GpuKernelSpec, KernelSpec

        L, Ccap = self.L, self.C
        jit = self.backend.device_function
        fval = make_fval(self.fsrc) if self.fsrc else None
        variant = (tuple(sorted(self.tr)), self.unsigned)
        build = _build5_cp_variant(*variant)
        if self.tr or self.unsigned:
            tree = ast.parse(_variant_source(*variant))

            def jit_source(f, _tree=tree, _jit=jit):
                if not getattr(f, "__ezg_src__", None):
                    node = next(
                        (n for n in ast.walk(_tree) if isinstance(n, ast.FunctionDef) and n.name == f.__name__),
                        None,
                    )
                    if node is not None:
                        f.__ezg_src__ = ast.unparse(node) + "\n"
                return _jit(f)
        else:
            jit_source = jit

        native_popc, native_mulhi = getattr(self.backend, "integer_intrinsics", lambda: (None, None))()
        native_clz = getattr(self.backend, "clz_intrinsic", lambda: None)()
        init5_cp, walk5_cp = build(jit_source, native_popc or jit(_popc), fval, native_mulhi, native_clz)

        extra = list(zip(_EXTRA_NAMES, self._extra))
        if self.fsrc:
            extra = [(nm, a.astype(U64) if nm == "FT" else a) for nm, a in extra]
        tables = (
            list(zip(_RATE_NAMES, self._rate_tables))
            + list(zip(_STRUCT_NAMES, self._struct_tables))
            + extra
        )
        all_scalars = {
            "ns": I64, "nwords": I64, "nz": I64, "ngen": I64, "C": I64,
            "invs": np.float32, "tau": np.float64, "do_count": I64,
            "nobs": I64, "ngrp": I64, "fscale": np.float64,
        }
        gbl = dict(globals())
        constants = {"HASFN": bool(self.fsrc)}

        def taken(fn):
            code = getattr(fn, "py_func", getattr(fn, "fn", fn)).__code__
            return {nm: all_scalars[nm] for nm in code.co_varnames[:code.co_argcount] if nm in all_scalars}

        def arrays(items):
            k = {
                "G": Ccap, "BX": 2 * Ccap, "SID": Ccap, "S1": Ccap >> BLK, "SLOT": L.ns,
                "P": L.nwords + L.nsw, "GEN": max(L.ngen, 1), "OBS": max(L.nobs, 1),
                "FKS": 2 * max(L.ngrp, 1), "TOT": 1, "N": 1, "PI": 1, "S": 1, "EV": 1, "MX": 1,
                "CNT": max(self.m.nr, 1),
            }
            d = {
                "G": U64, "BX": U64, "SID": I32, "S1": U64, "SLOT": self.slot_dtype,
                "P": U64, "GEN": U64, "OBS": I64, "FKS": U64, "TOT": U64,
                "N": I32, "PI": I32, "S": U64, "EV": I64, "MX": U64, "CNT": I32,
            }
            return {nm: (d[nm], "nwalkers" if nm in self.tr else k[nm]) for nm in items}

        init_names = ("G", "BX", "SID", "S1", "SLOT", "P", "GEN", "OBS", "FKS", "TOT", "N", "PI")
        walk_names = init_names + ("S", "EV", "MX", "CNT")
        i_spec = KernelSpec(
            "k_init_cp", init5_cp, scalars=taken(init5_cp), tables=tables,
            arrays=arrays(init_names), subs={"i": None, "pi": "PI", "n": "N"},
            ret="scalar", writeback=[("set", "TOT", 0)], constants=constants,
            module_globals=gbl, nofma=bool(self.fsrc),
        )
        w_spec = KernelSpec(
            "k_walk_cp", walk5_cp, scalars=taken(walk5_cp), tables=tables,
            arrays=arrays(walk_names), subs={"i": None, "pi": "PI", "s": "S", "tot": "TOT", "n": "N"},
            writeback=[("set", "S", 0), ("add", "EV", 1), ("max", "MX", 2), ("set", "TOT", 3), ("set", "N", 4)],
            constants=constants, module_globals=gbl, nofma=bool(self.fsrc),
        )
        self._kernels = self.backend.build(GpuKernelSpec(
            ("compact5_cp", self.fsrc, tuple(sorted(self.tr)), self.unsigned),
            self.backend.finish_spec(i_spec),
            self.backend.finish_spec(w_spec),
        ))

    def set_table(self, KT):
        """Replace ``KT`` on host and device (in-place table upload with zero recompile on CUDA)."""
        self._set_host_table(KT)
        if hasattr(self._kernels, "set_table"):
            for nm, arr in zip(_RATE_NAMES, self._rate_tables):
                self._kernels.set_table(nm, arr)
        else:
            self._build_gpu_kernels()

    def release(self):
        """Drop the retained workspace, if ``reuse_workspace=True``."""
        self._workspace = None

    @staticmethod
    def _copy_into(dst, src):
        src = np.ascontiguousarray(src)
        if hasattr(dst, "copy_to_device"):
            dst.copy_to_device(src)
        else:
            dst.copy_from(src)

    def _workspace_for(self, n, count):
        reuse = self.reuse_workspace and not count
        key = (int(n), bool(count))
        if reuse and self._workspace is not None and self._workspace["key"] == key:
            return self._workspace
        be, m, L, C, tr = self.backend, self.m, self.L, self.C, self.tr

        def shape(name, k):
            return (k, n) if name in tr else (n, k)

        arrays = {
            "SID": be.device_array(shape("SID", C), I32),
            "BX": be.device_array(shape("BX", 2 * C), U64),
            "N": be.device_array(n, I32),
            "PI": be.device_array(n, I32),
            "SLOT": be.device_array(shape("SLOT", L.ns), self.slot_dtype),
            "G": be.device_array(shape("G", C), U64),
            "S1": be.device_array(shape("S1", C >> BLK), U64),
            "P": be.device_array(shape("P", L.nwords + L.nsw), U64),
            "GEN": be.device_array(shape("GEN", max(L.ngen, 1)), U64),
            "TOT": be.device_array(n, U64),
            "OBS": be.device_array(shape("OBS", max(L.nobs, 1)), I64),
            "FKS": be.device_array(shape("FKS", 2 * max(L.ngrp, 1)), U64),
            "S": be.device_array(n, U64),
            "EV": be.device_array(n, I64),
            "MX": be.device_array(n, U64),
            "CNT": be.device_array((n, m.nr) if count else (1, 1), I32),
        }
        if self._counts is not None:
            arrays["CNTI"] = be.device_array((n, C), I32)
        ws = {
            "key": key,
            "arrays": arrays,
            "zero_EV": np.zeros(n, I64),
            "zero_MX": np.zeros(n, U64),
            "zero_CNT": np.zeros((n, m.nr) if count else (1, 1), I32),
        }
        if reuse:
            self._workspace = ws
        return ws

    def _scalars(self, n, tau, count):
        L, C = self.L, self.C
        return {
            "ns": L.ns, "nwords": L.nwords, "nz": L.nz, "ngen": L.ngen, "C": C,
            "invs": np.float32(self.invs), "tau": float(tau), "do_count": int(count),
            "nobs": self.nobs, "ngrp": self.ngrp, "fscale": float(self.fscale),   # float64, as declared (compact_kernel._scalars)
            "nwalkers": n,
        }

    def segment(self, X, PI, seed, tau, chunks=1, count=False, rows=None, dense_out=True):
        """Run every walker in ``X`` (or ``X[rows]``) with its parameter-set index ``PI[i]`` on GPU."""
        _inputs.segment_args(X, self.m.ns, tau, chunks)
        if rows is None:
            PI = _check_pi(PI, len(X), len(self.KT))
        SID, CNT, N = self.pack(X, rows)
        PI = _check_pi(PI, len(N), len(self.KT))
        o = self.segment_slots(SID, CNT, N, PI, seed, tau, chunks, count)
        o["X"] = self.unpack(o["SID"], o["CNT"], o["N"]) if (dense_out and o["flag"] is None) else None
        return o

    def segment_slots(self, SID, CNT, N, PI, seed, tau, chunks=1, count=False):
        """One GPU segment from slot tables plus per-walker parameter-set indices ``PI``."""
        _inputs.segment_args(None, self.m.ns, tau, chunks)
        be, m, C = self.backend, self.m, self.C
        SID = np.ascontiguousarray(SID, dtype=I32)
        N = np.ascontiguousarray(N, dtype=I32)
        n = len(N)
        PI = _check_pi(PI, n, len(self.KT))
        CNT = np.asarray(CNT)
        if CNT.dtype != I32 and CNT.size and int(CNT.max()) > np.iinfo(I32).max:
            raise ValueError("a copy number is %d; the GPU slot tables hold at most 2^31 - 1" % int(CNT.max()))
        if SID.shape[1] != C or np.shape(CNT)[1] != C:
            raise ValueError("slot tables have %d columns; this engine has %d slots (use fit)" % (SID.shape[1], C))
        if n == 0:
            return {
                "SID": np.zeros((0, C), I32),
                "CNT": np.zeros((0, C), I32),
                "N": np.zeros(0, I32),
                "events": np.zeros(0, I64),
                "max_total": np.zeros(0, U64),
                "counts": np.zeros((0, m.nr) if count else (1, 1), I32),
                "seconds": 0.0,
                "init_seconds": 0.0,
                "sort_seconds": 0.0,
                "flag": None,
                "present_max": 0,
            }

        t0 = time.perf_counter()
        if self.sort:
            SID, CNT = ck.sort_slots(SID, np.ascontiguousarray(CNT, dtype=I32), N)
        t_sort = time.perf_counter() - t0
        tr = self.tr

        def get(name, d):
            a = d.copy_to_host()
            return a.T if name in tr else a

        ws = self._workspace_for(n, count)
        d = ws["arrays"]
        dSID, dBX, dN, dPI = d["SID"], d["BX"], d["N"], d["PI"]
        dSLOT, dG, dS1 = d["SLOT"], d["G"], d["S1"]
        dP, dGEN, dTOT, dOBS, dFKS = d["P"], d["GEN"], d["TOT"], d["OBS"], d["FKS"]
        dS, dEV, dMX, dC = d["S"], d["EV"], d["MX"], d["CNT"]

        bx_tr = "BX" in tr
        if self._counts is not None:
            dCNT = d["CNTI"]
            self._copy_into(dCNT, np.ascontiguousarray(CNT, dtype=I32))
            self._counts.scatter(dCNT, dBX, bx_tr)
        else:
            bx = self._bx(CNT)
            self._copy_into(dBX, bx.T if bx_tr else bx)
        self._copy_into(dSID, SID.T if "SID" in tr else SID)
        self._copy_into(dN, N)
        self._copy_into(dPI, PI)
        self._copy_into(dS, seeds_for(n, seed))
        self._copy_into(dEV, ws["zero_EV"])
        self._copy_into(dMX, ws["zero_MX"])
        self._copy_into(dC, ws["zero_CNT"])
        blocks = (n + self.tpb - 1) // self.tpb

        init_arrs = dict(
            G=dG, BX=dBX, SID=dSID, S1=dS1, SLOT=dSLOT,
            P=dP, GEN=dGEN, OBS=dOBS, FKS=dFKS, TOT=dTOT, N=dN, PI=dPI,
        )
        walk_arrs = dict(init_arrs, S=dS, EV=dEV, MX=dMX, CNT=dC)
        scals = self._scalars(n, tau / chunks, count)

        be.synchronize()
        t0 = time.perf_counter()
        self._kernels.launch_init(blocks, self.tpb, init_arrs, scals)
        be.synchronize()
        t_init = time.perf_counter() - t0
        t0 = time.perf_counter()
        for _ in range(chunks):
            self._kernels.launch_walk(blocks, self.tpb, walk_arrs, scals)
        be.synchronize()
        dt = time.perf_counter() - t0

        if self._counts is not None:
            dCNT = d["CNTI"]
            self._counts.gather(dBX, dCNT, bx_tr, dN, dEV)
            EV = dEV.copy_to_host()
            N1 = dN.copy_to_host()
            CNT1 = dCNT.copy_to_host()
        else:
            EV = dEV.copy_to_host()
            N1 = dN.copy_to_host()
            BXh = get("BX", dBX)
            ck._count_wraps(BXh, N1, EV)
            CNT1 = BXh[:, 1::2].astype(I32)
        return {
            "SID": get("SID", dSID),
            "CNT": CNT1,
            "N": N1,
            "events": EV,
            "max_total": dMX.copy_to_host(),
            "counts": dC.copy_to_host(),
            "seconds": dt,
            "init_seconds": t_init,
            "sort_seconds": t_sort,
            "flag": flag_of(EV),
            "present_max": int(N1.max()) if n else 0,
        }
