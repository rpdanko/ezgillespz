"""R1 exact thinning for functional rates on the compact kernel (compact_kernel.py + thinning.py).

Verifies:
1. Pre-registered stiff-scale functional-rate CME test (N = 100,000, scipy.linalg.expm):
   unthinned (thin=False) fails chi2 (p < 1e-10) due to fixed-point rounding while thinned
   (thin=True) passes (p >= 1e-4, |mean_err| < 3 SE, consistent=True).
2. Exact CME parity (chi2 p >= 1e-4) across all functional evaluation paths:
   1D Hill (tabulated 1D FT_P), 2D Michaelis-Menten (tabulated 2D FT_P),
   3-observable dynamic (fval() -> FKP), out-of-table dynamic (short-tables),
   mixed constant + functional + 3-reactant groups, and exact_choice=True combined.
3. Edge cases: v <= 0 (zero, negative, NaN), v >= FLIM (OVERFLOW), exact integer v == Kup
   (P64 == UINT64_MAX, zero null draws), exact host Fraction FT_P precision, and
   FunctionalThinningWarning + diagnostics for very small v causing high null fraction.
4. Absent-feature byte-identical regression check: thin=False preserves generated kernel
   source and walker trajectories bit-for-bit against ezgillespz@0a0c829.
5. GPU = CPU walker-for-walker identity (X, events, nulls, max_total) on 1D, 2D, 3-obs
   dynamic, short-tables, and mixed models (runs on CUDA or Metal when available).
6. Full ezgillespz.testing.lawfuzz_gate (N = 10,000, K0-K3) wrapping compact kernel with
   thin=True -> VERDICT: PASS (K0: 0/20, K1: 2/2, K2: 2/2).
"""
import hashlib
import math
import tempfile
import warnings
from fractions import Fraction

import numpy as np
import pytest

pytest.importorskip("scipy")  # ezgillespz.testing needs it too

import ezgillespz as gg  # noqa: E402
from ezgillespz import compact_kernel as ck, network as nw, thinning as th  # noqa: E402
from ezgillespz.testing import lawfuzz_gate as LG, lawtest as LT  # noqa: E402
from scipy.linalg import expm  # noqa: E402


# ----------------------------------------------------------------------------- helpers
def _net(params, species, functions, reactions, groups):
    return (
        "begin parameters\n%send parameters\n"
        "begin functions\n%send functions\n"
        "begin species\n%send species\n"
        "begin reactions\n%send reactions\n"
        "begin groups\n%send groups\n"
        % (params, functions, species, reactions, groups)
    )


def _exact_cme(states, x0, moves, read, times):
    """Finite-state exact CME via matrix exponential; loss mass must stay < 1e-10."""
    ix = {s: i for i, s in enumerate(states)}
    loss = len(states)
    Q = np.zeros((loss + 1, loss + 1), dtype=np.float64)
    for s, i in ix.items():
        for nxt, r in moves(s):
            if r > 0.0:
                Q[i, ix.get(nxt, loss)] += r
    Q[np.diag_indices_from(Q)] = -Q.sum(axis=1)
    p0 = np.zeros(loss + 1, dtype=np.float64)
    p0[ix[x0]] = 1.0
    laws = []
    for t in times:
        p = p0 @ expm(Q * t)
        assert p[loss] < 1e-10, "FSP loss %.2e at t=%g" % (p[loss], t)
        law = {}
        for s, i in ix.items():
            k = s[read] if isinstance(read, int) else read(s)
            law[k] = law.get(k, 0.0) + max(float(p[i]), 0.0)
        laws.append(law)
    return laws


def _mean_se(law, n):
    mu = sum(k * p for k, p in law.items())
    var = sum(((k - mu) ** 2) * p for k, p in law.items())
    return mu, math.sqrt(var / n)


def _run_reads(model, times, n, seed, thin, device="cpu", exact_choice=False, **kw):
    eng = gg.make_engine(model, "compact", device, thin=thin, exact_choice=exact_choice, **kw)
    X = gg.tile(model.x0, n)
    reads = []
    t_prev = 0.0
    for k, t in enumerate(times):
        out = eng.segment(X, seed=seed + k, tau=t - t_prev)
        assert out["flag"] is None and (out["events"] >= 0).all()
        if "consistent" in out:
            assert out["consistent"] is True
        X = np.ascontiguousarray(out["X"], dtype=np.int32)
        reads.append((X.copy(), out))
        t_prev = t
    return eng, reads


# ----------------------------------------------------------------------------- 1. Stiff-scale CME test
@pytest.mark.parametrize(
    "case,a0,a1",
    [
        ("subhalf_silent_zero", 0.35, 0.05),   # v in [0.35, 0.40]: rounds to 0 unthinned (100% bias)
        ("abovehalf_overround", 0.60, 0.10),   # v in [0.60, 0.70]: rounds to 1 unthinned (+43..67% bias)
    ],
)
def test_stiff_scale_functional_cme(case, a0, a1):
    """3-species stiff network: fast A <-> B (k_fast = 1e4 s^-1) + slow functional 0 -> C at
    scale_bits = 0 so v_fn lies in (0, 1). Unthinned MUST fail chi2 (p < 1e-10); thinned MUST
    pass chi2 (p >= 1e-4) and mean error < 3 SE at N = 100,000."""
    kf, kd = 10000.0, 1.0
    text = _net(
        " 1 kf %.1f\n 2 kd %.1f\n 3 a0 %.4f\n 4 a1 %.4f\n" % (kf, kd, a0, a1),
        " 1 A() 1\n 2 B() 0\n 3 C() 0\n",
        " 1 fprod() a0+a1*At/(1.0+Ct)\n",
        " 1 1 2 kf\n 2 2 1 kf\n 3 0 3 fprod\n 4 3 0 kd\n",
        " 1 At 1\n 2 Ct 3\n",
    )
    m = nw.NetModel(text, "stiff_" + case)
    m.set_scale(0, rounding="ignore")
    assert int(m.ft_obs[0]) >= 0 and int(m.ft_obs2[0]) >= 0  # 2D tabulated

    cmax = 12
    states = [(a, 1 - a, c) for a in (0, 1) for c in range(cmax + 1)]

    def moves(s):
        a, b, c = s
        out = []
        if a > 0:
            out.append(((a - 1, b + 1, c), kf * a))
        if b > 0:
            out.append(((a + 1, b - 1, c), kf * b))
        out.append(((a, b, c + 1), a0 + a1 * a / (1.0 + c)))
        if c > 0:
            out.append(((a, b, c - 1), kd * c))
        return out

    times = (0.05, 0.15)
    N = 100000
    laws = _exact_cme(states, (1, 0, 0), moves, 2, times)

    # Unthinned: MUST fail chi2 (p < 1e-10)
    _, plain_reads = _run_reads(m, times, N, seed=6100, thin=False)
    for t, law, (X, _) in zip(times, laws, plain_reads):
        p_plain = LT.gof_cats(X[:, 2].tolist(), law, rng=np.random.default_rng(1)).p
        assert p_plain < 1e-10, "%s unthinned t=%g unexpectedly passed: p=%.3e" % (case, t, p_plain)

    # Thinned: MUST pass chi2 (p >= 1e-4) and |mean err| < 3 SE
    eng, thin_reads = _run_reads(m, times, N, seed=6100, thin=True)
    assert eng.plan.thin_fn is True
    assert eng.plan.fn_rounding_plain >= 0.4
    assert eng.plan.fn_rounding_thinned < 1e-17
    for t, law, (X, out) in zip(times, laws, thin_reads):
        p_thin = LT.gof_cats(X[:, 2].tolist(), law, rng=np.random.default_rng(1)).p
        mu, se = _mean_se(law, N)
        z = abs(float(X[:, 2].mean()) - mu) / se
        assert p_thin >= 1e-4, "%s thinned t=%g failed chi2: p=%.3e" % (case, t, p_thin)
        assert z < 3.0, "%s thinned t=%g mean error %.2f SE >= 3 SE" % (case, t, z)
        assert int(out["nulls"].sum()) > 0


# ----------------------------------------------------------------------------- 2. 1D, 2D, 3-obs dynamic, short-tables, mixed
def _model_1d_hill():
    """1D Hill function at scale_bits=0 (v in [0.35, 2.75], tabulated 1D FT_P)."""
    a, v, K, d, xmax = 0.35, 2.4, 3.0, 1.0, 40
    text = _net(
        " 1 a 0.35\n 2 v 2.4\n 3 K 3.0\n 4 d 1.0\n",
        " 1 X() 1\n",
        " 1 f1() a+v*Xt^2/(K^2+Xt^2)\n",
        " 1 0 1 f1\n 2 1 0 d\n",
        " 1 Xt 1\n",
    )
    m = nw.NetModel(text, "hill1d")
    m.set_scale(0, rounding="ignore")

    def moves(s):
        x = s[0]
        return [((x + 1,), a + v * x * x / (K * K + x * x)), ((x - 1,), d * x)]

    return m, [(x,) for x in range(xmax + 1)], (1,), moves, 0, (0.8, 2.0)


def _model_2d_mm():
    """2D Michaelis-Menten function at scale_bits=0 (tabulated 2D FT_P)."""
    V, Km, d, k1 = 1.7, 2.5, 1.0, 1.0
    text = _net(
        " 1 V 1.7\n 2 Km 2.5\n 3 d 1.0\n 4 k1 1.0\n",
        " 1 A() 2\n 2 B() 1\n",
        " 1 f2() V*(At+0.5)/(Km+At+Bt)\n",
        " 1 0 1 k1\n 2 1 0 d\n 3 0 2 f2\n 4 2 0 d\n",
        " 1 At 1\n 2 Bt 2\n",
    )
    m = nw.NetModel(text, "mm2d")
    m.set_scale(0, rounding="ignore")

    amax, bmax = 16, 16
    states = [(a, b) for a in range(amax + 1) for b in range(bmax + 1)]

    def moves(s):
        a, b = s
        return [
            ((a + 1, b), k1),
            ((a - 1, b), d * a),
            ((a, b + 1), V * (a + 0.5) / (Km + a + b)),
            ((a, b - 1), d * b),
        ]

    return m, states, (2, 1), moves, 1, (0.8, 2.0)


def _model_3obs_dynamic():
    """3-observable dynamic rate expression (hits fval() -> FKP, untabulated).
    A + B = 4 is conserved (5 states), C in 0..18 (95 states total, FSP loss < 1e-15)."""
    V, K, d, k_ab = 1.65, 2.0, 1.0, 1.0
    text = _net(
        " 1 V 1.65\n 2 K 2.0\n 3 d 1.0\n 4 kab 1.0\n",
        " 1 A() 2\n 2 B() 2\n 3 C() 1\n",
        " 1 f3() V*(At+0.4)/(K+At+2.0*Bt+Ct)\n",
        " 1 1 2 kab\n 2 2 1 kab\n 3 0 3 f3\n 4 3 0 d\n",
        " 1 At 1\n 2 Bt 2\n 3 Ct 3\n",
    )
    m = nw.NetModel(text, "dyn3obs")
    m.set_scale(0, rounding="ignore")

    cmax = 18
    states = [(a, 4 - a, c) for a in range(5) for c in range(cmax + 1)]

    def moves(s):
        a, b, c = s
        out = [
            ((a, b, c + 1), V * (a + 0.4) / (K + a + 2.0 * b + c)),
            ((a, b, c - 1), d * c),
        ]
        if a > 0:
            out.append(((a - 1, b + 1, c), k_ab * a))
        if b > 0:
            out.append(((a + 1, b - 1, c), k_ab * b))
        return out

    return m, states, (2, 2, 1), moves, 2, (0.8, 2.0)


def _model_mixed_const_and_fn():
    """Mixed network with BOTH a badly rounded constant decay (kd = 0.7 at 2^0 -> rounds to 1, +43%!)
    AND a badly rounded 1D functional production (f(X) = 0.35 + 1.4*X/(2+X)), plus a 3-reactant
    constant reaction 3X -> 2X at k3 = 0.035 (in FKS with grp_fn < 0, thinned via TB/TQ/TP!)."""
    a, v, K, kd, k3, xmax = 0.35, 1.4, 2.0, 0.7, 0.035, 30
    text = _net(
        " 1 a 0.35\n 2 v 1.4\n 3 K 2.0\n 4 kd 0.7\n 5 k3 0.035\n",
        " 1 X() 2\n",
        " 1 fm() a+v*Xt/(K+Xt)\n",
        " 1 0 1 fm\n 2 1 0 kd\n 3 1,1,1 1,1 k3\n",
        " 1 Xt 1\n",
    )
    m = nw.NetModel(text, "mixed_c_fn_tri")
    m.set_scale(5, rounding="ignore")  # k3*32 = 1.12 (rounds to 1, -11%); kd*32 = 22.4 (rounds to 22, -1.8%); fm*32 ~ 11.2..45

    def moves(s):
        x = s[0]
        return [
            ((x + 1,), a + v * x / (K + x)),
            ((x - 1,), kd * x + k3 * max(x * (x - 1) * (x - 2), 0)),
        ]

    return m, [(x,) for x in range(xmax + 1)], (2,), moves, 0, (1.0, 2.5)


@pytest.mark.parametrize(
    "label,builder,short_tables,exact_choice",
    [
        ("1d_hill_FT_P", _model_1d_hill, False, False),
        ("1d_hill_short_tables_dynamic", _model_1d_hill, True, False),
        ("2d_mm_FT_P", _model_2d_mm, False, False),
        ("3obs_dynamic_FKP", _model_3obs_dynamic, False, False),
        ("mixed_const_fn_tri", _model_mixed_const_and_fn, False, False),
        ("1d_hill_thin_and_exact_choice", _model_1d_hill, False, True),
    ],
)
def test_functional_thinning_cme_parity(label, builder, short_tables, exact_choice):
    """Exact CME parity (chi2 p >= 1e-4 at N = 50,000) across 1D tabulated, 2D tabulated,
    3-observable dynamic, out-of-table dynamic, mixed constant+functional+trimolecular,
    and combined exact_choice=True."""
    m, states, x0, moves, read, times = builder()
    if short_tables:
        m.table_min = m.table_max = 2
        m.set_scale(m.scale_bits, rounding="ignore")

    if label == "1d_hill_FT_P":
        assert int(m.ft_obs[0]) >= 0 and int(m.ft_obs2[0]) < 0
    elif label == "2d_mm_FT_P":
        assert int(m.ft_obs[0]) >= 0 and int(m.ft_obs2[0]) >= 0
    elif label == "3obs_dynamic_FKP":
        assert int(m.ft_obs[0]) == -1
    elif label == "1d_hill_short_tables_dynamic":
        assert int(m.ft_len[0]) == 2

    N = 50000
    laws = _exact_cme(states, x0, moves, read, times)

    # Confirm unthinned fails on the coarse-scale functional-only cases
    if not exact_choice and label in ("1d_hill_FT_P", "2d_mm_FT_P", "3obs_dynamic_FKP"):
        _, plain_reads = _run_reads(m, times, N, seed=7200, thin=False)
        ps_plain = [LT.gof_cats(X[:, read].tolist(), law, rng=np.random.default_rng(1)).p
                    for law, (X, _) in zip(laws, plain_reads)]
        assert min(ps_plain) < 1e-10, "%s unthinned unexpectedly passed: %s" % (label, ps_plain)

    eng, thin_reads = _run_reads(m, times, N, seed=7200, thin=True, exact_choice=exact_choice)
    assert eng.plan.thin_fn is True
    if label == "mixed_const_fn_tri":
        assert sorted(eng.plan.thin) == [1, 2]  # both kd (rxn 1) and k3 (rxn 2, 3-reactant in FKS) thinned!
    for t, law, (X, out) in zip(times, laws, thin_reads):
        p = LT.gof_cats(X[:, read].tolist(), law, rng=np.random.default_rng(1)).p
        assert p >= 1e-4, "%s t=%g failed CME chi2: p=%.3e" % (label, t, p)
        assert int(out["nulls"].sum()) > 0


# ----------------------------------------------------------------------------- 3. Edge cases, Fraction precision & warnings
def test_edge_case_nonpositive_and_nan():
    """v <= 0.0 (zero, negative, and NaN 0/0) -> Kup = 0, P64 = 0, zero firings, consistent=True."""
    for expr, name in [("0.0*(Xt+1)", "zero"), ("-2.5*(Xt+1)", "neg"), ("(Xt-Xt)/(Xt-Xt)", "nan")]:
        text = _net(
            " 1 d 1.0\n",
            " 1 X() 2\n",
            " 1 fb() %s\n" % expr,
            " 1 0 1 fb\n 2 1 0 d\n",
            " 1 Xt 1\n",
        )
        for use_tables in (True, False):
            m = nw.NetModel(text, name)
            m.use_tables = use_tables
            m.set_scale(2, rounding="ignore")
            eng = gg.make_engine(m, "compact", "cpu", thin=True)
            out = eng.segment(gg.tile(m.x0, 128), seed=19, tau=1.0, count=True)
            assert out["flag"] is None and out["consistent"] is True
            assert (out["counts"][:, 0] == 0).all()
            assert (out["nulls"] == 0).all()
            if use_tables:
                assert (eng.plan.FT_up == 0).all() and (eng.plan.FT_P == 0).all()


def test_edge_case_overflow_flim():
    """v >= FLIM (4e18) -> Kup = LIMIT, walker flagged 'overflow' (both tabulated and dynamic)."""
    text = _net(
        " 1 big 5.0e18\n 2 d 1.0\n",
        " 1 X() 1\n",
        " 1 fovf() big*(Xt+1.0)\n",
        " 1 0 1 fovf\n 2 1 0 d\n",
        " 1 Xt 1\n",
    )
    for use_tables in (True, False):
        m = nw.NetModel(text, "ovf")
        m.use_tables = use_tables
        m.set_scale(0, rounding="ignore")
        eng = gg.make_engine(m, "compact", "cpu", thin=True)
        out = eng.segment(gg.tile(m.x0, 16), seed=23, tau=1.0)
        assert out["flag"] == "overflow"
        if use_tables:
            assert int(eng.plan.FT_up[1]) == int(th.LIMIT) and int(eng.plan.FT_P[1]) == 0


def test_edge_case_exact_integer_no_null_draws():
    """When v == float(Kup) exactly (both tabulated and dynamic), P64 == UINT64_MAX and zero null draws occur."""
    text = _net(
        " 1 d 1.0\n",
        " 1 X() 2\n",
        " 1 fint() 3.0+2.0*Xt\n",
        " 1 0 1 fint\n 2 1 0 d\n",
        " 1 Xt 1\n",
    )
    for use_tables in (True, False):
        m = nw.NetModel(text, "exact_int")
        m.use_tables = use_tables
        m.set_scale(2, rounding="ignore")
        eng = gg.make_engine(m, "compact", "cpu", thin=True)
        if use_tables:
            assert (eng.plan.FT_P == th.PNONE).all()
        out = eng.segment(gg.tile(m.x0, 256), seed=31, tau=0.5)
        assert out["flag"] is None and out["consistent"] is True
        assert int(out["events"].sum()) > 100
        assert (out["nulls"] == 0).all()


def test_host_ft_p_bit_exact_to_fraction():
    """Host FT_P matches exact Fraction floor(2^64 * v / ceil(v)) bit-for-bit without 53-bit truncation."""
    vals = np.array([
        0.0, -3.0, math.nan, 4.0e18, 5.0e18,
        2.0 ** -65, 2.0 ** -64, 2.0 ** -63, 1e-12, 1e-4, 0.35, 0.5,
        1.0 - 2.0 ** -53, 1.0, 1.5, 2.9999999999999996, 3.0,
        10.123456789012345, float(2 ** 51) + 0.5, float(2 ** 52) - 0.5, float(2 ** 52), 3.5e18,
    ], dtype=np.float64)
    ft_up, ft_p = th._kup_p64_array(vals)
    two64 = 1 << 64
    pnone = two64 - 1
    for x, kup, p64 in zip(vals.tolist(), ft_up.tolist(), ft_p.tolist()):
        if not (x > 0.0):
            assert kup == 0 and p64 == 0
        elif x >= th.FN_FLIM:
            assert kup == int(th.LIMIT) and p64 == 0
        else:
            ref_kup = math.ceil(x)
            ref_p = min(pnone, (Fraction(x) * two64 / ref_kup).__floor__())
            assert kup == ref_kup, (x, kup, ref_kup)
            assert p64 == ref_p, (x, p64, ref_p)


def test_small_v_warning_and_diagnostics():
    """Host-tabulated functional entry with very small v (< 1e-3) emits FunctionalThinningWarning and
    populates Plan diagnostics without breaking the API."""
    text = _net(
        " 1 eps 1.0e-5\n 2 d 1.0\n",
        " 1 X() 1\n",
        " 1 fslow() eps/(1.0+Xt)\n",
        " 1 0 1 fslow\n 2 1 0 d\n",
        " 1 Xt 1\n",
    )
    m = nw.NetModel(text, "small_v")
    m.table_min = m.table_max = 16
    m.set_scale(0, rounding="ignore")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        eng = gg.make_engine(m, "compact", "cpu", thin=True)
    fn_warns = [x for x in w if issubclass(x.category, th.FunctionalThinningWarning)]
    assert len(fn_warns) == 1
    assert eng.plan.fn_small_count == 16
    assert eng.plan.fn_min_v == pytest.approx(1e-5 / 16.0, rel=1e-12)
    assert eng.plan.fn_max_null_prob > 0.9999
    # Still runs cleanly
    out = eng.segment(gg.tile(m.x0, 64), seed=7, tau=1.0)
    assert out["flag"] is None and out["consistent"] is True


def test_plan_table_mutation_guard_and_auto_dispatch():
    """Mutating functional tables after plan() raises ValueError; kind='compact' with thin=True thins the functional
    groups; kind='auto' with thin=True picks the engine auto picks without thin (no silent switch to compact)."""
    m, *_ = _model_1d_hill()
    pl = th.plan(m)
    m.set_tables(False)
    with pytest.raises(ValueError, match="lookup tables changed"):
        th.make_engine(m, "compact", None, pl)
    m.set_tables(True)
    eng = gg.make_engine(m, "compact", "cpu", thin=True)
    assert eng.plan.thin_fn is True
    out = eng.segment(gg.tile(m.x0, 64), seed=5, tau=0.5)
    assert out["flag"] is None and out["consistent"] is True
    auto_plain = gg.make_engine(m, "auto", "cpu", thin=False)
    auto_thin = gg.make_engine(m, "auto", "cpu", thin=True)
    assert type(auto_plain).__name__.rstrip("X") == type(auto_thin).__name__.rstrip("X")
    assert auto_thin.plan.thin_fn is False


def test_generated_thins_constants_only():
    """kind='generated' with thin=True keeps working on functional models, as before this PR: its constants are thinned,
    its functional groups are not (plan(fn=False) builds no functional tables). A plan that does thin functional
    groups is still refused by thinning.make_engine for 'generated'. thin=False + exact_choice=True still works."""
    for builder in (_model_1d_hill, _model_mixed_const_and_fn):
        m, *_ = builder()
        eng = gg.make_engine(m, "generated", "cpu", thin=True)
        assert eng.plan.thin_fn is False and eng.plan.FT_up is None
        out = eng.segment(gg.tile(m.x0, 32), seed=11, tau=0.5)
        assert out["flag"] is None
        pl = th.plan(m)
        assert pl.thin_fn is True
        with pytest.raises(ValueError, match="functional"):
            th.make_engine(m, "generated", None, pl)
    m, *_ = _model_1d_hill()
    eng_ex = gg.make_engine(m, "generated", "cpu", thin=False, exact_choice=True)
    assert eng_ex.plan.thin_fn is False and eng_ex.exact_choice is True
    out = eng_ex.segment(gg.tile(m.x0, 32), seed=17, tau=0.5)
    assert out["flag"] is None


def test_thin_zero_is_a_tolerance_not_off():
    """thin=0 and thin=0.0 are tolerances (0 == False in Python, so a membership test read them as off): the plan has
    tol 0 and thins the functional groups on compact, and the engine is the patched one, not trunk's."""
    from ezgillespz import compact_kernel as ck
    m, *_ = _model_1d_hill()
    for t in (0, 0.0):
        eng = gg.make_engine(m, "compact", "cpu", thin=t)
        assert eng.plan.tol == 0.0 and eng.plan.thin_fn is True
        assert type(eng) is not ck.CpuEngine5


def test_factor_edits_anchored_on_trunk(monkeypatch):
    """The thinned factor() is trunk's factor() with anchored edits: trunk's own lines survive, and a missing anchor
    fails loudly instead of dropping a trunk change from the thinned modules."""
    src = th.patch_source("compact", False, False, thin_fn=True)
    a = src.index("    def factor(")
    body = src[a:src.index("    def init5(", a)]
    assert "An expression of one observable is read from its table" in body     # trunk's docstring, not a copy
    assert "FKP[i, k] = FT_P[idx]" in body and body.count("FKP[i, k] = PNONE") >= 1
    bad = (("        return U(v + 0.5)  # not in trunk\n", "x"),) + th._FACTOR_EDITS[1:]
    monkeypatch.setattr(th, "_FACTOR_EDITS", bad)
    with pytest.raises(RuntimeError, match="anchor"):
        th.patch_source("compact", False, False, thin_fn=True)


def test_thin_none_matches_thin_false_on_auto_and_generated():
    """thin=None is treated identically to thin=False for kind='auto' and kind='generated'."""
    m, *_ = _model_1d_hill()
    X = gg.tile(m.x0, 64)
    for kind in ("auto", "generated"):
        e_false = gg.make_engine(m, kind, "cpu", thin=False)
        e_none = gg.make_engine(m, kind, "cpu", thin=None)
        assert type(e_none) is type(e_false)
        o_false = e_false.segment(X, seed=29, tau=0.5)
        o_none = e_none.segment(X, seed=29, tau=0.5)
        assert np.array_equal(o_none["X"], o_false["X"])
        assert np.array_equal(o_none["events"], o_false["events"])


def test_subnormal_v_no_runtime_warning():
    """Subnormal host-tabulated functional rate values (v < 1e-308) emit FunctionalThinningWarning and zero
    RuntimeWarning from float64 overflow in _note_stats."""
    text = _net(
        " 1 eps 1.0e-320\n 2 d 1.0\n",
        " 1 X() 1\n",
        " 1 fsub() eps/(1.0+Xt)\n",
        " 1 0 1 fsub\n 2 1 0 d\n",
        " 1 Xt 1\n",
    )
    m = nw.NetModel(text, "subnormal_v")
    m.table_min = m.table_max = 8
    m.set_scale(0, rounding="ignore")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pl = th.plan(m)
    rt_warns = [x for x in w if issubclass(x.category, RuntimeWarning)]
    fn_warns = [x for x in w if issubclass(x.category, th.FunctionalThinningWarning)]
    assert not rt_warns, rt_warns
    assert len(fn_warns) == 1
    assert pl.fn_small_count > 0 and pl.fn_min_v > 0.0


# ----------------------------------------------------------------------------- 4. Absent-feature byte-identical check
def test_thin_false_byte_identical_to_baseline():
    """thin=False produces byte-identical generated kernel source and walker trajectories to ezgillespz@0a0c829."""
    def sha(s):
        return hashlib.sha256(s.encode()).hexdigest()

    assert sha(ck.variant_source((), True)) == "ec8b79e9b2cdd281fa65880cab5621407a74b3eac0ed260b12e574e267660a4a"
    assert sha(ck.variant_source(ck.LAYOUTS["core"], True)) == "a7016cbbb4730585c1e74eacf025bf0742799c12f78ca16d485520ee357a8166"
    assert sha(ck.variant_source(ck.LAYOUTS["scan"], False)) == "6ef19107b83059cc14ea504cb9b059329ec04357c24eba28e1734f73a18c08fa"

    text = _net(
        " 1 a 1.0\n 2 v 6.0\n 3 K 4.0\n 4 d 0.5\n",
        " 1 X() 2\n",
        " 1 f() a+v*Xt^2/(K^2+Xt^2)\n",
        " 1 0 1 f\n 2 1 0 d\n",
        " 1 Xt 1\n",
    )
    m = nw.NetModel(text, "hill")
    m.set_scale(3, rounding="ignore")
    assert sha(ck.fval_source(m)) == "00a0faa43562a4fbf728048b5882324f92e8f37106dab8c2ee508f1121803f10"
    eng = gg.make_engine(m, "compact", "cpu", thin=False)
    assert type(eng) is ck.CpuEngine5
    out = eng.segment(gg.tile(m.x0, 256), seed=42, tau=2.0)
    assert "nulls" not in out
    assert hashlib.sha256(out["X"].tobytes()).hexdigest() == "263c02c64c5eb442863ef7f9f45a9b1eb28c58886e71ac8636841681730c9d81"
    assert hashlib.sha256(out["events"].tobytes()).hexdigest() == "031a2e9dc0aadcbc0695454141c651ffd9072ac2e597fd7f7ec6b5bea673443c"


# ----------------------------------------------------------------------------- 5. GPU = CPU walker-for-walker identity
HAVE_GPU = gg.gpu_available()
gpu = pytest.mark.skipif(not HAVE_GPU, reason="no CUDA or Metal GPU")


@gpu
@pytest.mark.parametrize(
    "label,builder,short_tables",
    [
        ("1d_hill", _model_1d_hill, False),
        ("1d_hill_short_tables", _model_1d_hill, True),
        ("2d_mm", _model_2d_mm, False),
        ("3obs_dynamic", _model_3obs_dynamic, False),
        ("mixed_const_fn_tri", _model_mixed_const_and_fn, False),
    ],
)
def test_gpu_equals_cpu_functional_thinning(label, builder, short_tables):
    """4,096 walkers on CPU vs GPU (CUDA/Metal) with identical seeds must match bit-for-bit on X, events, nulls."""
    m, _, _, _, _, times = builder()
    if short_tables:
        m.table_min = m.table_max = 2
        m.set_scale(m.scale_bits, rounding="ignore")
    X = gg.tile(m.x0, 4096)
    ce = gg.make_engine(m, "compact", "cpu", thin=True)
    ge = gg.make_engine(m, "compact", "gpu", thin=True)
    oc = ce.segment(X, seed=911, tau=times[1])
    og = ge.segment(X, seed=911, tau=times[1])
    assert oc["flag"] is None and og["flag"] is None
    assert oc["consistent"] is True
    assert int(oc["nulls"].sum()) > 0
    assert np.array_equal(oc["X"], og["X"]), label
    assert np.array_equal(oc["events"], og["events"]), label
    assert np.array_equal(oc["nulls"], og["nulls"]), label
    assert np.array_equal(oc["max_total"], og["max_total"]), label


@gpu
@pytest.mark.parametrize("layout", ["rows", "core", "all"])
def test_gpu_equals_cpu_transposed_fkp_layouts(layout):
    """Transposed GPU layouts (including 'all' which transposes FKP[i, k] -> FKP[k, i]) match CPU bit-for-bit."""
    m, _, _, _, _, times = _model_2d_mm()
    X = gg.tile(m.x0, 512)
    oc = gg.make_engine(m, "compact", "cpu", thin=True).segment(X, seed=314, tau=times[0])
    og = gg.make_engine(m, "compact", "gpu", thin=True, layout=layout).segment(X, seed=314, tau=times[0])
    assert np.array_equal(oc["X"], og["X"])
    assert np.array_equal(oc["events"], og["events"])
    assert np.array_equal(oc["nulls"], og["nulls"])


@gpu
@pytest.mark.parametrize(
    "label,expr,tau,expect_nulls",
    [
        ("v_1_plus_1e8", "1.00000001+0.0*(At+Bt+Ct)", 1.0, True),       # f32 rounds to 1.0f -> Kup=1, 0 nulls; f64 -> Kup=2
        ("v_2p24_plus_half", "16777216.5+0.0*(At+Bt+Ct)", 1e-6, False), # f32 rounds to 2^24; f64 -> Kup=2^24+1
        ("v_just_below_flim", "3.99999999e18+0.0*(At+Bt+Ct)", 1e-18, False),  # f32 rounds >= 4e18 -> false overflow
    ],
)
def test_gpu_equals_cpu_dynamic_soft_f64_precision(label, expr, tau, expect_nulls):
    """Dynamic (3-observable) factor() must run in IEEE-754 float64 (soft_f64 on Metal) and exact integer
    overflow checks in init5/walk5 so Metal/CUDA == CPU bit-for-bit across float32-breaking edge values."""
    text = _net(
        " 1 d 1.0\n",
        " 1 A() 1\n 2 B() 1\n 3 C() 1\n",
        " 1 f3() %s\n" % expr,
        " 1 0 3 f3\n 2 3 0 d\n",
        " 1 At 1\n 2 Bt 2\n 3 Ct 3\n",
    )
    m = nw.NetModel(text, label)
    m.set_scale(0, rounding="ignore")
    assert int(m.ft_obs[0]) == -1  # must hit dynamic fval() -> FKP path
    X = gg.tile(m.x0, 512)
    oc = gg.make_engine(m, "compact", "cpu", thin=True).segment(X, seed=42, tau=tau)
    og = gg.make_engine(m, "compact", "gpu", thin=True).segment(X, seed=42, tau=tau)
    assert oc["flag"] is None and og["flag"] is None
    assert oc["consistent"] is True
    if expect_nulls:
        assert int(oc["nulls"].sum()) > 100
    assert np.array_equal(oc["X"], og["X"]), label
    assert np.array_equal(oc["events"], og["events"]), label
    assert np.array_equal(oc["nulls"], og["nulls"]), label
    assert np.array_equal(oc["max_total"], og["max_total"]), label


@gpu
def test_gpu_equals_cpu_dynamic_fine_scale():
    """hill3_fn: at a fine scale the dynamic factor v = fval * fscale
    lies between 2^24 (every float32 is a whole number) and 2^52 (float64 still holds fractions), so whether a thinned
    functional group draws (FKP != PNONE iff v is not a whole number) depends on v's low bits. The GPU engine passed
    fscale as np.float32, which NumPy 2 kept as a float32 product where the kernel runs as Python (CUDA simulator):
    the GPU skipped draws the CPU made and the walkers parted. Plain arithmetic only, so this holds on real CUDA
    without det (transcendental rates need bit-identical fval: detmath_net)."""
    m, _, _, _, _, times = _model_3obs_dynamic()
    m.set_scale(40, rounding="ignore")
    assert int(m.ft_obs[0]) == -1                     # the dynamic fval() -> FKP path
    X = gg.tile(m.x0, 512)
    oc = gg.make_engine(m, "compact", "cpu", thin=True).segment(X, seed=19, tau=times[1])
    og = gg.make_engine(m, "compact", "gpu", thin=True).segment(X, seed=19, tau=times[1])
    assert oc["flag"] is None and og["flag"] is None
    assert np.array_equal(oc["X"], og["X"])
    assert np.array_equal(oc["events"], og["events"])
    assert np.array_equal(oc["nulls"], og["nulls"])
    assert np.array_equal(oc["max_total"], og["max_total"])


# ----------------------------------------------------------------------------- 6. Full lawfuzz_gate (K0-K3, N = 10,000)
def _compact_thin_sampler(thin_arg):
    def _sample(spec, N, seed):
        with tempfile.TemporaryDirectory(prefix="lawfuzz_compact_thin_") as d:
            p = d + "/" + spec["name"] + ".net"
            with open(p, "w") as f:
                f.write(LG.spec_net(spec))
            m = gg.load_net(p)
        nw.choose_scale(m, spec["T"], 6, rounding="ignore")
        eng = gg.make_engine(m, "compact", "cpu", thin=thin_arg)
        X = np.tile(np.asarray(m.x0, np.int32), (N, 1))
        out = np.zeros((N, 2, m.ns), np.int64)
        t_prev = 0.0
        for r, t in enumerate((spec["t1"], spec["t2"])):
            res = eng.segment(X, seed * 2 + r, t - t_prev, 1)
            if (res["events"] < 0).any() or res.get("flag") is not None:
                raise OverflowError("compact thin kernel flagged %s" % (res.get("flag") or "overflow"))
            X = res["X"]
            t_prev = t
            out[:, r, :] = X.astype(np.int64)
        return out
    return _sample


@pytest.mark.parametrize("thin_arg", [True, 0.0], ids=["thin_True", "thin_all_nonexact"])
def test_lawfuzz_gate_compact_thinned(thin_arg):
    """Full ezgillespz.testing.lawfuzz_gate (N = 10,000, K0-K3) wrapping compact kernel with thin=True (and
    thin=0.0 forcing the patched thinned kernel on every non-exact constant): MUST achieve VERDICT: PASS."""
    r = LG.gate(_compact_thin_sampler(thin_arg), N=10000, say=lambda s="": None)
    assert r["verdict"] == "PASS", r["verdict"]
    assert r["k0"] is True and r["candidates"]["K0"] == []
    assert r["k1"] == (2, 2)
    assert r["k2"] == (2, 2)
    assert not any("error" in row for row in r["rows"])
