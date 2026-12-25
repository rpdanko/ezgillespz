"""Regression tests for part 6 of the adversarial review (1 Dec 2026):
an irreversible SBML law that goes negative (B2), min / max / sign of NaN in kernel source (B3),
gstore's seed components by name (L2) and zero-amount seeds (L6b), a negative / NaN rule rate (L5), the Metal
overflow sentinel (M1) and count flag (F6) in the emitted MSL text, a zero-order constant sum past 2^62 (K7), the
lattice engine's chunks (F3), tau = inf (F4) and CpuEngineGP.run_inplace's checks (F5). CPU only."""
import math
import os
import re

import numba as nb
import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import bng_expr as bx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "tests", "data")
PKG = os.path.join(ROOT, "ezgillespz")


# ----------------------------------------------------------------------------- B2
MATH = '<math xmlns="http://www.w3.org/1998/Math/MathML">%s</math>'
KAB = "<apply><times/><ci>k</ci><apply><minus/><ci>A</ci><ci>B</ci></apply></apply>"         # k*(A - B)


def _sbml(rev, law, a0, b0):
    return ('<?xml version="1.0" encoding="UTF-8"?><sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" '
            'level="3" version="2"><model id="m"><listOfCompartments><compartment id="c" size="1" constant="true" '
            'spatialDimensions="3"/></listOfCompartments><listOfSpecies>'
            '<species id="A" compartment="c" initialAmount="%d" hasOnlySubstanceUnits="true" boundaryCondition="false" '
            'constant="false"/><species id="B" compartment="c" initialAmount="%d" hasOnlySubstanceUnits="true" '
            'boundaryCondition="false" constant="false"/></listOfSpecies><listOfParameters><parameter id="k" value="1" '
            'constant="true"/></listOfParameters><listOfReactions><reaction id="r" reversible="%s"><listOfReactants>'
            '<speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants><listOfProducts>'
            '<speciesReference species="B" stoichiometry="1" constant="true"/></listOfProducts><kineticLaw>%s'
            '</kineticLaw></reaction></listOfReactions></model></sbml>' % (a0, b0, rev, MATH % law))


def test_irreversible_negative_law_is_refused():
    pytest.importorskip("libsbml")
    from ezgillespz.sbml.importer import SbmlModel, SbmlError
    with pytest.raises(SbmlError, match="irreversible but its law"):
        SbmlModel(_sbml("false", KAB, 0, 10))
    sm = SbmlModel(_sbml("true", KAB, 0, 10))                 # reversible f - g: still split into two channels
    assert len(sm.model.rates) == 2


def test_irreversible_nonnegative_law_still_imports():
    pytest.importorskip("libsbml")
    from ezgillespz.sbml.importer import SbmlModel
    law = "<apply><times/><ci>k</ci><ci>A</ci><ci>B</ci></apply>"                            # k*A*B >= 0
    SbmlModel(_sbml("false", law, 5, 5))


# ----------------------------------------------------------------------------- B3
def _ast(text):
    names = {"a": ("obs", 0), "b": ("obs", 1)}
    return bx.parse(text, lambda n, called=False: names[n])


CASES = ["max(1, sqrt(a - 6))", "max(sqrt(a - 6), 1)", "min(2, (a - 3)/(a - 3))", "min((a - 3)/(a - 3), 2)",
         "1 + sign(sqrt(a - 6))", "sign(a - b)", "min(a, b, 2)", "max(a, b, 2)", "min(max(a, b), 4)", "max(a, -b)"]


@pytest.mark.parametrize("text", CASES)
@pytest.mark.parametrize("with_pre", [False, True])
def test_min_max_sign_source_matches_evaluate_with_nan(text, with_pre):
    """bng_expr.source (every in-kernel evaluation) and bng_expr.evaluate (host, tables) agree, NaN included."""
    a = _ast(text)
    pre = [] if with_pre else None
    src = bx.source(a, pre)
    body = "\n".join(["def f(o0, o1):"] + ["    " + l for l in (pre or [])] + ["    return " + src])
    env = {"math": math, "NAN": math.nan, "INF": math.inf}
    exec(body, env)
    f = nb.njit(error_model="numpy")(env["f"])                 # as the kernels compile it: sqrt(-1), 0/0 are NaN
    for x, y in ((3.0, 3.0), (7.0, 2.0), (10.0, 0.0), (0.0, 5.0), (6.0, 6.0), (5.0, 1.0)):
        with np.errstate(all="ignore"):
            want = float(np.asarray(bx.evaluate(a, [np.array([x]), np.array([y])], None)).ravel()[0])
        got = f(x, y)
        assert (math.isnan(want) and math.isnan(got)) or want == got, (text, x, y, want, got)


# ----------------------------------------------------------------------------- L2, L6b, L5
def test_gstore_reads_seed_components_by_name():
    pytest.importorskip("igraph")
    from ezgillespz.nf import gstore
    gm = gstore.GStoreModel(os.path.join(DATA, "sweep1201_seed_order.xml"))   # type A(y,x), seed A(x~P,y~U)
    t = gm.tnames[gm.mtype[0]]
    names = [c for c, _ in gm.comps[t]]
    row = gm.st0[:gm.NC]
    got = {c: gm.comps[t][q][1][row[q]] for q, c in enumerate(names)}
    assert got == {"y": "U", "x": "P"}


def test_lazy_refuses_a_nan_rate_constant():
    pytest.importorskip("igraph")
    from ezgillespz.nf import lazy_model as lz
    with pytest.raises(ValueError, match="negative or non-finite rate constant"):
        lz.LazyRuleModel(os.path.join(DATA, "sweep1201_rate_nan.xml"))


# ----------------------------------------------------------------------------- M1, F6 (MSL text; no Metal needed)
M1_FILES = ["codegen_timevar.py", "rdme/_metal_rdme.py", "_metal_cloning.py", "sbml/events.py", "score_kernel.py"]


@pytest.mark.parametrize("f", M1_FILES)
def test_metal_overflow_sentinel_is_minus_2_40(f):
    """ev = -1 on overflow was lost once EV accumulated over launches; the CPU twins write OVERFLOW = -2^40."""
    src = open(os.path.join(PKG, f), encoding="utf-8").read()
    assert not re.search(r"ev = -1L;", src)
    assert "ev = -1099511627776L;" in src


def test_metal_rule_kernels_test_the_count_product():
    for f, n in (("_metal_rule.py", 2), ("nf/_metal_nf.py", 4)):
        src = open(os.path.join(PKG, f), encoding="utf-8").read()
        assert src.count("ovf |= 2 * (int)(mulhi(") == n, f
    assert "-17592186044416L" in open(os.path.join(PKG, "_metal_rule.py"), encoding="utf-8").read()
    from ezgillespz import rule_kernel as rk
    assert rk.COUNTFLAG == -17592186044416


# ----------------------------------------------------------------------------- K7
def test_zero_order_constant_sum_past_2_62_is_refused():
    """Five 0 -> A at K = 0.95 x 2^62 each (each legal) summed past 2^64 and wrapped unflagged at x0."""
    from ezgillespz.network import NetModel
    k = 0.95 * 2.0 ** 22
    text = ("begin parameters\n  1 k %r\nend parameters\nbegin species\n  1 A() 0\nend species\nbegin reactions\n"
            % k + "".join("  %d 0 1 k\n" % (j + 1) for j in range(5)) + "end reactions\n")
    m = NetModel(text, "k7")
    with pytest.raises(OverflowError, match="zero-order"):
        m.set_scale(40, rounding="ignore")
    m.set_scale(37, rounding="ignore")                      # 5 x 0.95 x 2^59 < 2^62


# ----------------------------------------------------------------------------- F3, F4, F5
@pytest.mark.parametrize("chunks", [0, -2, 1.5])
def test_lattice_refuses_bad_chunks(chunks):
    from ezgillespz import rdme
    e = rdme.LatticeEngine(rdme.Lattice((3,)), ["A", "B"], {"A": 1.0}, [])
    e.set_scale(30)
    x0 = np.zeros((3, 2), np.int64); x0[0, 0] = 40
    with pytest.raises(ValueError, match="chunks"):
        e.run(x0, 8, [1.0, 2.0], seed=3, chunks=chunks)


def test_tau_inf_is_refused():
    m = gg.load_net("exmisa"); tau = gg.prepare(m, target_events=100)
    eng = gg.make_engine(m, "generated", "cpu")
    with pytest.raises(ValueError, match="finite"):
        eng.segment(gg.tile(m.x0, 4), 1, math.inf)
    eng.segment(gg.tile(m.x0, 4), 1, tau)


def test_gp_run_inplace_checks_pi_range_and_lengths():
    from ezgillespz import codegen_params as cp
    m = gg.load_net("exmisa"); tau = gg.prepare(m, target_events=100)
    KT = cp.rate_table(m, np.vstack([m.rates, m.rates * 1.5]))
    e = cp.CpuEngineGP(m, KT)
    n = 16
    X = np.ascontiguousarray(gg.tile(m.x0, n), np.int32)
    S = gg.seeds_for(n, 1) if hasattr(gg, "seeds_for") else np.arange(1, n + 1, dtype=np.uint64)
    EV = np.zeros(n, np.int64); MX = np.zeros(n, np.uint64)
    for bad in (2, 7, -1):
        with pytest.raises(ValueError, match="outside the table"):
            e.run_inplace(X.copy(), np.full(n, bad, np.int32), S.copy(), EV.copy(), MX.copy(), tau)
    with pytest.raises(ValueError, match="S must have one entry per walker"):
        e.run_inplace(X.copy(), np.zeros(n, np.int32), S[:10].copy(), EV.copy(), MX.copy(), tau)
    e.run_inplace(X, np.zeros(n, np.int32), S, EV, MX, tau)
    assert (EV > 0).all()


# ----------------------------------------------------------------------------- F7, F8, F10 (lawtest), F9 (lawfuzz gate)
def test_lawtest_counts_mixed_signedness_keeps_large_values_apart():
    pytest.importorskip("scipy")
    from ezgillespz.testing import lawtest as LT
    rng = np.random.default_rng(1)
    a = ((1 << 60) + rng.integers(0, 64, 4000)).astype(np.uint64)
    b = ((1 << 60) + 64 + rng.integers(0, 64, 4000)).astype(np.int64)   # disjoint support
    assert LT.counts(a, b).p < 1e-6
    assert LT.counts(a, a.astype(np.int64)).p > 1e-3


@pytest.mark.parametrize("fn", ["cont", "mean_z"])
def test_lawtest_refuses_nan_and_big_values(fn):
    pytest.importorskip("scipy")
    from ezgillespz.testing import lawtest as LT
    rng = np.random.default_rng(2)
    x = rng.normal(size=2000); y = rng.normal(size=2000); y[:20] = np.nan
    with pytest.raises(LT.SampleRefused):
        getattr(LT, fn)(x, y)
    big = np.full(100, (1 << 60), np.int64)
    with pytest.raises(LT.SampleRefused):
        getattr(LT, fn)(big, big + 64)


def test_report_fails_on_nan_draws_and_nan_check():
    pytest.importorskip("scipy")
    from ezgillespz.testing import lawtest as LT
    rng = np.random.default_rng(3)
    x = rng.normal(size=2000); y = rng.normal(size=2000); y[:20] = np.nan
    R = LT.Report("nan", echo=False)
    R.cont("times with NaN", x, y)
    R.control("c", x, x + 5, "cont")
    assert not R.verdict()
    R = LT.Report("nancheck", echo=False)
    R.check("an assert that is nan", float("nan"))
    R.control("c", x, x + 5, "cont")
    assert not R.verdict()


def test_gof_counts_draw_below_the_listed_range_is_impossible():
    pytest.importorskip("scipy")
    from ezgillespz.testing import lawtest as LT
    from scipy import stats
    law = {k: float(stats.poisson.pmf(k, 3)) for k in range(13)}           # sums to < 1: a top 'elsewhere' cell
    x = np.random.default_rng(4).poisson(3, 5000); x[:5] = -7
    t = LT.gof_counts(x, law)
    assert t.p == 0.0 and t.method == "impossible"


def test_lawfuzz_gate_needs_its_controls_and_a_smoke_is_not_a_pass():
    pytest.importorskip("scipy")
    from ezgillespz.testing import lawfuzz_gate as G
    assert G.main(["--sampler", "pkg", "--N", "200", "--controls", ""]) == 1
    r = G.gate("pkg", G.PACK, 200, ("K0",), 1, lambda s="": None)
    assert r["verdict"] == "FAIL"
    r = G.gate("pkg", G.PACK, 200, G.CONTROLS, 1, lambda s="": None, only=["m000"])
    assert r["verdict"].startswith("SMOKE")


# ----------------------------------------------------------------------------- group 3: inputs, scale range, counts
def _bd():
    m = gg.load_net("exmisa"); tau = gg.prepare(m, target_events=100)
    return m, tau


@pytest.mark.parametrize("bad", ["nan", "cols", "neg", "frac", "big"])
def test_score_kernel_checks_segment_args(bad):
    from ezgillespz import score_kernel as sc
    m, tau = _bd()
    X = gg.tile(m.x0, 4).astype(np.float64)
    if bad == "cols":
        X = X[:, :1]
    elif bad == "neg":
        X[0, 0] = -50
    elif bad == "frac":
        X[0, 0] = 2.7
    elif bad == "big":
        X[0, 0] = 2 ** 32 + 5
    eng = sc.CpuEngineGS(m, [0] * m.nr)
    with pytest.raises(ValueError):
        eng.segment(X, 1, math.nan if bad == "nan" else tau)


def test_gstore_run_checks_tau_and_chunks():
    pytest.importorskip("igraph")
    from ezgillespz.nf import gstore
    e = gstore.Engine(gstore.GStoreModel(os.path.join(DATA, "sweep1201_seed_order.xml")), 8, seed=1)
    for tau, ch in ((math.nan, 1), (-1.0, 1), (1.0, -2), (1.0, 0)):
        with pytest.raises(ValueError):
            e.run(tau, chunks=ch)


@pytest.mark.parametrize("bits", [150, -67])
def test_scale_outside_the_clock_range_is_refused(bits):
    from ezgillespz.network import NetModel
    m = NetModel("begin parameters\n  1 k 1.0\nend parameters\nbegin species\n  1 A() 0\nend species\n"
                 "begin reactions\n  1 0 1 k\nend reactions\n", "clk")
    with pytest.raises(OverflowError, match="clock range"):
        m.set_scale(bits, rounding="ignore")
    m2 = NetModel("begin parameters\n  1 k 1e-30\nend parameters\nbegin species\n  1 A() 0\nend species\n"
                  "begin reactions\n  1 0 1 k\nend reactions\n", "clk2")
    m2.set_scale(143, rounding="ignore")                   # still fine (2^-143 is a float32 subnormal power of two)


def test_tau_beyond_the_clock_is_refused():
    m, tau = _bd()
    with pytest.raises(ValueError, match="clock"):
        gg.make_engine(m, "compact", "cpu").segment(gg.tile(m.x0, 2), 1, 2.0 ** 128)


def test_lazy_copy_number_past_2_32_is_flagged():
    pytest.importorskip("igraph")
    from ezgillespz.nf import lazy_model as lz
    lm = lz.LazyRuleModel(os.path.join(DATA, "sweep1201_grow_2p32.xml")); lm.auto_scale()   # 0 -> A, A0 = 2^32 - 20
    for rules in ("incr", "generated"):
        e = lz.LazyCpuEngine(lm, 16, rules=rules)
        o = e.segment(*e.start(50), 1, 1.0)
        assert o["flag"] == "count", rules


def test_growth_level_rounding_is_flagged():
    from ezgillespz.network import NetModel, RateRoundingWarning
    from ezgillespz.growth import GrowthEngine
    m = NetModel("begin parameters\n 1 k 1.0\n end parameters\nbegin species\n 1 G() 11\nend species\nbegin reactions\n"
                 " 1 0 1 k\nend reactions\nbegin groups\n 1 Mass 1\nend groups\n", "yule")
    m.set_scale(3)
    eng = GrowthEngine(m, mass="Mass", m_ref=10, step=0.1)
    with pytest.warns(RateRoundingWarning, match="growth level tables"):
        eng.segment(gg.tile([11], 8), seed=7, tau=0.1)


@pytest.mark.parametrize("kind", ["reaction-centred", "generated"])
def test_zero_reaction_model_is_refused_not_hung(kind):
    from ezgillespz.network import NetModel
    m = NetModel("begin parameters\nend parameters\nbegin species\n 1 A() 3\nend species\nbegin reactions\nend reactions\n",
                 "norx")
    m.set_scale(20, rounding="ignore")
    with pytest.raises(ValueError, match="no reactions"):
        gg.make_engine(m, kind, "cpu").segment(gg.tile(m.x0, 2), 1, 1.0)


def test_choose_scale_with_every_constant_zero():
    from ezgillespz.network import NetModel, choose_scale
    m = NetModel("begin parameters\n 1 k0 0\nend parameters\nbegin species\n 1 A() 0\nend species\n"
                 "begin reactions\n 1 0 1 k0\nend reactions\n", "n5")
    assert choose_scale(m, 1.0) == (0.0, 0.0)


def test_ptx_audit_forward_declaration_and_fused_forms():
    from ezgillespz import ptx_audit as PA
    ptx = (".version 8.0\n.target sm_80\n.func  (.param .b64 func_retval0) f\n(\n\t.param .b64 p0\n)\n;\n"
           ".visible .entry k(){\n\tmad.rn.f64 \t%fd3, %fd1, %fd2, %fd3;\n\tmad.lo.s32 \t%r3, %r1, %r2, %r3;\n"
           "\tdiv.full.f32 \t%f4, %f1, %f2;\n\tret;\n}\n")
    bad = PA.forbidden(ptx)
    assert len(bad) == 2 and not any("mad.lo.s32" in b for b in bad)
    assert PA.int_as_float(ptx) == [] and PA.loop_float(ptx) == []


def test_metal_rule_row_layout_records_its_widest_row():
    src = open(os.path.join(PKG, "_metal_rule.py"), encoding="utf-8").read()
    assert '"max_cols"' in src
    assert "n * mc > 1 << 32" in open(os.path.join(PKG, "rule_kernel.py"), encoding="utf-8").read()
