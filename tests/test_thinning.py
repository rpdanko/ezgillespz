"""make_engine(thin=..., exact_choice=...): thinning of badly rounded rate constants and the exact reaction choice
(ezgillespz.thinning). Off by default; with nothing to thin the trunk engine itself; the patched kernels with nothing
thinned give the trunk's walkers; the thinned constants give the exact law where the rounded ones do not; GPU = CPU."""
import math
from fractions import Fraction

import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import codegen_kernel as cg, network as nbm, thinning as th

KINDS = ("species-centred", "compact", "reaction-centred")

B1 = """begin parameters
    1 kb 20.0
    2 kd 0.7
end parameters
begin species
    1 A() 0
end species
begin reactions
    1 0 1 kb
    2 1 0 kd
end reactions
begin groups
    1 Atot 1
end groups
"""
T1 = 2.0
LAM1 = 20 / 0.7 * (1 - math.exp(-0.7 * T1))                 # A(T1) is Poisson(LAM1) from A(0) = 0


def _b1(bits):
    m = nbm.NetModel(B1, "b1")
    m.set_scale(bits, rounding="ignore")                     # 2^3 rounds kd = 0.7 to 6 / 8: +7 %
    return m


def _same(a, b):
    return (a.get("flag") is None and b.get("flag") is None
            and np.array_equal(a["X"], b["X"]) and np.array_equal(a["events"], b["events"])
            and np.array_equal(a["max_total"], b["max_total"]))


@pytest.fixture(scope="module")
def exmisa():
    m = gg.load_net("exmisa")
    tau = gg.prepare(m, 300)
    return m, tau


def test_plan_b1():
    p = th.plan(_b1(3))
    assert sorted(p.thin) == [1]                             # kd only; kb = 20 is exact at 2^3
    Kup, P = p.thin[1]
    assert Kup == 6 and P == (Fraction(0.7) * 8 * 2 ** 64 / 6).__floor__()      # ceil(0.7 8) = 6
    assert p.rounding_plain > 0.07 and p.rounding_thinned < 1e-18


@pytest.mark.parametrize("kind", gg.ENGINES)
def test_off_and_nothing_to_thin_is_the_trunk(exmisa, kind):
    """Default off; thin=True on a model whose constants all round within rate_tol returns the trunk engine."""
    m, tau = exmisa
    assert not th.plan(m).thin
    a = gg.make_engine(m, kind, "cpu")
    b = gg.make_engine(m, kind, "cpu", thin=True)
    assert type(a) is type(b) and not b.plan.thin
    X = gg.tile(m.x0, 64)
    assert _same(a.segment(X, 7, tau), b.segment(X, 7, tau))


@pytest.mark.parametrize("kind", KINDS)
def test_patched_with_nothing_thinned_equals_trunk(exmisa, kind):
    """The inserted code, forced on with nothing thinned and the exact choice off, gives the trunk's walkers."""
    m, tau = exmisa
    empty = th.Plan(m, float("inf"))
    e = th.make_engine(m, kind, None, empty, False, force=True)
    assert type(e).__module__ != type(gg.make_engine(m, kind, "cpu")).__module__
    X = gg.tile(m.x0, 128)
    assert _same(e.segment(X, 11, tau), gg.make_engine(m, kind, "cpu").segment(X, 11, tau))


def test_generated_source_unchanged_when_off(exmisa):
    m, _ = exmisa
    assert th.walker_source(m, th.Plan(m, float("inf"))) == cg.walker_source(m, "stored")


@pytest.mark.parametrize("kind", gg.ENGINES)
def test_thinned_law_b1(kind):
    """B1 at 2^3: the rounded constant is visibly off the exact Poisson mean, the thinned one (and thinned + exact
    choice) on it; the kernel's state stays consistent."""
    m, N = _b1(3), 20000
    X = gg.tile(m.x0, N)
    plain = gg.make_engine(m, kind, "cpu").segment(X, 3, T1)["X"][:, 0]
    assert (plain.mean() - LAM1) / math.sqrt(LAM1 / N) < -10
    for exact in (False, True):
        e = gg.make_engine(m, kind, "cpu", thin=True, exact_choice=exact)
        assert sorted(e.plan.thin) == [1]
        o = e.segment(X, 3, T1)
        z = (o["X"][:, 0].mean() - LAM1) / math.sqrt(LAM1 / N)
        assert abs(z) < 5, (kind, exact, z)
        if "consistent" in o:
            assert o["consistent"] is True


@pytest.mark.parametrize("kind", gg.ENGINES)
def test_exact_choice_b1_fine_scale(kind):
    """B1 at 2^55 (totals near 2^61, a redraw every few events): the exact choice keeps the law and does redraw."""
    m, N = _b1(55), 4000
    X = gg.tile(m.x0, N)
    off = gg.make_engine(m, kind, "cpu").segment(X, 5, T1)
    on = gg.make_engine(m, kind, "cpu", exact_choice=True).segment(X, 5, T1)
    z = (on["X"][:, 0].mean() - LAM1) / math.sqrt(LAM1 / N)
    assert abs(z) < 5
    assert (on["X"][:, 0] != off["X"][:, 0]).mean() > 0.2


def test_tolerance_argument():
    m = _b1(3)
    assert not gg.make_engine(m, "compact", "cpu", thin=0.5).plan.thin          # 7 % < 50 %: nothing thinned
    assert sorted(gg.make_engine(m, "compact", "cpu", thin=1e-3).plan.thin) == [1]


def test_plan_scale_mismatch():
    m = _b1(3)
    p = th.plan(m)
    m.set_scale(4, rounding="ignore")
    with pytest.raises(ValueError):
        th.make_engine(m, "compact", None, p)


def test_exact_draw_reference():
    tot = 3                                                  # (2^64 - 3) mod 3 = 1: only lo = 0 is redrawn
    assert th.exact_draw_reference(iter([2 ** 63, 5]), tot) == ((2 ** 63 * tot) >> 64, 1)
    assert th.exact_draw_reference(iter([0, 2 ** 63]), tot) == ((2 ** 63 * tot) >> 64, 2)


# ----------------------------------------------------------------------------- GPU = CPU (CUDA and Metal)
try:
    from ezgillespz._cuda import CUDA_IMPORT_ERROR, cuda as _cuda
    HAVE_CUDA = CUDA_IMPORT_ERROR is None and bool(_cuda.is_available())
except Exception:
    HAVE_CUDA = False
from ezgillespz import _metal
HAVE_GPU = HAVE_CUDA or _metal.is_available()
gpu = pytest.mark.skipif(not HAVE_GPU, reason="no CUDA or Metal GPU")
cuda_only = pytest.mark.skipif(not HAVE_CUDA, reason="PTX audit is CUDA-only")


@gpu
@pytest.mark.parametrize("kind", gg.ENGINES)
@pytest.mark.parametrize("exact", [False, True])
def test_gpu_equals_cpu_b1_thinned(kind, exact):
    m = _b1(3)
    X = gg.tile(m.x0, 4096)
    c = gg.make_engine(m, kind, "cpu", thin=True, exact_choice=exact).segment(X, 9, T1)
    g = gg.make_engine(m, kind, "gpu", thin=True, exact_choice=exact).segment(X, 9, T1)
    assert _same(c, g)


@gpu
@pytest.mark.parametrize("kind", gg.ENGINES)
@pytest.mark.parametrize("exact", [False, True])
def test_gpu_equals_cpu_erk_thinned(kind, exact):
    """erk_activation at 2^40: 18 constants thinned, with multi-reaction species (covers compact exact_choice one < 0)."""
    m = gg.load_net("erk_activation")
    tau = gg.prepare(m, 500)
    m.set_scale(40, rounding="ignore")
    X = gg.tile(m.x0, 2048)
    ce = gg.make_engine(m, kind, "cpu", thin=True, exact_choice=exact)
    assert len(ce.plan.thin) > 0
    assert _same(ce.segment(X, 13, tau), gg.make_engine(m, kind, "gpu", thin=True, exact_choice=exact).segment(X, 13, tau))


@pytest.mark.parametrize("kind", gg.ENGINES)
def test_exact_choice_multi_reaction_species_cpu(kind):
    """Regression: compact exact_choice=True on a species with >1 reaction (one < 0) must not hit BADSEL."""
    m = nbm.NetModel(
        "begin parameters\n  1 k1 0.3\n  2 k2 0.7\nend parameters\n"
        "begin species\n  1 A() 10\n  2 B() 0\nend species\n"
        "begin reactions\n  1 1 2 k1\n  2 1 0 k2\nend reactions\n",
        "multi_rxn_exact",
    )
    m.set_scale(3, rounding="ignore")
    X = gg.tile(m.x0, 256)
    o = gg.make_engine(m, kind, "cpu", thin=True, exact_choice=True).segment(X, 9, 2.0)
    assert o["flag"] is None and o["X"] is not None and (o["events"] >= 0).all() and int(o["events"].sum()) > 0


@pytest.mark.parametrize("kind", ["species-centred", "compact"])
def test_exact_choice_two_zero_order_reactions_cpu(kind):
    """Regression (review of 6 Dec 2026): the Zc draw (which zero-order reaction) under exact_choice. Compact's
    Zc line sits one level deeper than species-centred's; the 16-space anchor matched inside the 20-space line and
    every walker of a model with two zero-order reactions flagged BADSEL."""
    m = nbm.NetModel(
        "begin parameters\n  1 k1 0.3\n  2 k2 0.7\n  3 d 0.1\nend parameters\n"
        "begin species\n  1 A() 5\n  2 B() 5\nend species\n"
        "begin reactions\n  1 0 1 k1\n  2 0 2 k2\n  3 1 0 d\n  4 2 0 d\nend reactions\n",
        "two_zero_order_exact",
    )
    m.set_scale(3, rounding="ignore")
    X = gg.tile(m.x0, 256)
    o = gg.make_engine(m, kind, "cpu", thin=True, exact_choice=True).segment(X, 9, 5.0)
    assert o["flag"] is None and (o["events"] >= 0).all() and int(o["events"].sum()) > 0


def test_patch_anchors_start_lines():
    """Every thinning anchor matches whole lines: an anchor indented less than its kernel line is an error, not a
    patch at the wrong depth (T-B1)."""
    from ezgillespz import thinning as th
    with pytest.raises(RuntimeError, match="found 0 times"):
        th._sub_once("    if a:\n        x = 1\n", "      x = 1\n", "y", "probe")
    assert th._sub_once("a\n    x = 1\n", "    x = 1\n", "    x = 2\n", "probe") == "a\n    x = 2\n"
    assert th._sub_once("f(a, b)\n", "a, b", "a, c, b", "probe") == "f(a, c, b)\n"     # a fragment may match mid-line
    for kind in KINDS:
        for thin, exact in ((True, False), (False, True), (True, True)):
            th.patch_source(kind, thin, exact)
    for thin, exact in ((False, False), (True, False), (False, True), (True, True)):   # #115: functional rate laws
        th.patch_source("compact", thin, exact, thin_fn=True)


@cuda_only
def test_gpu_thinned_kernels_ptx():
    """The patched kernels compiled above (B1 and erk_activation, thinned and exact): no fma / ftz / approx instruction
    (INVARIANTS A5) and no integer comparison carried out in float64 (A2: TQ, TP, TB are compared as integers)."""
    from ezgillespz import ptx_audit as pa
    m = _b1(3)
    X = gg.tile(m.x0, 256)
    engs = [gg.make_engine(m, kind, "gpu", thin=True, exact_choice=True) for kind in KINDS]
    for e in engs:
        e.segment(X, 1, T1)
    # The engines' own entry kernels: ptx_audit.kernels() names an entry kernel '?.<entry>' (the backend exec()s its
    # source with no module name), so a name filter cannot find them, and earlier tests compiled the same kernels.
    found = [("%s.%s" % (kind, n), k) for kind, e in zip(KINDS, engs)
             for n, k in (("init", e._kernels.k_init), ("walk", e._kernels.k_walk)) if k is not None]
    assert len(found) >= len(KINDS)
    for n, d in found:
        a = pa.audit(d)
        assert not a["forbidden"] and not a["int_as_float"], (n, a["forbidden"][:3], a["int_as_float"][:3])
