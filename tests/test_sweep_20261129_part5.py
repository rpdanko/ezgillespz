"""Regression tests for part 5 of the adversarial review (29 Nov 2026, second
batch): the rule engines' dense counts past 2^31, the two-pattern rule count past 2^64
(flag "count"), pack()'s and segment()'s input checks, choose_scale on a zero total rate, reaction weights that no q
makes whole, and the lattice engine's x0. Both copies of the rule kernel (top level and nf). CPU only."""
import numpy as np
import pytest

from ezgillespz import rule_kernel as rk_top
from ezgillespz.nf import rule_kernel as rk_nf

MODS = [pytest.param(rk_top, id="top"), pytest.param(rk_nf, id="nf")]

NET = """begin parameters
    1 kmake 1.0
    2 kdim %s
end parameters
begin species
    1 A() %d
    2 B() 1
end species
begin reactions
    1 2 1,2 kmake #make
    2 1,1 0 0.5*kdim #dim
end reactions
begin groups
    1 PB 2
    2 PA1 1
    3 PA2 1
end groups
"""
RULES = [["make", ["PB"], "kmake"], ["dim", ["PA1", "PA2"], "kdim"]]


def _model(rk, a0=10, kdim=1e-3, name="sw5"):
    rm = rk.RuleModel(NET % (repr(kdim), a0), RULES, name)
    rm.set_scale(40)
    return rm


# ----------------------------------------------------------------------------- R1
@pytest.mark.parametrize("rk", MODS)
@pytest.mark.parametrize("state", ["lean", "wide"])
def test_counts_past_2_31_come_back_whole(rk, state):
    a0 = (1 << 31) - 5
    rm = _model(rk, 10, 1e-30, "sw5_r1_%s" % state)
    X = np.zeros((50, 2), np.int64); X[:, 0] = a0; X[:, 1] = 1
    o = rk.CpuEngineR(rm, 2, state=state).segment(X, 1, 20.0)
    assert o["flag"] is None
    assert o["X"].dtype == np.int64 and o["X"][:, 0].min() >= a0
    assert (o["X"][:, 0] == a0 + o["events"]).all()      # only "make" fires (kdim 1e-30)


@pytest.mark.parametrize("rk", MODS)
def test_small_counts_stay_int32(rk):
    rm = _model(rk, 10, 1e-3, "sw5_small")
    o = rk.CpuEngineR(rm, 2).segment(np.tile(rm.net.x0, (20, 1)), 1, 1.0)
    assert o["flag"] is None and o["X"].dtype == np.int32


# ----------------------------------------------------------------------------- R2
@pytest.mark.parametrize("rk", MODS)
@pytest.mark.parametrize("rules", ["generated", "table", "incr"])
def test_two_pattern_count_past_2_64_is_flagged(rk, rules):
    rm = _model(rk, 10, 1e-20, "sw5_r2_%s" % rules)
    X = np.tile(np.array([5_000_000_000, 1], np.int64), (16, 1))   # A^2 = 2.5e19 > 2^64
    o = rk.CpuEngineR(rm, 2, rules=rules, state="wide").segment(X, 3, 1.0)
    assert o["flag"] == "count"
    assert o["X"] is None


@pytest.mark.parametrize("rk", MODS)
@pytest.mark.parametrize("rules", ["generated", "table", "incr"])
def test_two_pattern_count_below_2_64_is_not_flagged(rk, rules):
    rm = _model(rk, 10, 1e-12, "sw5_r2ok_%s" % rules)
    rm.set_scale(20)                      # dim's rate is 4.5e6: scale 40 is a scale overflow ("overflow"), not this
    X = np.tile(np.array([3_000_000_000, 1], np.int64), (16, 1))   # A^2 = 9e18 < 2^64
    o = rk.CpuEngineR(rm, 2, rules=rules, state="wide").segment(X, 3, 1e-6)
    assert o["flag"] is None and o["events"].sum() > 0


def test_flag_of_reads_the_count_code():
    for rk in (rk_top, rk_nf):
        assert rk.flag_of(np.array([3, rk.COUNTFLAG])) == "count"
        assert rk.flag_of(np.array([3, rk.MISS])) == "miss"
        assert rk.flag_of(np.array([3, rk.OVERFLOW])) == "overflow"


# ----------------------------------------------------------------------------- R3
@pytest.mark.parametrize("rk", MODS)
@pytest.mark.parametrize("bad", ["neg", "frac", "nan_tau", "chunks", "shape"])
def test_rule_engine_refuses_bad_inputs(rk, bad):
    rm = _model(rk, 10, 1e-3, "sw5_r3")
    e = rk.CpuEngineR(rm, 2)
    X = np.tile(rm.net.x0, (4, 1)).astype(np.int64)
    tau, kw = 1.0, {}
    if bad == "neg":
        X[0, 0] = -1
    elif bad == "frac":
        X = X.astype(float); X[0, 0] = 2.5
    elif bad == "nan_tau":
        tau = float("nan")
    elif bad == "chunks":
        kw = dict(chunks=0)
    elif bad == "shape":
        X = X[:, :1]
    with pytest.raises(ValueError):
        e.segment(X, 1, tau, **kw)


# ----------------------------------------------------------------------------- R4, R5
@pytest.mark.parametrize("rk", MODS)
def test_choose_scale_on_zero_total_rate(rk):
    net = NET.replace("    2 B() 1", "    2 B() 0")
    rm = rk.RuleModel(net % (repr(1e-3), 0), RULES, "sw5_r4")
    with pytest.raises(ValueError, match="total rate"):
        rk.choose_scale(rm, 1.0)


@pytest.mark.parametrize("rk", MODS)
def test_weights_no_q_makes_whole(rk):
    net = (NET % (repr(1e-3), 10)).replace("1 2 1,2 kmake #make", "1 2 1,2 0.37*kmake #make")
    with pytest.raises(ValueError, match="multiples"):
        rk.RuleModel(net, RULES, "sw5_r5")


# ----------------------------------------------------------------------------- W1
@pytest.mark.parametrize("v", [-1, 2.5, 2 ** 31])
def test_lattice_refuses_bad_x0(v):
    from ezgillespz import rdme
    lat = rdme.Lattice((4,))
    e = rdme.LatticeEngine(lat, ["A"], {"A": 1.0}, [])
    good = np.zeros((lat.V, 1), np.int64); good[0, 0] = 5
    e.choose_scale(good, 1.0)
    x0 = good.astype(float); x0[1, 0] = v
    with pytest.raises(ValueError, match="x0"):
        e.run(x0, 4, [1.0])
