"""Rate constants below one fixed-point unit (set_scale(..., subunit="up") + make_engine(..., thin=True)), and
scale_for_bound. A constant with k 2^bits < 1/2 is rounded up to K = 1 and thinned with probability k 2^bits, so it is
exact (~1e-19); without thinning the engine is refused; with every K >= 1 nothing changes."""
import math

import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import network as nbm

# one molecule on a three-state cycle S0 -> S1 -> S2 -> S0; at 2^2 the last two constants are below one unit
# (0.1 * 4 = 0.4, 0.05 * 4 = 0.2)
CYCLE = """begin parameters
    1 k1 3.0
    2 k2 0.1
    3 k3 0.05
end parameters
begin species
    1 S0() 1
    2 S1() 0
    3 S2() 0
end species
begin reactions
    1 1 2 k1
    2 2 3 k2
    3 3 1 k3
end reactions
"""
BITS, T, N = 2, 6.0, 20000


def _cycle(k2=None):
    txt = CYCLE if k2 is None else CYCLE.replace("2 k2 0.1", "2 k2 %r" % k2)
    return nbm.NetModel(txt, "cycle")


def _law(k1=3.0, k2=0.1, k3=0.05):
    from scipy.linalg import expm
    Q = np.array([[-k1, k1, 0.0], [0.0, -k2, k2], [k3, 0.0, -k3]])
    return np.array([1.0, 0.0, 0.0]) @ expm(Q * T)


def _state(X):
    return np.argmax(X, axis=1)                               # which of S0, S1, S2 holds the molecule


def _chi2_p(states, law):
    from scipy.stats import chisquare
    obs = np.bincount(states, minlength=3)
    return chisquare(obs, law * len(states)).pvalue


def test_default_still_raises():
    m = _cycle()
    with pytest.raises(ValueError, match="cannot hold the smallest rate constant"):
        m.set_scale(BITS)


def test_up_rounds_to_one_unit_and_lists_them():
    m = _cycle()
    m.set_scale(BITS, subunit="up")
    assert m.subunit_q == (1, 2)
    assert list(m.K) == [12, 1, 1]
    assert m.rate_rounding == 0.0                             # sub-unit constants are not counted as rounded


@pytest.mark.parametrize("kind", gg.ENGINES)
def test_unthinned_engine_is_refused(kind):
    m = _cycle()
    m.set_scale(BITS, subunit="up")
    with pytest.raises(ValueError, match="below one fixed-point unit"):
        gg.make_engine(m, kind, "cpu")


@pytest.mark.parametrize("kind", gg.ENGINES)
def test_subunit_constants_exact_law(kind):
    """X(T) of the thinned engine against the exact law (expm); a planted x10 on k2 must be rejected."""
    pytest.importorskip("scipy")
    law = _law()
    m = _cycle()
    m.set_scale(BITS, subunit="up")
    e = gg.make_engine(m, kind, "cpu", thin=True)
    assert set(m.subunit_q) <= set(e.plan.thin)
    o = e.segment(gg.tile(m.x0, N), 7, T)
    assert o.get("flag") is None
    assert _chi2_p(_state(o["X"]), law) > 1e-3
    bad = _cycle(k2=1.0)                                      # control: the same engine on a model with k2 x10
    bad.set_scale(BITS, subunit="up")
    ob = gg.make_engine(bad, kind, "cpu", thin=True).segment(gg.tile(bad.x0, N), 7, T)
    assert _chi2_p(_state(ob["X"]), law) < 1e-6


def test_every_k_at_least_one_unchanged():
    """birth_death at its prepared scale: subunit='up' gives the same K and the same walkers."""
    a, b = gg.load_net("birth_death"), gg.load_net("birth_death")
    bits = 20
    a.set_scale(bits)
    b.set_scale(bits, subunit="up")
    assert b.subunit_q == () and np.array_equal(a.K, b.K)
    X = gg.tile(a.x0, 256)
    oa = gg.make_engine(a, "compact", "cpu").segment(X, 11, 2.0)
    ob = gg.make_engine(b, "compact", "cpu").segment(X, 11, 2.0)
    assert np.array_equal(oa["X"], ob["X"]) and np.array_equal(oa["events"], ob["events"])


def test_scale_for_bound_one_molecule():
    m = _cycle()
    bits = gg.scale_for_bound(m, states=np.eye(3, dtype=np.int32), subunit="up")
    assert m.scale_bits == bits
    worst = max(int(m.K[j]) for j in range(3))                # one molecule: the total is one constant
    assert worst <= 1 << 61
    assert m.subunit_q == ()                                  # at the finest safe scale nothing is below one unit
    with pytest.raises(ValueError, match="exactly one"):
        gg.scale_for_bound(_cycle())
