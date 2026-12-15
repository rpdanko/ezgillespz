"""NetModel.set_scale flags a rate constant that the common fixed-point scale rounds by more than RATE_TOL (14 Oct
2026; a trap first found in the RDME engine, here for the species, compact, reaction and
generated kernels). K = round(k 2^bits) and the walkers are unchanged; only the flag is new."""
import math
import warnings

import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import network as nbm

_NET = """
begin parameters
    1 kb 500.0
    2 kd 0.5
    3 k3 %r
end parameters
begin species
    1 A() 1000
end species
begin reactions
    1 0 1 kb
    2 1 0 kd
    3 1,1,1 1,1 k3
end reactions
"""


def _model(k3=1.0 / 3e10, name="tri"):
    return nbm.NetModel(_NET % k3, name)


def _flags(fn, *a, **k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = fn(*a, **k)
    return out, [x for x in w if issubclass(x.category, nbm.RateRoundingWarning)]


def test_small_constant_is_flagged_once_by_prepare():
    """A constant with k 2^bits ~ 2e3 at the prepared scale is rounded by ~1e-4: prepare warns once (not for its pilots),
    naming the reaction; rate_errors / rate_rounding report it; K is round(k 2^bits) as before."""
    m = _model()
    _, w = _flags(gg.prepare, m, 200)
    j, txt, k, K, err = m.rate_errors[0]
    x = k * 2.0 ** m.scale_bits
    assert len(w) == 1 and "reaction 3" in str(w[0].message)
    assert j == 2 and txt.count("A") == 5 and x < 1e4 and K == round(x) and int(m.K[2]) == round(x)
    assert err == pytest.approx(round(x) / x - 1, rel=1e-12) and m.rate_rounding == pytest.approx(abs(err), rel=1e-12)
    assert m.rate_rounding > 10 * nbm.RATE_TOL


def test_raise_and_ignore_and_tolerance():
    m = _model()
    gg.prepare(m, 200)                                   # warns; the scale is now set
    bits = m.scale_bits
    m.rounding = "raise"
    with pytest.raises(nbm.RateRoundingError):
        m.set_scale(bits)
    assert not issubclass(nbm.RateRoundingError, ValueError)     # scale searches read ValueError as "too coarse"
    m.rounding = "warn"
    assert not _flags(m.set_scale, bits, rounding="ignore")[1]
    m.rate_tol = 1e-3
    assert not _flags(m.set_scale, bits)[1]


def test_choose_scale_pilot_is_silent():
    m = _model()
    _, w = _flags(nbm.choose_scale, m, 0.05, 5, None, "ignore")
    assert not w
    _, w = _flags(nbm.choose_scale, m, 0.05, 5)
    assert len(w) == 1


def test_constants_exact_in_binary_are_not_flagged():
    m = _model(k3=2.0 ** -28)
    _, w = _flags(gg.prepare, m, 200)
    assert not w and m.rate_rounding == 0.0


def test_walkers_do_not_depend_on_the_flag():
    """K is the same with the flag on, off or raising; so are the walkers."""
    m = _model()
    tau = _flags(gg.prepare, m, 200)[0]
    K1 = m.K.copy()
    m.set_scale(m.scale_bits, rounding="ignore")
    assert np.array_equal(K1, m.K) and np.array_equal(K1, np.rint(m.rates * 2.0 ** m.scale_bits).astype(np.uint64))
    X = np.tile(m.x0, (64, 1))
    a = gg.make_engine(m, "compact", "cpu").segment(X.copy(), 5, tau)
    b = gg.make_engine(m, "compact", "cpu").segment(X.copy(), 5, tau)
    assert np.array_equal(a["X"], b["X"]) and np.array_equal(a["events"], b["events"])


# ---- a constant at or above 2^62 on the scale: the uint64 cast used to make a
# constant >= 2^64 zero with only a RuntimeWarning, switching the channel off.
def _birth_death():
    import os
    return nbm.NetModel(open(os.path.join(os.path.dirname(__file__), "..", "models", "birth_death.net")).read(), "bd")


def test_set_scale_refuses_a_constant_at_or_above_2_62():
    m = _birth_death()                                   # kb = 20: 20 * 2^57 < 2^62 <= 20 * 2^58
    m.set_scale(57)
    assert int(m.K[0]) == 20 << 57
    for bits in (58, 60):
        with pytest.raises(OverflowError, match="reaction 1"):
            m.set_scale(bits)
    assert not issubclass(OverflowError, ValueError)     # the scale searches retry a ValueError with more bits


def test_choose_scale_from_a_quiet_initial_state_keeps_every_constant():
    net = """
begin parameters
    1 kf 1.0e6
    2 kd 1.0
end parameters
begin species
    1 A() 0
    2 B() 0
end species
begin reactions
    1 1,1 2 kf
    2 2 0 kd
end reactions
"""
    m = nbm.NetModel(net, "quiet")                        # a0 = 0 at x0: the pilot scale used to be 2^1042
    gg.network.choose_scale(m, 1.0)
    assert (m.K[m.rates > 0] >= 1).all() and int(m.K.max()) < 2 ** 62
