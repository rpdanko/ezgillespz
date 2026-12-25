"""choose_scale's event budget (ezgillespz.pilotcap): the repeated pilots of an overflowing model run on event-capped
copies of the CPU walkers, so a model that truly explodes within tau raises OverflowError in seconds instead of
running each coarser pilot ~256x longer. A walker under the cap is the package's own walker, bit for bit."""
import time

import numpy as np
import pytest

from ezgillespz import network as nbm, compact_kernel as ck, pilotcap

_RUNAWAY = """
begin parameters
    1 k1 60
    2 k2 1
    3 k3 1
end parameters
begin species
    1 A() 2000
    2 B() 1
    3 C() 0
end species
begin reactions
    1 1 1,1 k1
    2 2 2,3 k2
    3 3 0 k3
end reactions
"""

_GROW = """
begin parameters
    1 kg 1.0
    2 kd 0.01
end parameters
begin species
    1 A() 1
end species
begin reactions
    1 1 1,1 kg
    2 1 0 kd
end reactions
"""


def _grow(bits=40):
    m = nbm.NetModel(_GROW, "grow")
    m.set_scale(bits)
    return m


@pytest.mark.parametrize("bshift", [6, 8])
def test_capped_network_walker_equals_package_walker(bshift):
    m = _grow()
    X0 = np.tile(m.x0, (64, 1))
    for chunks in (1, 3):
        ref = nbm.CpuEngine2(m, bshift).segment(X0.copy(), 11, 6.0, chunks)
        cap = pilotcap.module("network", 1 << 40).CpuEngine2(m, bshift).segment(X0.copy(), 11, 6.0, chunks)
        assert np.array_equal(ref["events"], cap["events"]) and (ref["events"] > 0).all()
        assert np.array_equal(ref["X"], cap["X"])
        assert np.array_equal(ref["max_total"], cap["max_total"])


def test_capped_compact_walker_equals_package_walker():
    m = _grow()
    X0 = np.tile(m.x0, (64, 1))
    C = ck.capacity_for(m.ns, m.ns)
    ref = ck.CpuEngine5(m, C).segment(X0.copy(), 11, 6.0, 1)
    cap = pilotcap.module("compact", 1 << 40).CpuEngine5(m, C).segment(X0.copy(), 11, 6.0, 1)
    assert np.array_equal(ref["events"], cap["events"]) and (ref["events"] > 0).all()
    assert np.array_equal(ref["X"], cap["X"])


def test_cap_stops_walkers_exactly_at_the_cap():
    m = _grow()
    X0 = np.tile(m.x0, (64, 1))
    ref = nbm.CpuEngine2(m, 6).segment(X0.copy(), 5, 6.0, 1)
    c = int(np.median(ref["events"]))
    out = pilotcap.module("network", c).CpuEngine2(m, 6).segment(X0.copy(), 5, 6.0, 1)
    under = ref["events"] < c
    assert under.any() and (~under).any()
    assert np.array_equal(out["events"][under], ref["events"][under])
    assert np.array_equal(out["X"][under], ref["X"][under])
    assert (out["events"][~under] == pilotcap.EVCAP).all()
    assert pilotcap.capped(out["events"]) and not pilotcap.capped(ref["events"])


def test_scale_unchanged_under_the_cap():
    """grow at tau 14 overflows its first pilot and takes the retry path: same result with the cap off, on (default)
    and on the first pilot too."""
    m = nbm.NetModel(_GROW, "grow")
    got = [nbm.choose_scale(m, 14.0, 5, pilot_events=p, cap_first=c)
           for p, c in ((None, False), (nbm.PILOT_EVENTS, False), (nbm.PILOT_EVENTS, True))]
    assert got[0] == got[1] == got[2]


def test_runaway_model_raises_in_seconds():
    """A -> 2A at k 60 from 2000 within tau 20: before the budget, the coarser pilots ran for hours."""
    m = nbm.NetModel(_RUNAWAY, "runaway")
    t = time.time()
    with pytest.raises(OverflowError, match="event budget"):
        nbm.choose_scale(m, 20.0, pilot_events=1 << 16, cap_first=True)
    with pytest.raises(OverflowError, match="event budget"):
        nbm.choose_scale(m, 20.0)                         # default: uncapped first pilot overflows, capped retry stops
    assert time.time() - t < 300


def test_bad_budget_is_refused():
    m = nbm.NetModel(_GROW, "grow")
    with pytest.raises(ValueError, match="pilot_events"):
        nbm.choose_scale(m, 1.0, pilot_events=0)
    with pytest.raises(ValueError):
        pilotcap.module("network", 0)
    with pytest.raises(ValueError):
        pilotcap.module("species", 10)
