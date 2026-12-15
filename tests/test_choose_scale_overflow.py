"""network.choose_scale on a model that outgrows its pilot scale: the pilot starts 16 bits
above a0(x0), and a growth model whose total rate rises more than 2^16-fold within tau used to raise OverflowError
('pilot run overflowed the fixed-point range'). The same pilot is now repeated PILOT_COARSER_BITS coarser at a time."""
import numpy as np
import pytest

from ezgillespz import network as nbm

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


def test_growth_pilot_overflow_repeats_coarser():
    m = nbm.NetModel(_GROW, "grow")
    tau = 14.0                                            # E A(tau) ~ e^13.9 ~ 2^20: past the first pilot's 2^16 x a0
    seen = []

    def make(model):
        seen.append(model.scale_bits)
        return nbm.CpuEngine(model, 2)

    peak, ev = nbm.choose_scale(m, tau, 5, make)
    first = 62 - 16 - int(np.ceil(np.log2(m.propensities(m.x0)[0].sum())))
    assert seen[0] == first and len(seen) >= 2           # the first pilot overflowed, a coarser one did not
    assert all(b - a == -nbm.PILOT_COARSER_BITS for a, b in zip(seen, seen[1:]))
    assert peak > 2.0 ** 16 * m.propensities(m.x0)[0].sum()
    assert (m.K[m.rates > 0] >= 1).all() and int(m.K.max()) < 2 ** 62
    out = nbm.CpuEngine(m, 2).segment(np.tile(m.x0, (64, 1)), 7, tau, 1)
    assert not (out["events"] < 0).any()                  # the chosen scale runs with no flagged walker


class _Fake:
    """A pilot engine that overflows while the model's scale is finer than `ok_bits`."""
    def __init__(self, model, ok_bits, seen):
        self.m, self.ok = model, ok_bits
        seen.append(model.scale_bits)

    def segment(self, X, seed, tau, nseg):
        bad = self.m.scale_bits > self.ok
        return {"events": np.full(len(X), -1 if bad else 10, np.int64),
                "max_total": np.full(len(X), 2 ** 40, np.uint64), "X": None}


def test_descent_stops_at_the_smallest_constant():
    m = nbm.NetModel(_GROW.replace("kd 0.01", "kd %r" % 2.0 ** -40), "grow_small")
    seen = []
    with pytest.raises(OverflowError, match="pilot run overflowed"):
        nbm.choose_scale(m, 1.0, 5, lambda mm: _Fake(mm, -10 ** 6, seen))
    assert seen == [45, 40]                               # 45 -> 37 would zero kd = 2^-40: 40 is the coarsest that holds it


def test_no_overflow_means_one_pilot():
    m = nbm.NetModel(_GROW, "grow")
    seen = []
    nbm.choose_scale(m, 1.0, 5, lambda mm: _Fake(mm, 10 ** 6, seen))
    assert seen == [45]                                   # 62 - 16 - ceil(log2 a0), a0 = 1.01
