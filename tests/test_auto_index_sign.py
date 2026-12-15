"""
Index sign chosen by network size under CUDA (species_kernel.auto_unsigned; release gpuknob, 6 Dec 2026): unsigned
indices on networks of at most AUTO_UNSIGNED_MAX_REACTIONS reactions, signed above and off CUDA. The sign never
changes a walker; these tests check the rule and, on the card, that each engine applies it and gives the same walkers
as the other sign.
"""
import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import species_kernel as sk

SMALL, LARGE = "exmisa", "Motivating_example"          # 16 and 354 reactions: unsigned and signed sides in gpuknob


def test_rule_by_network_size():
    small, large = gg.load_net(SMALL), gg.load_net(LARGE)
    assert small.nr <= sk.AUTO_UNSIGNED_MAX_REACTIONS < large.nr
    assert sk.auto_unsigned(small, "cuda") is True and sk.auto_unsigned(large, "cuda") is False
    for other in ("metal", "", "cpu"):
        assert sk.auto_unsigned(small, other) is False and sk.auto_unsigned(large, other) is False


@pytest.mark.skipif(not gg.gpu_available(), reason="no GPU")
@pytest.mark.parametrize("name", [SMALL, LARGE])
def test_species_centred_default_follows_rule_same_walkers(name):
    m = gg.load_net(name)
    tau = gg.prepare(m, 200)
    X = gg.tile(m.x0, 512)
    auto = sk.GpuEngine3(m)
    if getattr(auto.backend, "name", "") != "cuda":
        pytest.skip("CUDA only")
    assert auto.unsigned is sk.auto_unsigned(m, "cuda")
    other = sk.GpuEngine3(m, unsigned=not auto.unsigned)
    a, b = auto.segment(X, 5, tau), other.segment(X, 5, tau)
    assert a["flag"] is None and np.array_equal(a["X"], b["X"]) and np.array_equal(a["events"], b["events"])


@pytest.mark.skipif(not gg.gpu_available(), reason="no GPU")
@pytest.mark.parametrize("name", [SMALL, LARGE])
def test_compact_default_follows_rule_same_walkers(name):
    from ezgillespz import compact_kernel as ck
    m = gg.load_net(name)
    tau = gg.prepare(m, 200)
    X = gg.tile(m.x0, 512)
    cap = int(m.ns)
    auto = ck.GpuEngine5(m, cap)
    if getattr(auto.backend, "name", "") != "cuda":
        pytest.skip("CUDA only")
    assert bool(auto.unsigned) is sk.auto_unsigned(m, "cuda")
    other = ck.GpuEngine5(m, cap, unsigned=not auto.unsigned)
    a, b = auto.segment(X, 5, tau), other.segment(X, 5, tau)
    assert a["flag"] is None and np.array_equal(a["X"], b["X"]) and np.array_equal(a["events"], b["events"])
