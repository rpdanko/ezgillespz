"""Two models whose GPU engines would otherwise share a cache key must not share compiled kernels or tables.

Regression test: the compact kernel's own key (scale, function source, capacity, variant) does not name the network,
so birth_death (1 species) and exmisa (8 species), which both get capacity 16 and scale 2^50, used to share one cached
kernel pair, and exmisa ran on birth_death's tables. Runs on a GPU or on Numba's CUDA simulator.
"""
import os

import pytest

import ezgillespz as gg

SIM = os.environ.get("NUMBA_ENABLE_CUDASIM") == "1"
pytestmark = pytest.mark.skipif(not gg.gpu_available(), reason="no GPU (set NUMBA_ENABLE_CUDASIM=1 to use the simulator)")


@pytest.mark.parametrize("kind", gg.ENGINES)
def test_second_model_gets_its_own_kernels(kind):
    n, ev = (8, 30.0) if SIM else (2048, 2000.0)
    for name in ("birth_death", "exmisa", "toggle2_fn"):
        m = gg.load_net(name)
        if m.has_functions and kind in ("species-centred", "reaction-centred"):
            continue
        tau = gg.prepare(m, ev)
        X = gg.tile(m.x0, n)
        c = gg.make_engine(m, kind, "cpu").segment(X, 17, tau)
        g = gg.make_engine(m, kind, "gpu").segment(X, 17, tau)
        assert (c["X"] == g["X"]).all() and (c["events"] == g["events"]).all(), (kind, name)


def test_same_model_twice():
    """A second engine of the same model takes the cached kernels (the generated kernel's cache hit used to set the
    wrong attribute, so the second engine failed on its first segment)."""
    n, ev = (8, 30.0) if SIM else (2048, 2000.0)
    m = gg.load_net("exmisa")
    tau = gg.prepare(m, ev)
    X = gg.tile(m.x0, n)
    for kind in gg.ENGINES:
        a = gg.make_engine(m, kind, "gpu").segment(X, 3, tau)
        b = gg.make_engine(m, kind, "gpu").segment(X, 3, tau)
        assert (a["X"] == b["X"]).all() and (a["events"] == b["events"]).all(), kind
