"""CUDA walker waves on the compact engine (GpuEngine5(wave=...)) and the explicit per-walker seed vector (seeds=).

A wave is a full segment on a slice of the slot tables and of the run's seed vector, so every walker is the walker of
the one-launch segment bit for bit; wave="auto" only chooses among such arms by timing. Measured on
17 models x 16k/64k/256k walkers (RTX 5070 Ti): identity, GPU = CPU and the timing gates pass.
"""
import os

import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import compact_kernel as ck

SIM = os.environ.get("NUMBA_ENABLE_CUDASIM") == "1"
try:
    from ezgillespz._cuda import CUDA_IMPORT_ERROR, cuda as _cuda

    HAVE_CUDA = CUDA_IMPORT_ERROR is None and bool(_cuda.is_available())
except Exception:
    HAVE_CUDA = False
cuda_only = pytest.mark.skipif(not HAVE_CUDA, reason="no CUDA GPU (waves are a CUDA option)")


def _same(a, b):
    return (a["X"] == b["X"]).all() and (a["events"] == b["events"]).all()


def test_cpu_seeds_slice_is_the_same_walkers():
    """A walker run on its slice of seeds_for(n, seed) is the walker of the full run."""
    m = gg.load_net("toggle2_fn")
    tau = gg.prepare(m, 200)
    X = gg.tile(m.x0, 64)
    e = gg.make_engine(m, "compact", "cpu")
    full = e.segment(X, 7, tau)
    S = ck.seeds_for(64, 7)
    part = e.segment(X[16:48], None, tau, seeds=S[16:48])
    assert (part["X"] == full["X"][16:48]).all() and (part["events"] == full["events"][16:48]).all()


def test_seed_vector_checks():
    with pytest.raises(ValueError, match="shape"):
        ck.seed_vector(4, None, np.arange(1, 4, dtype=np.uint64))
    with pytest.raises(ValueError, match="non-negative"):
        ck.seed_vector(2, None, np.array([1, -1]))
    with pytest.raises(ValueError, match="non-negative"):
        ck.seed_vector(2, None, np.array([1.0, 2.0]))
    assert (ck.seed_vector(3, 5) == ck.seeds_for(3, 5)).all()


@cuda_only
@pytest.mark.parametrize("bad", [-1, 1.5, True, "fast"])
def test_wave_option_checks(bad):
    m = gg.load_net("birth_death")
    gg.prepare(m, 10)
    with pytest.raises(ValueError, match="wave"):
        gg.make_engine(m, "compact", "gpu", wave=bad)


@cuda_only
@pytest.mark.parametrize("name", ["Motivating_example", "toggle2_fn"])
def test_waves_are_the_one_launch_walkers_and_the_cpu(name):
    m = gg.load_net(name)
    tau = gg.prepare(m, 30 if SIM else 500)
    n, w = (40, 16) if SIM else (1000, 96)
    X = gg.tile(m.x0, n)
    c = gg.make_engine(m, "compact", "cpu").segment(X, 11, tau, chunks=2)
    one = gg.make_engine(m, "compact", "gpu").segment(X, 11, tau, chunks=2)
    wav = gg.make_engine(m, "compact", "gpu", wave=w).segment(X, 11, tau, chunks=2)
    assert one["wave"] == 0 and wav["wave"] == w and wav["waves"] == -(-n // w)
    assert _same(one, wav) and _same(c, wav)
    # count=True concatenates the per-walker reaction counts too
    a = gg.make_engine(m, "compact", "gpu").segment(X, 12, tau, count=True)
    b = gg.make_engine(m, "compact", "gpu", wave=w).segment(X, 12, tau, count=True)
    assert _same(a, b) and (a["counts"] == b["counts"]).all()


@cuda_only
def test_auto_wave_picks_an_offered_arm_once_and_keeps_the_walkers(monkeypatch):
    monkeypatch.setattr(ck, "WAVE_ARMS", (16, 32) if SIM else (256, 512))
    m = gg.load_net("Motivating_example")
    tau = gg.prepare(m, 30 if SIM else 500)
    n = 48 if SIM else 1500
    X = gg.tile(m.x0, n)
    one = gg.make_engine(m, "compact", "gpu").segment(X, 21, tau)
    e = gg.make_engine(m, "compact", "gpu", wave="auto")
    o = e.segment(X, 21, tau)
    assert set(e.wave_picks) == {n} and e.wave_picks[n] in (0,) + ck.WAVE_ARMS and o["wave"] == e.wave_picks[n]
    assert _same(one, o)
    pick = e.wave_picks[n]
    o2 = e.segment(X, 22, tau)                              # cached: no second pilot, same pick
    assert e.wave_picks == {n: pick} and o2["wave"] == pick
    small = e.segment(X[:8], 23, tau)                       # below every arm: one launch, no pilot
    assert e.wave_picks[8] == 0 and small["wave"] == 0
