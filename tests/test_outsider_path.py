"""The outsider path (consolidation step 4, audit 1 Dec 2026): example models found by name, gg.simulate's time course
against an exact law, and a GPU error that says why. CPU only; a few seconds."""
import math
import os

import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import timecourse


def test_models_dir_and_names():
    assert os.path.isdir(gg.MODELS_DIR)
    names = gg.list_models()
    for nm in ("birth_death", "schlogl", "exmisa"):
        assert nm in names
    assert gg.load_net("birth_death").species == ["A()"]
    assert gg.load_net("birth_death.net").species == ["A()"]
    with pytest.raises(FileNotFoundError, match="example models are"):
        gg.load_net("no_such_model_here")


def test_packaged_models_listed_in_pyproject():
    # a pip install ships the top-level .net/.xml files of models/ as ezgillespz/models
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    text = open(os.path.join(root, "pyproject.toml"), encoding="utf-8").read()
    assert '"ezgillespz.models" = "models"' in text
    assert '"ezgillespz.models" = ["*.net", "*.xml"' in text       # (then LICENSES.md, the models' licences)


def test_simulate_birth_death_law():
    # 0 -> A at kb = 20, A -> 0 at kd = 1, from A = 0: A(t) ~ Poisson(20 (1 - e^-t)) exactly
    n, times = 20000, [0.0, 0.5, 1.0, 3.0, 10.0]
    tc = gg.simulate("birth_death", n=n, times=times, seed=11)
    assert tc.data.shape == (5, n, 1) and tc.data.dtype == np.int32
    assert np.all(tc["A"][0] == 0)
    for i, t in enumerate(times[1:], 1):
        lam = 20.0 * (1.0 - math.exp(-t))
        z = (tc.mean("A")[i] - lam) / math.sqrt(lam / n)
        assert abs(z) < 5, (t, tc.mean("A")[i], lam, z)
        assert abs(tc.std("A")[i] ** 2 / lam - 1.0) < 0.1         # Poisson: variance = mean


def test_simulate_steps_are_not_replays():
    # a seed repeated across steps replays the same draws; then A(t1 + dt) - A(t1) would be equal in law for
    # every step from the same state. Here the stationary walkers at t = 30 and t = 31 must be nearly uncorrelated.
    tc = gg.simulate("birth_death", n=20000, times=[30.0, 31.0, 32.0], seed=5)
    a, b = tc["A"][1].astype(float), tc["A"][2].astype(float)
    r = np.corrcoef(a, b)[0, 1]
    assert abs(r - math.exp(-1.0)) < 0.05                           # corr(A(t), A(t + 1)) = e^-kd at stationarity


def test_simulate_reproducible_and_seed_dependent():
    a = gg.simulate("birth_death", n=2000, times=[1.0, 2.0], seed=7)
    b = gg.simulate("birth_death", n=2000, times=[1.0, 2.0], seed=7)
    c = gg.simulate("birth_death", n=2000, times=[1.0, 2.0], seed=8)
    assert np.array_equal(a.data, b.data)
    assert not np.array_equal(a.data, c.data)


def test_simulate_observe_and_repeated_times():
    tc = gg.simulate("schlogl", n=500, times=[0.0, 1.0, 1.0], seed=1, observe=["X", "Xtot"])
    assert tc.names == ["X", "Xtot"] and tc.data.dtype == np.float64
    assert np.array_equal(tc["X"], tc["Xtot"])
    assert np.array_equal(tc["X"][1], tc["X"][2])
    with pytest.raises(KeyError, match="neither a species nor a group"):
        gg.simulate("schlogl", n=10, times=[1.0], observe=["nope"])
    with pytest.raises(KeyError, match="not in this time course"):
        tc["nope"]


@pytest.mark.parametrize("times", [[], [1.0, 0.5], [-1.0], [float("nan")], [float("inf")]])
def test_simulate_refuses_bad_times(times):
    with pytest.raises(ValueError):
        gg.simulate("birth_death", n=10, times=times)


def test_simulate_refuses_huge_time_course(monkeypatch):
    monkeypatch.setattr(timecourse, "_MAX_BYTES", 1000)
    with pytest.raises(MemoryError, match="observe="):
        gg.simulate("birth_death", n=1000, times=[1.0])


def test_why_no_gpu_names_a_cause():
    why = gg.why_no_gpu()
    if gg.gpu_available():
        assert why is None
    else:
        assert isinstance(why, str) and why
        m = gg.load_net("birth_death")
        m.set_scale(40)
        with pytest.raises(RuntimeError, match="device='cpu' runs"):
            gg.make_engine(m, "compact", "gpu")


@pytest.mark.skipif(not gg.gpu_available(), reason="no GPU backend")
@pytest.mark.parametrize("name", ["birth_death", "exmisa"])
def test_simulate_gpu_equals_cpu(name):
    # kind="auto" picks the same kind on both devices, so the same seed gives the same walkers
    kw = dict(n=4096, times=[0.0, 0.5, 2.0], seed=21)
    m = gg.load_net(name)
    gg.prepare(m)                           # one scale for both devices
    a = gg.simulate(m, device="cpu", **kw)
    b = gg.simulate(m, device="gpu", **kw)
    if gg.gpu_backend() == "cuda":
        assert np.array_equal(a.data, b.data)
    else:                                   # Metal: about 1 walker in 1,000 one event away (KNOWN_ISSUES #19)
        assert np.mean(np.any(a.data != b.data, axis=(0, 2))) < 0.01


@pytest.mark.skipif(gg.gpu_available(), reason="checks the no-GPU message")
def test_engine_classes_say_why_no_gpu():
    # the GPU engine classes built directly (not through make_engine) give the same cause
    from ezgillespz.species_kernel import GpuEngine3
    from ezgillespz.compact_kernel import GpuEngine5, capacity_for
    m = gg.load_net("birth_death")
    m.set_scale(40)
    for build in (lambda: GpuEngine3(m), lambda: GpuEngine5(m, capacity_for(m.ns, m.ns))):
        with pytest.raises(RuntimeError, match="no GPU backend available: .*device='cpu' runs"):
            build()
