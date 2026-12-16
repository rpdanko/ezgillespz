"""Regression tests for part 3 of the adversarial review (29 Nov 2026):
codegen_timevar's cache and the schedule's grid, codegen_params' PI length and rate
table, the segment() argument checks on the per-walker-parameter and time-varying engines, schedule keys, and
nf.machine's step count and zero total rate. CPU only."""
import glob
import os

import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import MODELS_DIR
from ezgillespz import codegen_params as cp, codegen_timevar as tv
from ezgillespz.species_kernel import seeds_for

NET = """
begin parameters
    1 k0 20.0
    2 c1 1.0
end parameters
begin species
    1 A() 0
end species
begin reactions
    1 0 1 k0
    2 1 0 c1
end reactions
begin groups
    1 Atot 1
end groups
"""


@pytest.fixture(scope="module")
def m():
    m = gg.NetModel(NET, "sweep1129")
    gg.prepare(m, target_events=200)
    return m


def _gp(m):
    return cp.CpuEngineGP(m, cp.rate_table(m, np.vstack([m.rates, m.rates * 2])))


def _gt(m):
    s = tv.Schedule([0.0, 1.0, 2.0], {0: np.array([20.0, 5.0])})
    tv.prepare_bounded(m, s, target_events=200)
    return tv.CpuEngineGT(m, s)


# ----------------------------------------------------------------------------- Q1: the grid is in the cache key
def test_timevar_cache_keeps_the_grid():
    m = gg.NetModel(NET, "sweep1129_q1")
    sA = tv.Schedule([0.0, 1.0, 2.0], {0: np.array([20.0, 0.0])})
    sB = tv.Schedule([0.0, 10.0, 20.0], {0: np.array([20.0, 0.0])})
    tv.prepare_bounded(m, sA, target_events=100)
    X = gg.tile(m.x0, 4000)
    a = tv.CpuEngineGT(m, sA).segment(X, 3, 5.0)["X"][:, 0].mean()
    b = tv.CpuEngineGT(m, sB).segment(X, 3, 5.0)["X"][:, 0].mean()
    assert abs(a - 0.2316) < 0.1          # exact 20 (1 - e^-1) e^-4
    assert abs(b - 19.865) < 0.5          # exact 20 (1 - e^-5); A's grid gave 0.24
    assert tv._grid_key(sA) != tv._grid_key(sB)


# ----------------------------------------------------------------------------- Q2, Q3: segment() arguments
def test_params_pi_length(m):
    with pytest.raises(ValueError, match="one parameter-set index per walker"):
        _gp(m).segment(gg.tile(m.x0, 100), np.zeros(10, np.int32), 1, 1.0)


@pytest.mark.parametrize("which", ["gp", "gt"])
def test_segment_args_reach_the_new_engines(m, which):
    eng = _gp(m) if which == "gp" else _gt(m)
    call = (lambda X, tau: eng.segment(X, np.zeros(len(X), np.int32), 1, tau)) if which == "gp" else \
           (lambda X, tau: eng.segment(X, 1, tau))
    with pytest.raises(ValueError, match="tau"):
        call(gg.tile(m.x0, 4), float("nan"))
    with pytest.raises(ValueError, match="shape"):
        call(np.zeros((8, 3), np.int32), 1.0)
    with pytest.raises(ValueError, match="negative"):
        call(np.full((8, 1), -5, np.int64), 1.0)
    call(gg.tile(m.x0, 4), 1.0)          # a good call still runs


def test_params_run_inplace_checks(m):
    eng = _gp(m)
    X = np.ascontiguousarray(gg.tile(m.x0, 4), np.int32)
    S = seeds_for(4, 1)
    EV, MX = np.zeros(4, np.int64), np.zeros(4, np.uint64)
    with pytest.raises(ValueError):
        eng.run_inplace(X, np.zeros(2, np.int32), S, EV, MX, 1.0)
    with pytest.raises(ValueError):
        eng.run_inplace(X, np.zeros(4, np.int32), S, EV, MX, float("nan"))


# ----------------------------------------------------------------------------- Q4, Q5: rates and schedule keys
@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
def test_rate_table_refuses_bad_rates(m, bad):
    with pytest.raises(ValueError, match="finite"):
        cp.rate_table(m, np.array([[20.0, 1.0], [bad, 1.0]]))


def test_schedule_refuses_nan():
    with pytest.raises(ValueError, match="finite"):
        tv.Schedule([0.0, 1.0, 2.0], {0: np.array([1.0, float("nan")])})


@pytest.mark.parametrize("q", [-1, 2])
def test_schedule_key_outside_the_reactions(m, q):
    s = tv.Schedule([0.0, 1.0, 2.0], {q: np.array([50.0, 50.0])})
    with pytest.raises(ValueError, match="reactions are numbered"):
        tv.prepare_bounded(m, s, target_events=200)
    with pytest.raises(ValueError, match="reactions are numbered"):
        tv.tables(m, s)


# ----------------------------------------------------------------------------- Q9: a failing pilot is not hidden
class _PilotFailed(Exception):
    pass


def _fail(*a, **k):
    raise _PilotFailed()


def test_failing_pilot_keeps_its_error(monkeypatch):
    m = gg.NetModel(NET, "sweep1129_q9")                  # no scale set yet: the case that hit UnboundLocalError
    s = tv.Schedule([0.0, 1.0, 2.0], {0: np.array([20.0, 5.0])})
    monkeypatch.setattr(gg, "prepare", _fail)
    with pytest.raises(_PilotFailed):
        tv.prepare_bounded(m, s, target_events=200)
    monkeypatch.setattr(cp.nbm, "choose_scale", _fail)
    with pytest.raises(_PilotFailed):
        cp.scale_for(m, np.vstack([m.rates]), 1.0)


# ----------------------------------------------------------------------------- Q6, Q7: nf.machine
def _xml(name):
    return glob.glob(os.path.join(MODELS_DIR, "**", name), recursive=True)[0]


def test_machine_refuses_a_partial_step():
    pytest.importorskip("rbe")
    from ezgillespz.nf import machine
    with pytest.raises(ValueError, match="whole number of steps"):
        machine.run_device(_xml("edg_oscillator.xml"), 4, 11.0, 3.0, "cpu", 1, core=0)
    r = machine.run_device(_xml("edg_oscillator.xml"), 4, 0.3, 0.1, "cpu", 1, core=0)
    assert r["obs"].shape[1] == 3


def test_lazy_model_refuses_sbml():
    pytest.importorskip("rbe")
    from ezgillespz.nf import lazy_model as lz
    with pytest.raises(ValueError, match="no BioNetGen reaction rules"):
        lz.LazyRuleModel(_xml("reset_immigration_death.xml"))
