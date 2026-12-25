"""Comprehensive Apple Metal tests for codegen_timevar, score_kernel/we_score, sbml.EventEngine."""
import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import _metal
from ezgillespz import codegen_timevar as tv
from ezgillespz import score_kernel as SK
from ezgillespz import we_score as WS
from ezgillespz.network import NetModel, choose_scale
from ezgillespz.weighted_ensemble import RectBins

pytestmark = pytest.mark.skipif(not _metal.is_available(), reason="no Apple Metal GPU")


def _poison_pool():
    """Fill pooled buffers with 0xDEADBEEF bytes so uninitialized memory reads are caught."""
    _metal.ezg_metal_pool_clear()
    junk = []
    for n in (4096, 16384, 65536):
        arr = _metal.device_array(n, np.uint32, zero=False)
        arr._mapped_view()[:] = 0xDEADBEEF
        junk.append(arr)
    del junk


# ----------------------------------------------------------------------------- codegen_timevar
def test_metal_timevar_chunks_t0_and_poisoned_pool():
    _poison_pool()
    m = gg.load_net("exmisa")
    edges = np.linspace(1.0, 9.0, 81)
    mid = 0.5 * (edges[1:] + edges[:-1])
    rates = {
        0: m.rates[0] * (0.2 + 0.8 * (0.5 + 0.5 * np.sin(2 * np.pi * mid / 4.0))),
        3: m.rates[3] * (0.3 + 0.7 * (0.5 + 0.5 * np.cos(2 * np.pi * mid / 3.0))),
    }
    sched = tv.Schedule(edges, rates)
    tau = tv.prepare_bounded(m, sched, target_events=400)
    X = gg.tile(m.x0, 513)  # odd walker count

    be = gg._backend.get_backend("metal")
    cpu = tv.CpuEngineGT(m, sched)
    gpu = tv.GpuEngineGT(m, sched, backend=be)

    for chunks in (1, 4):
        for t0 in (0.0, 1.37, 8.5):  # before first edge, middle, near/past end
            c = cpu.segment(X, seed=19, tau=tau, t0=t0, chunks=chunks)
            g = gpu.segment(X, seed=19, tau=tau, t0=t0, chunks=chunks)
            for k in ("X", "events", "nulls", "max_total"):
                assert np.array_equal(c[k], g[k]), (chunks, t0, k)


def test_metal_timevar_edge_tau_and_empty():
    m = gg.load_net("schlogl")
    edges = np.linspace(0.0, 2.0, 11)
    sched = tv.Schedule(edges, {0: np.linspace(0.5, 1.5, 10) * m.rates[0]})
    tv.prepare_bounded(m, sched, target_events=50)
    be = gg._backend.get_backend("metal")
    cpu = tv.CpuEngineGT(m, sched)
    gpu = tv.GpuEngineGT(m, sched, backend=be)

    X0 = gg.tile(m.x0, 64)
    c0 = cpu.segment(X0, seed=5, tau=0.0)
    g0 = gpu.segment(X0, seed=5, tau=0.0)
    for k in ("X", "events", "nulls", "max_total"):
        assert np.array_equal(c0[k], g0[k]), k

    Xe = np.zeros((0, m.ns), dtype=np.int32)
    ge = gpu.segment(Xe, seed=5, tau=1.0)
    assert ge["X"].shape == (0, m.ns) and ge["events"].size == 0


# ----------------------------------------------------------------------------- score_kernel / we_score
def test_metal_score_kernel_bit_exact_chunks_and_plant():
    _poison_pool()
    m = gg.load_net("exmisa")
    tau = gg.prepare(m, target_events=300)
    groups = [q % 5 if q % 7 != 0 else -1 for q in range(m.nr)]
    X = gg.tile(m.x0, 517)
    rng = np.random.default_rng(42)
    SC0 = rng.normal(size=(len(X), 5)).astype(np.float64)

    be = gg._backend.get_backend("metal")
    for plant in (None, "flip0"):
        cpu = SK.CpuEngineGS(m, groups, plant=plant)
        gpu = SK.GpuEngineGS(m, groups, backend=be, plant=plant)
        for chunks in (1, 3):
            c = cpu.segment(X, seed=31, tau=tau, chunks=chunks, SC=SC0)
            g = gpu.segment(X, seed=31, tau=tau, chunks=chunks, SC=SC0)
            for k in ("X", "events", "max_total"):
                assert np.array_equal(c[k], g[k]), (plant, chunks, k)
            # 0-ULP bit-for-bit IEEE-754 float64 identity on SC
            assert np.array_equal(c["SC"].view(np.uint64), g["SC"].view(np.uint64)), (plant, chunks)


def test_metal_score_weighted_ensemble_exact():
    from tests.test_we_score import schlogl, run_we, same_we
    m_c = schlogl(20, 2)
    m_g = schlogl(20, 2)
    groups = [0, 1, 2, 3, 0, 1, 2, 3]
    c = run_we(m_c, groups=groups, device="cpu", seed=17, n_iter=15, sort=False)
    g = run_we(m_g, groups=groups, device="metal", seed=17, n_iter=15, sort=False)
    assert same_we(c, g, score=True)
    assert np.array_equal(c.S.view(np.uint64), g.S.view(np.uint64))
    assert np.array_equal(np.array(c.dflux).view(np.uint64), np.array(g.dflux).view(np.uint64))


# ----------------------------------------------------------------------------- sbml.EventEngine
def test_metal_sbml_multi_event_and_functional_state_event():
    pytest.importorskip("libsbml")
    from ezgillespz import sbml
    from tests.test_sbml import _HEAD, _MATH, _ci, _cn, _ap, _reaction

    _poison_pool()
    # Two-species SBML model with BOTH a functional rate law (MM) and TWO state events
    xml = (
        _HEAD % "fn_multi_ev"
        + '<listOfCompartments><compartment id="cell" size="1" constant="true"/></listOfCompartments>'
        + '<listOfSpecies>'
        + '<species id="X" compartment="cell" initialAmount="2" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>'
        + '<species id="Y" compartment="cell" initialAmount="0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>'
        + '</listOfSpecies>'
        + '<listOfParameters>'
        + '<parameter id="kin" value="12.0" constant="true"/>'
        + '<parameter id="Vmax" value="8.0" constant="true"/>'
        + '<parameter id="Km" value="5.0" constant="true"/>'
        + '<parameter id="kdeg" value="0.4" constant="true"/>'
        + '</listOfParameters>'
        + '<listOfReactions>'
        + _reaction("bX", None, "X", _ci("kin"))
        + _reaction("cXY", "X", "Y", _ap("divide", _ap("times", _ci("Vmax"), _ci("X")), _ap("plus", _ci("Km"), _ci("X"))))
        + _reaction("dY", "Y", None, _ap("times", _ci("kdeg"), _ci("Y")))
        + '</listOfReactions>'
        + '<listOfEvents>'
        + '<event id="e1" useValuesFromTriggerTime="true"><trigger initialValue="true" persistent="true">'
        + (_MATH % _ap("geq", _ci("X"), _cn(15)))
        + '</trigger><listOfEventAssignments><eventAssignment variable="X">'
        + (_MATH % _cn(1))
        + '</eventAssignment></listOfEventAssignments></event>'
        + '<event id="e2" useValuesFromTriggerTime="true"><trigger initialValue="true" persistent="true">'
        + (_MATH % _ap("geq", _ap("plus", _ci("X"), _ap("times", _cn(2), _ci("Y"))), _cn(20)))
        + '</trigger><listOfEventAssignments><eventAssignment variable="Y">'
        + (_MATH % _cn(0))
        + '</eventAssignment></listOfEventAssignments></event>'
        + '</listOfEvents></model></sbml>\n'
    )
    sm = sbml.load_sbml(xml)
    sbml.prepare(sm, 6.0)
    X0 = gg.tile(sm.model.x0, 513)

    ec = sbml.EventEngine(sm, device="cpu")
    eg = sbml.EventEngine(sm, device="metal")
    oc = ec.segment(X0, seed=23, tau=6.0)
    og = eg.segment(X0, seed=23, tau=6.0)
    assert oc["stops"].sum() > 0
    for k in ("X", "events", "max_total", "stops"):
        assert np.array_equal(oc[k], og[k]), k

    # Also test direct _launch path and simulate() with device="metal"
    times = [0.0, 2.0, 4.0, 6.0]
    sc = [X.copy() for _, X in sbml.simulate(sm, 257, times, device="cpu", seed=9)]
    sg = [X.copy() for _, X in sbml.simulate(sm, 257, times, device="metal", seed=9)]
    assert all(np.array_equal(a, b) for a, b in zip(sc, sg))
