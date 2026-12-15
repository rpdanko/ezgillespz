"""Two extensions of the generated-code kernel: per-walker parameter tables (ezgillespz.codegen_params) and
time-varying rate constants by thinning (ezgillespz.codegen_timevar).  CPU always; GPU = CPU with a CUDA GPU or
Numba's simulator."""
import os

import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import codegen_kernel as cg, codegen_params as cp, codegen_timevar as tv

SIM = os.environ.get("NUMBA_ENABLE_CUDASIM") == "1"
try:
    from ezgillespz._cuda import CUDA_IMPORT_ERROR, cuda as _cuda

    HAVE_CUDA = CUDA_IMPORT_ERROR is None and bool(_cuda.is_available())
except Exception:
    HAVE_CUDA = False
from ezgillespz import _metal
HAVE_METAL = _metal.is_available()
gpu = pytest.mark.skipif(not HAVE_CUDA, reason="no CUDA GPU (or simulator)")
gpu_any = pytest.mark.skipif(not (HAVE_CUDA or HAVE_METAL), reason="no CUDA or Metal GPU (or simulator)")

CHAIN_NET = """
begin parameters
    1 k0 20.0
    2 c1 1.0
    3 c2 0.5
end parameters
begin species
    1 A() 0
    2 B() 0
end species
begin reactions
    1 0 1 k0
    2 1 2 c1
    3 2 0 c2
end reactions
begin groups
    1 Atot 1
    2 Btot 2
end groups
"""


def _params_case(n, events):
    m = gg.load_net("exmisa")
    tau = gg.prepare(m, target_events=events)
    rng = np.random.default_rng(5)
    R = np.vstack([m.rates, m.rates * rng.uniform(0.5, 1.5, m.nr), m.rates * rng.uniform(0.5, 1.5, m.nr)])
    return m, tau, R, cp.rate_table(m, R), gg.tile(m.x0, n), (np.arange(n) % 3).astype(np.int32)


def test_parameter_table_equals_literal_kernel_cpu():
    """Each parameter set's walkers equal the literal kernel built with that set's constants, at the same scale."""
    m, tau, R, KT, X, PI = _params_case(384, 1000)
    o = cp.CpuEngineGP(m, KT).segment(X, PI, 11, tau)
    assert (o["events"] > 0).all()
    for p in range(3):
        saved = m.rates.copy(); m.rates = R[p]; m.set_scale(m.scale_bits)
        ref = cg.CpuEngineG(m).segment(X, 11, tau)
        m.rates = saved; m.set_scale(m.scale_bits)
        rows = PI == p
        assert np.array_equal(o["X"][rows], ref["X"][rows]) and np.array_equal(o["events"][rows], ref["events"][rows]), p


@pytest.mark.parametrize("name", ["exmisa", "erk_activation", "sir_ring_20"])
def test_parameter_table_auto_style_equals_stored_cpu(name):
    """Review of 6 Dec 2026: CpuEngineGP's default is the trunk's CPU style with the native mulhi; the same walkers
    as style="stored" on every row of the table, including a row with zero rate constants."""
    m = gg.load_net(name)
    tau = gg.prepare(m, target_events=300)
    rng = np.random.default_rng(3)
    z = m.rates.copy()
    z[::3] = 0.0
    R = np.vstack([m.rates, m.rates * rng.uniform(0.5, 1.5, m.nr), z, m.rates * rng.uniform(0.5, 1.5, m.nr)])
    KT = cp.rate_table(m, R)
    X, PI = gg.tile(m.x0, 256), (np.arange(256) % 4).astype(np.int32)
    a = cp.CpuEngineGP(m, KT)
    assert a.style == cg._resolved_style(m, "auto", None, "cpu")[0]
    o, ref = a.segment(X, PI, 7, tau), cp.CpuEngineGP(m, KT, style="stored").segment(X, PI, 7, tau)
    assert np.array_equal(o["X"], ref["X"]) and np.array_equal(o["events"], ref["events"])
    assert (o["events"][PI == 0] > 0).all()


@gpu
@pytest.mark.parametrize("name", ["exmisa", "erk_activation", "sir_ring_20", "Motivating_example"])
def test_parameter_table_auto_style_equals_stored_gpu(name):
    """Review of 6 Dec 2026, GPU half: GpuEngineGP's default is the trunk's GPU style; the same walkers as
    style="stored" and as CpuEngineGP on every row of the table, including a row with zero rate constants."""
    m = gg.load_net(name)
    tau = gg.prepare(m, target_events=60 if SIM else 300)
    rng = np.random.default_rng(3)
    z = m.rates.copy()
    z[::3] = 0.0
    R = np.vstack([m.rates, m.rates * rng.uniform(0.5, 1.5, m.nr), z, m.rates * rng.uniform(0.5, 1.5, m.nr)])
    KT = cp.rate_table(m, R)
    n = 32 if SIM else 2048
    X, PI = gg.tile(m.x0, n), (np.arange(n) % 4).astype(np.int32)
    a = cp.GpuEngineGP(m, KT)
    if a.backend.name == "cuda":
        assert a.style == cg._resolved_style(m, "auto", None, "gpu")[0]
    else:
        assert a.style == "stored"
    o = a.segment(X, PI, 7, tau)
    ref = cp.GpuEngineGP(m, KT, style="stored").segment(X, PI, 7, tau)
    c = cp.CpuEngineGP(m, KT).segment(X, PI, 7, tau)
    for r in (ref, c):
        assert np.array_equal(o["X"], r["X"]) and np.array_equal(o["events"], r["events"])
    assert (o["events"][PI == 0] > 0).all()


def test_parameter_table_rejects_bad_index_and_shape():
    m, tau, R, KT, X, PI = _params_case(8, 100)
    with pytest.raises(ValueError):
        cp.CpuEngineGP(m, KT).segment(X, PI + 3, 1, tau)
    with pytest.raises(ValueError):
        cp.rate_table(m, R[:, :-1])


@gpu
def test_parameter_table_gpu_equals_cpu():
    m, tau, R, KT, X, PI = _params_case(32 if SIM else 4096, 60 if SIM else 1000)
    c = cp.CpuEngineGP(m, KT).segment(X, PI, 11, tau)
    g = cp.GpuEngineGP(m, KT).segment(X, PI, 11, tau)
    assert np.array_equal(c["X"], g["X"]) and np.array_equal(c["events"], g["events"])


def _gated_and_hand_gated_models(r0, r1, r2, r3):
    """Return (base_model_for_gates, hand_gated_literal_model) with identical scale and rates.

    Reaction 0 (`A -> A + B`) is gated on modulator species `M` (index 2, which fluctuates 0..5).
    In the hand-gated model, reaction 0 uses an exact BNG function `if(ObsM > 0, r0, 0.0)`,
    so its fixed-point propensity is identical bit-for-bit to `gates={0: 2}`.
    """
    base_net = f"""
begin parameters
    1 r0 {r0}
    2 r1 {r1}
    3 r2 {r2}
    4 r3 {r3}
end parameters
begin species
    1 A() 3
    2 B() 0
    3 M() 2
end species
begin reactions
    1 1 1,2 r0
    2 2 0 r1
    3 0 3 r2
    4 3 0 r3
end reactions
begin groups
    1 ObsM 3
end groups
"""
    hand_net = f"""
begin parameters
    1 r0 {r0}
    2 r1 {r1}
    3 r2 {r2}
    4 r3 {r3}
end parameters
begin functions
    1 fg() if(ObsM > 0, r0, 0.0)
end functions
begin species
    1 A() 3
    2 B() 0
    3 M() 2
end species
begin reactions
    1 1 1,2 fg
    2 2 0 r1
    3 0 3 r2
    4 3 0 r3
end reactions
begin groups
    1 ObsM 3
end groups
"""
    return gg.NetModel(base_net, "gated_base"), gg.NetModel(hand_net, "hand_gated")


@pytest.mark.parametrize("style", ("stored", "twopass"))
def test_parameter_table_gates_equals_hand_gated_cpu(style):
    """Gated CpuEngineGP equals literal CpuEngineG of the hand-gated model, for both stored and twopass."""
    R = np.array([
        [1.5, 0.3, 0.8, 1.2],
        [2.5, 0.5, 0.4, 0.9],
        [0.75, 0.2, 1.5, 1.0],
    ], dtype=np.float64)
    m, _ = _gated_and_hand_gated_models(*R[0])
    scale = 30
    m.set_scale(scale)
    KT = cp.rate_table(m, R)
    n = 192
    rng = np.random.default_rng(13)
    X = np.column_stack([
        rng.integers(1, 5, size=n, dtype=np.int32),
        np.zeros(n, dtype=np.int32),
        rng.integers(0, 4, size=n, dtype=np.int32),
    ])
    PI = (np.arange(n) % 3).astype(np.int32)
    tau = 4.0
    o = cp.CpuEngineGP(m, KT, style=style, gates={0: 2}).segment(X, PI, 29, tau, chunks=2)
    assert (o["events"] > 0).sum() > n // 2
    for p in range(3):
        _, hm = _gated_and_hand_gated_models(*R[p])
        hm.set_scale(scale)
        ref = cg.CpuEngineG(hm, style=style).segment(X, 29, tau, chunks=2)
        rows = PI == p
        assert np.array_equal(o["X"][rows], ref["X"][rows]), (style, p)
        assert np.array_equal(o["events"][rows], ref["events"][rows]), (style, p)

    # Also verify consumed-reactant gate: `on + room -> on + pol` with gates={0: 2} drops mass-action `U(x_room)`
    consumed_net = """
begin species
    1 on() 2
    2 pol() 0
    3 room() 50
end species
begin reactions
    1 1,3 1,2 1.0
    2 2 3 0.25
end reactions
"""
    mc = gg.NetModel(consumed_net, "gated_consumed")
    mc.set_scale(30)
    KTc = cp.rate_table(mc, np.array([[1.0, 0.25], [2.0, 0.5]]))
    Xc50 = gg.tile(mc.x0, 64)
    Xc20 = Xc50.copy(); Xc20[:, 2] = 20
    PIc = (np.arange(64) % 2).astype(np.int32)
    o50 = cp.CpuEngineGP(mc, KTc, style=style, gates={0: 2}).segment(Xc50, PIc, 7, 0.5)
    o20 = cp.CpuEngineGP(mc, KTc, style=style, gates={0: 2}).segment(Xc20, PIc, 7, 0.5)
    # While room > 0 throughout the short segment, pol counts and events are identical regardless of initial room.
    assert (o20["X"][:, 2] > 0).all()
    assert np.array_equal(o50["X"][:, 1], o20["X"][:, 1])
    assert np.array_equal(o50["events"], o20["events"])
    assert np.all(o50["X"][:, 1] + o50["X"][:, 2] == 50)


@gpu_any
@pytest.mark.parametrize("style", ("stored", "twopass"))
def test_parameter_table_gates_equals_hand_gated_gpu(style):
    """Gated GpuEngineGP equals literal hand-gated model on CUDA and Metal for both stored and twopass."""
    R = np.array([
        [1.5, 0.3, 0.8, 1.2],
        [2.5, 0.5, 0.4, 0.9],
        [0.75, 0.2, 1.5, 1.0],
    ], dtype=np.float64)
    m, _ = _gated_and_hand_gated_models(*R[0])
    scale = 30
    m.set_scale(scale)
    KT = cp.rate_table(m, R)
    n = 32 if SIM else 192
    rng = np.random.default_rng(13)
    X = np.column_stack([
        rng.integers(1, 5, size=n, dtype=np.int32),
        np.zeros(n, dtype=np.int32),
        rng.integers(0, 4, size=n, dtype=np.int32),
    ])
    PI = (np.arange(n) % 3).astype(np.int32)
    tau = 1.0 if SIM else 4.0
    c = cp.CpuEngineGP(m, KT, style=style, gates={0: 2}).segment(X, PI, 29, tau, chunks=2)
    g = cp.GpuEngineGP(m, KT, style=style, gates={0: 2}).segment(X, PI, 29, tau, chunks=2)
    assert np.array_equal(g["X"], c["X"]), style
    assert np.array_equal(g["events"], c["events"]), style
    for p in range(3):
        _, hm = _gated_and_hand_gated_models(*R[p])
        hm.set_scale(scale)
        ref = cg.CpuEngineG(hm, style=style).segment(X, 29, tau, chunks=2)
        rows = PI == p
        assert np.array_equal(g["X"][rows], ref["X"][rows]), (style, p)
        assert np.array_equal(g["events"][rows], ref["events"][rows]), (style, p)


@gpu_any
def test_generated_schedule_validation_cross_platform():
    """GpuEngineG validates schedule/refill_k/persistent_blocks and warns when ignored on non-Metal backends."""
    m = gg.load_net("exmisa")
    gg.prepare(m, target_events=60)
    with pytest.raises(ValueError, match="schedule"):
        cg.GpuEngineG(m, schedule="refil")
    with pytest.raises(ValueError, match="refill_k"):
        cg.GpuEngineG(m, refill_k=0)
    with pytest.raises(ValueError, match="persistent_blocks"):
        cg.GpuEngineG(m, persistent_blocks=0)
    if HAVE_CUDA:
        with pytest.warns(UserWarning, match="ignoring"):
            cg.GpuEngineG(m, backend=gg._backend.get_backend("cuda"), gpu_sort=True)
        with pytest.warns(UserWarning, match="ignoring"):
            cg.GpuEngineG(m, backend=gg._backend.get_backend("cuda"), schedule="refill")


def _timevar_case():
    m = gg.NetModel(CHAIN_NET, "chain_tv")
    P = 4.0
    edges = np.linspace(0.0, 2 * P, 2 * 50 + 1)
    mid = 0.5 * (edges[1:] + edges[:-1])
    sched = tv.Schedule(edges, {0: 20.0 * (1.0 + 0.8 * np.sin(2 * np.pi * mid / P))})
    tv.prepare_bounded(m, sched, target_events=100)
    return m, sched, P


def test_time_varying_rates_match_exact_means_cpu():
    """Forced production in a chain from empty: A and B are Poisson with means from the exact linear ODE on the grid."""
    from codegen_timevar_check import _exact_means          # validation/ is on sys.path (conftest)
    m, sched, P = _timevar_case()
    n = 20000
    exact = _exact_means(sched, sched.rates[0], 1.0, 0.5, [P])
    o = tv.CpuEngineGT(m, sched).segment(gg.tile(m.x0, n), 3, P / 2, t0=0.0)
    o = tv.CpuEngineGT(m, sched).segment(o["X"], 4, P / 2, t0=P / 2)
    ex = exact[P]
    z = (o["X"].mean(0) - ex) / np.sqrt(ex / n)
    assert np.abs(z).max() < 4.5, z
    assert o["nulls"].sum() > 0 and 0.5 < o["events"].sum() / (o["events"].sum() + o["nulls"].sum()) < 0.95


def test_schedule_validation():
    with pytest.raises(ValueError):
        tv.Schedule([0.0, 1.0, 3.0], {0: np.ones(2)})            # not uniform
    with pytest.raises(ValueError):
        tv.Schedule([0.0, 1.0, 2.0], {0: np.ones(3)})            # wrong length


@gpu_any
def test_time_varying_rates_gpu_equals_cpu():
    m, sched, P = _timevar_case()
    X = gg.tile(m.x0, 32 if SIM else 4096)
    c = tv.CpuEngineGT(m, sched).segment(X, 7, P / 4 if SIM else P / 2, t0=P / 3)
    g = tv.GpuEngineGT(m, sched).segment(X, 7, P / 4 if SIM else P / 2, t0=P / 3)
    for k in ("X", "events", "nulls"):
        assert np.array_equal(c[k], g[k]), k
