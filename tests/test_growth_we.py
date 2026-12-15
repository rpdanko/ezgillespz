"""Division as the split (ezgillespz.growth_we): segment_split's first n walkers are GrowthEngine.segment's own, draw
for draw; lineage bookkeeping is exact; the population growth rate of a cell cycle with an exact answer is recovered by
LineageWE; GPU = CPU byte for byte (segment_split and LineageWE iterations)."""
import os

import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz.growth import GrowthEngine
from ezgillespz.growth_we import SplitGrowthEngine, LineageWE

HERE = os.path.dirname(os.path.abspath(__file__))
CELL = os.path.join(HERE, "..", "models", "growing_cell.net")
CELL_KW = dict(mass="Mass", m_ref=40, divide_at=80)

# A cell cycle with an exact growth rate: a phase Ph advances at rate k and the cell divides when Ph reaches K, both
# daughters starting at phase 0. The generation time is Erlang(K, k), so the population grows at Lambda with
# 2 (k / (k + Lambda))^K = 1 (Euler-Lotka): Lambda = k (2^(1/K) - 1).
K_PHASE, K_RATE = 4, 1.0
ERLANG = """begin species
1 Cell() 1
2 Ph() 0
end species
begin reactions
1 1 1,2 %r
end reactions
begin groups
1 Phase 2
end groups
""" % K_RATE


def erlang_split(x, rng):
    x1 = x.copy()
    x1[1] = 0
    return x1, x1.copy()


def erlang(device):
    m = gg.NetModel(ERLANG, "erlang_cycle")
    gg.prepare(m, 200)
    return m, SplitGrowthEngine(m, mass="Phase", m_ref=1, divide_at=K_PHASE, split=erlang_split, device=device)


def cell(device):
    m = gg.load_net(CELL)
    gg.prepare(m, 500)
    return m, SplitGrowthEngine(m, device=device, **CELL_KW)


def chain_plain(m, kw, X, seeds, tau, device, se=None):
    """GrowthEngine.segment chained over seeds; with se, divisions use se's split through its follow_handler."""
    eng = GrowthEngine(m, device=device, **kw)
    handler = eng.handler = se.follow_handler(eng) if se is not None else None
    outs = []
    for s in seeds:
        if handler is not None:
            handler.seed = s
        o = eng.segment(X, s, tau)
        outs.append(o)
        X = o["X"]
    return outs


def check_identity(m, se, kw, n, tau, custom):
    X0 = gg.tile(m.x0, n)
    seeds = [11, 12, 13]
    plain = chain_plain(m, kw, X0, seeds, tau, "cpu", se if custom else None)
    X, born = X0, 0
    for s, p in zip(seeds, plain):
        o = se.segment_split(X, s, tau)
        for k in ("X", "events", "divisions", "seeds"):
            assert np.array_equal(o[k][:n], p[k]), k
        w = np.bincount(o["root"], weights=np.ldexp(1.0, -o["gen"]), minlength=n)
        assert np.all(w == 1.0)                                      # lineage weights 0.5^gen: exactly 1 per root
        assert np.all(o["parent"][:n] == -1) and np.all(o["parent"][n:] >= 0)
        assert np.all((o["birth"] >= 0) & (o["birth"] <= tau))
        born += len(o["X"]) - n
        X = o["X"][:n]                                               # carry the followed lineage
    assert born > 0


def test_segment_split_first_n_are_growth_engine_walkers():
    """Binomial division (the default) on growing_cell, volume-scaled rates: the first n output walkers of
    segment_split are GrowthEngine.segment's, X, events, divisions and generator states, over 3 chained segments."""
    m, se = cell("cpu")
    check_identity(m, se, CELL_KW, 128, 6.0, custom=False)


def test_custom_split_matches_growth_engine_through_follow_handler():
    """A custom split rule, through GrowthEngine's handler (follow_handler): the same walkers."""
    m, se = erlang("cpu")
    check_identity(m, se, dict(mass="Phase", m_ref=1, divide_at=K_PHASE), 128, 3.0, custom=True)


def test_population_growth_rate_is_exact():
    """LineageWE (measure pop, bins on the phase, M = 40) recovers Lambda = k (2^(1/K) - 1) of the Erlang cell cycle.
    The ratio estimator's O(1/M) bias is far below the tolerance here (measured: +0.04 % at M = 10, -0.03 % at 40)."""
    m, se = erlang("cpu")
    lam = K_RATE * (2.0 ** (1.0 / K_PHASE) - 1.0)
    w = LineageWE(se, [0, 1], np.arange(1, K_PHASE), 1.0, M=40, measure="pop", seed=3)
    for _ in range(350):
        w.step()
    g = np.array(w.log_growth[50:])
    b = g.reshape(25, -1).mean(1)                                   # batch means: iterations are correlated
    se_ = b.std(ddof=1) / np.sqrt(len(b))
    assert abs(g.mean() - lam) < 4 * se_ + 0.005 * lam, (g.mean(), lam, se_)
    gl = w.growth_rate(50)                                          # log(mean W_t) / tau: no Jensen bias
    assert abs(gl - lam) < 4 * se_ + 0.005 * lam, (gl, lam, se_)
    assert w.growth_rate(50, how="meanlog") == pytest.approx(g.mean(), rel=1e-12)


def test_stop_masses_are_inherited_by_both_daughters():
    """segment_split(stop=60) with divide_at 80: every walker, daughters 2 included, divides at 60 (a daughter
    inherits its parent's stop mass) and returns stop 60; LineageWE carries the stops through resampling."""
    m, se = cell("cpu")
    o = se.segment_split(gg.tile(m.x0, 128), 31, 6.0, stop=60)
    assert (o["parent"] >= 0).sum() > 0
    assert np.all(o["mass"] < 60) and np.all(o["stop"] == 60)
    o2 = se.segment_split(gg.tile(m.x0, 128), 31, 6.0)
    assert np.all(o2["stop"] == 80) and o2["mass"].max() >= 60


def test_handler_without_pause_rx_is_refused():
    """A division is made by split=; a handler given without pause_rx would never be called, so it is refused."""
    m = gg.load_net(CELL)
    gg.prepare(m, 500)
    with pytest.raises(ValueError):
        SplitGrowthEngine(m, handler=lambda *a: None, **CELL_KW)


def test_lineage_measure_keeps_total_weight():
    """measure lin: both daughters get half the weight, so the total weight stays 1 and log_growth is 0."""
    m, se = erlang("cpu")
    w = LineageWE(se, [0, 1], np.arange(1, K_PHASE), 1.0, M=20, measure="lin", seed=5)
    for _ in range(10):
        w.step()
    assert np.allclose(w.log_growth, 0.0, atol=1e-12) and abs(w.w.sum() - 1.0) < 1e-12


def test_options_are_checked():
    m, se = erlang("cpu")
    with pytest.raises(ValueError):
        LineageWE(se, [0, 1], [], 1.0, measure="both")
    with pytest.raises(ValueError):
        LineageWE(se, [0, 1], [], 1.0, resampler="multinomial")


@pytest.mark.parametrize("build, pc, edges, tau", [
    (cell, [1, 2], np.arange(40, 81, 4), 6.0),
    (erlang, [0, 1], np.arange(1, K_PHASE), 1.0),
])
def test_gpu_equals_cpu(build, pc, edges, tau):
    """segment_split and 12 LineageWE iterations (pop and lin): GPU = CPU, byte for byte."""
    if not gg.gpu_available():
        pytest.skip("needs a GPU")
    res = {}
    for dev in ("cpu", "gpu"):
        m, se = build(dev)
        o = se.segment_split(gg.tile(m.x0, 512), 5, tau)
        runs = []
        for meas in ("pop", "lin"):
            w = LineageWE(se, pc, edges, tau, M=20, measure=meas, seed=21)
            for _ in range(12):
                w.step()
            runs.append((w.X.copy(), w.w.copy(), np.array(w.log_growth), w.events))
        res[dev] = (o, runs)
    oc, og = res["cpu"][0], res["gpu"][0]
    for k in ("X", "events", "divisions", "gen", "root", "parent", "birth", "seeds", "stop"):
        assert np.array_equal(oc[k], og[k]), k
    for a, b in zip(res["cpu"][1], res["gpu"][1]):
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2]) and a[3] == b[3]


# A cell with a fixed ($) species G that carries mass: P is made and degraded, M = P + 10 G. With G = 9 (mass 90) and
# divide_at 80 no binomial split can bring a daughter below the stop (G is copied to both): the split loop used to run
# forever. With G = 3 (mass 30) the cell divides normally.
FIXED_CELL = """begin parameters
    1 kb 10.0
    2 kd 0.05
end parameters
begin species
    1 P() 30
    2 $G() %d
end species
begin reactions
    1 2 1,2 kb
    2 1 0 kd
end reactions
begin groups
    1 Mass 1,10*2
end groups
"""


def test_divide_guard_fixed_mass_at_or_above_stop_raises():
    """SplitGrowthEngine refuses (ValueError) instead of looping forever when the fixed species alone carry mass >= the
    stop: in segment_split's own split loop, and in follow_handler's. divide_at <= 0 is refused at construction."""
    import signal
    for bad in (0, -5):
        m = gg.NetModel(FIXED_CELL % 3, "fixed_cell")
        gg.prepare(m, 200)
        with pytest.raises(ValueError, match="divide_at"):
            SplitGrowthEngine(m, mass="Mass", m_ref=40, divide_at=bad, device="cpu")

    def alarm(*_):
        raise TimeoutError("the split loop did not end")
    old = signal.signal(signal.SIGALRM, alarm) if hasattr(signal, "SIGALRM") else None
    try:
        if old is not None:
            signal.alarm(300)
        m = gg.NetModel(FIXED_CELL % 9, "fixed_cell")
        gg.prepare(m, 200)
        assert m.fixed.tolist() == [False, True]
        se = SplitGrowthEngine(m, mass="Mass", m_ref=40, divide_at=80, device="cpu")
        X = np.tile(np.array([[30, 9]], np.int32), (4, 1))
        with pytest.raises(ValueError, match="fixed"):
            se.segment_split(X, 1, 50.0)
        eng = GrowthEngine(m, mass="Mass", m_ref=40, divide_at=80, device="cpu")
        eng.handler = h = se.follow_handler(eng)
        h.seed = 1
        with pytest.raises(ValueError, match="fixed"):
            eng.segment(X.copy(), 1, 50.0)
        # stop= below the fixed mass is refused the same way
        m3 = gg.NetModel(FIXED_CELL % 3, "fixed_cell")
        gg.prepare(m3, 200)
        se3 = SplitGrowthEngine(m3, mass="Mass", m_ref=40, divide_at=80, device="cpu")
        X3 = np.tile(np.array([[30, 3]], np.int32), (4, 1))
        with pytest.raises(ValueError, match="fixed"):
            se3.segment_split(X3, 1, 50.0, stop=np.full(4, 30, np.int64))
        # fixed mass 30 < 80: divides and every walker ends below its stop
        o = se3.segment_split(X3, 1, 5.0)                 # short: the population doubles every ~2 time units
        assert int(o["divisions"].sum()) > 0
        assert ((o["X"].astype(np.int64) @ se3.wm) < 80).all()
        assert (o["X"][:, 1] == 3).all()                   # G copied to every daughter
    finally:
        if old is not None:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)


def test_resample_per_bin_equals_resample_for_equal_targets():
    """M per bin (prototype split_growth 5): resample_per_bin with full(nbins, M) is
    weighted_ensemble.resample(bins, w, M) after the same seed (both legacy Numba RNG and explicit per-bin streams),
    weights and parents; the systematic resampler with an array of one value is the int's. With unequal targets every
    occupied bin b ends with Mb[b] walkers and keeps its weight."""
    from ezgillespz import weighted_ensemble as we
    from ezgillespz.growth_we import resample_per_bin, systematic
    rng = np.random.default_rng(5)
    for case in range(60):
        nb = int(rng.integers(1, 61)); n = int(rng.integers(1, 401)); M = int(rng.integers(1, 51))
        bins = rng.integers(0, nb, n).astype(np.int64); w = rng.random(n); w /= w.sum()
        we._seed(case); a = we.resample(bins, w, M)
        we._seed(case); b = resample_per_bin(bins, w, np.full(nb, M))
        assert all(np.array_equal(x, y) for x, y in zip(a, b)), case
        a_s = we.resample(bins, w, M, seed=case, iteration=3)
        b_s = resample_per_bin(bins, w, np.full(nb, M), seed=case, iteration=3)
        assert all(np.array_equal(x, y) for x, y in zip(a_s, b_s)), ("stream", case)
        c = systematic(bins, w, M, case); d = systematic(bins, w, np.full(nb, M), case)
        assert all(np.array_equal(x, y) for x, y in zip(c, d)), case
        Mb = rng.integers(1, 30, nb)
        for nw, par in (resample_per_bin(bins, w, Mb), resample_per_bin(bins, w, Mb, seed=case, iteration=3),
                        systematic(bins, w, Mb, case)):
            occ = np.unique(bins)
            assert len(nw) == Mb[occ].sum()
            nbin = np.bincount(bins[par], minlength=nb)
            assert np.array_equal(nbin[occ], Mb[occ])
            Wold = np.bincount(bins, weights=w, minlength=nb); Wnew = np.bincount(bins[par], weights=nw, minlength=nb)
            assert np.allclose(Wold, Wnew, rtol=1e-12, atol=0)
    with pytest.raises(ValueError):
        resample_per_bin(bins, w, np.full(nb, M), iteration=1)


def test_resample_different_seeds_differ():
    """Different seeds produce different merge choices for both legacy (we._seed) and per-bin streams (seed=),
    in both we.resample and resample_per_bin, and inside LineageWE.step."""
    from ezgillespz import weighted_ensemble as we
    from ezgillespz.growth_we import resample_per_bin
    rng = np.random.default_rng(7)
    nb, n, M = 8, 300, 12
    bins = rng.integers(0, nb, n).astype(np.int64)
    w = rng.random(n) ** 3; w /= w.sum()
    Mb = np.full(nb, M, np.int64)
    # Legacy Numba RNG via we._seed
    we._seed(11); p1 = we.resample(bins, w, M)[1]
    we._seed(22); p2 = we.resample(bins, w, M)[1]
    we._seed(11); q1 = resample_per_bin(bins, w, Mb)[1]
    we._seed(22); q2 = resample_per_bin(bins, w, Mb)[1]
    assert np.array_equal(p1, q1) and np.array_equal(p2, q2) and not np.array_equal(p1, p2)
    # Explicit per-bin streams
    ps1 = we.resample(bins, w, M, seed=11, iteration=0)[1]
    ps2 = we.resample(bins, w, M, seed=22, iteration=0)[1]
    qs1 = resample_per_bin(bins, w, Mb, seed=11, iteration=0)[1]
    qs2 = resample_per_bin(bins, w, Mb, seed=22, iteration=0)[1]
    assert np.array_equal(ps1, qs1) and np.array_equal(ps2, qs2) and not np.array_equal(ps1, ps2)
    # LineageWE.step with identical segment_split output (fixed propagation) and different resampling seeds b:
    # must choose different parents in both legacy and per-bin stream modes, for int M and per-bin array Mb.
    edges = np.arange(1, K_PHASE)
    m, se = erlang("cpu")
    base_X = np.tile(m.x0, (120, 1))
    base_X[:, 1] = rng.integers(0, K_PHASE, 120)
    base_X[:, 0] = np.arange(1, 121, dtype=np.int32)                # distinct states so parent choice is visible in X
    base_out = dict(
        X=base_X,
        root=np.arange(120, dtype=np.int64),
        gen=np.zeros(120, dtype=np.int64),
        events=np.ones(120, dtype=np.int64),
        stop=np.full(120, K_PHASE, dtype=np.int64),
    )
    base_w = rng.random(120) ** 3; base_w /= base_w.sum()

    class _FixedSeedSeq:
        def __init__(self, b_val):
            self._b = b_val

        def spawn(self, k):
            return [self] * k

        def generate_state(self, n, dtype=np.uint32):
            return np.array([1, self._b], dtype=dtype)

    for resample_streams in (False, True):
        for M_arg in (8, np.full(len(edges) + 1, 8)):
            outs = []
            for b_val in (11, 22):
                lwe = LineageWE(se, [0, 1], edges, 1.0, M=M_arg, measure="pop", seed=1,
                                resample_streams=resample_streams)
                assert lwe.resample_streams is resample_streams
                lwe.X = base_X.copy()
                lwe.w = base_w.copy()
                lwe.ss = _FixedSeedSeq(b_val)
                lwe.eng = type("_Stub", (), {"segment_split": staticmethod(lambda *a, **kw: base_out)})()
                lwe.step()
                outs.append(lwe.X[:, 0].copy())
            assert not np.array_equal(outs[0], outs[1]), (resample_streams, np.ndim(M_arg))


@pytest.mark.parametrize("resampler,resample_streams", [("westpa", False), ("westpa", True), ("systematic", False)])
def test_lineage_we_m_array_of_one_value_is_the_int(resampler, resample_streams):
    """LineageWE with M = full(len(edges) + 1, 20) gives M = 20's walkers, weights and growth rates at every iteration."""
    edges = np.arange(1, K_PHASE)
    runs = []
    for M in (20, np.full(len(edges) + 1, 20)):
        m, se = erlang("cpu")
        w = LineageWE(se, [0, 1], edges, 1.0, M=M, measure="pop", seed=9, resampler=resampler,
                      resample_streams=resample_streams)
        it = []
        for _ in range(15):
            w.step()
            it.append((w.X.copy(), w.w.copy()))
        runs.append((it, np.array(w.log_growth), w.events))
    for (xa, wa), (xb, wb) in zip(runs[0][0], runs[1][0]):
        assert np.array_equal(xa, xb) and np.array_equal(wa, wb)
    assert np.array_equal(runs[0][1], runs[1][1]) and runs[0][2] == runs[1][2]


def test_lineage_we_unequal_m_per_bin():
    """Unequal M per bin: after each iteration every occupied bin holds M[b] walkers; a wrong shape, a non-integer or
    an entry below 1 is refused."""
    edges = np.arange(1, K_PHASE)
    Mb = np.array([10, 30, 10, 30])
    m, se = erlang("cpu")
    w = LineageWE(se, [0, 1], edges, 1.0, M=Mb, measure="pop", seed=4)
    assert len(w.X) == Mb[0]                                        # n0 = M of x0's bin (phase 0: bin 0)
    for _ in range(10):
        w.step()
        b = np.digitize(w.X.astype(np.int64) @ np.array([0, 1]), edges)
        occ = np.unique(b)
        assert np.array_equal(np.bincount(b, minlength=len(Mb))[occ], Mb[occ])
        assert w.w.sum() == pytest.approx(1.0, rel=1e-12)
    for bad in (np.array([10, 30, 10]), np.array([10.0, 30, 10, 30]), np.array([10, 0, 10, 30])):
        with pytest.raises(ValueError):
            LineageWE(se, [0, 1], edges, 1.0, M=bad)
