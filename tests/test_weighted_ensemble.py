"""Weighted-ensemble bookkeeping."""
import numpy as np
import ezgillespz as gg
from ezgillespz import weighted_ensemble as we


def test_resample_conserves_weight_per_bin():
    rng = np.random.default_rng(1)
    bins = rng.integers(0, 5, 300); w = rng.random(300); w /= w.sum()
    we._seed(3)
    w2_leg, p_leg = we.resample(bins, w, 10)
    w2_str, p_str = we.resample(bins, w, 10, seed=3)
    for w2, parents in ((w2_leg, p_leg), (w2_str, p_str)):
        assert len(w2) == 10 * len(np.unique(bins))
        for b in np.unique(bins):
            assert np.isclose(w2[bins[parents] == b].sum(), w[bins == b].sum())
    # Default path uses we._seed (legacy Numba RNG), so different seeds resample differently.
    we._seed(11); p1 = we.resample(bins, w, 10)[1]
    we._seed(22); p2 = we.resample(bins, w, 10)[1]
    assert not np.array_equal(p1, p2)
    # Per-bin stream options require an explicit seed so callers cannot silently get a fixed stream.
    for kw in (dict(iteration=1), dict(parallel=True), dict(parallel=False)):
        try:
            we.resample(bins, w, 10, **kw)
        except ValueError:
            pass
        else:
            raise AssertionError("resample(%r) without seed must raise" % (kw,))
    try:
        we.resample_serial(bins, w, 10, seed=None)
    except ValueError:
        pass
    else:
        raise AssertionError("resample_serial(seed=None) must raise")


def test_sort_orders():
    """sort defaults to True ("asc", fewest first) and resample_streams defaults to False; sort="desc" puts the
    busiest parents first. On the CPU the sorted walkers are dealt out to the threads in turn, so each thread's block
    is in order. Weight is kept either way."""
    import numba as nb
    m = gg.load_net("schlogl")
    default_sim = we.WeightedEnsemble(m, [[1.0]], we.RectBins([np.arange(100.0, 400, 30.0)]), 6, 0.25,
                                      engine="generated", device="cpu", seed=4)
    assert default_sim.sort is True and default_sim.resample_streams is False
    T = max(1, nb.get_num_threads())
    for sort, sign in (("asc", 1), ("desc", -1), (True, 1)):
        sim = we.WeightedEnsemble(m, [[1.0]], we.RectBins([np.arange(100.0, 400, 30.0)]), 6, 0.25, engine="generated",
                                  device="cpu", seed=4, sort=sort)
        sim.run(3)
        assert np.isclose(sim.w.sum(), 1.0)
        k = np.asarray(sim.key); n = len(k)
        sizes = [len(range(t, n, T)) for t in range(T)]
        start = 0
        for size in sizes:
            block = k[start:start + size]
            assert (np.diff(sign * block) >= 0).all(), sort
            start += size
    try:
        we.WeightedEnsemble(m, [[1.0]], we.RectBins([np.arange(100.0, 400, 30.0)]), 6, 0.25, engine="generated", device="cpu", sort="up")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown sort order must be refused")


def test_run_keeps_total_weight_and_recycles():
    m = gg.load_net("schlogl")
    sim = we.WeightedEnsemble(m, [[1.0]], we.RectBins([np.arange(100.0, 400, 30.0)]), 6, 0.25,
                              target=lambda pc: pc[:, 0] >= 200, engine="generated", device="cpu", seed=2)
    sim.run(15)
    assert np.isclose(sim.w.sum() + 0.0, 1.0)
    assert len(sim.flux) == 15 and all(f >= 0 for f in sim.flux)
    assert (sim.last["pcoord"][:, 0] < 200).all()          # recycled walkers are back at the start


def test_adaptive_voronoi_rules():
    """Nearest centre, ties to the lowest centre; the farthest walker (first of equals) becomes the next centre, one per
    iteration, up to max_centers; nothing is added when every walker sits on a centre."""
    bins = we.AdaptiveVoronoiBins([[0.0, 0.0]], max_centers=3)
    pc = np.array([[1.0, 0.0], [3.0, 4.0], [0.0, 5.0], [0.0, 0.0]])
    assert (bins.assign(pc) == 0).all()
    bins.update(pc, 1)                                   # distances 1, 5, 5, 0: the first of the two at 5
    assert np.array_equal(bins.centers, [[0.0, 0.0], [3.0, 4.0]])
    assert np.array_equal(bins.assign(np.array([[1.5, 2.0], [2.0, 2.0], [0.0, 5.0]])), [0, 1, 1])   # (1.5, 2) is a tie
    bins.update(pc, 2)
    assert bins.nbins == 3 and np.array_equal(bins.centers[2], [0.0, 5.0])
    bins.update(pc, 3)
    assert bins.nbins == 3                               # max_centers reached
    full = we.AdaptiveVoronoiBins([[0.0, 0.0], [1.0, 0.0]])
    full.update(np.array([[0.0, 0.0], [1.0, 0.0]]), 1)
    assert full.nbins == 2 and full.skipped == 1


def test_adaptive_voronoi_matches_westpa():
    """Same bins as WESTPA's VoronoiBinMapper with WEBNG's distance function, and the same new centre as WESTPA's
    adaptive Voronoi plugin, on integer progress coordinates (many ties), as in the gene switch. Needs WESTPA."""
    pytest = __import__("pytest")
    pytest.importorskip("westpa")
    pytest.importorskip("scipy")
    from westpa.core.binning import VoronoiBinMapper
    from scipy.spatial.distance import cdist

    def dfunc(p, centers):                               # WEBNG's, as `webng setup` writes it
        return np.array(cdist(np.array([p]), centers)[0], dtype=p.dtype)

    rng = np.random.default_rng(5)
    ours = we.AdaptiveVoronoiBins([[4.0, 18.0]], max_centers=40)
    centers = np.array([[4.0, 18.0]], np.float32)
    for it in range(1, 40):
        pc = rng.integers(0, 40, size=(500, 2)).astype(np.float32)
        assert np.array_equal(VoronoiBinMapper(dfunc, centers).assign(pc), ours.assign(pc))
        d = np.array([min(dfunc(p, centers)) for p in pc])                 # the plugin's update_centers
        centers = np.vstack((centers, pc[np.where(d == d.max())[0][0]]))
        ours.update(pc, it)
        assert np.array_equal(centers.astype(np.float64), ours.centers)


def test_adaptive_voronoi_in_the_loop():
    """In the loop a centre is added after every iteration, every occupied bin is filled to the target, weight is kept."""
    m = gg.load_net("exmisa")
    pc0 = np.array([m.groups[g] for g in ("Atot", "Btot")]) @ m.x0
    bins = we.AdaptiveVoronoiBins([pc0], max_centers=6)
    sim = we.WeightedEnsemble(m, ["Atot", "Btot"], bins, 8, 20.0, engine="generated", device="cpu", seed=3)
    for it in range(1, 8):
        sim.step()
        assert bins.nbins == min(1 + it, 6) or bins.skipped
        assert np.isclose(sim.w.sum(), 1.0)
        assert len(sim.w) == 8 * len(np.unique(sim.last["bins"]))
    assert sim.timing["bin_update"] > 0.0


def _cases(rng, k):
    for case in range(k):
        n = int(rng.integers(50, 4000))
        bins = rng.integers(0, int(rng.integers(8, 200)), n).astype(np.int64)
        w = rng.random(n) ** 3
        if case % 3 == 0:
            w = np.round(w * 40) + 1.0                         # many exact ties
        if case % 4 == 1:
            w[rng.integers(0, n, 4)] *= 1e4                    # heavy walkers to split
        if case % 5 == 2:
            w = 10.0 ** rng.uniform(-300, 8, n)                # weights spanning 300 decades
        yield bins, w / w.sum(), int(rng.integers(1, 30)), case


def test_parallel_resample_equals_serial():
    """Every bin draws from its own stream (seed, iteration, bin), so the bins can run in any order on any number of
    threads: the weights and parents are those of the serial version, bit for bit."""
    import numba as nb
    T0 = nb.get_num_threads()
    try:
        for bins, w, target, case in _cases(np.random.default_rng(8), 16):
            a = we.resample_serial(bins, w, target, seed=case, iteration=7)
            for T in sorted({1, 2, T0}):
                nb.set_num_threads(T)
                b = we.resample(bins, w, target, seed=case, iteration=7, parallel=True)
                assert np.array_equal(a[0].view(np.int64), b[0].view(np.int64)) and np.array_equal(a[1], b[1]), (case, T)
    finally:
        nb.set_num_threads(T0)


def test_resample_streams_are_private():
    """The choices depend only on (weights, bins, target, seed, iteration): not on Numba's np.random state or on
    other resampling calls in between. Different iterations or seeds give different choices."""
    import numba as nb

    @nb.njit
    def _burn(k):
        s = 0.0
        for _ in range(k):
            s += np.random.random()
        return s

    rng = np.random.default_rng(3)
    bins = rng.integers(0, 40, 3000); w = rng.random(3000) ** 4; w /= w.sum()
    we._seed(1); a = we.resample(bins, w, 20, seed=11, iteration=5)
    we._seed(2); _burn(12345); we.resample(bins[::-1], w[::-1], 7, seed=99, iteration=0)
    b = we.resample(bins, w, 20, seed=11, iteration=5)
    assert np.array_equal(a[1], b[1]) and np.array_equal(a[0], b[0])
    assert not np.array_equal(a[1], we.resample(bins, w, 20, seed=11, iteration=6)[1])
    assert not np.array_equal(a[1], we.resample(bins, w, 20, seed=12, iteration=5)[1])


def test_resample_unbiased():
    """Averaged over iterations, the weight a parent passes to its children equals its own weight."""
    rng = np.random.default_rng(5)
    n, target, R = 400, 12, 3000
    bins = rng.integers(0, 6, n); w = rng.exponential(1.0, n) ** 2; w /= w.sum()
    tot = np.zeros((R, n))
    for it in range(R):
        w2, par = we.resample(bins, w, target, seed=1, iteration=it)
        assert abs(w2.sum() - 1.0) < 1e-12
        np.add.at(tot[it], par, w2)
    mean, sd = tot.mean(0), tot.std(0, ddof=1)
    ideal = np.array([w[bins == b].sum() for b in bins]) / target
    exact = (np.abs(mean - w) <= 1e-9 * w) & (sd <= 1e-9 * w)           # never merged: weight passed on (to rounding)
    never = (sd == 0) & (mean == 0)                                     # never kept in R draws: only very light walkers
    random = ~exact & ~never
    assert random.sum() > 50
    assert (w[never] < 0.01 * ideal[never]).all()
    z = (mean[random] - w[random]) / (sd[random] / np.sqrt(R))
    assert 0.75 < np.sqrt((z ** 2).mean()) < 1.3 and np.abs(z).max() < 6


def test_interleaved_ensembles_are_independent():
    """With resample_streams=True, two ensembles stepped alternately in one process each give what they give alone
    (with Numba's shared generator, the default, their resampling choices interleave)."""
    m = gg.load_net("schlogl")

    def make(seed):
        return we.WeightedEnsemble(m, [[1.0]], we.RectBins([np.arange(100.0, 400, 30.0)]), 6, 0.25,
                                   engine="generated", device="cpu", seed=seed, resample_streams=True)

    alone = []
    for seed in (4, 5):
        s = make(seed); s.run(3); alone.append((s.w.copy(), np.asarray(s.key).copy()))
    a, b = make(4), make(5)
    for _ in range(3):
        a.run(1); b.run(1)
    for s, (w0, k0) in zip((a, b), alone):
        assert np.array_equal(s.w, w0) and np.array_equal(np.asarray(s.key), k0)


def _we_run(m, seed, kind, device, mle, n_iter=12):
    sim = we.WeightedEnsemble(m, [[1.0]], we.RectBins([np.arange(100.0, 400, 10.0)]), 8, 0.25,
                              target=lambda pc: pc[:, 0] >= 400, engine=kind, device=device, seed=seed, max_launch_events=mle)
    used = []
    eng = sim.engine
    orig = eng.chunks
    eng.chunks = lambda e: used.append(orig(e)) or used[-1]
    sim.run(n_iter)
    return sim, used


def test_chunks_from_expected_events_only():
    """KNOWN_ISSUES #40: with max_launch_events the launch split is ceil(1.5 x expected / N) on either device and
    does not read the measured rate; without it the CPU runs one launch and the GPU splits by the measured rate."""
    m = gg.load_net("schlogl")
    gg.prepare(m, 100)
    e = we.Engine(m, "generated", "cpu", 1, max_launch_events=100)
    for rate in (None, 1.0, 1e12):
        e.rate = rate
        assert e.chunks(1000) == 15 and e.chunks(None) == 1 and e.chunks(66) == 1 and e.chunks(67) == 2
    e.device = "gpu"
    e.rate = 10.0
    assert e.chunks(1000) == 15
    e.max_launch_events = None                         # the default: unchanged behaviour
    assert e.chunks(1000) == 150 and e.chunks(None) == 1
    e.device = "cpu"
    assert e.chunks(1000) == 1
    for bad in (0, -5.0):
        try:
            we.Engine(m, "generated", "cpu", 1, max_launch_events=bad)
        except ValueError:
            pass
        else:
            raise AssertionError("a non-positive max_launch_events must be refused")


def test_max_launch_events_reproducible():
    """Two runs with the same seed and max_launch_events are bit-identical, and segments were really split."""
    m = gg.load_net("schlogl")
    for kind in ("generated", "compact"):
        a, ua = _we_run(m, 5, kind, "cpu", 40)
        b, ub = _we_run(m, 5, kind, "cpu", 40)
        assert ua == ub and max(ua) > 1, (kind, ua)
        assert a.events == b.events and np.array_equal(a.w, b.w) and np.array_equal(a.ens.dense(), b.ens.dense()), kind
