"""Score-carrying walkers (ezgillespz.score_kernel, ezgillespz.we_score).

The score walker must be the generated walker plus score lines only (so the trajectory is that kernel's bit for bit),
score=None must be WeightedEnsemble itself, the score must not change a single walker, GPU = CPU for the score too,
and the score must be an unbiased estimator of the derivative (an exact case, with a planted sign flip as control).
The full statistical check of the weighted-ensemble gradient against an exact reference (Schlogl, 4-64 parameters)
is a separate, longer check, not this file.
"""
import math
import re

import numpy as np
import pytest

import ezgillespz
from ezgillespz import codegen_kernel as cg
from ezgillespz import score_kernel as SK
from ezgillespz import we_score as WS
from ezgillespz.network import NetModel, choose_scale
from ezgillespz.weighted_ensemble import RectBins, WeightedEnsemble

BETA, DELTA, KAPPA1, KAPPA2 = 60.0, 77.0, 18.0, 1.0


def schlogl(Omega=20, m=1):
    """Schlogl with each channel split into m identical reactions (one score parameter per reaction)."""
    c = [BETA * Omega, DELTA, KAPPA1 / Omega, KAPPA2 / Omega ** 2]
    L = ["begin parameters"] + ["    %d c%d %.17g" % (j + 1, j, c[j] / m) for j in range(4)]
    L += ["end parameters", "begin species", "    1 X() %d" % Omega, "end species", "begin reactions"]
    rx = [("0", "1"), ("1", "0"), ("1,1", "1,1,1"), ("1,1,1", "1,1")]
    n = 0
    for j in range(4):
        for _ in range(m):
            n += 1
            L.append("    %d %s %s c%d" % (n, rx[j][0], rx[j][1], j))
    L += ["end reactions", "begin groups", "    1 Xtot 1", "end groups"]
    return NetModel("\n".join(L) + "\n", "schlogl_O%d_m%d" % (Omega, m))


def two_species():
    net = """begin parameters
 1 k1 5.0
 2 k2 0.3
 3 k3 0.02
 4 k4 1.0
end parameters
begin species
 1 A() 10
 2 B() 3
end species
begin reactions
 1 0 1 k1
 2 1 2 k2
 3 1,2 2,2 k3
 4 2 0 k4
end reactions
begin groups
 1 Atot 1
 2 Btot 2
end groups
"""
    return NetModel(net, "two_species")


SCORE_ONLY = re.compile(r"^\s*(n\d+|a\d+|ag\d+|dtt|told) (=|\+=) |^\s*SC\[")


@pytest.mark.parametrize("make,groups", [
    (lambda: schlogl(20, 1), [0, 1, 2, 3]),
    (lambda: schlogl(20, 3), list(range(12))),
    (lambda: schlogl(20, 1), [0, -1, 1, -1]),
    (two_species, [0, 0, 1, -1]),
])
def test_score_walker_is_the_generated_walker_plus_score_lines(make, groups):
    m = make()
    ezgillespz.prepare(m)
    base = cg.make_walker(m, "stored").__ezg_src__
    src = SK.score_source(m, groups)
    kept = [l for l in src.split("\n") if not SCORE_ONLY.match(l)]
    kept[0] = kept[0].replace(", SC):", "):")
    assert "\n".join(kept) == base


def run_we(m, groups=None, device="cpu", seed=7, n_iter=20, plant=None, sort=True, resample_streams=False):
    Omega = 20
    b = 7 * Omega
    kw = dict(target=lambda pc: pc[:, 0] >= b, engine="generated", device=device, seed=seed, sort=sort,
              max_launch_events=2e8, resample_streams=resample_streams)
    bins = RectBins([np.linspace(0, b, 41)[1:]])
    if groups is None:
        w = WeightedEnsemble(m, ["Xtot"], bins, 20, 0.1, **kw)
    else:
        w = WS.ScoreWeightedEnsemble(m, ["Xtot"], bins, 20, 0.1, score=groups, _plant=plant, **kw)
    w.run(n_iter)
    return w


def same_we(a, b, score=False):
    ok = (np.array_equal(np.array(a.flux), np.array(b.flux)) and np.array_equal(a.w, b.w)
          and np.array_equal(a.ens.dense(), b.ens.dense()) and a.events == b.events)
    if score:
        ok = ok and np.array_equal(a.S, b.S) and np.array_equal(np.array(a.dflux), np.array(b.dflux))
    return ok


def test_score_none_is_weighted_ensemble():
    m = schlogl()
    b = 140
    w = WS.ScoreWeightedEnsemble(m, ["Xtot"], RectBins([np.linspace(0, b, 41)[1:]]), 20, 0.1, score=None,
                                 target=lambda pc: pc[:, 0] >= b, engine="generated", device="cpu", seed=7,
                                 max_launch_events=2e8)
    assert type(w) is WeightedEnsemble
    w.run(20)
    assert same_we(w, run_we(schlogl()))


@pytest.mark.parametrize("mm", [1, 4])
@pytest.mark.parametrize("resample_streams", [False, True])
def test_the_score_changes_no_walker(mm, resample_streams):
    m = schlogl(20, mm)
    on = run_we(m, groups=list(range(m.nr)), resample_streams=resample_streams)
    off = run_we(schlogl(20, mm), resample_streams=resample_streams)
    assert same_we(on, off)
    assert on.S.shape == (len(on.w), m.nr) and np.isfinite(on.S).all() and np.abs(on.S).max() > 0
    assert len(on.dflux) == 20


@pytest.mark.skipif(not ezgillespz.gpu_available(), reason="no GPU")
def test_gpu_equals_cpu_for_the_score():
    m = schlogl(20, 4)
    c = run_we(m, groups=list(range(m.nr)), device="cpu", sort=False, seed=13)
    g = run_we(schlogl(20, 4), groups=list(range(m.nr)), device="gpu", sort=False, seed=13)
    assert same_we(c, g, score=True)


def immigration_death():
    net = """begin parameters
 1 k 8.0
 2 d 0.5
end parameters
begin species
 1 X() 0
end species
begin reactions
 1 0 1 k
 2 1 0 d
end reactions
begin groups
 1 Xtot 1
end groups
"""
    return NetModel(net, "immigration_death")


@pytest.mark.parametrize("plant", [None, "flip0"])
def test_score_is_the_exact_derivative(plant):
    """Immigration-death from 0: E[X_T] = (k/d)(1 - e^{-dT}), so d E[X_T]/d ln k = E[X_T] and
    d E[X_T]/d ln d = -(k/d)(1 - e^{-dT}) + k T e^{-dT}. E[S] = 0 and E[S X_T] = the derivative; the planted sign flip
    on the first group must be caught."""
    k, d, T, N = 8.0, 0.5, 2.0, 200000
    m = immigration_death()
    choose_scale(m, T, 6, rounding="ignore")              # k, d are exact in binary: no rate rounding
    o = SK.CpuEngineGS(m, [0, 1], plant=plant).segment(ezgillespz.tile(m.x0, N), 99, T)
    S, x = o["SC"], o["X"][:, 0].astype(np.float64)
    mean = k / d * (1 - math.exp(-d * T))
    exact = np.array([mean, -mean + k * T * math.exp(-d * T)])
    zS = S.mean(0) / (S.std(0, ddof=1) / math.sqrt(N))
    est = S * x[:, None]
    z = (est.mean(0) - exact) / (est.std(0, ddof=1) / math.sqrt(N))
    if plant is None:
        assert np.all(np.abs(zS) <= 4.5), zS
        assert np.all(np.abs(z) <= 4.5), (est.mean(0), exact, z)
    else:
        assert abs(z[0]) > 10, z
        assert abs(z[1]) <= 4.5, z


def test_refusals():
    m = schlogl()
    ezgillespz.prepare(m)
    with pytest.raises(ValueError):
        SK.check_groups(m, [0, 1, 2])                     # not one per reaction
    with pytest.raises(ValueError):
        SK.check_groups(m, [-1, -1, -1, -1])              # no parameter
    with pytest.raises(ValueError):
        SK.check_groups(m, [0, 0, 2, 2])                  # parameter 1 has no reaction
    with pytest.raises(ValueError, match="generated"):
        WS.ScoreWeightedEnsemble(m, ["Xtot"], RectBins([np.linspace(0, 140, 41)[1:]]), 20, 0.1, score=[0, 1, 2, 3],
                                 engine="species", device="cpu")


def fewest_first(pc, w, ens=None, seed=0, iteration=0, target_count=20):
    """A custom resampler: systematic resampling to target_count equal weights."""
    u = np.random.default_rng([seed, iteration]).random()
    c = np.cumsum(w) / np.sum(w)
    parents = np.minimum(np.searchsorted(c, (np.arange(target_count) + u) / target_count, side="right"), len(w) - 1)
    return np.full(target_count, np.sum(w) / target_count), parents


@pytest.mark.parametrize("what", ["resampler", "pcoord function"])
def test_the_score_follows_weighted_ensemble_options(what):
    """The iteration is WeightedEnsemble's own: a custom resampler or a progress-coordinate function gives the plain
    run's walkers, and each walker keeps the score its parent had."""
    b = 140
    kw = dict(target=lambda pc: pc[:, 0] >= b, engine="generated", device="cpu", seed=7, max_launch_events=2e8,
              resample_streams=True)                    # the default resampler's stream is shared by the process
    bins, pcoord = RectBins([np.linspace(0, b, 41)[1:]]), ["Xtot"]
    if what == "resampler":
        bins, kw["resampler"] = None, fewest_first
    else:
        pcoord = lambda ens: ens.dense()[:, 0].astype(np.float64)
    on = WS.ScoreWeightedEnsemble(schlogl(), pcoord, bins, 20, 0.1, score=[0, 1, 2, 3], **kw)
    off = WeightedEnsemble(schlogl(), pcoord, bins, 20, 0.1, **kw)
    on.run(15)
    off.run(15)
    assert same_we(on, off)
    assert on.S.shape == (len(on.w), 4) and len(on.dflux) == 15
    kept = {tuple(s) for s in on.last["score"]}
    assert all(tuple(s) in kept for s in on.S)


def test_flux_gradient_is_the_recycled_weight_times_score():
    """dflux[n] = sum of w S over the walkers recycled at iteration n, and zero where none is."""
    m = schlogl()
    w = WS.ScoreWeightedEnsemble(m, ["Xtot"], RectBins([np.linspace(0, 40, 21)[1:]]), 20, 0.1, score=[0, 1, 2, 3],
                                 target=lambda pc: pc[:, 0] >= 30, engine="generated", device="cpu", seed=7,
                                 max_launch_events=2e8)
    hits = 0
    for _ in range(15):
        w.step()
        end, weights = w._end[0], w.last["weights"]
        if w.flux[-1] == 0.0:
            assert end.hit is None and not w.dflux[-1].any()
            continue
        hits += 1
        assert w.flux[-1] == float(weights[end.hit].sum())
        assert np.array_equal(w.dflux[-1], weights[end.hit] @ w.last["score"][end.hit])
        assert (end.X[end.hit] == m.x0).all()
    assert hits > 0


def test_amd_is_refused():
    class Hip:
        name = "hip"
    m = schlogl()
    ezgillespz.prepare(m)
    with pytest.raises(NotImplementedError, match="AMD"):
        SK.GpuEngineGS(m, [0, 1, 2, 3], backend=Hip())
