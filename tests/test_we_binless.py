"""Tests for ezgillespz.we_resamplers and pluggable/binless WeightedEnsemble."""
import math
import os

import numpy as np
import pytest

import ezgillespz as ezg
from ezgillespz.weighted_ensemble import WeightedEnsemble, RectBins
from ezgillespz.we_resamplers import (
    REVOResampler,
    KMeansBinlessResampler,
    validate_resampling,
)


def _model_path(name):
    return os.path.join(os.path.dirname(__file__), "..", "models", name)


def test_validate_resampling_checks_conservation_and_bounds():
    w_in = np.array([0.25, 0.25, 0.5])
    w_ok, p_ok = validate_resampling(w_in, np.array([0.5, 0.5]), np.array([0, 2]))
    assert math.isclose(w_ok.sum(), 1.0)
    assert np.array_equal(p_ok, [0, 2])

    with pytest.raises(ValueError, match="conserve"):
        validate_resampling(w_in, np.array([0.4, 0.4]), np.array([0, 1]))
    with pytest.raises(ValueError, match="out-of-range"):
        validate_resampling(w_in, np.array([0.5, 0.5]), np.array([0, 5]))
    with pytest.raises(ValueError, match="negative"):
        validate_resampling(w_in, np.array([-0.1, 1.1]), np.array([0, 1]))


def test_weighted_ensemble_keeps_required_positional_args():
    """Item #2: omitting target_count or tau must still raise TypeError (no silent defaults)."""
    m = ezg.load_net(_model_path("birth_death.net"))
    W = np.eye(m.ns)[:1]
    bins = RectBins([np.arange(0.0, 20.0, 5.0)])
    with pytest.raises(TypeError):
        WeightedEnsemble(m, W, bins)
    with pytest.raises(TypeError):
        WeightedEnsemble(m, W, bins, 4)


def test_revo_published_novelty_and_variation_maximizing_merge_rule():
    """Item #1: REVO uses phi_i = max(0, log(w_i / p_min) + log(char_weight)) and selects
    the merge pair maximizing expected post-merge variation (Donyapour et al. 2019)."""
    revo = REVOResampler(n_walkers=6, p_min=1e-6, p_max=0.9, alpha=4.0, char_weight=100.0)
    # Verify exact phi formula: log(w / p_min) + log(100) (NOT +100)
    phi_val = revo._phi(np.array([1e-4, 1e-6, 1e-9]))
    assert math.isclose(phi_val[0], math.log(1e-4 / 1e-6) + math.log(100.0), rel_tol=1e-12)
    assert math.isclose(phi_val[1], math.log(100.0), rel_tol=1e-12)
    assert phi_val[2] == 0.0  # clamped at 0 when log(w/p_min) + log(100) < 0

    # Construct a case where the CLOSEST pair has high variation (far from bulk, high weight),
    # whereas a slightly farther pair in the crowded bulk has MUCH higher post-merge variation!
    # Walkers 0,1 at x=0.0, 0.25 (bulk, low weight each);
    # Walkers 2,3 at x=0.0, 0.25 (bulk, low weight each);
    # Walkers 4,5 at x=10.0, 10.1 (outliers, closest pair d=0.1, high weight each -> merging them loses huge V!).
    pc = np.array([[0.0], [0.25], [0.05], [0.20], [10.0], [10.1]])
    w = np.array([0.05, 0.05, 0.05, 0.05, 0.40, 0.40])
    revo_m = REVOResampler(n_walkers=6, p_min=1e-6, p_max=0.9, alpha=4.0, char_weight=100.0, max_moves=1)
    w_out, parents = revo_m(pc, w, seed=11, iteration=0)
    validate_resampling(w, w_out, parents)
    # Outliers 4 and 5 (closest pair d=0.1) MUST NOT be merged with each other; one is cloned instead!
    assert (4 in parents) and (5 in parents)
    assert np.sum(parents >= 4) >= 3  # outlier cloned, bulk pair merged


def test_revo_and_kmeans_exact_unbiasedness_over_many_seeds():
    """Item #3: Verify exact unbiasedness E[sum w_out * f(x_out)] == sum w_in * f(x_in)
    across 4,000 independent seeds for both REVOResampler and KMeansBinlessResampler."""
    pc = np.array([
        [0.0], [0.05], [0.10], [0.15], [0.20], [0.25],
        [2.0], [2.1], [5.0], [9.5], [10.0], [10.2],
    ])
    w = np.array([0.20, 0.15, 0.15, 0.10, 0.10, 0.10, 0.08, 0.06, 0.04, 0.01, 0.006, 0.004])
    assert math.isclose(float(w.sum()), 1.0, rel_tol=1e-14)

    # Test functions: linear x, quadratic x^2, rare tail indicator (x >= 9.0)
    f_vals = np.column_stack([pc[:, 0], pc[:, 0] ** 2, (pc[:, 0] >= 9.0).astype(np.float64)])
    exact_means = w @ f_vals  # shape (3,)

    n_seeds = 4000
    for name, resampler in (
        ("revo", REVOResampler(n_walkers=12, p_min=1e-6, p_max=0.5, alpha=4.0)),
        ("kmeans", KMeansBinlessResampler(n_clusters=4)),
    ):
        ests = np.empty((n_seeds, 3), dtype=np.float64)
        for s in range(n_seeds):
            w_out, parents = resampler(pc, w, seed=1000 + s, iteration=s % 7, target_count=3)
            assert math.isclose(float(w_out.sum()), 1.0, rel_tol=1e-12)
            ests[s] = w_out @ f_vals[parents]
        for j, fname in enumerate(("x", "x^2", "I(x>=9)")):
            mean_est = float(ests[:, j].mean())
            se = float(ests[:, j].std(ddof=1)) / math.sqrt(n_seeds)
            if se > 0.0:
                z = abs(mean_est - float(exact_means[j])) / se
                assert z < 3.5, f"{name} biased on {fname}: est={mean_est:.6f}, exact={exact_means[j]:.6f}, |z|={z:.2f}"
            else:
                assert math.isclose(mean_est, float(exact_means[j]), rel_tol=1e-12, abs_tol=1e-14)


def test_revo_resampler_increases_variation_and_conserves_weight():
    pc = np.array([[0.0], [0.01], [0.02], [0.03], [0.04], [0.05],
                   [0.06], [0.07], [0.08], [0.09], [9.5], [10.0]])
    w = np.full(len(pc), 1.0 / len(pc))
    revo = REVOResampler(n_walkers=12, p_min=1e-6, p_max=0.5, alpha=4.0)
    w_out, parents = revo(pc, w, seed=7, iteration=0)
    validate_resampling(w, w_out, parents)
    assert len(w_out) == 12
    assert math.isclose(w_out.sum(), 1.0, rel_tol=1e-12)
    it, n_moves, v0, v1 = revo.history[-1]
    assert n_moves >= 1
    assert v1 > v0
    assert np.sum(parents >= 10) > 2

    w_out2, parents2 = REVOResampler(n_walkers=12, p_min=1e-6, p_max=0.5, alpha=4.0)(pc, w, seed=7, iteration=0)
    assert np.array_equal(w_out, w_out2)
    assert np.array_equal(parents, parents2)


def test_kmeans_binless_resampler_conserves_weight_and_is_deterministic():
    rng = np.random.default_rng(11)
    pc = np.vstack([rng.normal(0.0, 0.2, (20, 2)), rng.normal(5.0, 0.2, (20, 2))])
    w = np.full(len(pc), 1.0 / len(pc))
    km1 = KMeansBinlessResampler(n_clusters=6)
    w1, p1 = km1(pc, w, seed=19, iteration=3, target_count=4)
    validate_resampling(w, w1, p1)
    assert math.isclose(w1.sum(), 1.0, rel_tol=1e-12)

    km2 = KMeansBinlessResampler(n_clusters=6)
    w2, p2 = km2(pc, w, seed=19, iteration=3, target_count=4)
    assert np.array_equal(w1, w2)
    assert np.array_equal(p1, p2)


def test_weighted_ensemble_revo_and_nonlinear_pcoord_end_to_end():
    m = ezg.load_net(_model_path("birth_death.net"))

    def nonlinear_pc(ens):
        X = ens.dense()
        a = X[:, 0].astype(np.float64)
        return np.column_stack([a, np.log1p(np.maximum(a, 0.0))])

    revo = REVOResampler(n_walkers=24, p_min=1e-8, p_max=0.5, standardize=True)
    we = WeightedEnsemble(
        m,
        pcoord=nonlinear_pc,
        bins=None,
        target_count=4,
        tau=0.5,
        engine="generated",
        device="cpu",
        seed=101,
        resampler=revo,
    )
    means = we.run(12, observe=lambda s: float((s.last["pcoord"][:, 0] * s.last["weights"]).sum()))
    assert len(means) == 12
    assert math.isclose(float(we.w.sum()), 1.0, rel_tol=1e-12)
    assert all(n == 24 for n in we.n_walkers)
    assert all(np.isfinite(x) and x >= 0.0 for x in means)

    revo2 = REVOResampler(n_walkers=24, p_min=1e-8, p_max=0.5, standardize=True)
    we2 = WeightedEnsemble(
        m,
        pcoord=nonlinear_pc,
        bins=None,
        target_count=4,
        tau=0.5,
        engine="generated",
        device="cpu",
        seed=101,
        resampler=revo2,
    )
    means2 = we2.run(12, observe=lambda s: float((s.last["pcoord"][:, 0] * s.last["weights"]).sum()))
    assert np.allclose(means, means2, rtol=0.0, atol=0.0)


def test_weighted_ensemble_kmeans_binless_and_custom_callable():
    m = ezg.load_net(_model_path("birth_death.net"))
    W = np.eye(m.ns)[:1]

    we_km = WeightedEnsemble(
        m, pcoord=W, bins=None, target_count=4, tau=0.5,
        engine="generated", device="cpu", seed=23,
        resampler=KMeansBinlessResampler(n_clusters=6),
    )
    we_km.run(10)
    assert math.isclose(float(we_km.w.sum()), 1.0, rel_tol=1e-12)

    def identity_resampler(pc, w, **kwargs):
        return w.copy(), np.arange(len(w), dtype=np.int64)

    we_id = WeightedEnsemble(
        m, pcoord=W, bins=None, target_count=16, tau=0.5,
        engine="generated", device="cpu", seed=23,
        resampler=identity_resampler,
    )
    we_id.run(6)
    assert math.isclose(float(we_id.w.sum()), 1.0, rel_tol=1e-12)
    assert len(we_id.w) == 16

    with pytest.raises(ValueError, match="either bins or resampler"):
        WeightedEnsemble(m, pcoord=W, bins=None, target_count=4, tau=0.5, engine="generated", device="cpu")


@pytest.mark.skipif(not ezg.gpu_available(), reason="GPU backend not available")
def test_weighted_ensemble_binless_gpu_revo_and_kmeans():
    # max_launch_events: else a GPU segment is cut by measured speed, and a busy card draws other paths (KNOWN_ISSUES #40)
    m = ezg.load_net(_model_path("birth_death.net"))

    def nonlinear_pc(ens):
        X = ens.dense()
        a = X[:, 0].astype(np.float64)
        return np.column_stack([a, np.log1p(np.maximum(a, 0.0))])

    we_revo = WeightedEnsemble(
        m, pcoord=nonlinear_pc, bins=None, target_count=4, tau=0.5,
        engine="generated", device="gpu", seed=101, sort=False, max_launch_events=1e9,
        resampler=REVOResampler(n_walkers=24, p_min=1e-8, p_max=0.5, standardize=True),
    )
    means = we_revo.run(10, observe=lambda s: float((s.last["pcoord"][:, 0] * s.last["weights"]).sum()))
    assert len(means) == 10
    assert math.isclose(float(we_revo.w.sum()), 1.0, rel_tol=1e-12)
    assert all(np.isfinite(x) and x >= 0.0 for x in means)

    we_revo_cpu = WeightedEnsemble(
        m, pcoord=nonlinear_pc, bins=None, target_count=4, tau=0.5,
        engine="generated", device="cpu", seed=101, sort=False, max_launch_events=1e9,
        resampler=REVOResampler(n_walkers=24, p_min=1e-8, p_max=0.5, standardize=True),
    )
    means_cpu = we_revo_cpu.run(10, observe=lambda s: float((s.last["pcoord"][:, 0] * s.last["weights"]).sum()))
    assert np.allclose(means, means_cpu, rtol=1e-12, atol=1e-12)

    W = np.eye(m.ns)[:1]
    we_km = WeightedEnsemble(
        m, pcoord=W, bins=None, target_count=4, tau=0.5,
        engine="generated", device="gpu", seed=23,
        resampler=KMeansBinlessResampler(n_clusters=6),
    )
    we_km.run(8)
    assert math.isclose(float(we_km.w.sum()), 1.0, rel_tol=1e-12)
    we_revo.release()
    we_km.release()


def test_callable_pcoord_shape_checked():
    """A callable pcoord may return (N,) or (N, D); a transposed (D, N) result must raise, not be reshaped
    (a reshape would mix several walkers' values in each row)."""
    m = ezg.load_net(_model_path("birth_death.net"))

    def make(pc_fn):
        return WeightedEnsemble(m, pcoord=pc_fn, bins=None, target_count=4, tau=0.5, engine="compact",
                                device="cpu", seed=3, resampler=KMeansBinlessResampler(4))

    def pc_1d(ens):
        return np.asarray(ens.dense(), dtype=float)[:, 0]

    def pc_nd(ens):
        x = np.asarray(ens.dense(), dtype=float)[:, 0]
        return np.column_stack([x, 2.0 * x])

    def pc_transposed(ens):
        x = np.asarray(ens.dense(), dtype=float)[:, 0]
        return np.stack([x, 2.0 * x])

    we = make(pc_1d)
    we.step()
    assert we.last["pcoord"].shape == (len(we.last["pcoord"]), 1)
    we = make(pc_nd)
    we.step()
    pc = we.last["pcoord"]
    assert pc.shape[1] == 2 and np.array_equal(pc[:, 1], 2.0 * pc[:, 0])
    we = make(pc_transposed)
    with pytest.raises(ValueError, match=r"\(N,\) or \(N, D\)"):
        we.step()
