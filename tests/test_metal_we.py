"""Focused Metal regression tests for WeightedEnsemble (weighted_ensemble.py).

Covers:
  - Counting sort, 256-bucket radix sort, and zero-alloc merge sort exact stability, n<=1 edge cases,
    negative keys, and INT64_MAX signed overflow UB protection.
  - Resampling large bins and extreme weights.
  - CPU == Metal bit-exact WeightedEnsemble parity and zero_copy=True == zero_copy=False parity
    across RectBins, AdaptiveVoronoiBins, and engines.
"""
from __future__ import annotations

import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import _metal, weighted_ensemble as we

HAVE_METAL = _metal.is_available()
pytestmark = pytest.mark.skipif(not HAVE_METAL, reason="Apple Metal device not available")


def test_we_sort_by_key_counting_radix_and_int64_max_edge_cases():
    rng = np.random.default_rng(77)
    cases = [
        np.array([], np.int64),
        np.array([42], np.int64),
        np.array([7, 7, 7, 7], np.int64),
        np.array([np.iinfo(np.int64).max, 0, 5, 100000, 0, np.iinfo(np.int64).max], np.int64),
        rng.integers(0, 65536, size=2048, dtype=np.int64),
        rng.integers(0, 500_000, size=2048, dtype=np.int64),
        rng.integers(0, 1 << 50, size=2048, dtype=np.int64),
    ]
    for keys in cases:
        n = len(keys)
        w2 = rng.random(n)
        parents = np.arange(n, dtype=np.int64)
        for desc in (False, True):
            ok, ow, op, okk = we._sort_by_key_counting(w2, parents, keys, desc)
            assert ok
            ref = np.argsort(-keys if desc else keys, kind="stable") if n > 0 else np.array([], np.int64)
            np.testing.assert_array_equal(op, parents[ref])
            np.testing.assert_array_equal(ow, w2[ref])
            np.testing.assert_array_equal(okk, keys[ref])

    ok_neg, *_ = we._sort_by_key_counting(np.array([1.0]), np.array([0]), np.array([-5], np.int64), False)
    assert not ok_neg


def test_we_resample_large_bins_and_extreme_weights():
    rng = np.random.default_rng(123)
    for target in (8, 64, 128):
        n = target * 16
        bins = rng.integers(0, 16, size=n, dtype=np.int64)
        w = rng.random(n) ** 4
        w[0] = w.sum() * 10.0
        w /= w.sum()
        we._seed(9)
        w2, par = we.resample(bins, w, target)
        nocc = len(np.unique(bins))
        assert len(w2) == nocc * target
        for b in np.unique(bins):
            assert np.isclose(w2[bins[par] == b].sum(), w[bins == b].sum(), rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("bin_kind", ["rect", "voronoi"])
@pytest.mark.parametrize("eng_kind", ["generated", "species-centred", "compact"])
def test_we_metal_matches_cpu_and_zc_matches_nonzc(bin_kind, eng_kind):
    m = gg.load_net("exmisa")
    pc0 = np.array([m.groups[g] for g in ("Atot", "Btot")]) @ m.x0

    def make_bins():
        if bin_kind == "rect":
            return we.RectBins([np.linspace(0, 60, 11), np.linspace(0, 60, 11)])
        return we.AdaptiveVoronoiBins([pc0], max_centers=20)

    target_fn = lambda pc: pc[:, 0] >= 45
    sc = we.WeightedEnsemble(m, ["Atot", "Btot"], make_bins(), 8, 5.0, target=target_fn,
                             engine=eng_kind, device="cpu", seed=3, sort=False, max_launch_events=1e9)
    sc.run(8)
    sg = we.WeightedEnsemble(m, ["Atot", "Btot"], make_bins(), 8, 5.0, target=target_fn,
                             engine=eng_kind, device="gpu", seed=3, sort=False, max_launch_events=1e9)
    sg.run(8)
    assert sc.events == sg.events
    np.testing.assert_array_equal(sg.w, sc.w)
    np.testing.assert_array_equal(sg.ens.dense(), sc.ens.dense())
    assert np.allclose(sc.flux, sg.flux, rtol=0.0, atol=0.0)
    if bin_kind == "voronoi":
        np.testing.assert_array_equal(sg.bins.centers, sc.bins.centers)
    sg.release()

    s1 = we.WeightedEnsemble(m, ["Atot", "Btot"], make_bins(), 16, 5.0, target=target_fn,
                             engine=eng_kind, device="gpu", seed=5, sort="desc", max_launch_events=1e9, zero_copy=True)
    s1.run(6)
    s2 = we.WeightedEnsemble(m, ["Atot", "Btot"], make_bins(), 16, 5.0, target=target_fn,
                             engine=eng_kind, device="gpu", seed=5, sort="desc", max_launch_events=1e9, zero_copy=False)
    s2.run(6)
    assert s1.events == s2.events
    np.testing.assert_array_equal(s1.w, s2.w)
    np.testing.assert_array_equal(s1.ens.dense(), s2.ens.dense())
    s1.release()
    s2.release()
