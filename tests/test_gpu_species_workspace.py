"""Opt-in species-centred GPU workspace reuse preserves segment outputs."""

import numpy as np
import pytest
from concurrent.futures import ThreadPoolExecutor

import ezgillespz as gg


pytestmark = pytest.mark.skipif(not gg.gpu_available(), reason="requires a GPU backend")


def _assert_segment_equal(actual, expected):
    for key in ("X", "events", "max_total", "counts"):
        assert np.array_equal(actual[key], expected[key]), key


def test_species_workspace_reuse_resets_state_and_returns_snapshots():
    model = gg.load_net("birth_death")
    tau = gg.prepare(model, target_events=120)
    fresh = gg.make_engine(model, "species-centred", "gpu")
    reused = gg.make_engine(model, "species-centred", "gpu", reuse_workspace=True)
    assert fresh.backend.name == reused.backend.name == gg.gpu_backend()
    assert reused.reuse_workspace is True
    cpu = gg.make_engine(model, "species-centred", "cpu")

    x64 = gg.tile(model.x0, 64)
    x64_changed = x64.copy()
    x64_changed[:, 0] += 2
    x16 = gg.tile(model.x0, 16)
    xzero = np.zeros_like(x16)

    cases = [
        (x64, 17, 1, False),
        (x64_changed, 29, 4, False),
        (x16, 29, 4, True),
        (x64, 17, 1, False),
        (x16, 31, 2, False),
        (x64, 17, 1, False),
        (xzero, 41, 2, False),
    ]
    prior_results = []
    for index, (X, seed, chunks, count) in enumerate(cases):
        expected = fresh.segment(X, seed, tau, chunks=chunks, count=count)
        actual = reused.segment(X, seed, tau, chunks=chunks, count=count)
        _assert_segment_equal(actual, expected)
        _assert_segment_equal(actual, cpu.segment(X, seed, tau, chunks=chunks, count=count))
        prior_results.append((actual, {key: actual[key].copy() for key in ("X", "events", "max_total", "counts")}))
        if index == 0:
            # init3 must overwrite every read-visible cell even when retained buffers contain poison.
            for name in ("P", "B", "W"):
                buffer = reused._workspace[name]
                reused._copy_into(buffer, np.full(buffer.shape, 0xA5A5A5A5A5A5A5A5, dtype=buffer.dtype))

    # Later calls, including count=True at another n and a walker-count change, cannot mutate host snapshots.
    for actual, before in prior_results:
        for key, value in before.items():
            assert np.array_equal(actual[key], value), key
    for (X, seed, chunks, count), (_, before) in zip(cases, prior_results):
        expected = fresh.segment(X, seed, tau, chunks=chunks, count=count)
        _assert_segment_equal(before, expected)

    reused.release()
    assert reused._workspace is None
    after_release = reused.segment(x64, 17, tau, chunks=1, count=False)
    expected = fresh.segment(x64, 17, tau, chunks=1, count=False)
    _assert_segment_equal(after_release, expected)

    concurrent_cases = [(x64, 51, 1), (x16, 52, 2), (x64_changed, 53, 4), (xzero, 54, 1)]
    expected = [fresh.segment(X, seed, tau, chunks=chunks, count=False)
                for X, seed, chunks in concurrent_cases]
    with ThreadPoolExecutor(max_workers=4) as pool:
        actual = list(pool.map(lambda q: reused.segment(q[0], q[1], tau, chunks=q[2], count=False),
                               concurrent_cases))
    for result, reference in zip(actual, expected):
        _assert_segment_equal(result, reference)
