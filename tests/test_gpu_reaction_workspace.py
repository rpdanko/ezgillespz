"""Opt-in reaction-centred GPU workspace reuse preserves segment results."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pytest
import ezgillespz as gg

pytestmark = pytest.mark.skipif(not gg.gpu_available(), reason="requires a GPU backend")


def _assert_segment_equal(actual, expected):
    for key in ("X", "events", "max_total", "counts"):
        assert np.array_equal(actual[key], expected[key]), key


def test_reaction_workspace_reuse_resets_state_and_returns_snapshots():
    model = gg.load_net("exmisa")
    tau = gg.prepare(model, target_events=120)
    fresh = gg.make_engine(model, "reaction-centred", "gpu", tpb=128)
    reused = gg.make_engine(model, "reaction-centred", "gpu", tpb=128, reuse_workspace=True)
    assert fresh.backend.name == reused.backend.name == gg.gpu_backend()
    assert reused.reuse_workspace is True
    cpu = gg.make_engine(model, "reaction-centred", "cpu")
    x64 = gg.tile(model.x0, 64)
    x64_changed = x64.copy()
    x64_changed[:, 0] += 2
    x16 = gg.tile(model.x0, 16)
    xzero = np.zeros_like(x16)
    cases = [(x64, 17, 1, False), (x64_changed, 29, 4, False), (x16, 29, 4, True),
             (x64, 17, 1, False), (x16, 31, 2, False), (x64, 17, 1, False), (xzero, 41, 2, False)]
    prior = []
    for index, (X, seed, chunks, count) in enumerate(cases):
        expected = fresh.segment(X, seed, tau, chunks=chunks, count=count)
        actual = reused.segment(X, seed, tau, chunks=chunks, count=count)
        _assert_segment_equal(actual, expected)
        _assert_segment_equal(actual, cpu.segment(X, seed, tau, chunks=chunks, count=count))
        if index == 0:
            from ezgillespz.network import GpuEngine2
            alternate_tree = GpuEngine2(model, bshift=2, tpb=128, backend=reused.backend)
            _assert_segment_equal(expected, alternate_tree.segment(X, seed, tau, chunks=chunks, count=count))
        prior.append((actual, {key: actual[key].copy() for key in ("X", "events", "max_total", "counts")}))
        if index == 1:
            cache_before_counted_call = reused._workspace
        if index == 2:
            assert reused._workspace is cache_before_counted_call
        if index == 0:
            ws = reused._workspace
            for name in ("P", "W"):
                buffer = ws[name]
                reused._copy_into(buffer, np.full(buffer.shape, 0xA5A5A5A5A5A5A5A5, dtype=buffer.dtype))
    for actual, before in prior:
        for key, value in before.items():
            assert np.array_equal(actual[key], value), key
    reused.release()
    assert reused._workspace is None
    _assert_segment_equal(reused.segment(x64, 17, tau), fresh.segment(x64, 17, tau))
    concurrent = [(x64, 51, 1), (x16, 52, 2), (x64_changed, 53, 4), (xzero, 54, 1)]
    expected = [fresh.segment(X, seed, tau, chunks=chunks) for X, seed, chunks in concurrent]
    with ThreadPoolExecutor(max_workers=4) as pool:
        actual = list(pool.map(lambda q: reused.segment(q[0], q[1], tau, chunks=q[2]), concurrent))
    for result, reference in zip(actual, expected):
        _assert_segment_equal(result, reference)
