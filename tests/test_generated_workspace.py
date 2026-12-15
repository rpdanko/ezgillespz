import itertools

import numpy as np
import pytest

from ezgillespz import codegen_kernel as cg
import ezgillespz as gg


class _Array:
    def __init__(self, values):
        self.values = np.asarray(values).copy()

    def copy_from(self, values):
        self.values[...] = values

    def copy_to_host(self):
        return self.values.copy()


class _Pair:
    def launch_walk(self, blocks, tpb, arrays, scalars):
        self.starting_seeds.append(arrays["S"].values.copy())
        self.launches.append((blocks, tpb, scalars.copy()))
        arrays["S"].values += 10
        arrays["EV"].values += 1
        arrays["MX"].values[:] = np.maximum(arrays["MX"].values, arrays["EV"].values)

    def __init__(self):
        self.launches = []
        self.starting_seeds = []


class _Backend:
    def __init__(self):
        self.name = "test-generated-workspace-" + str(next(_ids))
        self.allocations = 0
        self.pair = _Pair()

    @staticmethod
    def device_function(fn):
        return fn

    @staticmethod
    def device_function_type():
        return None

    @staticmethod
    def finish_spec(spec):
        return spec

    def build(self, spec):
        return self.pair

    def to_device(self, values):
        self.allocations += 1
        return _Array(values)

    def device_array(self, shape, dtype):
        self.allocations += 1
        return _Array(np.zeros(shape, dtype=dtype))

    @staticmethod
    def synchronize():
        pass


_ids = itertools.count()


def _engine(reuse_workspace):
    import ezgillespz as gg

    model = gg.load_net("birth_death")
    gg.prepare(model, target_events=10)
    backend = _Backend()
    return cg.GpuEngineG(model, backend=backend, reuse_workspace=reuse_workspace), backend


def test_generated_workspace_reuses_exact_shape_and_keeps_host_snapshots():
    eng, backend = _engine(True)
    first_input = np.tile(eng.m.x0, (5, 1))
    first = eng.segment(first_input, seed=11, tau=0.1, chunks=2)
    assert backend.allocations == 4
    first_x = first["X"].copy()

    # Poison all retained buffers. Every input/accumulator must be refreshed before the next walk.
    for name in ("X", "S", "EV", "MX"):
        eng._workspace[name].values.fill(99)

    second_input = first_input + 2
    second = eng.segment(second_input, seed=12, tau=0.1, chunks=1)
    assert backend.allocations == 4
    assert np.array_equal(first["X"], first_x)
    assert np.array_equal(second["X"], second_input)
    assert not np.shares_memory(first["X"], second["X"])
    assert np.array_equal(first["events"], np.full(5, 2, dtype=np.int64))
    assert np.array_equal(second["events"], np.full(5, 1, dtype=np.int64))
    assert np.array_equal(first["max_total"], np.full(5, 2, dtype=np.uint64))
    assert np.array_equal(second["max_total"], np.full(5, 1, dtype=np.uint64))
    from ezgillespz.species_kernel import seeds_for
    assert np.array_equal(backend.pair.starting_seeds[2], seeds_for(5, 12))

    eng.segment(np.tile(eng.m.x0, (7, 1)), seed=13, tau=0.1)
    assert backend.allocations == 8  # a different walker count replaces the retained shape

    eng.release()
    assert eng._workspace is None
    eng.segment(first_input, seed=14, tau=0.1)
    assert backend.allocations == 12


def test_generated_workspace_disabled_keeps_allocating_per_segment():
    eng, backend = _engine(False)
    x = np.tile(eng.m.x0, (5, 1))
    eng.segment(x, seed=1, tau=0.1)
    eng.segment(x, seed=2, tau=0.1)
    assert backend.allocations == 8


@pytest.mark.skipif(not gg.gpu_available(), reason="requires a GPU backend")
def test_generated_gpu_workspace_matches_cpu_and_sync_across_reuse():
    model = gg.load_net("birth_death")
    tau = gg.prepare(model, target_events=200)
    cpu = gg.make_engine(model, "generated", "cpu")
    reusable = gg.make_engine(model, "generated", "gpu", reuse_workspace=True)
    synchronous = gg.make_engine(model, "generated", "gpu", reuse_workspace=False)
    assert reusable.backend.name == synchronous.backend.name == gg.gpu_backend()
    last_candidate = None
    last_snapshot = None
    for n, seed, chunks in ((64, 13, 1), (64, 14, 4), (33, 15, 1), (64, 16, 2)):
        if reusable._workspace is not None and reusable._workspace["n"] == n:
            # Poison the actual retained device buffers before the next segment.
            for name in ("X", "S", "EV", "MX"):
                buf = reusable._workspace[name]
                reusable._copy_into(buf, np.full(buf.shape, 99, dtype=buf.dtype))
        x = gg.tile(model.x0, n)
        expected = cpu.segment(x.copy(), seed, tau, chunks=chunks)
        candidate = reusable.segment(x.copy(), seed, tau, chunks=chunks)
        reference = synchronous.segment(x.copy(), seed, tau, chunks=chunks)
        for result in (candidate, reference):
            for key in ("X", "events", "max_total"):
                assert np.array_equal(result[key], expected[key]), (n, seed, chunks, key)
                assert np.array_equal(result[key], candidate[key]), (n, seed, chunks, key)
        if last_candidate is not None:
            for key, frozen in last_snapshot.items():
                assert np.array_equal(last_candidate[key], frozen), key
        last_candidate = candidate
        last_snapshot = {key: candidate[key].copy() for key in ("X", "events", "max_total")}

    held = last_candidate
    held_snapshot = {key: last_snapshot[key].copy() for key in last_snapshot}
    zero_input = gg.tile(model.x0, 64)
    reusable._copy_into(reusable._workspace["EV"], np.full(64, 99, dtype=np.int64))
    reusable._copy_into(reusable._workspace["MX"], np.full(64, np.iinfo(np.uint64).max, dtype=np.uint64))
    zero = reusable.segment(zero_input, 17, 0.0)
    zero_expected = cpu.segment(zero_input.copy(), 17, 0.0)
    assert np.array_equal(zero["X"], zero_expected["X"])
    assert not np.any(zero["events"])
    assert np.array_equal(zero["max_total"], zero_expected["max_total"])
    for key, frozen in held_snapshot.items():
        assert np.array_equal(held[key], frozen), key

    reusable.release()
    assert reusable._workspace is None
    after_release = reusable.segment(gg.tile(model.x0, 64), 18, tau, chunks=1)
    expected = cpu.segment(gg.tile(model.x0, 64), 18, tau, chunks=1)
    for key in ("X", "events", "max_total"):
        assert np.array_equal(after_release[key], expected[key]), key
    for key, frozen in held_snapshot.items():
        assert np.array_equal(held[key], frozen), key


def test_generated_thinning_subclass_forwards_workspace_option():
    from ezgillespz import thinning

    model = gg.load_net("birth_death")
    gg.prepare(model, target_events=10)
    backend = _Backend()
    plan = thinning.plan(model, tol=float("inf"))
    eng = thinning.GpuEngineGX(model, plan, backend=backend, reuse_workspace=True)
    x = np.tile(model.x0, (5, 1))
    eng.segment(x, seed=31, tau=0.1)
    assert backend.allocations == 4
    eng.segment(x, seed=32, tau=0.1)
    assert backend.allocations == 4
    eng.release()
    assert eng._workspace is None
    eng.segment(x, seed=33, tau=0.1)
    assert backend.allocations == 8
