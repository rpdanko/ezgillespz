"""The CUDA backend's code generation, checked without a CUDA GPU.

CudaBackend writes the @cuda.jit entry kernels from the same KernelSpec the Metal backend transpiles.  That
generated source is what the CUDA path runs, and it cannot be exercised on a machine without an NVIDIA driver,
so this test pins it: it builds the entry for the species-centred kernel with a stand-in for numba.cuda and
compares the result with the wrapper that used to be written by hand.
"""

import math
import os

import numpy as np
import pytest

from ezgillespz import species_kernel as sk
from ezgillespz._backend import CudaBackend, GpuKernelSpec, KernelSpec

STATIC = ["Uc", "Hc", "su_ptr", "su_q", "su_K", "sh_ptr", "sh_q", "sh_K", "op", "pK", "prs", "rq", "rK",
          "os_b", "os_r", "ow_m", "ow_r", "tp", "tK", "ps_b", "ps_r", "pw_m", "pw_r", "zq", "zK", "gq",
          "sg_ptr", "sg_idx", "K", "rp", "ri", "sp", "si", "sv", "off", "sizes", "bs", "lf", "ls", "hb", "h1", "h2", "tq", "pkp", "suC", "zC"]


class _FakeCuda:
    """Just enough of numba.cuda for the code generator: a decorator that returns the function."""

    class grid:
        def __init__(self, n):
            self.n = n

        def __call__(self):
            return 0

    @staticmethod
    def jit(fn=None, device=False):
        return fn if fn is not None else (lambda f: f)


def _species_specs():
    """The two KernelSpecs GpuEngine3 builds, with the device functions marked the Metal way."""
    model = _model()
    L = sk.Layout3(model, 6)
    init3, walk3 = sk.build3(lambda f: f)
    static = list(zip(STATIC, L.static3()))
    scalars = {"ns": np.int64, "nwords": np.int64, "nz": np.int64, "ngen": np.int64, "Zc": np.uint64,
               "bshift": np.int64, "nlev": np.int64, "invs": np.float32, "tau": np.float64,
               "do_count": np.int64}

    def taken(fn):
        code = fn.__code__
        return {nm: scalars[nm] for nm in code.co_varnames[:code.co_argcount] if nm in scalars}

    init = KernelSpec("k_init", init3, scalars=taken(init3), tables=static,
                      arrays={"X": (np.int32, L.ns), "P": (np.uint64, L.nwords + L.nsw),
                              "B": (np.uint64, L.nb), "W": (np.uint64, L.nnodes)},
                      subs={"i": None})
    walk = KernelSpec("k_walk", walk3, scalars=taken(walk3), tables=static,
                      arrays={"X": (np.int32, L.ns), "P": (np.uint64, L.nwords + L.nsw),
                              "B": (np.uint64, L.nb), "W": (np.uint64, L.nnodes), "S": (np.uint64, None),
                              "EV": (np.int64, None), "MX": (np.uint64, None),
                              "CNT": (np.int32, model.nr)},
                      subs={"i": None, "s": "S"},
                      writeback=[("set", "S", 0), ("add", "EV", 1), ("max", "MX", 2)])
    return model, GpuKernelSpec(("test",), init, walk), init3, walk3


def _model():
    import ezgillespz as gg
    m = gg.load_net("exmisa")
    gg.prepare(m, 100)
    return m


class _Marked:
    """What a backend's device_function returns: the function, carrying `.fn` the way numba's does."""

    def __init__(self, fn):
        self.fn = fn


class _Arr:
    """A device array that is a numpy array underneath: this test never runs a kernel."""

    def __init__(self, a):
        self.a = np.asarray(a)

    @property
    def shape(self):
        return self.a.shape

    def copy_to_host(self):
        return self.a

    def copy_from(self, arr):
        self.a = np.asarray(arr)


class _RecordingBackend:
    """Builds no kernels: it records the KernelSpecs it is handed and the scalars each launch passes.

    The name carries an id: codegen keys its kernel cache on the backend name, and a second engine built
    against another recording backend must not be handed this one's entry (nor a real CUDA build later,
    which is why the name never starts with plain "cuda").
    """

    def __init__(self):
        self.name = "cuda-spec-%d" % id(self)
        self.specs = []
        self.init, self.walk = None, None
        self.device_allocations = 0

    def device_function(self, fn):
        return _Marked(fn)

    def device_function_type(self):
        return _Marked

    def finish_spec(self, spec):       # CudaBackend.finish_spec is the identity
        return spec

    def build(self, spec):
        self.specs.append(spec)
        return self

    def memory_budget(self):
        return 0

    def launch_init(self, blocks, tpb, arrays, scalars):
        self.init = dict(scalars)

    def launch_walk(self, blocks, tpb, arrays, scalars):
        self.walk = dict(scalars)

    def to_device(self, a):
        return _Arr(a)

    def device_array(self, shape, dtype):
        self.device_allocations += 1
        return _Arr(np.zeros(shape, dtype))

    def synchronize(self):
        pass


def _engines_with(rec):
    """Every GPU engine, built against `rec` instead of a device: construction compiles nothing else."""
    import ezgillespz as gg
    from ezgillespz import codegen_kernel as cg, compact_kernel as ck, network as nw, rule_kernel as rk

    m = _model()
    X = gg.tile(m.x0, 8)
    built = [(cg.GpuEngineG(m, backend=rec), X),
             (ck.GpuEngine5(m, ck.capacity_for(m.ns, m.ns), backend=rec), X),
             (sk.GpuEngine3(m, 6, backend=rec), X),
             (nw.GpuEngine2(m, 6, backend=rec), X)]

    rm = rk.RuleModel.load(os.path.join(gg.MODELS_DIR, "rules"), "bcr")
    smallest = float(rm.k_eff[rm.k_eff > 0].min())
    rm.set_scale(int(math.ceil(math.log2(1.0 / smallest))) + 8)   # no pilot: the kernels never run here
    built.append((rk.GpuEngineR(rm, rm.net.ns, backend=rec), gg.tile(rm.net.x0, 8)))
    return m, built


def test_tau_is_float64_in_every_walk_spec():
    """The walk spec declares tau float64, so the CUDA kernel ends a segment where the CPU's does.

    A tau from `prepare()` is rarely float32-representable; passing it through float32 moves the segment
    boundary (6 walkers in 20,000 on Schlögl, KNOWN_ISSUES #19), which is exactly the CPU = GPU mismatch
    the tests are there to catch.
    """
    rec = _RecordingBackend()
    _engines_with(rec)
    for spec in rec.specs:
        assert spec.walk.scalars["tau"] is np.float64, spec.walk.entry_name


def test_tau_reaches_the_launch_unrounded():
    """The launch passes tau as the float64 it was given — the value, not just the declaration."""
    rec = _RecordingBackend()
    _m, built = _engines_with(rec)
    for engine, X in built:
        tau = 4.245697969380233                        # a double no float32 holds
        engine.segment(X, 5, tau, count=True)
        assert rec.walk["tau"] == tau, type(engine).__name__
        assert isinstance(rec.walk["tau"], float), type(engine).__name__


def _entry_source(spec):
    """The CUDA entry source the backend generates, from the real generator."""
    backend = object.__new__(CudaBackend)
    backend.cuda = _FakeCuda
    return backend.entry_source(spec)


@pytest.fixture(scope="module")
def species():
    return _species_specs()


def test_cuda_init_entry(species):
    """The init kernel takes init3's parameters, minus the walker's index, and guards on X's length."""
    _model_, spec, init3, _walk3 = species
    src = _entry_source(spec.init)
    params = src.split("(", 1)[1].split(")", 1)[0].split(", ")
    expected = [p for p in init3.__code__.co_varnames[:init3.__code__.co_argcount] if p != "i"]
    assert params == expected
    assert "if i < X.shape[0]:" in src
    assert "init3(i, X, P, B, W, ns, nwords" in src
    assert "cuda.grid(1)" in src


def test_cuda_walk_entry(species):
    """The walk kernel binds S, EV and MX, passes S[i] for the seed, and writes the result back."""
    _model_, spec, _init3, walk3 = species
    src = _entry_source(spec.walk)
    params = src.split("(", 1)[1].split(")", 1)[0].split(", ")
    # every parameter of walk3 appears, except the index; S replaces the seed, EV and MX are added
    walk_params = walk3.__code__.co_varnames[:walk3.__code__.co_argcount]
    for p in walk_params:
        if p not in ("i", "s"):
            assert p in params, p
    assert params[:4] == ["X", "P", "B", "W"]
    assert "S" in params and "EV" in params and "MX" in params
    assert "walk3(i, X, P, B, W, S[i], tau, CNT, do_count, ns, nwords" in src
    assert "f0, f1, f2 = walk3(" in src
    assert "    S[i] = f0" in src
    assert "    EV[i] += f1" in src
    assert "    if f2 > MX[i]: MX[i] = f2" in src


def test_cuda_entry_is_executable(species):
    """The generated source is valid Python and keeps the device function's name bound."""
    _model_, spec, init3, walk3 = species
    for k in (spec.init, spec.walk):
        src = _entry_source(k)
        env = {"cuda": _FakeCuda, k.fn.__name__: k.fn, "np": np}
        exec(compile(src, "<cuda entry>", "exec"), env)
        fn = env[k.entry_name]
        assert fn.__code__.co_varnames[:fn.__code__.co_argcount][0] == "X"


def test_kernel_cache_key_tells_models_apart():
    """Two models whose engines have the same engine key (same scale, capacity and options) must not share a compiled
    pair: the pair holds device copies of the first model's tables."""
    import ezgillespz as gg
    from ezgillespz import compact_kernel as ck
    rec = _RecordingBackend()
    keys = []
    for name in ("exmisa", "schlogl"):
        m = gg.load_net(name)
        m.set_scale(40)
        ck.GpuEngine5(m, 16, backend=rec)
        keys.append(CudaBackend._cache_key(rec.specs[-1]))
    assert keys[0][0] == keys[1][0]               # the engine keys alone are the same ...
    assert keys[0] != keys[1]                     # ... the keys with table contents (Metal's) are not
    code = [CudaBackend._cache_key(s, values=False) for s in rec.specs[-2:]]
    assert code[0] == code[1]                     # CUDA shares the compiled code and keeps tables per engine


def test_generated_engine_built_twice():
    """A second generated-code engine for the same model at the same scale reuses the compiled kernel, and runs."""
    import ezgillespz as gg
    from ezgillespz import codegen_kernel as cg
    rec = _RecordingBackend()
    m = _model()
    cg.GpuEngineG(m, backend=rec)
    again = cg.GpuEngineG(m, backend=rec)
    assert again.compile_seconds == 0.0
    again.segment(gg.tile(m.x0, 8), 5, 1.5)
    assert rec.walk["tau"] == 1.5
def test_compact_gpu_reuses_exact_shape_workspace():
    """With reuse_workspace, repeated WE-like segments allocate once; a new walker count needs new buffers."""
    import ezgillespz as gg
    from ezgillespz import compact_kernel as ck

    rec = _RecordingBackend()
    m = _model()
    eng = ck.GpuEngine5(m, ck.capacity_for(m.ns, m.ns), backend=rec, reuse_workspace=True)
    X = gg.tile(m.x0, 8)
    SID, CNT, N = eng.pack(X)

    eng.segment_slots(SID, CNT, N, 1, 0.01)
    first = rec.device_allocations
    assert first > 0

    eng.segment_slots(SID, CNT, N, 2, 0.01)
    assert rec.device_allocations == first

    # A different walker count changes transposed row strides, so a new exact-shape workspace is required.
    SID9, CNT9, N9 = eng.pack(gg.tile(m.x0, 9))
    eng.segment_slots(SID9, CNT9, N9, 3, 0.01)
    assert rec.device_allocations == 2 * first

    eng.release()                                          # and the retained buffers are the caller's to drop
    assert eng._workspace is None
    eng.segment_slots(SID, CNT, N, 4, 0.01)
    assert rec.device_allocations == 3 * first             # a fresh set of the 15 arrays a segment needs


def test_compact_gpu_does_not_retain_a_workspace_by_default():
    """Without reuse_workspace the engine holds nothing between segments, so many engines can be alive at once."""
    import ezgillespz as gg
    from ezgillespz import compact_kernel as ck

    rec = _RecordingBackend()
    m = _model()
    eng = ck.GpuEngine5(m, ck.capacity_for(m.ns, m.ns), backend=rec)
    SID, CNT, N = eng.pack(gg.tile(m.x0, 8))

    eng.segment_slots(SID, CNT, N, 1, 0.01)
    first = rec.device_allocations
    assert first > 0
    assert eng._workspace is None

    eng.segment_slots(SID, CNT, N, 2, 0.01)
    assert rec.device_allocations == 2 * first             # allocated again for the second segment
    assert eng._workspace is None


def test_compact_gpu_counting_segment_is_never_reused():
    """A counting segment allocates its own buffers: CNT is (n, nr), the largest array in the set."""
    import ezgillespz as gg
    from ezgillespz import compact_kernel as ck

    rec = _RecordingBackend()
    m = _model()
    eng = ck.GpuEngine5(m, ck.capacity_for(m.ns, m.ns), backend=rec, reuse_workspace=True)
    SID, CNT, N = eng.pack(gg.tile(m.x0, 8))

    eng.segment_slots(SID, CNT, N, 1, 0.01, count=True)
    assert eng._workspace is None

    eng.segment_slots(SID, CNT, N, 2, 0.01, count=True)
    assert rec.device_allocations == 30                    # 15 arrays per counting segment, every time


class _FakeCudaBuild(_FakeCuda):
    """numba.cuda for CudaBackend.build without a GPU: jit returns the function, to_device copies."""

    @staticmethod
    def to_device(a):
        return np.array(a, copy=True)


def test_cuda_build_shares_code_and_keeps_tables_per_engine():
    """Two compact engines on different models with the same options get the same compiled kernels and each its own
    device tables; generated kernels whose rate literals differ do not share code."""
    import ezgillespz as gg
    from ezgillespz import compact_kernel as ck, codegen_kernel as cg
    backend = object.__new__(CudaBackend)
    backend.cuda = _FakeCudaBuild
    rec = _RecordingBackend()
    pairs = []
    for name in ("exmisa", "schlogl"):
        m = gg.load_net(name)
        m.set_scale(40)
        ck.GpuEngine5(m, 16, backend=rec)
        pairs.append(backend.build(rec.specs[-1]))
    assert pairs[0].k_walk is pairs[1].k_walk and pairs[0].k_init is pairs[1].k_init
    assert not np.array_equal(pairs[0].tables["K"], pairs[1].tables["K"])
    m = gg.load_net("birth_death")
    keys = []
    for k in (1.0, 2.0):
        m.rates[:] = k
        m.set_scale(40)
        rec2 = _RecordingBackend()
        cg.GpuEngineG(m, backend=rec2)
        keys.append(CudaBackend._cache_key(rec2.specs[-1], values=False))
    assert keys[0] != keys[1]                     # the rate constants are literals of the generated source
