"""The graph store's engines (gstore, din, trace) on an AMD GPU (HIP): the CPU engines' walkers, one for one.

The layers of test_hip_nf.py. On a stand-in runtime, anywhere: every kernel the engines submit converts, and a parameter
the host forgets to declare is caught. With a ROCm clang: no rounding-changing operation in the optimised IR. With an AMD
GPU: every array of every walker equals the CPU engine's, with EZG_HIP_VERIFY's comparison at every launch on.
"""
import glob
import os
import re
import subprocess
import sys

import numpy as np
import pytest

from ezgillespz import nf
from tests.test_hip_ir import _compile, _flags, ir_rounding_changes, needs_clang
from tests.test_hip_nf import fake, needs_hip                                                    # noqa: F401 (fixture)

pytestmark = pytest.mark.skipif(not nf.available(), reason="the Rust rule engine rbe is not installed (nfengine/README.md)")

if nf.available():
    from ezgillespz.nf import _hip_nf as H
    from ezgillespz.nf import gstore as gs
    from ezgillespz.nf.din import GStoreDinEngine
    from ezgillespz.nf.trace import GStoreTraceEngine

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VARS = ["base", "base+uf", "base+delta+coop", "base+uf+coop", "leaf+delta+uf+coop"]
CASES = [(v, c, 1) for v in VARS for c in (1, 0)] + [("base+coop", 1, g) for g in (1, 2, 4, 8, 16)] + \
        [("base+uf+coop", 0, g) for g in (4, 16)]
DIN = ("N_FIRED", "N_ACTIVATE", "DIN", "DIN_ABS")
TRACE = ("TR_HEAD", "TR_RULE", "TR_TIME", "TR_M0", "TR_M1", "TR_M2", "TR_M3", "TR_WMOD")


def _tag(c):
    return "%s-%s-lanes%d" % (c[0], "compact" if c[1] else "wide", c[2])


def _xml(name):
    sys.path.insert(0, os.path.join(ROOT, "validation", "nf"))
    import _nfpaths
    return glob.glob(os.path.join(_nfpaths.corpus(), name + "_*", name + ".xml"))[0]


def _model(name="edg_branched_polymer", copies=5, kf=1.0):
    return gs.GStoreModel(gs.XmlRules(_xml(name)).scaled(copies, kf))


def _set(monkeypatch, case):
    monkeypatch.setenv("EZG_GSTORE_COMPACT", str(case[1]))
    monkeypatch.setenv("EZG_GSTORE_LANES", str(case[2]))
    return case[0]


def _build(kind, monkeypatch, n=16, seed=42, device="hip", model=None):
    """An engine: kind is a case, or "din" / "trace"."""
    gm = _model() if model is None else model
    if kind == "din":
        return GStoreDinEngine(gm, n=n, seed=seed, device=device, measure="relative")
    if kind == "trace":
        return GStoreTraceEngine(gm, n=n, seed=seed, device=device, trace_len=64)
    v = _set(monkeypatch, kind)
    return gs.Engine(gm, n=n, seed=seed, device=device, variant=v if device == "hip" else v.replace("+coop", ""))


KINDS = CASES + ["din", "trace"]
_id = lambda k: k if isinstance(k, str) else _tag(k)


# ------------------------------------------------------------------------------------------- without a GPU
def _sources(kind, fake, monkeypatch):
    e = _build(kind, monkeypatch)
    e.run(0.5, chunks=2)
    e.run(0.25)
    assert fake.sources
    return list(fake.sources)


@pytest.mark.parametrize("kind", KINDS, ids=_id)
def test_kernels_convert(kind, fake, monkeypatch):
    for src in _sources(kind, fake, monkeypatch):
        assert not re.search(r"\[\[|\bsimd_\w+\(|\bdevice\b|(?m:^inline\b)", src)
        assert src.count('extern "C" __global__ void') >= 2


@pytest.mark.parametrize("kind", [CASES[0], CASES[1], "din", "trace"], ids=_id)
def test_an_undeclared_parameter_is_caught(kind, fake, monkeypatch):
    e = _build(kind, monkeypatch)
    e.run(0.5)
    e._wrote = lambda *arrays: None
    with pytest.raises(RuntimeError, match="EZG_HIP_VERIFY"):
        e.run(0.25)


@pytest.mark.parametrize("kind", ["din", "trace"])
def test_a_reset_goes_up(kind, fake, monkeypatch):
    e = _build(kind, monkeypatch)
    e.run(0.5)
    a = e._m_nfired if kind == "din" else e._m_tr_rule
    a._buf.mem[:] = 7
    (e.reset_din if kind == "din" else e.reset_trace)()
    e.run(0.25)
    assert not a._buf.mem[:a.nbytes].any()


def test_backend_choice(fake, monkeypatch):
    monkeypatch.delenv("EZG_BACKEND", raising=False)
    assert gs._resolve_gpu_backend("amd", hip=True) == "hip" and gs._resolve_gpu_backend("cpu", hip=True) is None
    monkeypatch.setenv("EZG_BACKEND", "hip")
    assert gs._resolve_gpu_backend("gpu", hip=True) == "hip"
    for d in ("gpu", "hip"):                                    # an engine without an AMD path says so
        with pytest.raises(NotImplementedError, match="HIP"):
            gs._resolve_gpu_backend(d)
    with pytest.raises(ValueError, match="'hip'"):
        gs._resolve_gpu_backend("vulkan")


def test_lanes_per_walker():
    from ezgillespz.nf._gstore_metal import choose_lanes
    coop, pick = gs.VARIANTS["base+coop"], lambda n, nm: choose_lanes(gs.VARIANTS["base+coop"], n, nm, hip=True)
    assert [pick(n, 80) for n in (256, 2048, 4096, 16384, 32768)] == [16, 16, 8, 2, 8]
    assert [pick(n, 240) for n in (256, 4096, 8192, 32768)] == [16, 8, 8, 8]
    assert [pick(n, 800) for n in (256, 16384, 65536)] == [16, 16, 16]
    assert choose_lanes(gs.VARIANTS["base"], 256, 800, hip=True) == 1
    assert [choose_lanes(coop, n, 800) for n in (256, 2048, 16384)] == [16, 4, 1]                  # Metal: as before


def test_only_whole_numbers_are_summed_over_a_wave():
    from ezgillespz import _hip_msl
    src = "kernel void f(device uint* a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] = %s; }"
    assert _hip_msl.WAVE_SUMS not in _hip_msl.msl_kernel_to_hip(src % "i")[0]
    assert _hip_msl.WAVE_SUMS in _hip_msl.msl_kernel_to_hip(src % "simd_sum(i)")[0]
    assert _hip_msl.WAVE_SUMS.count("static_assert(__is_integral(T)") == 2


# --------------------------------------------------------------------------------------------- the compiler
@needs_clang
@pytest.mark.parametrize("kind", KINDS, ids=_id)
def test_gstore_ir_no_rounding_changes(kind, fake, monkeypatch):
    for src in dict.fromkeys(_sources(kind, fake, monkeypatch)):
        bad = ir_rounding_changes(_compile(src, _flags() + ["-mno-wavefrontsize64", "-std=c++17"], "ir"))
        assert not bad, "%s: rounding-changing IR %s" % (_id(kind), bad)


# ------------------------------------------------------------------------------------------------- the card
SUMS = """
kernel void sums(device uint* a [[buffer(0)]], const device uint* x [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    a[2 * i] = simd_sum(x[i]); a[2 * i + 1] = simd_prefix_inclusive_sum(x[i]); }
"""


@needs_hip
def test_wave_sums():
    x = np.random.default_rng(1).integers(0, 1 << 32, 4096, np.uint32)
    a = H.device_array((4096, 2), np.uint32)
    H.Kernel(SUMS, "sums", [("a",), ("x",)])[4096 // 64, 64](a, H.to_device(x))
    got, w = a.copy_to_host(), x.reshape(-1, 32)
    assert np.array_equal(got[:, 1].reshape(-1, 32), np.cumsum(w, 1, dtype=np.uint32))
    assert np.array_equal(got[:, 0], np.repeat(w.sum(1, dtype=np.uint32), 32))


def _walkers(a):
    """The arrays that define a walker (not the scratch space), of any of the engines."""
    return tuple(gs.Engine(a.gm, n=1, device="cpu").semantic_names()) + ("S", "EV", "MX", "NUL", "DRW")


def _same(a, b, names):
    for k in names:
        x, y = getattr(a, k), getattr(b, k)
        assert np.array_equal(x.view(np.uint64) if x.dtype == np.float64 else x,
                              y.view(np.uint64) if y.dtype == np.float64 else y), k


def _pair(kind, monkeypatch, segs=((0.0, 1), (-0.0, 1), (0.01, 1), (0.5, 2), (0.02, 1)), **kw):
    monkeypatch.setattr(H, "VERIFY", True)
    gpu_seed = kw.pop("gpu_seed", kw.get("seed", 42))
    a = _build(kind, monkeypatch, device="cpu", **kw)
    b = _build(kind, monkeypatch, device="hip", **dict(kw, seed=gpu_seed))
    for tau, chunks in segs:
        a.run(tau, chunks=chunks)
        b.run(tau, chunks=chunks)
    assert int(a.EV.sum()) > 0 and a.flags() == b.flags() == 0
    return a, b


@needs_hip
@pytest.mark.parametrize("kind", KINDS, ids=_id)
def test_equals_cpu(kind, monkeypatch):
    a, b = _pair(kind, monkeypatch, n=100)                       # not a whole number of waves
    if isinstance(kind, str):
        _same(a, b, _walkers(a) + (DIN if kind == "din" else TRACE))
        return
    _same(a, b, tuple(a.semantic_names(labels=not b.vflags[2])) + ("S", "EV", "MX"))
    for w in range(a.n):
        assert np.array_equal(a.labels(w), b.labels(w))


@needs_hip
@pytest.mark.parametrize("name,kf", [("ft_tlbr", 10.0), ("ss_tlbr_rings", 1.0), ("nf_linear_polymer", 1.0)])
@pytest.mark.parametrize("variant", ["base+coop", "base+uf+coop"])
def test_gels_equal_cpu(name, kf, variant, monkeypatch):
    """Large complexes: the wave searches them together (NCP counts those), at the lane count the engine picks."""
    monkeypatch.setattr(H, "VERIFY", True)
    monkeypatch.delenv("EZG_GSTORE_LANES", raising=False)
    gm = _model(name, 1, kf)
    a = gs.Engine(gm, n=64, seed=11, device="cpu", variant=variant)
    b = gs.Engine(gm, n=64, seed=11, device="hip", variant=variant)
    for _ in range(2):
        a.run(5.0, chunks=2)
        b.run(5.0, chunks=2)
    _same(a, b, tuple(a.semantic_names(labels="uf" not in variant)) + ("S", "EV", "MX"))
    assert all(np.array_equal(a.sizes(w), b.sizes(w)) for w in range(a.n))
    assert np.array_equal(a.bonds(), b.bonds()) and np.array_equal(a.largest(), b.largest())
    if name == "ft_tlbr":
        assert int(b.NCP.sum()) > 0 and np.array_equal(a.NCP, b.NCP)


@needs_hip
@pytest.mark.parametrize("kind", ["din", "trace"])
def test_equals_cpu_after_a_reset(kind, monkeypatch):
    monkeypatch.setattr(H, "VERIFY", True)
    a, b = (_build(kind, monkeypatch, device=d, n=40) for d in ("cpu", "hip"))
    for e in (a, b):
        e.run(0.5)
        (e.reset_din if kind == "din" else e.reset_trace)()
        e.run(0.5, chunks=2)
    _same(a, b, _walkers(a) + (DIN if kind == "din" else TRACE))


_FALLBACK = r'''
import numpy as np
from ezgillespz.nf import gstore
assert gstore.JMAX == 0
gm = gstore.GStoreModel(%(xml)r)
for variant in ("base", "base+coop"):
    a = gstore.Engine(gm, n=64, seed=5, device="cpu", variant=variant)
    b = gstore.Engine(gm, n=64, seed=5, device="hip", variant=variant)
    a.run(10.0)
    b.run(10.0)
    for k in a.semantic_names():
        assert np.array_equal(getattr(a, k), getattr(b, k)), (variant, k)
    assert b.flags() == 0 and int(b.EV.sum()) > 0
print("OK")
'''


@needs_hip
def test_exact_fallback_past_the_cap():
    """With the rejection cap at 0 every pair choice takes the exact path."""
    env = dict(os.environ, GSTORE_JMAX="0", PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run([sys.executable, "-c", _FALLBACK % {"xml": _xml("ft_tlbr")}], capture_output=True, text=True, env=env)
    assert r.returncode == 0 and "OK" in r.stdout, r.stderr[-2000:]


@needs_hip
@pytest.mark.parametrize("kind", [("base+coop", 1, 4), "din", "trace"], ids=_id)
def test_another_seed_differs(kind, monkeypatch):
    """The comparison can fail."""
    a, b = _pair(kind, monkeypatch, n=64, segs=((0.5, 1),), gpu_seed=43)
    assert (a.S != b.S).all() and not np.array_equal(a.PR, b.PR)
