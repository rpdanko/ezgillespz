"""The RDME warp engine on an AMD GPU (HIP): the CPU LatticeEngine's walkers, one for one.

Three layers. The Metal warp kernel converts to HIP for every case here (runs anywhere). Where a ROCm clang is installed,
the optimised IR has no rounding-changing operation (test_hip_ir's audit; EZG_HIP_PLANT=fastmath must turn it red).
Where there is an AMD GPU, every snapshot, event count and seed equals the CPU engine's, for each lane-group size.
"""
import numpy as np
import pytest

from ezgillespz import _hip_msl, rdme
from ezgillespz.rdme import _hip_rdme
from tests.test_hip_ir import _compile, _flags, ir_rounding_changes, needs_clang
from tests.test_rdme import D2, I64, RX, SP


def _have_hip():
    try:
        from ezgillespz._hip import HipBackend
        return HipBackend.is_available()
    except Exception:
        return False


needs_hip = pytest.mark.skipif(not _have_hip(), reason="no AMD GPU with ROCm")


def _periodic3d():
    lat = rdme.Lattice((4, 4, 4), periodic=True)
    x0 = np.zeros((lat.V, 2), I64); x0[:, 0] = 2; x0[::3, 1] = 1
    return dict(lat=lat, sp=SP, D=D2, rx=RX, x0=x0, n=517, times=[1.0, 2.0], seed=21, chunks=3, G=(4, 8, 16, 32))


def _masked():
    lat = rdme.Lattice((8, 8))
    dom = np.ones(lat.V, bool); dom[[27, 28, 35, 36]] = False
    x0 = np.zeros((lat.V, 2), I64); x0[9, 0] = 15; x0[10, 1] = 10
    return dict(lat=lat, sp=SP, D=D2, rx=RX, x0=x0, n=512, times=[1.5, 3.0], seed=19, G=(4, 8),
                masks={"A": dom, "B": lambda v, w: not (v % 8 == 3 and w % 8 == 4)})


def _overflow16():
    return dict(lat=rdme.Lattice((2,)), sp=["A"], D={"A": 0.01}, rx=[([], ["A"], 4000.0), (["A"], [], 0.001)],
                x0=np.array([[62000], [60000]], I64), n=128, times=[0.5, 1.5], seed=3, G=(8,), reruns=1)


def _shifted():
    om, lat = 800, rdme.Lattice((8,))
    rx = [([], ["X"], 15.0 * om), (["X"], [], 23.0), (["X", "X"], ["X", "X", "X"], 9.0 / om),
          (["X", "X", "X"], ["X", "X"], 1.0 / om ** 2)]
    return dict(lat=lat, sp=["X"], D={"X": 10.0}, rx=rx, x0=np.full((lat.V, 1), 150, I64), n=256, times=[0.005, 0.01],
                seed=5, G=(8, 32), bits=30)


def _two_levels():
    lat = rdme.Lattice((32, 32), periodic=True)
    x0 = np.zeros((lat.V, 2), I64); x0[:, 0] = 1; x0[::7, 1] = 2
    return dict(lat=lat, sp=SP, D=D2, rx=RX, x0=x0, n=4096, times=[0.5, 1.0], seed=31, G=(8, 32))


CASES = {"3d_periodic": _periodic3d, "hop_masks": _masked, "overflow_16bit": _overflow16, "shifted_rate": _shifted,
         "two_tree_levels": _two_levels}
CASE_G = [(name, G) for name, f in CASES.items() for G in f()["G"]]


def _cpu(c):
    e = rdme.LatticeEngine(c["lat"], c["sp"], c["D"], c["rx"], device="cpu", masks=c.get("masks"),
                           counts="i32" if c.get("reruns") else "auto")
    if "bits" in c:
        e.set_scale(c["bits"])
    else:
        e.choose_scale(c["x0"], c["times"][-1])
    return e


def _warp(c, G, bits):
    w = rdme.WarpLatticeEngine(c["lat"], c["sp"], c["D"], c["rx"], G=G, device="hip", masks=c.get("masks"))
    w.set_scale(bits)
    return w


@pytest.mark.parametrize("name,G", CASE_G)
def test_warp_kernel_converts(name, G):
    """No Metal left, contraction off, the clock on native doubles; both count widths."""
    c = CASES[name]()
    w = _warp(c, G, c.get("bits", 40))
    assert w.shifted() == (name == "shifted_rate")
    for cnt in ("u16", "i32"):
        src, entry = _hip_rdme.warp_source(w, cnt)
        assert src.startswith("#pragma clang fp contract(off)")
        assert 'extern "C" __global__ void %s(' % entry in src
        for word in ("simd_", "simdgroup", "metal", "[[", "device ulong", "_f64_pack"):
            assert word not in src.replace("(a Metal SIMD group is 32 lanes)", ""), word
        assert "_mu_wave_sync();" in src and "_mu_d(a) + (double)b" in src


def test_conversion_refuses_what_it_does_not_cover():
    from ezgillespz.nf import _f64_msl
    k = "kernel void f(device uint* a [[buffer(0)]], uint i [[%s]]) { %s }"
    assert _hip_msl.msl_kernel_to_hip(k % ("thread_position_in_grid", "a[i] = 1U;"))[1] == ["f"]
    for bad in (k % ("thread_position_in_grid", "a[i] = simd_max(a[i]);"), k % ("dispatch_threads_per_threadgroup", ""),
                k % ("thread_position_in_grid", "threadgroup_barrier(mem_flags::mem_none);"),
                k % ("thread_position_in_grid", "f64_t t = 0UL;"), "static inline int g() { return 1; }",
                _f64_msl.F64_MATH_MSL + k % ("thread_position_in_grid", "")):
        with pytest.raises(ValueError):
            _hip_msl.msl_kernel_to_hip(bad)


def test_wave32_only_and_one_lane_engine_refused(monkeypatch):
    from ezgillespz import _backend
    for arch in ("gfx1030", "gfx1100", "gfx1201"):
        _hip_msl.require_wave32(arch, "x")
    for arch in ("gfx906", "gfx90a", "gfx942"):
        with pytest.raises(NotImplementedError, match="32-lane"):
            _hip_msl.require_wave32(arch, "x")
    c = _periodic3d()
    monkeypatch.setattr(_backend, "get_backend", lambda name="auto": type("Hip", (), {"name": "hip"})())
    e = rdme.LatticeEngine(c["lat"], SP, D2, RX, device="gpu")
    e.set_scale(40)
    with pytest.raises(NotImplementedError, match="WarpLatticeEngine runs on HIP"):
        e.run(c["x0"], 8, [0.1])


@needs_clang
@pytest.mark.parametrize("name,G", CASE_G)
def test_warp_ir_no_rounding_changes(name, G):
    c = CASES[name]()
    w = _warp(c, G, c.get("bits", 40))
    src, _entry = _hip_rdme.warp_source(w, w.lean(c["x0"]))
    flags = _flags() + ["-mno-wavefrontsize64"]
    hits = ir_rounding_changes(_compile(src, flags, "ir"))
    assert not hits, "%s G %d: rounding-changing IR %s" % (name, G, hits)


@needs_hip
@pytest.mark.parametrize("name", list(CASES))
def test_warp_equals_cpu(name):
    c = CASES[name]()
    e = _cpu(c)
    kw = dict(seed=c["seed"], chunks=c.get("chunks", 1))
    ref = e.run(c["x0"], c["n"], c["times"], **kw)
    if c.get("reruns"):
        assert ref[-1].max() > 65535                                       # the case does pass the 16-bit range
    for G in c["G"]:
        w = _warp(c, G, e.bits)
        out = w.run(c["x0"], c["n"], c["times"], **kw)
        assert len(out) == len(ref) and all(np.array_equal(a, b) for a, b in zip(out, ref)), G
        assert np.array_equal(w.last_events, e.last_events) and np.array_equal(w.last_seeds, e.last_seeds), G
        assert getattr(w, "reruns", 0) == c.get("reruns", 0), G
    other = w.run(c["x0"], c["n"], c["times"], seed=c["seed"] + 1, chunks=c.get("chunks", 1))
    assert not np.array_equal(other[-1], ref[-1])                          # control: the comparison can fail
