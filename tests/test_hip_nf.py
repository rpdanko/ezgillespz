"""The network-free engine on an AMD GPU (HIP): the CPU engine's walkers, one for one.

Four layers. A stand-in runtime (numpy memory, no kernels) runs the engine's host path anywhere: every kernel it submits
converts to HIP, and the copy rules hold (what the host wrote goes up, no more; an undeclared write is caught). Where a
ROCm clang is installed the optimised IR has no rounding-changing operation (test_hip_ir's audit; EZG_HIP_PLANT=fastmath
must turn it red). Where there is an AMD GPU, slots, copy numbers, events and slot counts equal the CPU engine's, with
EZG_HIP_VERIFY's comparison of every array at every launch on. tests/test_nf.py's GPU tests run there too, with
EZG_BACKEND=hip.
"""
import ctypes
import os
import re

import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import nf
from tests.test_hip_ir import ARCH, _compile, _flags, ir_rounding_changes, needs_clang

pytestmark = pytest.mark.skipif(not nf.available(), reason="the Rust rule engine rbe is not installed (nfengine/README.md)")

if nf.available():
    from ezgillespz.nf import _hip_nf as H
    from ezgillespz.nf import lazy_model as lz


def _have_hip():
    try:
        from ezgillespz._hip import HipBackend
        return HipBackend.is_available()
    except Exception:
        return False


needs_hip = pytest.mark.skipif(not _have_hip(), reason="no AMD GPU with ROCm")


# ------------------------------------------------------------------------------- a runtime without a GPU
class _Launched(Exception):
    pass


class _Buf:
    def __init__(self, nbytes):
        self.mem = np.full(max(nbytes, 1), 0xEE, np.uint8)
        self.nbytes = nbytes
        self.ptr = ctypes.c_void_p(self.mem.ctypes.data)

    def free(self):
        self.ptr = None


class _FakeRuntime:
    """hiprt's calls on numpy memory. `on_launch(name, args)` stands for a kernel; the scatter kernel is done here."""

    def __init__(self):
        self.sources, self.ups, self.on_launch = [], [], None

    def empty(self, shape, dtype):
        return _Buf(int(np.prod(shape)) * np.dtype(dtype).itemsize)

    def host_array(self, shape, dtype):
        return np.empty(shape, dtype)

    def upload(self, d, offset, host_ptr, nbytes):
        assert 0 <= offset and offset + nbytes <= d.nbytes
        ctypes.memmove(d.ptr.value + offset, host_ptr, nbytes)
        self.ups.append(nbytes)

    def download(self, d, host_ptr, nbytes):
        assert nbytes <= d.nbytes
        ctypes.memmove(host_ptr, d.ptr, nbytes)

    def zero(self, d):
        d.mem[:] = 0

    def sync(self):
        pass

    def compile(self, src, options=(), name=""):
        self.sources.append(src)
        return self

    def function(self, name):
        return name

    def launch(self, fn, grid, block, args):
        if fn == "ezg_scatter_rows":
            dst, idx, rows, n, w = args
            n, w = int(n), int(w)
            i = idx.mem.view(np.int64)[:n]
            dst.mem.view(np.uint32).reshape(-1, w)[i] = rows.mem[:n * w * 4].view(np.uint32).reshape(n, w)
        elif self.on_launch is not None:
            self.on_launch(fn, args)


@pytest.fixture
def fake(monkeypatch):
    from ezgillespz._hip import HipBackend
    rt = _FakeRuntime()
    monkeypatch.setattr(H, "_BE", type("Fake", (), {"rt": rt, "arch": "gfx1201"})())
    monkeypatch.setattr(HipBackend, "is_available", staticmethod(lambda: True))
    for d in ("_MODULES", "_KERNELS", "_STAGE"):
        monkeypatch.setattr(H, d, {})
    monkeypatch.setattr(H, "VERIFY", True)
    return rt


KERNEL = """
kernel void add_one(device ulong* a [[buffer(0)]], const device ulong* t [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) { a[i] += t[i]; }
"""


def _add_one():
    return H.Kernel(KERNEL, "add_one", [("a",), ("t",)])


def test_only_written_rows_go_up(fake):
    k = _add_one()
    a, t = H.device_array(8, np.uint64), H.device_array((200_000, 2), np.uint64, zero=False)
    t.rows_to_write(0, 1000)[:] = 1
    go = lambda: H.wait_cb(H.submit_res(k, 1, 32, (a, t)))
    go()
    assert fake.ups == [16_000]
    fake.ups.clear(); go()
    assert fake.ups == []                                               # nothing written: nothing sent
    t.rows_to_write(1000, 1001)[:] = 2                                  # a tail, and one row far away: two pieces
    t.rows_to_write(150_000, 150_001)[:] = 3
    go()
    assert fake.ups == [16, 16]
    fake.ups.clear()
    idx = np.array([7, 199_999, 7])
    v = t.slots_to_write(idx); v[idx] = 9
    go()
    assert sorted(fake.ups) == [16, 32]                                 # two (index, row) pairs, scattered in place
    dev = t._buf.mem.view(np.uint64).reshape(-1, 2)
    assert (dev[[7, 199_999]] == 9).all() and (dev[[1000]] == 2).all() and (dev[150_000] == 3).all()
    fake.ups.clear()
    idx = np.arange(0, 200_000, 2)                                      # half the table: as rows
    v = t.slots_to_write(idx); v[idx] = 4
    go()
    assert len(fake.ups) == 1 and (t._buf.mem.view(np.uint64).reshape(-1, 2)[idx] == 4).all()
    with pytest.raises(IndexError):
        t.slots_to_write([200_000]); go()


def test_an_undeclared_write_is_caught(fake):
    """Controls for the comparison the GPU tests run under."""
    k = _add_one()
    a, t = H.device_array(8, np.uint64), H.device_array(8, np.uint64)
    v = t._mapped_view(); v[:] = 1
    H.wait_cb(H.submit_res(k, 1, 32, (a, t)))
    v[3] = 5                                                            # through a view it kept, not declared
    with pytest.raises(RuntimeError, match="not what the host wrote"):
        H.submit_res(k, 1, 32, (a, t))
    H.wrote(t)
    H.wait_cb(H.submit_res(k, 1, 32, (a, t)))
    n0 = H.STATS["compared"]
    H.submit_res(k, 1, 32, (a, a), resources=[t, None])                 # tables reached by pointer are compared too
    assert H.STATS["compared"] > n0
    w = a._mapped_view()
    H.wait_cb(H.submit_res(k, 1, 32, (a, t)))
    w[0] = 1                                                            # its copy is out of date now
    with pytest.raises(RuntimeError, match="out-of-date"):
        a._mapped_view()


def test_what_a_launch_writes_comes_back(fake):
    k = _add_one()
    assert k.writes == (0,)

    def run(_name, args):
        args[0].mem.view(np.uint64)[:] += args[1].mem.view(np.uint64)
    fake.on_launch = run
    a, t = H.device_array(8, np.uint64), H.to_device(np.arange(8, dtype=np.uint64))
    for eager in (False, True):
        a.zero(); a.eager = eager
        v = a._mapped_view()
        H.wait_cb(H.submit_batch_res([(k, 1, 32, (a, t))] * 3))         # the host copy goes up once, before the first
        if eager:
            assert (v == 3 * np.arange(8)).all()
        assert (a.copy_to_host() == 3 * np.arange(8)).all() and (v == 3 * np.arange(8)).all()
    a.release(); a.release()


# ------------------------------------------------------------------------------- conversion and IR
def _xml(name):
    for d in ("features", "nfsim"):
        p = os.path.join(gg.MODELS_DIR, d, name + ".xml")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(name)


# (model, engine keywords, slab kernels)
CASES = [("fceri_x1", dict(rules="generated"), True), ("fceri_x1", dict(rules="incr"), True),
         ("fceri_x1", dict(rules="incr", species="bitmap"), True),
         ("fceri_x1", dict(rules="incr", layout="aos"), False), ("fceri_x1", dict(rules="incr", layout="soa"), False),
         ("fceri_x1", dict(rules="incr", layout="sums"), False), ("fceri_x1", dict(rules="generated", layout="soa"), False),
         ("fceri_x1", dict(rules="incr", species="bitmap", layout="aos"), False)]
CASES += [("fceri_x1", dict(rules="incr", lanes=g), False) for g in (2, 4, 8, 16, 32)]
CASES += [("fceri_x1", dict(rules="incr", lanes=4, species="bitmap"), False),
          ("fceri_x1", dict(rules="incr", lanes=8, update="lane0"), False),
          ("fceri_x1", dict(rules="incr", lanes=8, scan="groups", unroll=2), False),
          ("fceri_x1", dict(rules="incr", lanes=8, core=16, core_pick="linear"), False),
          ("fceri_x1", dict(rules="incr", lanes=8, core=64, core_pick="indexed"), False)]
CASES += [(m, dict(rules="incr", lanes=g), False) for m in ("ft_functional_rate", "ft_mm_ratelaw", "ft_local_functions")
          for g in (1, 8)]


def _tag(c):
    return "-".join([c[0]] + ["%s=%s" % kv for kv in sorted(c[1].items())] + ["slab"] * c[2])


def _pair(name, kw, C=64, tail=0):
    ms = []
    for _ in range(2):
        lm = lz.LazyRuleModel(_xml(name)); lm.set_scale(32); ms.append(lm)
    cpu = {k: v for k, v in kw.items() if k in ("rules", "species", "core", "core_pick")}
    return lz.LazyCpuEngine(ms[0], C, **cpu), lz.LazyGpuEngine(ms[1], C, backend="hip", tail=tail, **kw)


def _sources(case, fake, monkeypatch):
    """HIP sources of the first launches (init kernels, walk) and of the walk's other function constants."""
    monkeypatch.setenv("EZG_METAL_NF_SLAB", "auto" if case[2] else "0")
    _c, g = _pair(case[0], case[1])

    def stop(_name, _args):
        raise _Launched()
    fake.on_launch = stop
    with pytest.raises(_Launched):
        g.segment(*g.start(37), 5, 0.25)
    assert (g._slab_kernels is not None) == case[2]
    walk = g._walk_metal_spec(2 * 200 + 1, 200, skip_cum_init=True, slab=case[2])
    out = fake.sources + [walk.source()]
    g.release()
    return out


@pytest.mark.parametrize("case", CASES, ids=_tag)
def test_kernels_convert(case, fake, monkeypatch):
    srcs = _sources(case, fake, monkeypatch)
    assert len(set(srcs)) >= 3                                          # init, first walk, later walks
    for s in srcs:
        code = re.sub(r"//[^\n]*|/\*.*?\*/", "", s, flags=re.S)
        assert s.startswith("#pragma clang fp contract(off)") and 'extern "C" __global__ void' in s
        assert not re.search(r"\[\[|\bmetal\b|\bsimd_\w+\(|\bfunction_constant\b|\bdevice\s+\w+\s*\*", code)
    soft = "_f64_pack" in srcs[-1]
    assert soft == (case[0] in ("ft_functional_rate", "ft_mm_ratelaw"))  # functional laws: Soft-FP64 kept; else doubles


@needs_clang
@pytest.mark.parametrize("case", CASES, ids=_tag)
def test_nf_ir_no_rounding_changes(case, fake, monkeypatch):
    for s in dict.fromkeys(_sources(case, fake, monkeypatch)):
        hits = ir_rounding_changes(_compile(s, _flags() + ["-mno-wavefrontsize64", "-std=c++17"], "ir"))
        assert not hits, "%s: rounding-changing IR %s" % (_tag(case), hits)


def test_backend_choice(fake, monkeypatch):
    assert lz._select_nf_backend("rocm") == "hip"
    monkeypatch.setattr(H._backend(), "arch", "gfx90a", raising=False)
    with pytest.raises(NotImplementedError, match="32-lane"):
        _pair("fceri_x1", dict(rules="incr"))


# ------------------------------------------------------------------------------- GPU = CPU
def _differ(a, b):
    n = len(a["N"])
    d = (a["N"] != b["N"]) | (a["events"] != b["events"]) | (a["max_total"] != b["max_total"])
    for k in ("SID", "CNT"):
        d |= (np.asarray(a[k]).reshape(n, -1) != np.asarray(b[k]).reshape(n, -1)).any(1)
    return int(d.sum())


def _compare(case, n, segs, monkeypatch, seed=100, gpu_seed=None, tail=0, nocopy=False, **kw):
    monkeypatch.setattr(H, "VERIFY", True)
    monkeypatch.setenv("EZG_METAL_NF_SLAB", "auto" if case[2] else "0")
    c, g = _pair(case[0], case[1], tail=tail)
    try:
        sc, sg, bad = c.start(n), g.start(n), 0
        for i, (tau, chunks) in enumerate(segs):
            a = c.segment(*sc, seed + i, tau, chunks=chunks, **kw)
            b = g.segment(*sg, (seed if gpu_seed is None else gpu_seed) + i, tau, chunks=chunks,
                          **(dict(kw, _nocopy=True) if nocopy else kw))
            assert a["flag"] is None and b["flag"] is None and a["events"].sum() > 0
            bad += _differ(a, b)
            sc, sg = ((o["SID"], o["CNT"], o["N"]) for o in (a, b))
        return bad
    finally:
        g.release()


@needs_hip
@pytest.mark.parametrize("case", CASES, ids=_tag)
def test_nf_equals_cpu(case, monkeypatch):
    segs = [(0.25, 1), (0.25, 2)] if case[0] == "fceri_x1" else [(5.0, 2), (5.0, 1)]
    assert _compare(case, 37, segs, monkeypatch) == 0
    assert _compare(case, 37, segs, monkeypatch, defer=True, budget=200) == 0


@needs_hip
@pytest.mark.parametrize("lanes", [1, 8])
def test_nf_equals_cpu_while_the_tables_grow(lanes, monkeypatch):
    """4,096 walkers: many misses, so the tables grow and hash slots are patched between launches - and only those rows
    are sent. Control: another seed differs."""
    case = ("fceri_x1", dict(rules="incr", lanes=lanes), lanes == 1)
    s0 = dict(H.STATS)
    segs = [(0.5, 2), (0.5, 2), (1.0, 4)]
    assert _compare(case, 4096, segs, monkeypatch, seed=7, defer=True) == 0
    assert all(H.STATS[k] > s0[k] for k in ("partial", "scatters", "deferred", "compared"))
    assert _compare(case, 512, segs[:1], monkeypatch, seed=7, gpu_seed=8) > 256


@needs_hip
@pytest.mark.parametrize("kw,extra", [(dict(rules="incr", layout="aos"), dict(halves=True)),
                                      (dict(rules="incr", lanes=8), dict(halves=True)),
                                      (dict(rules="incr", layout="aos"), dict(tail=256)),
                                      (dict(rules="incr"), dict(tail=256, nocopy=True)),
                                      (dict(rules="incr", lanes=8), dict(nocopy=True))])
def test_nf_other_schedules_equal_cpu(kw, extra, monkeypatch):
    """Halves, the CPU tail, and results handed over as views (the weighted ensemble's way)."""
    case = ("fceri_x1", kw, bool(extra.get("tail")) and "layout" not in kw)
    assert _compare(case, 512, [(0.5, 2), (0.5, 1), (0.5, 2)], monkeypatch, **extra) == 0


@needs_hip
def test_verify_sees_a_lost_row(monkeypatch):
    """Control on the card: a scatter that drops its last row must be caught."""
    real = H._scatter
    monkeypatch.setattr(H, "_scatter", lambda a, idx: real(a, idx[:-1]) if len(idx) > 1 else None)
    with pytest.raises(RuntimeError, match="not what the host wrote"):
        _compare(("fceri_x1", dict(rules="incr", lanes=8), False), 4096, [(0.5, 2)] * 3, monkeypatch, defer=True)
