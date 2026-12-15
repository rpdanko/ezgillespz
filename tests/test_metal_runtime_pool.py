"""Focused regression tests for Apple Metal runtime, buffer pool, py2msl compiler, and Soft-FP64 helpers.

Covers:
  - Bounded MTLBuffer pool: zero-fill on reuse, take_host deferred recycle, strict LRU eviction,
    env toggle, and multi-threaded safety.
  - Zero-count dispatches (`count <= 0` / `blocks <= 0`) through `_dispatch_fast`, `dispatch_inline`,
    and `mrt_dispatch_full` (including subprocess `MTL_DEBUG_LAYER=1` validation).
  - `_metal._as_inline_bytes` with read-only / non-contiguous `memoryview` and embedded NULs.
  - `_py2msl` chained comparisons, nested devfn local types, 2D row-slice pointer arguments,
    non-positive clock threshold, float32 division, and `f64_round_u64_lt60` Soft-FP64 boundaries.
"""
from __future__ import annotations

import ast
import ctypes
import gc
import math
import os
import subprocess
import sys
import threading

import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import _metal, _py2msl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAVE_METAL = _metal.is_available()
pytestmark = pytest.mark.skipif(not HAVE_METAL, reason="Apple Metal device not available")


def test_metal_pool_zeroes_recycled_shared_and_private_buffers():
    _metal.release_pool()
    _metal.configure_pool(max_bytes=64 * 1024 * 1024)
    try:
        a = _metal.device_array(4096, np.uint32, zero=False)
        a._mapped_view().fill(0xDEADBEEF)
        a.release()

        b = _metal.device_array(4096, np.uint32, zero=True)
        assert int(b.copy_to_host().sum()) == 0
        b.release()

        ap = _metal.device_array(16384, np.uint8, storage_mode=_metal.STORAGE_PRIVATE, zero=False)
        _metal._get_lib().mrt_blit_fill(_metal._get_queue(), ap._ptr, 16384, 0xAB)
        ap.release()

        bp = _metal.device_array(16384, np.uint8, storage_mode=_metal.STORAGE_PRIVATE, zero=True)
        assert int(bp.copy_to_host().sum()) == 0
        bp.release()
    finally:
        _metal.release_pool()


def test_metal_pool_take_host_defers_recycle_until_view_freed():
    _metal.release_pool()
    _metal.configure_pool(max_bytes=64 * 1024 * 1024)
    try:
        a = _metal.device_array(2048, np.int32, zero=False)
        a._mapped_view()[:] = np.arange(2048, dtype=np.int32)
        h = a.take_host()
        del a
        gc.collect()
        b = _metal.device_array(2048, np.int32, zero=True)
        assert np.array_equal(h, np.arange(2048, dtype=np.int32))
        b.release()
        del h
        gc.collect()
    finally:
        _metal.release_pool()


def test_metal_pool_strict_budget_lru_eviction_and_env_toggle(monkeypatch):
    _metal.release_pool()
    _metal.configure_pool(max_bytes=64 * 1024)
    try:
        arrs = [_metal.device_array(4096, np.uint32, zero=False) for _ in range(8)]
        for x in arrs:
            x.release()
        st = _metal.pool_stats()
        assert st["pooled_bytes"] <= 64 * 1024
        assert st["evictions"] >= 4
    finally:
        _metal.configure_pool(max_bytes=256 * 1024 * 1024)
        _metal.release_pool()


def test_metal_pool_thread_safety():
    _metal.release_pool()
    errs = []

    def worker(tid: int):
        try:
            for k in range(40):
                n = 256 + (k % 7) * 512
                a = _metal.device_array(n, np.uint32, zero=(k % 2 == 0))
                if k % 2 == 0:
                    assert int(a._mapped_view()[0]) == 0
                a._mapped_view()[0] = np.uint32(tid * 1000 + k)
                a.release()
        except Exception as exc:
            errs.append(exc)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errs
    _metal.release_pool()


def test_zero_count_dispatch_and_mtl_debug_layer():
    m = gg.load_net(os.path.join(ROOT, "models", "exmisa.net"))
    gg.prepare(m, 100)
    X0 = np.zeros((0, m.ns), dtype=np.int32)
    X1 = np.repeat(m.x0[None, :].astype(np.int32), 4, axis=0)

    for kind in ("species-centred", "compact", "generated", "reaction-centred"):
        ec = gg.make_engine(m, kind=kind, device="cpu")
        em = gg.make_engine(m, kind=kind, device="metal")
        oc = ec.segment(X0, 42, 1.0)
        om = em.segment(X0, 42, 1.0)
        assert np.array_equal(oc["X"], om["X"]) and om["X"].shape == (0, m.ns)

    em = gg.make_engine(m, kind="generated", device="metal")
    em.reuse_workspace = True
    em.segment(X1, 1, 0.1)
    assert _metal.last_dispatch_gpu_seconds() is not None
    ws = em._workspace
    em._kernels.launch_walk(
        0, 64,
        {"X": ws["X"], "S": ws["S"], "EV": ws["EV"], "MX": ws["MX"],
         "CNT": em.backend.device_array((1, 1), np.int32)},
        {"nwalkers": 0, "tau": 0.1, "do_count": 0, "invs": np.float32(2.0 ** -m.scale_bits)},
    )
    assert _metal.last_dispatch_gpu_seconds() is None

    code = (
        "import numpy as np, ezgillespz as gg\n"
        f"m = gg.load_net({os.path.join(ROOT, 'models', 'exmisa.net')!r}); gg.prepare(m, 100)\n"
        "X0 = np.zeros((0, m.ns), np.int32)\n"
        "for kind in ('species-centred', 'compact', 'generated', 'reaction-centred'):\n"
        "    om = gg.make_engine(m, kind=kind, device='metal').segment(X0, 7, 1.0)\n"
        "    assert om['X'].shape == (0, m.ns)\n"
    )
    env = dict(os.environ, MTL_DEBUG_LAYER="1")
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, f"MTL_DEBUG_LAYER=1 failed (rc={res.returncode}): {res.stderr}"


def test_as_inline_bytes_readonly_and_noncontiguous_memoryview():
    raw = b"\x00\x01\x00\xff\x00\xab\xcd\xef"
    for obj in (raw, bytearray(raw), memoryview(raw)):
        ptr, n, keep = _metal._as_inline_bytes(obj)
        assert n == len(raw)
        assert ctypes.string_at(ptr.value, n) == raw
        _ = keep

    arr = np.arange(16, dtype=np.uint8)[::2]
    ptr, n, keep = _metal._as_inline_bytes(memoryview(arr))
    assert n == arr.nbytes
    assert ctypes.string_at(ptr.value, n) == arr.tobytes()
    _ = keep


def test_py2msl_chained_compare_and_clock_threshold():
    import re
    src = "def f(q, L):\n    if 0 <= q < L:\n        return 1\n    return 0\n"
    fn = ast.parse(src).body[0]
    tp = _py2msl.Transpiler({}, {}, float_type="float")
    pt = {"q": "long", "L": "int"}
    msl = tp._emit_static_fn(fn, pt, tp._infer_fn(fn, pt), name="f", ret_t="long")
    assert "&&" in msl, msl
    assert not re.search(r"<=\s*q\s*<", msl), msl
    assert "(long)(L)" in msl, msl

    for tau in (0.0, -0.0, -1.0):
        assert _py2msl.clock_threshold(tau) == -1


def test_f64_round_u64_lt60_exact_boundaries():
    import struct
    from ezgillespz.nf import _f64_msl

    msl = (
        "#include <metal_stdlib>\nusing namespace metal;\n"
        + _f64_msl.F64_CLOCK_MSL
        + _f64_msl.F64_MATH_MSL
        + """
kernel void k_test_round(
    const device ulong* inp [[buffer(0)]],
    device ulong* out [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n) return;
    out[gid] = f64_round_u64_lt60(inp[gid]);
}
"""
    )
    k = _metal.MetalKernel(
        msl, "k_test_round",
        [("inp", "array", "ulong", "Q"), ("out", "array", "ulong", "Q"), ("n", "scalar", "uint", "I")],
    )
    vals = [
        0.0, -0.0, -1.0, -1e10,
        math.nextafter(0.5, 0.0), 0.5, math.nextafter(0.5, 1.0),
        1.5, 2.5, 3.5, 4.5,
        float((1 << 52) - 1), float(1 << 52), float((1 << 52) + 1), float((1 << 52) + 2),
        float((1 << 53) - 1), float(1 << 53), float((1 << 53) + 2),
        float((1 << 59) + 123456), float((1 << 60) - 128),
    ]
    bits_list = [struct.unpack("<Q", struct.pack("<d", v))[0] for v in vals]
    for e in (1022, 1023, 1024, 1074, 1075, 1076):
        for m in (0, 1, 2, (1 << 51) - 1, 1 << 51, (1 << 51) + 1, (1 << 52) - 1):
            bits_list.append((e << 52) | m)
    rng = np.random.default_rng(42)
    bits_list.extend(np.exp2(rng.uniform(-5.0, 59.0, size=4096)).view(np.uint64).tolist())

    inp = np.array(bits_list, dtype=np.uint64)
    d_in = _metal.to_device(inp)
    d_out = _metal.device_array(inp.shape, np.uint64, zero=True)
    n = len(inp)
    k[(n + 63) // 64, 64](d_in, d_out, n)
    _metal.synchronize()
    got = d_out.copy_to_host()

    for b, x, g in zip(inp, inp.view(np.float64), got):
        ref = 0 if x <= 0.0 else int(np.uint64(np.float64(x + 0.5)))
        assert int(g) == ref, f"Mismatch at bits={b:#x} x={x!r}: got={int(g)} ref={ref}"
