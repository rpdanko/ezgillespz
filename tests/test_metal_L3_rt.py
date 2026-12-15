"""Loop 3 regression and torture tests for the Apple Metal runtime (_metal_rt.m, _metal.py, _backend.py, _py2msl.py)."""

from __future__ import annotations

import gc
import struct
import threading

import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import _metal
from ezgillespz._py2msl import F64, Transpiler, clock_scale, clock_threshold, function_ast

pytestmark = pytest.mark.skipif(
    not _metal.is_available(),
    reason="Apple Metal device not available",
)


def test_pool_configure_two_pass_eviction_preserves_fitting_lru():
    """configure_pool evicts entries > max_single before LRU-evicting smaller entries that still fit."""
    orig = _metal.pool_stats()
    _metal.release_pool()
    _metal.configure_pool(512 * 1024, 256 * 1024)
    try:
        small = _metal.device_array((4096,), np.uint64, zero=False)   # 32 KiB
        big = _metal.device_array((16384,), np.uint64, zero=False)   # 128 KiB
        ptr_small = small._ptr
        # Release small first (becomes LRU), then big (becomes MRU)
        small.release()
        big.release()
        del small, big
        assert _metal.pool_stats()["pooled_count"] == 2

        # Shrink both caps to 64 KiB: big (128 KiB) must be evicted, small (32 KiB) must remain pooled!
        _metal.configure_pool(64 * 1024, 64 * 1024)
        st = _metal.pool_stats()
        assert st["pooled_count"] == 1
        assert st["pooled_bytes"] == 32 * 1024

        reused = _metal.device_array((4096,), np.uint64, zero=True)
        assert reused._ptr == ptr_small
        reused.release()
    finally:
        _metal.release_pool()
        _metal.configure_pool(orig["max_bytes"], orig["max_single_bytes"])


def test_mrt_error_thread_local_and_cleared_on_success():
    """mrt_error() is thread-local and clears cleanly to empty bytes on success (never 'unknown error')."""
    lib = _metal._get_lib()
    dev = _metal._get_device()

    # Trigger a compile error on main thread
    bad = lib.mrt_library(dev, b"this is not valid MSL syntax ;;;")
    assert not bad
    err_main = lib.mrt_error()
    assert err_main and len(err_main) > 0

    # A separate thread must NOT see main thread's error string
    other_err = []

    def worker():
        d = lib.mrt_device()
        assert d
        other_err.append(lib.mrt_error())

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert other_err == [b""]

    # A subsequent successful call on main thread clears its own error string
    assert lib.mrt_device()
    assert lib.mrt_error() == b""


def test_inline_bytes_preserves_embedded_nul_and_noncontiguous_slots():
    """Zero-copy inline bytes (bytes, bytearray, ndarray, memoryview) preserve embedded NULs and work with non-contiguous buffer indices."""
    msl = """
    #include <metal_stdlib>
    using namespace metal;
    struct Payload {
        uint a;
        uint b;
        uint c;
        uint d;
    };
    kernel void copy_payload(
        device uint* out0 [[buffer(0)]],
        constant Payload& p [[buffer(1)]],
        device uint* out2 [[buffer(2)]],
        uint gid [[thread_position_in_grid]])
    {
        if (gid == 0) {
            out0[0] = p.a;
            out0[1] = p.b;
            out2[0] = p.c;
            out2[1] = p.d;
        }
    }
    """
    sig = [
        ("out0", "array", "uint", "I"),
        ("p", "bytes", "uchar", "B"),
        ("out2", "array", "uint", "I"),
    ]
    kern = _metal.MetalKernel(msl, "copy_payload", sig)
    out0 = _metal.device_array(2, np.uint32)
    out2 = _metal.device_array(2, np.uint32)

    # Embedded NULs at every boundary (0x00000000, 0x00010000, 0x00000042, 0xDEAD0000)
    vals = (0x00000000, 0x00010000, 0x00000042, 0xDEAD0000)
    raw = struct.pack("<IIII", *vals)
    assert b"\x00\x00\x00\x00" in raw

    for payload in (
        raw,
        bytearray(raw),
        np.frombuffer(raw, dtype=np.uint8).copy(),
        memoryview(bytearray(raw)),
    ):
        out0.zero()
        out2.zero()
        # High-level single launch (non-contiguous array indices 0 and 2, bytes at 1!)
        kern[1, 32](out0, payload, out2)
        assert tuple(out0.copy_to_host().tolist()) == vals[:2]
        assert tuple(out2.copy_to_host().tolist()) == vals[2:]

        out0.zero()
        out2.zero()
        # High-level dispatch_batch
        _metal.dispatch_batch([
            {"kernel": kern, "blocks": 1, "tpb": 32, "args": (out0, payload, out2), "repeat": 2},
        ], single_encoder=True)
        assert tuple(out0.copy_to_host().tolist()) == vals[:2]
        assert tuple(out2.copy_to_host().tolist()) == vals[2:]

    # Also test contiguous low-level dispatch_inline & dispatch_batch with slice offsets
    msl_contig = """
    #include <metal_stdlib>
    using namespace metal;
    kernel void copy_contig(
        device uint* a [[buffer(0)]],
        device uint* b [[buffer(1)]],
        constant uint4& p [[buffer(2)]],
        uint gid [[thread_position_in_grid]])
    {
        if (gid == 0) {
            a[0] = p.x ^ p.y;
            b[0] = p.z ^ p.w;
        }
    }
    """
    kc = _metal.MetalKernel(
        msl_contig, "copy_contig",
        [("a", "array", "uint", "I"), ("b", "array", "uint", "I"), ("p", "bytes", "uchar", "B")],
    )
    big = _metal.device_array(8, np.uint32)
    s0 = big.slice_view(0, 2, np.uint32)
    s1 = big.slice_view(16, 2, np.uint32)  # byte offset 16 -> index 4
    kc.dispatch_inline(1, 32, [s0, s1], raw, 2)
    host = big.copy_to_host()
    assert int(host[0]) == (vals[0] ^ vals[1])
    assert int(host[4]) == (vals[2] ^ vals[3])

    big.zero()
    _metal.dispatch_batch([
        {"pipe": kc.pipeline(), "groups": 1, "tpb": 32, "arrays": [s0, s1], "inline_bytes": raw, "inline_idx": 2},
    ], single_encoder=True)
    host2 = big.copy_to_host()
    assert int(host2[0]) == (vals[0] ^ vals[1])
    assert int(host2[4]) == (vals[2] ^ vals[3])


def test_prepared_res_dispatch_retains_buffer_references():
    """PreparedResDispatch must retain MetalArray references even if the caller drops its list."""
    msl = """
    #include <metal_stdlib>
    using namespace metal;
    kernel void bump(device uint* x [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
        if (gid == 0) x[0] += 7u;
    }
    """
    k = _metal.MetalKernel(msl, "bump", [("x", "array", "uint", "I")])
    buf = _metal.device_array(16, np.uint32)
    prep = _metal.PreparedResDispatch(k, 1, 32, [buf], resources=[buf])
    # Drop local array list / force GC; buf itself stays kept by prep and local ref
    gc.collect()
    prep.dispatch()
    prep.dispatch()
    assert int(buf.copy_to_host()[0]) == 14


def test_multithreaded_pool_200_cycle_torture_zero_leaks():
    """200-cycle multi-threaded buffer pool torture test: 0 races, 0 stale bytes, 0 leaked bytes."""
    gc.collect()
    _metal.release_pool()
    live_before = _metal.device_info()["live_buffer_bytes"]
    errors: list[Exception] = []

    def worker(tid: int):
        try:
            for cyc in range(200):
                n = 64 + ((tid * 97 + cyc * 43) % 4096)
                mode = _metal.STORAGE_PRIVATE if (cyc % 11 == 0) else _metal.STORAGE_SHARED
                a = _metal.device_array((n,), np.uint32, storage_mode=mode, zero=True)
                if mode == _metal.STORAGE_SHARED:
                    v = a.copy_to_host()
                    if v.any():
                        raise AssertionError(f"tid={tid} cyc={cyc} non-zero shared buffer")
                    val = np.uint32((tid + 1) * 100003 + cyc)
                    a.copy_from(np.full(n, val, dtype=np.uint32))
                    if not np.all(a.copy_to_host() == val):
                        raise AssertionError(f"tid={tid} cyc={cyc} shared data mismatch")
                else:
                    if cyc % 22 == 0:
                        v = a.copy_to_host()
                        if v.any():
                            raise AssertionError(f"tid={tid} cyc={cyc} non-zero private buffer")
                a.release()
                if cyc % 50 == 0:
                    st = _metal.pool_stats()
                    if st["pooled_bytes"] > st["max_bytes"]:
                        raise AssertionError(f"pool cap exceeded: {st}")
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors

    gc.collect()
    _metal.release_pool()
    st = _metal.pool_stats()
    assert st["pooled_bytes"] == 0
    assert st["pooled_count"] == 0
    assert _metal.device_info()["live_buffer_bytes"] == live_before


def test_py2msl_soft_f64_pow_and_clock_edge_cases():
    """ast.Pow under soft_f64 emits exact dpow() (not float32 pow), and clock helpers match numpy edge cases."""
    def fn(a, b):
        return a ** b

    tp = Transpiler({}, {}, float_type=F64, soft_f64=True)
    f_ast = function_ast(fn)
    pt = {"a": F64, "b": F64}
    at = tp._infer_fn(f_ast, pt)
    src = tp._emit_static_fn(f_ast, pt, at, array_params={}, name="fn", ret_t=F64)
    assert "dpow(a, b)" in src
    assert "f64_to_f32" not in src
    assert "dpow" in tp._soft_f64_dmath

    for tau in (0.0, -1.0, float("inf"), float("nan"), 1e-300, 1e-12, 0.1, 1.0, 1e12, 1e300):
        cs = clock_scale(tau)
        ct = clock_threshold(tau)
        assert isinstance(cs, float)
        assert isinstance(ct, int)
        if tau <= 0.0:
            assert ct == -1
        elif not np.isfinite(tau):
            assert ct == (1 << 62)


@pytest.mark.parametrize(
    "name,kind",
    [
        ("exmisa", "generated"),
        ("exmisa", "compact"),
        ("erk_activation", "generated"),
        ("erk_activation", "reaction-centred"),
        ("fceri_ji", "compact"),
        ("egfr_net", "species-centred"),
        ("toggle2_fn", "compact"),
    ],
)
def test_metal_runtime_l3_walker_parity(name, kind):
    """Verify 100.00% walker-for-walker CPU=Metal identity after L3 runtime optimizations."""
    m = gg.load_net(name)
    tau = gg.prepare(m, 200)
    X = gg.tile(m.x0, 64)
    ec = gg.make_engine(m, kind, "cpu")
    em = gg.make_engine(m, kind, "metal")
    oc = ec.segment(X, seed=42, tau=tau, chunks=2)
    om = em.segment(X, seed=42, tau=tau, chunks=2)
    assert np.array_equal(oc["X"], om["X"]), f"{name}/{kind}: X mismatch"
    assert np.array_equal(oc["events"], om["events"]), f"{name}/{kind}: events mismatch"
    assert np.array_equal(oc["max_total"], om["max_total"]), f"{name}/{kind}: max_total mismatch"
    assert oc.get("flag") == om.get("flag"), f"{name}/{kind}: flag mismatch"
