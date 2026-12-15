"""Focused Metal regression tests for the direct MSL species-centred engine (_metal_species + species_kernel).

Covers:
  - Direct MSL unguarded parity across small/medium/large networks (erk_activation, fceri_ji, egfr_net,
    multisite_phos, fceri_gamma) under a poisoned MTLBuffer pool.
  - Native Metal guard=True (exact E4c Theorem 4, counts=True/False, b_reg nown<=8, fused lv=1 init,
    mulhi split_ok_fn, overflow detection).
  - Species-indexed owner bitmap (`obmap`) boundary owner counts (63, 64, 65, 128, 256, 257).
  - Opt-in gpu_sort=True and schedule='refill' bit-exact parity.
"""
from __future__ import annotations

import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import _metal, species_kernel as sk

HAVE_METAL = _metal.is_available()
pytestmark = pytest.mark.skipif(not HAVE_METAL, reason="Apple Metal device not available")


def _poison_pool():
    _metal.release_pool()
    bufs = []
    for p in range(10, 17):
        sz = 1 << p
        a = _metal.device_array(sz // 4, np.uint32, zero=False)
        a._mapped_view().fill(0xDEADBEEF)
        bufs.append(a)
    for b in bufs:
        b.release()


@pytest.mark.parametrize("name", ["erk_activation", "fceri_ji", "egfr_net", "multisite_phos", "fceri_gamma"])
def test_species_metal_direct_exact_across_networks(name):
    m = gg.load_net(name)
    tau = gg.prepare(m, 250)
    X = gg.tile(m.x0, 64)
    _poison_pool()
    c = gg.make_engine(m, "species-centred", "cpu").segment(X, 42, tau, chunks=2)
    g = gg.make_engine(m, "species-centred", "metal").segment(X, 42, tau, chunks=2)
    np.testing.assert_array_equal(g["X"], c["X"])
    np.testing.assert_array_equal(g["events"], c["events"])
    np.testing.assert_array_equal(g["max_total"], c["max_total"])


@pytest.mark.parametrize("name", ["birth_death", "exmisa", "erk_activation", "fceri_gamma"])
@pytest.mark.parametrize("counts", [True, False])
def test_species_metal_guard_direct_exact(name, counts):
    m = gg.load_net(name)
    tau = gg.prepare(m, 200)
    X = gg.tile(m.x0, 64)
    _poison_pool()
    c = gg.make_engine(m, "species-centred", "cpu", guard=True, counts=counts).segment(X, 19, tau, chunks=2)
    g = gg.make_engine(m, "species-centred", "metal", guard=True, counts=counts).segment(X, 19, tau, chunks=2)
    np.testing.assert_array_equal(g["X"], c["X"])
    np.testing.assert_array_equal(g["events"], c["events"])
    np.testing.assert_array_equal(g["max_total"], c["max_total"])


@pytest.mark.parametrize("target_nown", [63, 64, 65, 128, 256, 257])
def test_species_metal_obmap_boundary_owner_counts(target_nown):
    ns = target_nown + 2
    lines = ["begin parameters", "  1 k1 0.5", "  2 k2 0.1", "end parameters", "begin species"]
    for i in range(1, ns + 1):
        lines.append(f"  {i} S{i}() {5 if i <= 8 else 2}")
    lines.append("end species")
    lines.append("begin reactions")
    rx = 1
    for i in range(1, target_nown + 1):
        p = ((i) % target_nown) + 1
        lines.append(f"  {rx} {i},{p} {ns} k2")
        rx += 1
    lines.append(f"  {rx} {ns} 1 k1")
    lines.append("end reactions")
    m = gg.NetModel("\n".join(lines), name=f"sp_obmap_{target_nown}")
    tau = gg.prepare(m, 100)
    X = gg.tile(m.x0, 32)
    for guard in (False, True):
        c = gg.make_engine(m, "species-centred", "cpu", guard=guard).segment(X, 7, tau)
        g = gg.make_engine(m, "species-centred", "metal", guard=guard).segment(X, 7, tau)
        np.testing.assert_array_equal(g["X"], c["X"])
        np.testing.assert_array_equal(g["events"], c["events"])


def test_species_metal_gpu_sort_and_refill_exact():
    m = gg.load_net("schlogl")
    tau = gg.prepare(m, 1000)
    X = gg.tile(m.x0, 256)
    X[::10, 0] = 600
    be = gg._backend.get_backend("metal")
    e0 = sk.GpuEngine3(m, backend=be)
    e1 = sk.GpuEngine3(m, backend=be, gpu_sort=True, schedule="refill")
    o0 = e0.segment(X, 33, tau)
    o1 = e1.segment(X, 33, tau)
    np.testing.assert_array_equal(o1["X"], o0["X"])
    np.testing.assert_array_equal(o1["events"], o0["events"])
