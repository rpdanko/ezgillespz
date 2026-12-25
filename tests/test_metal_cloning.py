"""Comprehensive Apple Metal tests for cloning.py + cloning_control.py."""
import warnings

import numpy as np
import pytest

from ezgillespz import _metal
from ezgillespz import cloning as cl
from ezgillespz.cloning import CloneControl, Control
from tests.test_cloning import J0_RING, _cycle, _schlogl
from tests.test_clone_control import DT, L, WR, ctl_mix, ring_net, x0_ring
import ezgillespz as gg

pytestmark = pytest.mark.skipif(not _metal.is_available(), reason="no Apple Metal GPU")


def _poison_pool():
    _metal.ezg_metal_pool_clear()
    junk = []
    for n in (4096, 16384, 65536):
        arr = _metal.device_array(n, np.uint32, zero=False)
        arr._mapped_view()[:] = 0xDEADBEEF
        junk.append(arr)
    del junk


def test_metal_clone_ep_and_current_non_power_of_two_and_poisoned_pool():
    _poison_pool()
    m = _schlogl()
    # Odd Nc > CH_M (256) and multiple replicates to exercise multi-chunk max/scan/offsets
    Nc, R = 317, 5
    Xs = np.random.default_rng(12).integers(2, 25, size=(Nc * R, 2), dtype=np.int32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rc = cl.CloneEP(m, device="cpu").run(Xs, -0.4, Nc, R, 0.35, 0.005, seed=17)
        rg = cl.CloneEP(m, device="metal").run(Xs, -0.4, Nc, R, 0.35, 0.005, seed=17)
    for k in ("X", "LMK", "STK", "lnZ", "lnZ_half", "max_total", "overflow"):
        assert np.array_equal(rc[k], rg[k]), k

    # CloneCurrent with ep=True + weights simultaneously
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cc = cl.CloneCurrent(m, weights=J0_RING, ep=True, device="cpu").run(Xs, -0.2, Nc, R, 0.25, 0.005, seed=29)
        cg = cl.CloneCurrent(m, weights=J0_RING, ep=True, device="metal").run(Xs, -0.2, Nc, R, 0.25, 0.005, seed=29)
    for k in ("X", "LMK", "STK", "lnZ"):
        assert np.array_equal(cc[k], cg[k]), k


@pytest.mark.parametrize("logw", ["interval", "event"])
@pytest.mark.parametrize("hoist", [True, False])
@pytest.mark.parametrize("twist", [True, False])
@pytest.mark.parametrize("tilt_rates", [True, False])
def test_metal_clone_control_all_modes_bit_exact(logw, hoist, twist, tilt_rates):
    _poison_pool()
    m = gg.NetModel(ring_net(), "schlogl_ring4_D10")
    cl.choose_bits(m, 300)
    s = -0.1
    ctl = ctl_mix(s)
    Nc, R = 301, 3  # exercises multi-chunk (>256) resampling + multiple replicates
    X = x0_ring(Nc * R, 41)

    c = CloneControl(m, weights=WR, control=ctl, tilt_rates=tilt_rates, twist=twist,
                     device="cpu", logw=logw, hoist=hoist)
    g = CloneControl(m, weights=WR, control=ctl, tilt_rates=tilt_rates, twist=twist,
                     device="metal", logw=logw, hoist=hoist)

    pc = c.propagate(X, seed=7, tau=0.25, s=s)
    pg = g.propagate(X, seed=7, tau=0.25, s=s)
    for k in ("X", "S", "events", "max_total", "sigma", "lc"):
        assert np.array_equal(pc[k], pg[k]), (logw, hoist, twist, tilt_rates, k)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rc = c.run(X, s, Nc, R, 0.15, DT, seed=9)
        rg = g.run(X, s, Nc, R, 0.15, DT, seed=9)
    for k in ("X", "LMK", "STK", "lnZ", "theta_mid"):
        assert np.array_equal(rc[k], rg[k]), (logw, hoist, twist, tilt_rates, k)


def test_metal_clone_control_multiple_s_updates_ct():
    """Calling run()/propagate() with different s values on the same Metal CloneControl updates dCT cleanly."""
    m = gg.NetModel(ring_net(), "schlogl_ring4_D10")
    cl.choose_bits(m, 300)
    ctl = ctl_mix(-0.1)
    X = x0_ring(512, 77)
    c = CloneControl(m, weights=WR, control=ctl, device="cpu")
    g = CloneControl(m, weights=WR, control=ctl, device="metal")
    for s in (-0.1, 0.0, 0.15):
        pc = c.propagate(X, seed=5, tau=0.2, s=s)
        pg = g.propagate(X, seed=5, tau=0.2, s=s)
        for k in ("X", "S", "events", "sigma", "lc"):
            assert np.array_equal(pc[k], pg[k]), (s, k)
