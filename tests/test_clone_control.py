"""ezgillespz.cloning_control: controlled cloning (CloneControl) with the exact reweighting.

The checks:
  I0  h = 1, tilt off: CloneControl is CloneCurrent walker for walker (propagation and a whole run), both logw;
      on the GPU too where there is CUDA
  I1  GPU = CPU with a control on (propagation and a whole run), both logw (CUDA only)
  H   hoist=True = hoist=False bit for bit (propagation, a whole run), both logw
  N   logw='interval' vs 'event': X, S, events, max_total, accumulator equal; |LC difference| <= 2 Q32 units
  Z   h = 1, tilt off: LC = 0 on every walker, both logw
  A   one volume, the exact Doob control: theta_mid = the Perron root of the tilted generator to 1e-6 (|d| ~ 1e-8 seen;
      about 7 s on the CPU, so it is not marked slow)
Models: Schlogl J0 (beta 15, k2 1, delta 23, k1 9) on a periodic ring of 4 voxels (Omega 3, hop 10) and one volume
V 12; J0 weights birth +1, death -1. Controls from the Perron vectors of one voxel and one volume (numpy, here).
"""
import math
import os

import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import cloning as cl
from ezgillespz.cloning import CloneControl, Control

try:
    from ezgillespz._cuda import CUDA_IMPORT_ERROR, cuda as _cuda
    HAVE_CUDA = CUDA_IMPORT_ERROR is None and bool(_cuda.is_available())
except Exception:
    HAVE_CUDA = False
from ezgillespz import _metal
HAVE_METAL = _metal.is_available()
SIM = os.environ.get("NUMBA_ENABLE_CUDASIM") == "1"
DEVS = ["cpu"] + (["gpu"] if (HAVE_CUDA or HAVE_METAL) and not SIM else [])

BETA, K2, OM, L, D, V = 15.0, 1.0, 3.0, 4, 10.0, 12.0
DT = 0.005


def ring_net(x0=5):
    kb, k2, k3 = BETA * OM, 9.0 / OM, 1.0 / OM ** 2
    rx = []
    for v in range(1, L + 1):
        rx += ["0 %d %r" % (v, kb), "%d 0 %r" % (v, 23.0), "%d,%d %d,%d,%d %r" % (v, v, v, v, v, k2),
               "%d,%d,%d %d,%d %r" % (v, v, v, v, v, k3)]
    for v in range(1, L + 1):
        rx += ["%d %d %r" % (v, v % L + 1, D), "%d %d %r" % (v, (v - 2) % L + 1, D)]
    sp = "\n".join("    %d X%d %d" % (v, v - 1, x0) for v in range(1, L + 1))
    return ("begin species\n%s\nend species\nbegin reactions\n%s\nend reactions\n"
            % (sp, "\n".join("    %d %s" % (i + 1, r) for i, r in enumerate(rx))))


def vol_net(x0=5):
    kb, k2, k3 = BETA * V, 9.0 / V, 1.0 / V ** 2
    rx = ["0 1 %r" % kb, "1 0 %r" % 23.0, "1,1 1,1,1 %r" % k2, "1,1,1 1,1 %r" % k3]
    return ("begin species\n    1 X0 %d\nend species\nbegin reactions\n%s\nend reactions\n"
            % (x0, "\n".join("    %d %s" % (i + 1, r) for i, r in enumerate(rx))))


WR = [1, -1, 0, 0] * L + [0] * (2 * L)
WV = [1, -1, 0, 0]


@pytest.fixture(scope="module")
def ring():
    m = gg.NetModel(ring_net(), "schlogl_ring4_D10")
    cl.choose_bits(m, 300)
    return m


@pytest.fixture(scope="module")
def vol():
    m = gg.NetModel(vol_net(), "schlogl_vol12")
    cl.choose_bits(m, 600)
    return m


def perron(Om, cap, s):
    """(h with h(0) = 1, theta, pi0) of one volume's J0-tilted birth-death generator capped at cap (dense eigh)."""
    n = np.arange(cap + 1, dtype=np.float64)
    bp = np.full(cap + 1, BETA * Om); ap = 9.0 / Om * n * (n - 1); bp[-1] = ap[-1] = 0.0
    bm = 23.0 * n; am = K2 / Om ** 2 * n * (n - 1) * (n - 2)
    up = bp[:-1] * math.exp(s) + ap[:-1]; dn = bm[1:] * math.exp(-s) + am[1:]
    e = np.sqrt(up * dn)
    w, v = np.linalg.eigh(np.diag(-(bp + ap + bm + am)) + np.diag(e, 1) + np.diag(e, -1))
    lnD = np.concatenate([[0.0], np.cumsum(0.5 * (np.log(dn) - np.log(up)))])
    lh = lnD + np.log(np.maximum(np.abs(v[:, -1]), 1e-300))
    up0 = bp[:-1] + ap[:-1]; dn0 = bm[1:] + am[1:]
    p = np.concatenate([[0.0], np.cumsum(np.log(up0) - np.log(dn0))]); p = np.exp(p - p.max()); p /= p.sum()
    return np.exp(np.clip(lh - lh[0], -700, 700)), float(w[-1]), p


def ctl_mix(s, a=0.6):
    """h(x) = prod_v h1(x_v)^(1 - a) * hV(sum x)^a: one voxel's and one volume's Perron vectors."""
    h1 = perron(OM, 80, s)[0]
    hV = perron(V, 330, s)[0]
    return Control([h1 ** (1 - a), hV ** a], {v: 0 for v in range(L)}, groups=[(1, list(range(L)))])


def x0_ring(n, seed):
    return np.random.default_rng(seed).choice(81, size=(n, L), p=perron(OM, 80, 0.0)[2]).astype(np.int32)


def x0_vol(n, seed):
    return np.random.default_rng(seed).choice(251, size=(n, 1), p=perron(V, 250, 0.0)[2]).astype(np.int32)


PROP = ("X", "S", "events", "max_total", "sigma")
RUN = ("X", "LMK", "STK", "lnZ")


def same(a, b, keys):
    return all(np.array_equal(a[k], b[k]) for k in keys)


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("logw", ["interval", "event"])
def test_i0_h1_is_clone_current(ring, vol, dev, logw):
    for m, w, X in ((ring, WR, x0_ring(1024, 1)), (vol, WV, x0_vol(1024, 1))):
        c0 = CloneControl(m, weights=w, control=Control.ones(range(m.ns)), tilt_rates=False, device=dev, logw=logw)
        p0 = cl.CloneCurrent(m, weights=w, device=dev)
        a, b = c0.propagate(X, 11, 0.5, s=0.0), p0.propagate(X, 11, 0.5)
        assert same(a, b, PROP) and not a["lc"].any()
    X = x0_ring(512, 2)
    c0 = CloneControl(ring, weights=WR, control=Control.ones(range(L)), tilt_rates=False, device=dev, logw=logw)
    p0 = cl.CloneCurrent(ring, weights=WR, device=dev)
    for s in (-0.1, 0.1):
        assert same(c0.run(X, s, 256, 2, 0.1, DT, seed=5), p0.run(X, s, 256, 2, 0.1, DT, seed=5), RUN)


@pytest.mark.parametrize("logw", ["interval", "event"])
def test_z_h1_lc_zero(vol, logw):
    c0 = CloneControl(vol, weights=WV, control=Control.ones([0], NH=4), tilt_rates=False, logw=logw)
    assert not c0.propagate(x0_vol(512, 3), 7, 0.5, s=0.1)["lc"].any()


@pytest.mark.parametrize("logw", ["interval", "event"])
def test_h_hoist_bit_identical(ring, logw):
    X = x0_ring(1024, 4)
    for s in (-0.1, 0.1):
        ctl = ctl_mix(s)
        a = CloneControl(ring, weights=WR, control=ctl, logw=logw, hoist=True)
        b = CloneControl(ring, weights=WR, control=ctl, logw=logw, hoist=False)
        pa, pb = a.propagate(X, 13, 0.5, s=s), b.propagate(X, 13, 0.5, s=s)
        assert same(pa, pb, PROP + ("lc",))
        assert same(a.run(X[:512], s, 256, 2, 0.1, DT, seed=6), b.run(X[:512], s, 256, 2, 0.1, DT, seed=6), RUN)


def test_n_interval_vs_event(ring, vol):
    for m, w, X, ctl in ((ring, WR, x0_ring(1024, 5), ctl_mix(-0.1)),
                         (vol, WV, x0_vol(1024, 5), Control([perron(V, 250, 0.1)[0]], {0: 0}))):
        s = -0.1 if m is ring else 0.1
        a = CloneControl(m, weights=w, control=ctl, logw="interval").propagate(X, 17, 0.5, s=s)
        b = CloneControl(m, weights=w, control=ctl, logw="event").propagate(X, 17, 0.5, s=s)
        assert same(a, b, PROP)
        assert np.abs(a["lc"] - b["lc"]).max() <= 2
        assert a["lc"].any()


@pytest.mark.skipif(len(DEVS) < 2, reason="no CUDA or Metal GPU")
@pytest.mark.parametrize("logw", ["interval", "event"])
def test_i1_gpu_equals_cpu(ring, logw):
    X = x0_ring(2048, 6)
    for s in (-0.1, 0.1):
        ctl = ctl_mix(s)
        c, g = (CloneControl(ring, weights=WR, control=ctl, device=d, logw=logw) for d in ("cpu", "gpu"))
        assert same(c.propagate(X, 19, 0.5, s=s), g.propagate(X, 19, 0.5, s=s), PROP + ("lc",))
        assert same(c.run(X[:1024], s, 512, 2, 0.5, DT, seed=8), g.run(X[:1024], s, 512, 2, 0.5, DT, seed=8), RUN)


def test_refusals(ring):
    with pytest.raises(ValueError):
        CloneControl(ring, weights=WR, control=None)
    with pytest.raises(ValueError):
        CloneControl(ring, weights=WR, control=Control.ones(range(L)), ep=True)
    with pytest.raises(ValueError):
        Control([np.array([1.0, 0.0])], {0: 0})
    with pytest.raises(ValueError):                    # a group x0 + x0: a birth changes its sum by 2
        CloneControl(ring, weights=WR, control=Control([np.ones(3)], groups=[(0, [0, 0])]))


@pytest.mark.parametrize("s", [-0.1, 0.1])
def test_a_exact_doob_one_volume(vol, s):
    h, _, _ = perron(V, 250, s)
    theta = perron(V, 600, s)[1]
    Nc, R, T = 200, 8, 2.0
    out = CloneControl(vol, weights=WV, control=Control([h], {0: 0}), device=DEVS[-1]).run(
        x0_vol(Nc * R, 21), s, Nc, R, T, DT, seed=3)
    th = out["theta_mid"]
    se = th.std(ddof=1) / math.sqrt(R)
    assert abs(th.mean() - theta) <= max(2.5 * se, 1e-6), (th.mean(), theta, se)
