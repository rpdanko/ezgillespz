"""Regression tests for part 4 of the adversarial review (29 Nov 2026, the
non-Metal items): float-valued floor / ceil / rint in the
kernels' rate laws (nf and network), one NaN rule for sqrt on the host and in the kernels, the lazy engine's segment()
arguments, and the CUDA kernel pair's zero grid and per-device tables. CPU only (the CUDA pair is driven by a stand-in
for numba.cuda)."""
import math
import os

import numba as nb
import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import bng_expr as bx
from ezgillespz import _backend
from ezgillespz.nf import dmath


# ----------------------------------------------------------------------------- K1: dmath, compiled and on the host
@pytest.mark.parametrize("x", [0.3, -0.3, 2.5, -2.5, 4e18, 4e19, -4e19, 2.0 ** 52 + 1, math.inf, -math.inf])
def test_dmath_floor_ceil_rint_are_float_valued(x):
    jf, jc, jr = nb.njit(dmath.dfloor), nb.njit(dmath.dceil), nb.njit(dmath.drint)
    for f, j, ref in ((dmath.dfloor, jf, np.floor), (dmath.dceil, jc, np.ceil), (dmath.drint, jr, lambda v: np.floor(v + 0.5))):
        assert f(x) == ref(x) == j(x)
    assert math.isnan(jf(math.nan)) and math.isnan(dmath.dfloor(math.nan))


def test_dsqrt_is_nan_below_zero_on_both():
    j = nb.njit(dmath.dsqrt)
    assert math.isnan(dmath.dsqrt(-1.0)) and math.isnan(j(-1.0))
    assert dmath.dsqrt(4.0) == j(4.0) == 2.0
    assert dmath.dmax2(dmath.dsqrt(-1.0), 1.0) == nb.njit(dmath.dmax2)(j(-1.0), 1.0) == 1.0


# ----------------------------------------------------------------------------- K1 on the network path (bng_expr)
def _net(rate):
    return ("begin species\n 1 A 0\nend species\n"
            "begin groups\n 1 Atot 1\nend groups\n"
            "begin functions\n 1 f() %s\nend functions\n"
            "begin reactions\n 1 0 1 f()\n 2 1 0 1.0\nend reactions\n" % rate)


@pytest.mark.parametrize("fn", ["floor", "ceil", "rint"])
@pytest.mark.parametrize("kind", ["generated", "compact"])
def test_network_floor_past_2_63_gives_the_same_walkers(fn, kind):
    """20 * fn(y) / y with y = (Atot + 1) 4e18 is exactly 20 (y >= 2^52 is whole): the same walkers as the rate 20.
    Before: Numba's int64 floor wrapped to -2^63, the rate was negative and taken as 0."""
    ref = gg.NetModel(_net("20.0 + 0.0*Atot"), "sw4_ref_%s" % kind)
    big = gg.NetModel(_net("20.0*%s((Atot + 1)*4e18)/((Atot + 1)*4e18)" % fn), "sw4_%s_%s" % (fn, kind))
    out = []
    for m in (ref, big):
        m.set_scale(40)
        m.set_tables(False)
        out.append(gg.make_engine(m, kind, "cpu").segment(gg.tile(m.x0, 256), 7, 1.0)["X"])
    assert (out[0] == out[1]).all()
    assert out[0][:, 0].mean() > 5


def test_bng_expr_floor_source_is_float_valued():
    tree = ("call", "floor", [("bin", "*", ("obs", 0), ("num", 4e18))])
    pre = []
    src = bx.source(tree, pre)
    for v in (0.0, 1.0, 3.0):
        w = {"math": math, "o0": v}
        for line in pre:
            exec(line, w)
        assert eval(src, w) == np.floor(v * 4e18)
    assert "math.floor(" in src and "float(" in src


# ----------------------------------------------------------------------------- L1: lazy segment() arguments
def _lazy():
    pytest.importorskip("rbe")                                    # the rule engine, built from nfengine/rust
    from ezgillespz.nf import lazy_model as lz
    p = os.path.join(gg.MODELS_DIR, "features", "ft_functional_rate.xml")
    lm = lz.LazyRuleModel(p)
    lm.set_scale(40)
    return lz.LazyCpuEngine(lm, 48, rules="incr", species="scan", core=0)


@pytest.mark.parametrize("bad", [dict(chunks=-2), dict(chunks=0), dict(chunks=1.5), dict(tau=float("nan")),
                                 dict(tau=-1.0), dict(budget=-1)])
def test_lazy_segment_refuses_bad_scalars(bad):
    e = _lazy()
    S = e.start(4)
    kw = dict(tau=1.0, chunks=1, budget=0)
    kw.update(bad)
    tau = kw.pop("tau")
    with pytest.raises(ValueError):
        e.segment(*S, 1, tau, **kw)


# ----------------------------------------------------------------------------- G1, G2: the CUDA kernel pair
class _Dev:
    def __init__(self, i):
        self.id = i


class _Ctx:
    def __init__(self, cu):
        self.device = _Dev(cu.cur)


class _FakeCuda:
    """Stands in for numba.cuda: which device is current, and what was uploaded to which."""
    def __init__(self):
        self.cur, self.uploads = 0, []

    def current_context(self):
        return _Ctx(self)

    def to_device(self, a):
        self.uploads.append(self.cur)
        return ("dev%d" % self.cur, np.array(a))


class _Kern:
    def __init__(self):
        self.calls = []

    def __getitem__(self, cfg):
        return lambda *args: self.calls.append((cfg, args))


def _pair(cu):
    kw = _Kern()
    host = {"FT": np.arange(3.0)}
    tables = {"FT": cu.to_device(host["FT"])}
    p = _backend._CudaPair(None, kw, tables, [], [("FT", "table"), ("X", "array")], {}, host_tables=host, cuda=cu)
    return p, kw


def test_cuda_pair_skips_a_zero_grid():
    cu = _FakeCuda()
    p, kw = _pair(cu)
    p.launch_walk(0, 32, {"X": None}, {})
    assert kw.calls == []
    p.launch_walk(1, 32, {"X": None}, {})
    assert len(kw.calls) == 1


def test_cuda_pair_uploads_its_tables_on_each_device():
    cu = _FakeCuda()
    p, kw = _pair(cu)
    p.launch_walk(1, 32, {"X": None}, {})
    assert kw.calls[-1][1][0][0] == "dev0" and cu.uploads == [0]
    cu.cur = 1                                          # network.pick_device switched devices
    p.launch_walk(1, 32, {"X": None}, {})
    assert kw.calls[-1][1][0][0] == "dev1" and cu.uploads == [0, 1]
    p.launch_walk(1, 32, {"X": None}, {})               # uploaded once per device
    assert cu.uploads == [0, 1]
    p.set_table("FT", np.zeros(3))                      # a replaced table (cloning_control's CT) drops the others
    assert kw.calls and cu.uploads == [0, 1, 1]
    cu.cur = 0
    p.launch_walk(1, 32, {"X": None}, {})
    dev, arr = kw.calls[-1][1][0]
    assert dev == "dev0" and (arr == 0).all()
