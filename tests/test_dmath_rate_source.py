"""Functional rate laws on the generated and compact engines take their transcendental functions and powers from
nf.dmath (bng_expr.source det=True), so the CPU and the GPU compute the same bits; a whole-number power from 2 to 4
stays a product, so no shipped model's kernel source changes."""
import glob
import os

import ezgillespz as gg
from ezgillespz import bng_expr as bx, codegen_kernel as cg, compact_kernel as ck
from ezgillespz.nf import dmath

MODELS = os.path.join(os.path.dirname(gg.__file__), "..", "models")


def _functional_models():
    for p in sorted(glob.glob(os.path.join(MODELS, "*.net"))):
        if "begin functions" in open(p, encoding="utf-8", errors="replace").read() and not p.endswith("hill3_fn.net"):
            yield p


def test_shipped_models_source_unchanged():
    n = 0
    for p in _functional_models():
        m = gg.load_net(p)
        m.set_scale(40)
        assert cg.walker_source(m, det=True) == cg.walker_source(m, det=False), p
        assert ck.fval_source(m, det=True) == ck.fval_source(m, det=False), p
        n += 1
    assert n >= 3


def test_hill3_uses_dmath():
    m = gg.load_net(os.path.join(MODELS, "hill3_fn.net"))
    m.set_scale(40)
    det, old = cg.walker_source(m, det=True), cg.walker_source(m, det=False)
    for name in ("dpow(", "dexp(", "dlog(", "dtanh("):
        assert name in det and name not in old
    assert "math.pow(" in old and "math.pow(" not in det


def test_thinned_generated_walker_uses_dmath():
    """The thinned / exact-choice generated walker (ezgillespz.thinning) is built from the same source: det=True
    leaves shipped models unchanged and gives hill3_fn dmath's functions."""
    from ezgillespz import thinning as th
    for p in _functional_models():
        m = gg.load_net(p)
        m.set_scale(40)
        pl = th.plan(m, 0.0)
        assert th.walker_source(m, pl, True, det=True) == th.walker_source(m, pl, True, det=False), p
    m = gg.load_net(os.path.join(MODELS, "hill3_fn.net"))
    m.set_scale(40)
    src = th.walker_source(m, th.plan(m, 0.0), True, det=True)
    assert "dpow(" in src and "math.pow(" not in src


def test_det_calls_match_network_free_engine():
    from ezgillespz.nf import fn_kernel
    for k, v in bx.DET_CALLS.items():
        assert fn_kernel._CALL[k] == v, k


def test_dmath_compiled_cpu_equals_python():
    import math
    import numba
    f = dmath.compiled(numba.njit(error_model="numpy"))
    for x in (0.3, 1.0 + 2.0 ** -40, 7.5, 123.456):
        assert f["dlog"](x) == dmath.dlog(x) and f["dexp"](-x) == dmath.dexp(-x)
        assert f["dpow"](x, 2.3) == dmath.dpow(x, 2.3) and f["dtanh"](x / 9) == dmath.dtanh(x / 9)
        assert abs(dmath.dlog(x) - math.log(x)) <= 2 * math.ulp(abs(math.log(x)) or 1.0)
