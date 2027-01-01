"""ezgillespz.moving: bounds, turning, exactness in a field, GPU = CPU, refusals. The full law check is
validation/moving_check.py."""
import math
import numpy as np
import pytest
import ezgillespz as gg
from ezgillespz import bng_expr as bx, moving
from ezgillespz._backend import get_backend

_be = get_backend("auto")
gpu = pytest.mark.skipif(_be is None or _be.name != "cuda", reason="needs a CUDA GPU")

NET = """begin parameters
    1 k 1
end parameters
begin functions
    1 rate() %s
end functions
begin species
    1 A() 1
    2 B() 0
    3 Food() 1
end species
begin reactions
    1 1 2 rate
    2 2 1 k
end reactions
begin groups
    1 Food 3
    2 Ao 1
end groups
"""


def net(rate="Food"):
    return gg.NetModel(NET % rate, "moving_test")


def go(m, mo, n, tau, seed=1, heading=None, device="cpu", **kw):
    X, P = np.tile(m.x0, (n, 1)).astype(np.int32), moving.start(n, 5, heading=heading)
    moving.prepare(m, mo, X, P)
    out = moving.make_engine(m, mo, device).segment(X, P, seed, tau, **kw)
    assert out["flag"] is None, out["flag"]
    return out


# ---- the bound rules: on random boxes, every sampled value lies inside
EXPRS = ["x*y", "x-y", "(x+2)/(y-3)", "x^2+y^2", "x^3", "x^-2", "(1+x^2)^1.5", "(1+x^2)^y", "2^x", "-x", "exp(-(x^2+y^2)/2)",
         "ln(1+x^2)", "ln(3+x)", "log10(5+y)", "log2(5+y)", "sqrt(1+x)", "abs(x*y)", "sin(3*x)", "cos(2*x+y)", "tanh(x)",
         "sinh(y)", "cosh(x-y)", "asinh(x)", "atan(x/y)", "min(x,y,0.3)", "max(x,y*y)", "if(x>y,x,2*y)", "x>0.2", "!(x>0)",
         "(x>0)&&(y>0)", "floor(4*x)", "ceil(4*y)", "rint(3*x)", "sign(x)", "1/(1+exp(5*x-y))", "x/(1+x*x)"]


@pytest.mark.parametrize("text", EXPRS)
def test_interval_bounds_hold(text):
    from ezgillespz.nf import dmath
    ast = bx.parse(text, lambda nm, called: {"x": ("obs", 0), "y": ("obs", 1)}.get(nm))
    L = []
    iv = moving._Intervals(L, "    ")
    iv.obs = {0: ("xl", "xh"), 1: ("yl", "yh")}
    lo, hi = iv.eval(ast)
    env = {"math": math, "INF": math.inf, "NAN": math.nan, **{n: getattr(dmath, n) for n in dmath.NAMES}}
    exec("def box(xl, xh, yl, yh):\n%s\n    return %s, %s" % ("\n".join(L), lo, hi), env)
    rng, tight = np.random.default_rng(7), 0
    for w in (1e-3, 0.1, 1.0, 3.0):
        for _ in range(150):
            a, b = rng.uniform(-2, 2, 2)
            c, d = a + w * rng.random(), b + w * rng.random()
            try:
                l, h = env["box"](a, c, b, d)
            except (ZeroDivisionError, OverflowError, ValueError):       # IEEE inf / nan in the compiled kernel: flagged
                continue
            with np.errstate(all="ignore"):
                v = np.asarray(bx.evaluate(ast, [np.r_[a, c, a, c, rng.uniform(a, c, 200)], np.r_[b, b, d, d, rng.uniform(b, d, 200)]], None), float)
            v = v[np.isfinite(v)]
            if not (math.isfinite(l) and math.isfinite(h)) or not len(v):
                continue
            tol = 1e-12 * (1 + np.abs(v).max())
            assert l <= v.min() + tol and h >= v.max() - tol, (text, a, c, b, d)
            tight += 1
    assert tight > 100                                                  # the rule gives real bounds, not only "no bound"


def test_survival_in_a_gradient():
    """One reaction at rate c(x(t)) along a straight path: the share that has not fired is exp(-integral)."""
    n, tau, v = 40000, 2.0, 3.0
    m = net()
    m = gg.NetModel((NET % "Food").replace("2 2 1 k\n", "2 2 2 k\n"), "one_way")         # B is absorbing
    for heading, sg in ((0.0, 1), (math.pi, -1)):
        out = go(m, moving.Motion({"Food": "0.5*exp(x/4)"}, v), n, tau, heading=heading)
        p = math.exp(-0.5 * 4 / (sg * v) * (math.exp(sg * v * tau / 4) - 1))
        assert abs(out["X"][:, 0].mean() - p) < 4.5 * math.sqrt(p * (1 - p) / n)
        assert np.allclose(out["P"][:, 0], sg * v * tau, rtol=1e-12)


def test_run_and_tumble_spread():
    """Turns at rate k, new heading uniform: E|r|^2 = 2 v^2 (t / k - (1 - exp(-k t)) / k^2); half the events turn."""
    n, tau, v, k = 20000, 10.0, 2.0, 1.0
    m = gg.NetModel((NET % "1+0*Food").replace("1 1 2 rate", "1 1 1 rate"), "turner")
    out = go(m, moving.Motion({"Food": "1+x-x"}, v, turns=[0], log=[0]), n, tau, log_cap=64)
    r2 = (out["P"][:, :2] ** 2).sum(1)
    want = 2 * v * v * (tau / k - (1 - math.exp(-k * tau)) / k ** 2)
    assert abs(r2.mean() - want) < 4.5 * r2.std() / math.sqrt(n)
    assert abs(out["P"][:, 0].mean()) < 4.5 * out["P"][:, 0].std() / math.sqrt(n)
    assert np.array_equal(out["logged"], out["counts"][:, 0])
    th = np.concatenate([out["log"][i, :out["logged"][i], 3] for i in range(n)])
    h = np.histogram(th, 16, (0, 2 * math.pi))[0]
    assert ((h - h.mean()) ** 2 / h.mean()).sum() < 45                   # chi-square, 15 df: p about 1e-4
    t = out["log"][0, :out["logged"][0], 0]
    assert (np.diff(t) > 0).all() and t[-1] <= tau


def test_moves_only_while_moving():
    out = go(net("1+0*Food"), moving.Motion({"Food": "x"}, 2.0, moving="B()", log=[0, 1]), 200, 5.0, heading=0.0)
    for i in range(200):                                                 # time spent in B, from the log
        ev = out["log"][i, :out["logged"][i]]
        on, last, tot = False, 0.0, 0.0
        for t, *_, q in ev:
            tot += (t - last) * on
            on, last = q == 0, t
        assert abs(out["P"][i, 0] - 2.0 * (tot + (5.0 - last) * on)) < 1e-9


def test_window_does_not_change_the_law():
    a, b = (go(net(), moving.Motion({"Food": "1+sin(x)"}, 3.0, window=w), 40000, 3.0, heading=0.0)["X"][:, 0].mean() for w in (0.05, 1.5))
    assert abs(a - b) < 4.5 * math.sqrt(0.5 / 40000)


@gpu
@pytest.mark.parametrize("field", ["1+sin(x)*cos(y)", "3*exp(-(x^2+y^2)/8)", "(2+x^2)^0.7/(1+abs(y))"])
def test_gpu_equals_cpu(field):
    mo = moving.Motion({"Food": field}, 2.0, moving="A()", turns=[1], log=[0, 1])
    a, b = (go(net("Food*Ao^1.3"), mo, 500, 8.0, device=d, chunks=3) for d in ("cpu", "gpu"))
    for k in ("X", "P", "events", "nulls", "counts", "max_total", "log", "logged"):
        assert np.array_equal(a[k], b[k]), k


def test_refusals_and_flags():
    m = net()
    bad = [lambda: moving.Motion({}, 1.0), lambda: moving.Motion({"Food": "x"}, -1.0), lambda: moving.Motion({"Food": "x"}, 1.0, window=0),
           lambda: moving.walker_source(m, moving.Motion({"Fod": "x"}, 1.0)), lambda: moving.walker_source(m, moving.Motion({"Food": "z"}, 1.0)),
           lambda: moving.walker_source(m, moving.Motion({"Food": "x"}, 1.0, moving="C()")),
           lambda: moving.walker_source(m, moving.Motion({"Food": "x"}, 1.0, turns=[2])),
           lambda: moving.walker_source(m, moving.Motion({"Food": "tan(x)"}, 1.0)),
           lambda: moving.walker_source(net("k"), moving.Motion({"Food": "x"}, 1.0))]
    for f in bad:
        with pytest.raises(ValueError):
            f()
    X, P = np.tile(m.x0, (4, 1)), moving.start(4, 1, x=-1.0, heading=0.0)
    mo = moving.Motion({"Food": "1/x"}, 1.0)                              # no finite bound where the path meets x = 0
    m.set_scale(40)
    assert moving.make_engine(m, mo, "cpu").segment(X, P, 1, 3.0)["flag"] == "overflow"
    with pytest.raises(ValueError):
        moving.make_engine(m, mo, "cpu").segment(X, P[:, :2], 1, 3.0)
    mo = moving.Motion({"Food": "50"}, 1.0, log=[0, 1])
    assert moving.make_engine(m, mo, "cpu").segment(X, P, 1, 20.0, log_cap=2)["flag"] == "log"
