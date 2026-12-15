"""Every model file loads, and the host-side propensities and expression code behave."""
import glob, math, os
import numpy as np
import pytest
import ezgillespz as gg
from ezgillespz import bng_expr as bx

NETS = sorted(glob.glob(os.path.join(gg.MODELS_DIR, "*.net")))


@pytest.mark.parametrize("path", NETS, ids=[os.path.basename(p) for p in NETS])
def test_model_loads(path):
    m = gg.load_net(path)
    assert m.ns == len(m.x0) and m.nr == len(m.reactants)
    a = m.propensities(m.x0)
    assert a.shape == (1, m.nr) and np.isfinite(a).all() and (a >= 0).all()
    assert a.sum() > 0


def test_expressions():
    names = {"x": ("obs", 0), "k": ("num", 2.0)}
    resolve = lambda n, called: names.get(n)
    cases = {"k*x^2": lambda x: 2 * x ** 2, "if(x<3,k,1/k)": lambda x: np.where(x < 3, 2.0, 0.5),
             "-x^2": lambda x: -x ** 2, "max(x,k)+min(x,1)": lambda x: np.maximum(x, 2) + np.minimum(x, 1),
             "(x>=2)&&(x!=4)": lambda x: ((x >= 2) & (x != 4)).astype(float), "exp(ln(k))*sqrt(x)": lambda x: 2 * np.sqrt(x)}
    x = np.arange(6.0)
    for text, ref in cases.items():
        ast = bx.parse(text, resolve)
        assert np.allclose(bx.evaluate(ast, [x], []), ref(x)), text
        env = {"math": math, "NAN": math.nan, "INF": math.inf}
        for v in x:                                            # the source emitted for the kernels gives the same values
            env["o0"] = float(v)
            assert math.isclose(eval(bx.source(ast, None), env), float(ref(np.array([v]))[0]), rel_tol=1e-12, abs_tol=1e-12), text


def test_time_dependent_rate_rejected():
    with pytest.raises(ValueError):
        gg.NetModel("begin parameters\n 1 k 1\nend parameters\nbegin species\n 1 A() 1\nend species\n"
                    "begin functions\n 1 f() k*time()\nend functions\nbegin reactions\n 1 1 0 f\nend reactions\n", "t")
