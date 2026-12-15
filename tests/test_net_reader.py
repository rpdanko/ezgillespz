"""The .net reader's front end: parameter
expressions use BioNetGen's built-in functions; starting amounts that int32 counts cannot hold are refused at load
instead of wrapping to -2^31; a constant-valued function is inlined at every call and never registered."""
import math

import numpy as np
import pytest

from ezgillespz import network as nbm


def _net(params, x0="10", funcs="", rate="k"):
    return ("begin parameters\n%s\nend parameters\nbegin species\n  1 A() %s\n  2 B() 0\nend species\n"
            "%sbegin reactions\n  1 1 2 %s\nend reactions\n"
            % ("\n".join("  %d %s %s" % (i + 1, n, e) for i, (n, e) in enumerate(params)), x0,
               ("begin functions\n%s\nend functions\n" % funcs) if funcs else "", rate))


@pytest.mark.parametrize("expr,value", [
    ("2*acos(0)", math.pi), ("2*asin(1)", math.pi), ("cos(0)+sin(0)+tan(0)", 1.0), ("atan(1)*4", math.pi),
    ("log2(8)", 3.0), ("rint(2.5)", 2.0), ("rint(3.5)", 4.0), ("sign(-3)", -1.0), ("sqrt(16)", 4.0),
    ("cosh(0)+sinh(0)+tanh(0)", 1.0), ("if(2>1, 5, 7)", 5.0), ("if((1>2) || (3>2), 5, 7)", 5.0),
    ("if((1>2) && (3>2), 5, 7)", 7.0), ("max(2, 3) + min (4, 1)", 4.0), ("exp(0) + ln(1) + log10(100)", 3.0),
    ("_pi", math.pi), ("2^10", 1024.0),
])
def test_parameter_expressions_with_builtin_functions(expr, value):
    m = nbm.NetModel(_net([("p", expr), ("k", "1.0")]), "probe")
    assert m._ev("p") == pytest.approx(value)


def test_parameters_refer_to_each_other_in_any_order():
    m = nbm.NetModel(_net([("m", "(2*pi)/period"), ("pi", "2*acos(0)"), ("period", "4"), ("k", "m")]), "probe")
    assert m.rates[0] == pytest.approx(math.pi / 2)


def test_params_override_is_the_text_edit():
    """Review of 6 Dec 2026: params={name: value} is the same model as editing the file; dependents follow;
    model.params lists every parameter in the file's order; bad overrides are refused by name."""
    import ezgillespz as gg
    from ezgillespz import codegen_kernel as cg
    with open(gg.MODELS_DIR + "/exmisa.net") as f:
        text = f.read()
    a = gg.load_net("exmisa", params={"g0": 5})
    b = nbm.NetModel(text.replace("1 g0    4.0", "1 g0    5.0"), "exmisa")
    assert list(a.params) == ["g0", "g1", "k", "ha", "hr", "fa", "fr"] and a.params["g0"] == 5.0
    assert np.array_equal(a.rates, b.rates) and gg.load_net("exmisa").params["g0"] == 4.0
    for m in (a, b):
        m.set_scale(30)
    X = gg.tile(a.x0, 128)
    oa, ob = cg.CpuEngineG(a).segment(X, 3, 2.0), cg.CpuEngineG(b).segment(X, 3, 2.0)
    assert np.array_equal(oa["X"], ob["X"]) and np.array_equal(oa["events"], ob["events"])
    m = nbm.NetModel(_net([("k1", "2.0"), ("k", "3*k1")]), "probe", params={"k1": 0.5})
    assert m.rates[0] == pytest.approx(1.5) and m.params == {"k1": 0.5, "k": 1.5}
    for bad, msg in (({"kk": 1.0}, "not a parameter"), ({"k1": float("nan")}, "finite"), ({"k1": "2"}, "finite"),
                     ({"k1": None}, "finite"), ({"k1": True}, "finite")):
        with pytest.raises(ValueError, match=msg):
            nbm.NetModel(_net([("k1", "2.0"), ("k", "3*k1")]), "probe", params=bad)


def test_a_parameter_named_like_a_function_is_a_parameter():
    m = nbm.NetModel(_net([("sign", "2.0"), ("k", "sign*3")]), "probe")
    assert m.rates[0] == pytest.approx(6.0)


def test_unsupported_function_is_named():
    with pytest.raises(ValueError, match=r"mratio\(\)"):
        nbm.NetModel(_net([("u", "mratio(1,2,3)"), ("k", "1.0")]), "probe")


@pytest.mark.parametrize("x0", ["2147483648", "1e12", "-10", "-0.6"])
def test_starting_amount_int32_cannot_hold_is_refused(x0):
    with pytest.raises(ValueError, match="starting amount of species A"):
        nbm.NetModel(_net([("k", "1.0")], x0=x0), "probe")


def test_starting_amount_expression_out_of_range_is_refused():
    with pytest.raises(ValueError, match="below 2\\^31"):
        nbm.NetModel(_net([("k", "1.0"), ("big", "3.5e9")], x0="big"), "probe")


@pytest.mark.parametrize("x0,count", [("2147483647", 2147483647), ("0", 0), ("2.4", 2), ("-0.4", 0)])
def test_starting_amounts_in_range_still_load(x0, count):
    m = nbm.NetModel(_net([("k", "1.0")], x0=x0), "probe")
    assert m.x0[0] == count and m.x0.dtype == np.int32


def test_constant_function_is_inlined_and_not_registered():
    funcs = "  1 c() 2.5\n  2 f() c()*A_obs\n"
    text = _net([("k", "1.0")], funcs=funcs, rate="f").replace(
        "begin reactions", "begin groups\n  1 A_obs 1\nend groups\nbegin reactions")
    m = nbm.NetModel(text, "probe")
    assert "c" not in m.fun_names and "f" in m.fun_names
    x = np.array([[4, 0]])
    a = m.propensities(x)[0]
    assert a[0] == pytest.approx(2.5 * 4 * 4)                # f = 2.5 * A, times the reactant count A


# Audit 1 Dec 2026 A1 (and sweep B7): parameters were read with Python's eval, whose builtins-stripped sandbox a chain of
# attribute lookups escapes (the payload below returned os.getpid() as a rate). They are read with BioNetGen's grammar
# (bng_expr) now, in the .net reader, both rule_kernel copies and nf.tcr_fx: no text is run as Python.
_PAYLOADS = ["[*().__class__.__base__.__subclasses__()[i].__init__.__globals__.values()][j]()", "().__class__",
             "__import__('os').getpid()", "k.__class__", "(lambda: 1)()", "1 if 1 else 2", "7//2", "0x10", "[1][0]"]


@pytest.mark.parametrize("expr", _PAYLOADS)
def test_python_in_a_parameter_is_refused(expr):
    with pytest.raises(ValueError):
        nbm.NetModel(_net([("k", "1.0"), ("p", expr)]), "probe")


@pytest.mark.parametrize("expr", _PAYLOADS)
def test_python_in_a_rate_or_species_amount_is_refused(expr):
    with pytest.raises(ValueError):
        nbm.NetModel(_net([("k", "1.0")], rate=expr), "probe")
    with pytest.raises((ValueError, NameError)):
        nbm.NetModel(_net([("k", "1.0")], x0=expr), "probe")


@pytest.mark.parametrize("expr", _PAYLOADS)
def test_python_in_rule_kernel_parameters_is_refused(expr):
    from ezgillespz import rule_kernel
    from ezgillespz.nf import rule_kernel as nf_rule_kernel
    text = _net([("k", "1.0"), ("p", expr)])
    for mod in (rule_kernel, nf_rule_kernel):
        with pytest.raises(ValueError):
            mod._parameters(text)


@pytest.mark.parametrize("expr,value", [("2 && 3", 1.0), ("0 || 4", 1.0), ("!2", 0.0), ("3 > 2", 1.0)])
def test_logic_gives_one_or_zero_as_in_bionetgen(expr, value):
    assert nbm.NetModel(_net([("p", expr), ("k", "1.0")]), "probe")._ev("p") == value     # eval gave 3 and 4


def test_param_value_resolves_names_only_through_lookup():
    seen = []

    def look(nm):
        seen.append(nm)
        if nm == "a":
            return 2.0
        raise NameError(nm)
    assert nbm.param_value("a^3 + exp(0)", look) == 9.0 and seen == ["a"]
    with pytest.raises(NameError):
        nbm.param_value("b + 1", look)
