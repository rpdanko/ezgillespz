"""Regression tests for _py2msl.py translator fixes M1-M4 (clock-as-seconds, chained compares, inf/nan, math.*)."""

import ast
import math
import os
import textwrap

import numpy as np
import pytest

from ezgillespz._backend import MetalBackend, get_backend
from ezgillespz._py2msl import Transpiler, function_ast, integer_clock

HAS_METAL = MetalBackend.is_available()


def _transpile_fn(fn, pt, *, gbl=None, clo=None, soft_f64=False, int_clock=False, ret_t=None):
    fdef = function_ast(fn)
    if int_clock:
        fdef, cinfo = integer_clock(fdef)
        pt = dict(pt)
        if cinfo["uses_clock"]:
            pt["clkscale"] = "float"
            pt["tauticks"] = "long"
    tp = Transpiler(gbl or {"math": math, "np": np}, clo or {},
                    float_type="double" if soft_f64 else "float",
                    soft_f64=soft_f64)
    at = tp._infer_fn(fdef, pt)
    msl = tp._emit_static_fn(fdef, pt, at, array_params={}, name=fn.__name__, ret_t=ret_t)
    return msl, tp


def test_m1_integer_clock_reads_as_seconds():
    """M1: reading clock `t` outside init/step/compare must convert integer ticks back to seconds."""
    def walker_tv(t0, tau, TFIRST, INVDT, NBM1):
        t = T(0.0)
        tb_acc = 0
        while True:
            t = t + T(0.25)
            if t > tau:
                break
            tb = int((t0 + t - TFIRST) * INVDT)
            if tb < 0:
                tb = 0
            if tb > NBM1:
                tb = NBM1
            tb_acc += tb
        return tb_acc

    fdef, info = integer_clock(function_ast(walker_tv))
    assert info["uses_clock"] is True
    assert info["clock_read_as_seconds"] is True
    rewritten = ast.unparse(fdef)
    # Clock compare stays in integer ticks against tauticks
    assert "t > tauticks" in rewritten
    # Reading `t` in the bin calculation converts ticks -> seconds via clkscale
    assert "T(t) / T(clkscale)" in rewritten

    msl, _ = _transpile_fn(
        walker_tv,
        {"t0": "float", "tau": "float", "TFIRST": "float", "INVDT": "float", "NBM1": "int"},
        int_clock=True,
    )
    assert "(float)(t) / (float)(clkscale)" in msl or "((float)(t)) / ((float)(clkscale))" in msl


@pytest.mark.skipif(not HAS_METAL, reason="Metal not available")
def test_m1_timevar_metal_execution_matches_cpu():
    """M1 end-to-end: GpuEngineGT via MetalBackend (_py2msl.py) must track schedule bins, not stay stuck on last bin."""
    from ezgillespz import codegen_timevar as tv
    from ezgillespz.network import NetModel

    # Simple 0 -> A birth process whose rate drops from 50.0 in bin 0 to 0.0 in bin 1
    net_txt = textwrap.dedent("""\
        begin parameters
            1 k0 100.0
        end parameters
        begin species
            1 A() 0
        end species
        begin reactions
            1 0 1 k0
        end reactions
        begin groups
        end groups
    """)
    m = NetModel(net_txt, "tv_step")
    edges = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    # Bin 0 [0, 1): rate = 50.0; Bin 1 [1, 2): rate = 0.0.
    # If M1 bug were present (reading ticks as seconds -> always last bin = 0.0), 0 events would ever fire!
    sched = tv.Schedule(edges, {0: np.array([50.0, 0.0])})
    tv.prepare_bounded(m, sched, target_events=50.0)

    X0 = np.zeros((256, m.ns), dtype=np.int32)
    cpu = tv.CpuEngineGT(m, sched)
    gpu = tv.GpuEngineGT(m, sched, backend=get_backend("metal"))
    oc = cpu.segment(X0, 123, tau=1.5, t0=0.0)
    og = gpu.segment(X0, 123, tau=1.5, t0=0.0)

    # Mean events in [0, 1.5] should be ~50 (NOT 0!) and Metal must match CPU closely
    assert oc["events"].mean() > 35.0
    assert og["events"].mean() > 35.0
    assert abs(og["events"].mean() - oc["events"].mean()) < 1.0
    assert np.array_equal(og["X"], oc["X"]) or np.abs(og["X"].mean() - oc["X"].mean()) < 1.0


def test_m2_chained_comparison_msl_and_oob_fallback():
    """M2: chained comparisons `0 <= q < N` emit `(0 <= q) && (q < N)` and out-of-range table lookup falls back."""
    def check_bounds(q, N):
        if 0 <= q < N:
            return 1
        return 0

    msl, _ = _transpile_fn(check_bounds, {"q": "long", "N": "int"})
    assert "&&" in msl
    assert "0 <= q <" not in msl

    if not HAS_METAL:
        return
    # End-to-end Metal functional-rate OOB fallback test (KNOWN_ISSUES #19)
    from ezgillespz import codegen_kernel as cg
    from ezgillespz.network import NetModel

    net_path = os.path.join(os.path.dirname(__file__), "..", "models", "fn_test.net")
    m = NetModel(open(net_path).read(), "fn_test")
    m.set_scale(30)
    # Push species count way past table length so 0 <= q < ft_len[f] MUST be false and fall back
    X0 = np.tile(m.x0, (64, 1)).astype(np.int32)
    X0[:, 0] = 5000
    cpu = cg.CpuEngineG(m)
    gpu = cg.GpuEngineG(m, backend=get_backend("metal"))
    oc = cpu.segment(X0, 42, tau=0.05)
    og = gpu.segment(X0, 42, tau=0.05)
    assert np.array_equal(og["X"], oc["X"])
    assert np.array_equal(og["events"], oc["events"])


def test_m3_inf_nan_constants_valid_msl():
    """M3: inf/nan literals and math.inf/math.nan emit valid INFINITY/NAN (never inf.0f/nan.0f)."""
    def use_inf_nan(x):
        a = INF
        b = NAN
        c = math.inf
        d = math.nan
        if x > a or x != b or x > c or x != d:
            return 1.0
        return 0.0

    gbl = {"math": math, "np": np, "INF": math.inf, "NAN": math.nan}
    msl_f32, _ = _transpile_fn(use_inf_nan, {"x": "float"}, gbl=gbl, soft_f64=False, ret_t="float")
    assert "inf.0f" not in msl_f32 and "nan.0f" not in msl_f32
    assert "/* attr:" not in msl_f32
    assert "INFINITY" in msl_f32 and "NAN" in msl_f32

    msl_f64, _ = _transpile_fn(use_inf_nan, {"x": "double"}, gbl=gbl, soft_f64=True, ret_t="double")
    assert "inf.0" not in msl_f64 and "nan.0" not in msl_f64
    assert "0x7FF0000000000000UL" in msl_f64 and "0x7FF8000000000000UL" in msl_f64

    if HAS_METAL:
        from ezgillespz import _metal
        src = "#include <metal_stdlib>\nusing namespace metal;\n" + msl_f32 + (
            "\nkernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {"
            " if (i == 0) out[0] = use_inf_nan(1.0f); }\n"
        )
        kern = _metal.MetalKernel(src, "k", [("out", "array", "float", None)])
        out = _metal.device_array(1, np.float32)
        kern[1, 1](out)
        _metal.synchronize()
        assert float(out.copy_to_host()[0]) == 1.0


def test_m4_math_functions_and_refusal_of_unsupported():
    """M4: math.* functions emit real MSL calls (not 0), and unsupported math.* calls raise loudly."""
    def math_suite(x):
        return (math.exp(x) + math.sqrt(x + 1.0) + math.pow(x + 1.0, 2.0)
                + math.sin(x) + math.cos(x) + math.log(x + 2.0) + math.log2(x + 2.0))

    msl_f32, _ = _transpile_fn(math_suite, {"x": "float"}, soft_f64=False, ret_t="float")
    for fn_name in ("exp(", "sqrt(", "pow(", "sin(", "cos(", "log(", "log2("):
        assert fn_name in msl_f32, f"missing {fn_name} in MSL:\n{msl_f32}"
    assert "unknown_call" not in msl_f32

    msl_f64, tp64 = _transpile_fn(math_suite, {"x": "double"}, soft_f64=True, ret_t="double")
    for dname in ("dexp", "dpow", "dsin", "dcos", "dlog", "dlog2"):
        assert dname in tp64._soft_f64_dmath
    assert "f64_sqrt(" in msl_f64

    # Unsupported math.* call must raise loudly instead of silently returning 0
    def unsupported_math(x):
        return math.lgamma(x)

    with pytest.raises(NotImplementedError, match="lgamma"):
        _transpile_fn(unsupported_math, {"x": "float"}, soft_f64=False)

    # Inexact approximations (expm1, log1p, hypot) must also be refused in both f32 and soft-f64 modes
    def use_expm1(x):
        return math.expm1(x)

    def use_log1p(x):
        return math.log1p(x)

    def use_hypot(x, y):
        return math.hypot(x, y)

    for name, fn, pt32, pt64 in (
        ("expm1", use_expm1, {"x": "float"}, {"x": "double"}),
        ("log1p", use_log1p, {"x": "float"}, {"x": "double"}),
        ("hypot", use_hypot, {"x": "float", "y": "float"}, {"x": "double", "y": "double"}),
    ):
        with pytest.raises(NotImplementedError, match=name):
            _transpile_fn(fn, pt32, soft_f64=False)
        with pytest.raises(NotImplementedError, match=name):
            _transpile_fn(fn, pt64, soft_f64=True)

    # Unsupported attribute must raise loudly instead of silently returning 0
    def unsupported_attr(x):
        return math.not_a_real_const

    with pytest.raises(NotImplementedError):
        _transpile_fn(unsupported_attr, {"x": "float"}, soft_f64=False)

    if HAS_METAL:
        from ezgillespz import _metal
        src = "#include <metal_stdlib>\nusing namespace metal;\n" + msl_f32 + (
            "\nkernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {"
            " if (i == 0) out[0] = math_suite(0.5f); }\n"
        )
        kern = _metal.MetalKernel(src, "k", [("out", "array", "float", None)])
        out = _metal.device_array(1, np.float32)
        kern[1, 1](out)
        _metal.synchronize()
        got = float(out.copy_to_host()[0])
        expected = math_suite(0.5)
        assert abs(got - expected) < 1e-4, f"got={got} expected={expected}"
