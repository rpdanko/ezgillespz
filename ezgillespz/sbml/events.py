"""
State-triggered SBML events in the package's generated-code kernel: a walker stops right after the reaction that
makes an event's trigger go from false to true, the host applies the event's assignments, and the walker goes on for
the rest of the interval. Exact: the process is Markov in the counts, so restarting the clock at the stop changes no
probability (the walker's next draws are simply the next numbers of its own stream).

The walker is codegen_kernel's own generated walker, with these lines added (text inserted into its source, the rest
byte for byte the same):
    at entry     if the walker has no time left (tau <= 0) it returns at once; otherwise each trigger's value is
                 taken from the counts (pv)
    each event   after the state update: each trigger's new value (cv); a trigger that went from 0 to 1 sets its bit
                 in `stop`, and the walker breaks out of its loop (a break, like the end of the interval: no
                 `continue`, the event loop keeps one path back to its top)
    returns      s, events, largest total, the time of the stop, and the bits of the triggers that fired
Triggers are integer comparisons of counts: each relation of the trigger must be linear in the species amounts with
integer coefficients, or involve one species (any coefficient, thresholds then rounded to the integers they mean:
x > 30.5 is x >= 31); combined with and / or / not. The coefficients are read as exact fractions (a
compartment of size 3 gives 1/3), so no floating point enters the kernel's decisions.

    from ezgillespz import sbml
    sm = sbml.load_sbml("dimerisation_with_reset.xml"); sbml.prepare(sm, T)
    eng = sbml.EventEngine(sm, device="cpu")        # or "gpu" (CUDA)
    out = eng.segment(X, seed, tau)                 # the package engines' interface: X, events, seconds, stops
"""
import ast, math, struct, time
from fractions import Fraction

import numpy as np
from .. import _inputs
import numba as nb

from . import importer as si
from .. import codegen_kernel as cg
from .. import species_kernel as sk
from ..species_kernel import seeds_for, _nlog

I32, I64, U64, F64 = np.int32, np.int64, np.uint64, np.float64


# ----------------------------------------------------------------------------- triggers as integer code
def _affine(e, sm):
    """(a0, {k: a_k}) with e = a0 + sum a_k x_k (x_k the state amounts), or None if e is not affine in them."""
    S = len(sm.state)
    rng = np.random.default_rng(7)
    X = np.concatenate([np.zeros((1, S)), np.eye(S), rng.integers(0, 1000, (12, S))]).astype(np.int64)
    amt, env = sm.env_of(X)
    try:
        v = np.broadcast_to(np.asarray(si.evaluate(e, env), np.float64), (len(X),))
    except KeyError:
        return None
    a0 = float(v[0])
    a = {k: float(v[1 + k] - a0) for k in range(S) if v[1 + k] != a0}
    pred = a0 + sum(c * X[:, k] for k, c in a.items())
    if not np.allclose(pred, v, rtol=1e-12, atol=1e-9):
        return None
    return a0, a


def _exact(v):
    """The rational a float coefficient stands for: the fraction with denominator <= 1000 within 1e-12 relative of
    it (a compartment of size 3 gives 1/3, not 0.333...33), or the float's own binary value if none is that close."""
    f = Fraction(v).limit_denominator(1000)
    if abs(float(f) - v) <= 1e-12 * max(1.0, abs(v)):
        return f
    return Fraction(v)


def _floor(q):
    return q.numerator // q.denominator


def _ceil(q):
    return -((-q.numerator) // q.denominator)


def trigger_code(e, sm):
    """Python source (integer comparisons over locals x<k>) for a trigger tree, as 0/1. The coefficients of each
    comparison are taken as exact fractions (_exact), so a threshold such as A >= 2 on a concentration in a
    compartment of size 3 is x >= 6 exactly, not a float that rounds to 7 or is never equal."""
    k = e[0]
    if k in ("and", "or"):
        return "(" + (" & " if k == "and" else " | ").join("(%s)" % trigger_code(a, sm) for a in e[1]) + ")"
    if k == "not":
        return "(1 - (%s))" % trigger_code(e[1], sm)
    if k == "num":
        return "1" if e[1] != 0 else "0"
    if k != "rel":
        raise si.SbmlError("trigger part %r is not a comparison" % (k,))
    lin = _affine(("op", "-", [e[2], e[3]]), sm)          # lhs - rhs = a0 + sum a_k x_k   REL 0
    if lin is None:
        raise si.SbmlError("trigger comparison is not linear in the species amounts")
    a0, a = _exact(lin[0]), {kk: _exact(c) for kk, c in lin[1].items()}
    a = {kk: c for kk, c in a.items() if c != 0}
    op = e[1]
    if not a:
        return "1" if {"<": a0 < 0, "<=": a0 <= 0, ">": a0 > 0, ">=": a0 >= 0, "==": a0 == 0, "!=": a0 != 0}[op] else "0"
    if len(a) == 1:
        (kk, c), = a.items()
        thr = -a0 / c                                      # x REL' thr, exact
        near = Fraction(round(thr))
        if thr != near and abs(thr - near) <= Fraction(1, 10 ** 9) * max(1, abs(near)):
            thr = near                                     # a float coefficient's rounding: the whole number meant
        if c < 0:
            op = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "==": "==", "!=": "!="}[op]
        x = "x%d" % kk
        if op == ">":
            return "int(%s >= %d)" % (x, _floor(thr) + 1)
        if op == ">=":
            return "int(%s >= %d)" % (x, _ceil(thr))
        if op == "<":
            return "int(%s <= %d)" % (x, _ceil(thr) - 1)
        if op == "<=":
            return "int(%s <= %d)" % (x, _floor(thr))
        if op in ("==", "!="):
            if thr.denominator != 1:
                return "0" if op == "==" else "1"
            return "int(%s %s %d)" % (x, op, thr.numerator)
    den = math.lcm(a0.denominator, *(c.denominator for c in a.values()))   # scale to integer coefficients, exactly
    lhs = " + ".join("%d * x%d" % (int(c * den), kk) for kk, c in sorted(a.items()))
    return "int(%s %s %d)" % (lhs, op, int(-a0 * den))


# ----------------------------------------------------------------------------- the walker
def event_source(model, conds):
    """codegen_kernel's walker source with the trigger lines inserted (see the module docstring)."""
    base = cg.walker_source(model)
    L = base.split("\n")
    assert L[0] == "def walker(X, i, s, tau, FT):", L[0]
    i_t = L.index("    t = T(0.0)")
    i_ev = max(k for k, ln in enumerate(L) if ln == "        ev += 1")
    assert L[-1] == "    return s, ev, mx" and L[i_ev + 1].startswith("    X[i, ")
    head = ["    if tau <= T(0.0):", "        return s, 0, UZERO, T(0.0), 0"]
    pre = ["    pv%d = %s" % (e, c) for e, c in enumerate(conds)] + ["    stop = 0"]
    post = ["        cv%d = %s" % (e, c) for e, c in enumerate(conds)]
    post += ["        stop = %s" % " | ".join("(cv%d & (1 - pv%d)) * %d" % (e, e, 1 << e) for e in range(len(conds))),
             "        if stop != 0:", "            break"]
    post += ["        pv%d = cv%d" % (e, e) for e in range(len(conds))]
    out = [L[0]] + head + L[1:i_t] + pre + L[i_t:i_ev + 1] + post + L[i_ev + 1:-1] + ["    return s, ev, mx, t, stop"]
    return "\n".join(out)


def _f32_msl(val):
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return "as_type<float>(0x%08Xu)" % bits


def _trigger_to_msl(expr_py: str) -> str:
    """Translate trigger_code() Python integer expression to 64-bit-safe MSL int (0 or 1)."""
    tree = ast.parse(expr_py, mode="eval").body

    def emit(node):
        if isinstance(node, ast.Constant):
            return "%dL" % int(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return "(-(%s))" % emit(node.operand)
        if isinstance(node, ast.Name):
            return "(long)%s" % node.id
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "int":
            return "(long)(%s)" % emit(node.args[0])
        if isinstance(node, ast.Compare):
            assert len(node.ops) == 1 and len(node.comparators) == 1
            op_map = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!="}
            return "(%s %s %s ? 1L : 0L)" % (emit(node.left), op_map[type(node.ops[0])], emit(node.comparators[0]))
        if isinstance(node, ast.BinOp):
            op_map = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.BitAnd: "&", ast.BitOr: "|"}
            return "(%s %s %s)" % (emit(node.left), op_map[type(node.op)], emit(node.right))
        raise si.SbmlError("unsupported trigger AST node: %s" % type(node).__name__)

    return "(int)(%s)" % emit(tree)


def _term_msl(model, q):
    head = "kf%d" % int(model.rfun[q]) if model.rfun[q] >= 0 else "%dUL" % int(model.K[q])
    parts, prev, m = [head], -1, 0
    for s in model.reactants[q]:
        m = m + 1 if s == prev else 0
        prev = s
        parts.append("(ulong)(long)x%d" % s if m == 0 else "((ulong)(long)x%d - %dUL)" % (s, m))
    return " * ".join(parts)


def _update_tree_msl(model, lo, hi, ind, out):
    pad = " " * ind
    if hi - lo == 1:
        for p in range(model.sp[lo], model.sp[lo + 1]):
            out.append("%sx%d += %d;" % (pad, model.si[p], model.sv[p]))
        return
    mid = (lo + hi) // 2
    out.append("%sif (j < %d) {" % (pad, mid))
    _update_tree_msl(model, lo, mid, ind + 4, out)
    out.append("%s} else {" % pad)
    _update_tree_msl(model, mid, hi, ind + 4, out)
    out.append("%s}" % pad)


def _metal_event_msl(model, conds):
    """Direct Metal Shading Language kernel for SBML EventEngine with exact 0-ULP Soft-FP64 clock."""
    from .._py2msl import F64, I32, Transpiler, agx_clock_msl_helpers, agx_nlog_msl_helpers, soft_f64_dmath_msl
    from ..nf import _f64_msl

    ns, nr = int(model.ns), int(model.nr)
    has_fn = bool(model.has_functions)
    invs_lit = _f32_msl(np.float32(2.0 ** -model.scale_bits))
    use_int_clock = (sk.CLOCK != "libm")
    used_dmath = set()

    fn_body = []
    if has_fn:
        nfn = int(model.nfn)
        fscale_bits = _f64_msl.f64_bits(float(model.fscale))
        flim_bits = _f64_msl.f64_bits(4.0e18)
        half_bits = _f64_msl.f64_bits(0.5)

        def obs_int_py(o):
            w = model.obs_w[o]
            terms = ["x%d" % s if w[s] == 1 else "(%d * x%d)" % (int(w[s]), s) for s in np.nonzero(w)[0]]
            return "(" + " + ".join(terms) + ")" if terms else "0"

        def obs_int_msl(o):
            w = model.obs_w[o]
            terms = ["(long)x%d" % s if w[s] == 1 else "(%dL * (long)x%d)" % (int(w[s]), s) for s in np.nonzero(w)[0]]
            return "(" + " + ".join(terms) + ")" if terms else "0L"

        def obs_src(o):
            return "float(%s)" % obs_int_py(o)

        def py_to_msl(py_lines):
            tree = ast.parse("\n".join(py_lines))
            tp = Transpiler({"math": math, "F": cg.F, "T": cg.T, "NAN": math.nan, "INF": math.inf}, {},
                            float_type=F64, soft_f64=True)
            types = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    if node.id.startswith("x") and node.id[1:].isdigit():
                        types[node.id] = I32
                    elif node.id not in ("math", "float", "min", "max", "abs", "NAN", "INF"):
                        types[node.id] = F64
            out = []
            for stmt in tree.body:
                tp._emit_stmt(stmt, types, out, indent=0, declared=set(types.keys()))
            used_dmath.update(tp._soft_f64_dmath)
            return out

        def emit_rate_eval(ks, pad):
            msl_lines = py_to_msl(model.rate_code(ks, obs_src))
            vars_needed = {ln.split("=")[0].strip() for ln in msl_lines if ln.split("=")[0].strip().isidentifier()}
            out = [pad + "{"]
            if vars_needed:
                out.append(pad + "    f64_t " + ", ".join(sorted(vars_needed)) + ";")
            out.extend(pad + "    " + ln for ln in msl_lines)
            for k in ks:
                out.append(f"{pad}    g{k} = f64_mul(g{k}, {fscale_bits});")
                out.append(
                    f"{pad}    kf{k} = f64_ge(g{k}, {flim_bits}) ? 4611686018427387904UL : "
                    f"(f64_gt(g{k}, 0UL) ? f64_to_u64(f64_add(g{k}, {half_bits})) : 0UL);"
                )
            out.append(pad + "}")
            return out

        for k in range(nfn):
            fn_body.append("        ulong kf%d = 0UL;" % k)
        computed = [k for k in range(nfn) if int(model.ft_obs[k]) < 0]
        if computed:
            fn_body += emit_rate_eval(computed, "        ")
        for k in range(nfn):
            if int(model.ft_obs[k]) < 0:
                continue
            if int(model.ft_obs2[k]) < 0:
                fn_body += [
                    "        long q%d = %s;" % (k, obs_int_msl(int(model.ft_obs[k]))),
                    "        if (q%d >= 0L && q%d < %dL) {" % (k, k, int(model.ft_len[k])),
                    "            kf%d = FT[%dUL + (ulong)q%d];" % (k, int(model.ft_off[k]), k),
                    "        } else {",
                ] + emit_rate_eval([k], "            ") + ["        }"]
            else:
                fn_body += [
                    "        long q%d = %s;" % (k, obs_int_msl(int(model.ft_obs[k]))),
                    "        long r%d = %s;" % (k, obs_int_msl(int(model.ft_obs2[k]))),
                    "        if (q%d >= 0L && q%d < %dL && r%d >= 0L && r%d < %dL) {" % (
                        k, k, int(model.ft_len[k]), k, k, int(model.ft_len2[k])),
                    "            kf%d = FT[%dUL + (ulong)q%d * %dUL + (ulong)r%d];" % (
                        k, int(model.ft_off[k]), k, int(model.ft_len2[k]), k),
                    "        } else {",
                ] + emit_rate_eval([k], "            ") + ["        }"]
        for k in range(nfn):
            fn_body += ["        if (kf%d >= 4611686018427387904UL) { ev = -1099511627776L; break; }" % k]

    L = [
        "#include <metal_stdlib>",
        "#pragma clang fp contract(off)",
        "using namespace metal;",
        _f64_msl.F64_CLOCK_MSL,
    ]
    if has_fn:
        L.append(_f64_msl.F64_MATH_MSL)
        if used_dmath:
            L.append(soft_f64_dmath_msl(used_dmath))
    L.append(agx_clock_msl_helpers(u64_to_f32=True, fast_ticks=False))
    if use_int_clock:
        L.append(agx_nlog_msl_helpers())
        L.append(
            "static inline float _ev_wait_dt(ulong z1, ulong tot) {\n"
            "    float nlog_v = _nlog_rawE(z1 >> 40) * 9.313225746154785e-10f;\n"
            f"    return nlog_v / (_u64_to_f32_lt62(tot) * {invs_lit});\n"
            "}\n"
        )
    else:
        L.append(
            "static inline float _ev_wait_dt(ulong z1, ulong tot) {\n"
            "    float u = ((float)(z1 >> 40) + 0.5f) * 5.9604644775390625e-8f;\n"
            "    float nlog_v = -metal::log(u);\n"
            f"    return nlog_v / (_u64_to_f32_lt62(tot) * {invs_lit});\n"
            "}\n"
        )

    msl_conds = [_trigger_to_msl(c) for c in conds]
    L += [
        "kernel void kern_sbml_ev(",
        "    device int* X [[buffer(0)]],",
        "    device ulong* S [[buffer(1)]],",
        "    device long* EV [[buffer(2)]],",
        "    device ulong* MX [[buffer(3)]],",
        "    const device ulong* TAU [[buffer(4)]],",
        "    device ulong* TP [[buffer(5)]],",
        "    device long* FL [[buffer(6)]],",
        "    const device ulong* FT [[buffer(7)]],",
        "    constant uint& nwalkers [[buffer(8)]],",
        "    uint i [[thread_position_in_grid]]",
        ") {",
        "    if (i >= nwalkers) return;",
        "    f64_t tau_b = TAU[i];",
        "    if (f64_le(tau_b, 0UL)) {",
        "        TP[i] = 0UL;",
        "        FL[i] = 0L;",
        "        return;",
        "    }",
        "    ulong s = S[i];",
    ]
    if ns > 0:
        L.append("    ulong xbase = (ulong)i * %dUL;" % ns)
        L += ["    int x%d = X[xbase + %dUL];" % (k, k) for k in range(ns)]
    L += ["    int pv%d = %s;" % (e, c) for e, c in enumerate(msl_conds)]
    L += [
        "    long stop = 0L;",
        "    f64_t t = 0UL;",
        "    long ev = 0L;",
        "    ulong mx = 0UL;",
        "    while (true) {",
    ]
    L += fn_body
    for q in range(nr):
        L.append("        ulong c%d = %s%s;" % (q, "" if q == 0 else "c%d + " % (q - 1), _term_msl(model, q)))
    L += [
        "        ulong tot = c%d;" % (nr - 1),
        "        if (tot == 0UL) break;",
        "        if (tot >= 4611686018427387904UL) { ev = -1099511627776L; break; }",
        "        if (tot > mx) mx = tot;",
        "        s += 0x9E3779B97F4A7C15UL;",
        "        ulong z1 = s;",
        "        z1 = (z1 ^ (z1 >> 30)) * 0xBF58476D1CE4E5B9UL;",
        "        z1 = (z1 ^ (z1 >> 27)) * 0x94D049BB133111EBUL;",
        "        z1 ^= (z1 >> 31);",
        "        s += 0x9E3779B97F4A7C15UL;",
        "        ulong z2 = s;",
        "        z2 = (z2 ^ (z2 >> 30)) * 0xBF58476D1CE4E5B9UL;",
        "        z2 = (z2 ^ (z2 >> 27)) * 0x94D049BB133111EBUL;",
        "        z2 ^= (z2 >> 31);",
        "        float dt = _ev_wait_dt(z1, tot);",
        "        t = f64_add_pos_f32(t, dt);",
        "        if (f64_gt(t, tau_b)) break;",
        "        ulong r = metal::mulhi(z2, tot);",
        "        int j = 0;",
    ]
    for q in range(nr - 1):
        L.append("        j += (int)(r >= c%d);" % q)
    _update_tree_msl(model, 0, nr, 8, L)
    L.append("        ev += 1L;")
    if msl_conds:
        L += ["        int cv%d = %s;" % (e, c) for e, c in enumerate(msl_conds)]
        stop_expr = " | ".join("((long)(cv%d & (1 - pv%d)) << %d)" % (e, e, e) for e in range(len(msl_conds)))
        L += [
            "        stop = %s;" % stop_expr,
            "        if (stop != 0L) break;",
        ]
        L += ["        pv%d = cv%d;" % (e, e) for e in range(len(msl_conds))]
    L.append("    }")
    if ns > 0:
        L += ["    X[xbase + %dUL] = x%d;" % (k, k) for k in range(ns)]
    L += [
        "    S[i] = s;",
        "    EV[i] += ev;",
        "    if (mx > MX[i]) MX[i] = mx;",
        "    TP[i] = t;",
        "    FL[i] = stop;",
        "}",
    ]
    return "\n".join(L)


_CACHE = {}


class EventEngine:
    """The generated kernel with an SBML model's state events, on the CPU (all threads), CUDA, or Metal, with the
    package engines' segment interface. Build it after the scale is set (ezgillespz.sbml.prepare)."""

    def __init__(self, sm, device="cpu", tpb=128):
        if len(sm.state_events) > 30:
            raise si.SbmlError("at most 30 state events")
        self.sm, self.m, self.device, self.tpb = sm, sm.model, device, tpb
        self.conds = [trigger_code(e.trigger, sm) for e in sm.state_events]
        self.src = event_source(self.m, self.conds)
        self.FT = np.ascontiguousarray(self.m.FT)
        if device == "cpu":
            key = ("cpu", self.m.scale_bits, self.src, self.m.K.tobytes(), self.FT.tobytes())
            if key in _CACHE:
                self.k = _CACHE[key]; return
            w = nb.njit(error_model="numpy")(self._walker(None))

            @nb.njit(parallel=True, error_model="numpy")
            def run(X, S, EV, MX, TAU, TP, FL, FT):
                for i in nb.prange(X.shape[0]):
                    s, ev, mx, t, st = w(X, i, S[i], TAU[i], FT)
                    S[i] = s
                    EV[i] += ev
                    if mx > MX[i]:
                        MX[i] = mx
                    TP[i] = t
                    FL[i] = st
            self.k = run
            _CACHE[key] = self.k
            return
        from .._backend import GpuKernelSpec, KernelSpec, get_backend
        be = get_backend("auto" if device == "gpu" else device)
        if be is None:
            from .._backend import no_gpu_error
            raise no_gpu_error()
        from .._backend import refuse_hip
        refuse_hip(be, "SBML events")
        if be.name == "metal":
            from .. import _metal
            key = ("metal-sbml", sk.CLOCK, self.m.scale_bits, self.src, self.m.K.tobytes(), self.FT.tobytes())
            if key in _CACHE:
                self.k = _CACHE[key]; return
            msl = _metal_event_msl(self.m, self.conds)
            sig = [
                ("X", "array", "int", None),
                ("S", "array", "ulong", None),
                ("EV", "array", "long", None),
                ("MX", "array", "ulong", None),
                ("TAU", "array", "ulong", None),
                ("TP", "array", "ulong", None),
                ("FL", "array", "long", None),
                ("FT", "array", "ulong", None),
                ("nwalkers", "scalar", "uint", "I"),
            ]
            kern = _metal.MetalKernel(msl, "kern_sbml_ev", sig)
            ft_arr = np.ascontiguousarray(self.FT, dtype=U64) if self.FT.size else np.zeros((1,), dtype=U64)
            dFT = _metal.to_device(ft_arr)
            self.k = (be, kern, dFT)
            _CACHE[key] = self.k
            return
        key = (be.name, self.m.scale_bits, self.src, self.m.K.tobytes(), self.FT.tobytes())
        if key in _CACHE:
            self.k = _CACHE[key]; return
        w = self._walker(be.device_function(_nlog))
        spec = KernelSpec(
            "kern", be.device_function(w), scalars={}, tables=[("FT", self.FT)],
            arrays={"X": (I32, self.m.ns), "S": (U64, None), "EV": (I64, None), "MX": (U64, None),
                    "TAU": (F64, None), "TP": (F64, None), "FL": (I64, None)},
            subs={"i": None, "s": "S", "tau": "TAU"},
            writeback=[("set", "S", 0), ("add", "EV", 1), ("max", "MX", 2), ("set", "TP", 3), ("set", "FL", 4)],
            constants={k: v for k, v in w.__ezg_env__.items() if k != "walker"}, module_globals=dict(cg.__dict__))
        self.k = (be, be.build(GpuKernelSpec(key, None, be.finish_spec(spec))))
        _CACHE[key] = self.k

    def _walker(self, nlog):
        env = dict(cg.make_walker(self.m, nlog=nlog).__ezg_env__)
        exec(self.src, env)
        fn = env["walker"]
        fn.__ezg_src__ = self.src
        fn.__ezg_env__ = {k: v for k, v in env.items() if k != "walker"}
        return fn

    def _launch(self, X, S, EV, MX, TAU, TP, FL):
        if self.device == "cpu":
            self.k(X, S, EV, MX, TAU, TP, FL, self.FT)
            return X, S, EV, MX, TP, FL
        if len(self.k) == 3:
            from .. import _metal
            _be, kern, dFT = self.k
            n = len(X)
            dX = _metal.to_device(np.ascontiguousarray(X, dtype=I32))
            dS = _metal.to_device(np.ascontiguousarray(S, dtype=U64))
            dEV = _metal.to_device(np.ascontiguousarray(EV, dtype=I64))
            dMX = _metal.to_device(np.ascontiguousarray(MX, dtype=U64))
            dTAU = _metal.to_device(np.ascontiguousarray(TAU, dtype=F64).view(U64))
            dTP = _metal.to_device(np.ascontiguousarray(TP, dtype=F64).view(U64))
            dFL = _metal.to_device(np.ascontiguousarray(FL, dtype=I64))
            kern[(n + self.tpb - 1) // self.tpb, self.tpb](dX, dS, dEV, dMX, dTAU, dTP, dFL, dFT, int(n))
            _metal.synchronize()
            return (dX.take_host(), dS.take_host(), dEV.take_host(), dMX.take_host(),
                    dTP.take_host().view(F64), dFL.take_host())
        be, pair = self.k
        n = len(X)
        d = {"X": be.to_device(X), "S": be.to_device(S), "EV": be.to_device(EV), "MX": be.to_device(MX),
             "TAU": be.to_device(TAU), "TP": be.to_device(TP), "FL": be.to_device(FL)}
        pair.launch_walk((n + self.tpb - 1) // self.tpb, self.tpb, d, {"nwalkers": n})
        be.synchronize()
        return tuple(d[a].copy_to_host() for a in ("X", "S", "EV", "MX", "TP", "FL"))

    def segment(self, X, seed, tau, t0=0.0):
        """Every walker of X (n, S) for time tau with its state events, starting at model time t0 (the time an event
        assignment reads, if it uses time). Returns {"X", "events", "max_total", "seconds", "stops" (events fired
        per walker)}."""
        _inputs.segment_args(X, self.m.ns, tau)   # sweep 1 Dec F1: tau NaN hung, 3 columns / -50 / 0.7 accepted
        X = np.ascontiguousarray(X, dtype=I32).copy()
        n = len(X)
        if n == 0:
            return {"X": X, "events": np.zeros(0, I64), "max_total": np.zeros(0, U64),
                    "seconds": 0.0, "stops": np.zeros(0, I64), "init_seconds": 0.0}
        if self.device != "cpu" and len(self.k) == 3:
            from .. import _metal
            _be, kern, dFT = self.k
            dX = _metal.to_device(X)
            dS = _metal.to_device(seeds_for(n, seed))
            dEV = _metal.device_array(n, I64)
            dMX = _metal.device_array(n, U64)
            dTAU = _metal.to_device(np.full(n, float(tau), F64).view(U64))
            dTP = _metal.device_array(n, U64)
            dFL = _metal.device_array(n, I64)
            Xv = dX._mapped_view()
            EVv = dEV._mapped_view()
            TAUv = dTAU._mapped_view().view(F64)
            TPv = dTP._mapped_view().view(F64)
            FLv = dFL._mapped_view()
            stops = np.zeros(n, I64)
            blocks = (n + self.tpb - 1) // self.tpb
            sec = 0.0
            while True:
                t0 = time.perf_counter()
                kern[blocks, self.tpb](dX, dS, dEV, dMX, dTAU, dTP, dFL, dFT, int(n))
                _metal.synchronize()
                sec += time.perf_counter() - t0
                hit = np.nonzero(FLv)[0]
                if (EVv < 0).any() or len(hit) == 0:
                    break
                for e, ev in enumerate(self.sm.state_events):        # in document order
                    rows = hit[(FLv[hit] >> e) & 1 == 1]
                    if len(rows):
                        sub = Xv[rows].copy()
                        self.sm.apply(ev, sub)
                        Xv[rows] = sub
                stops[hit] += 1
                left = TAUv[hit] - TPv[hit]
                TAUv[:] = 0.0
                TAUv[hit] = left
                FLv[:] = 0
            return {"X": dX.take_host(), "events": dEV.take_host(), "max_total": dMX.take_host(),
                    "seconds": sec, "stops": stops, "init_seconds": 0.0}
        S = seeds_for(n, seed); EV = np.zeros(n, I64); MX = np.zeros(n, U64)
        TAU = np.full(n, float(tau), F64); TP = np.zeros(n, F64); FL = np.zeros(n, I64)
        EL = np.zeros(n, F64)                                   # time each walker has run in this segment
        stops = np.zeros(n, I64)
        sec = 0.0
        while True:
            t0_ = time.perf_counter()
            X, S, EV, MX, TP, FL = self._launch(X, S, EV, MX, TAU, TP, FL)
            sec += time.perf_counter() - t0_
            hit = np.nonzero(FL)[0]
            if (EV < 0).any() or len(hit) == 0:
                break
            EL[hit] += TP[hit]
            for e, ev in enumerate(self.sm.state_events):        # in document order
                rows = hit[(FL[hit] >> e) & 1 == 1]
                if len(rows):
                    sub = X[rows]
                    self.sm.apply(ev, sub, float(t0) + EL[rows])
                    X[rows] = sub
            stops[hit] += 1
            left = TAU[hit] - TP[hit]
            TAU[:] = 0.0
            TAU[hit] = left
            FL[:] = 0
        return {"X": X, "events": EV, "max_total": MX, "seconds": sec, "stops": stops, "init_seconds": 0.0}
