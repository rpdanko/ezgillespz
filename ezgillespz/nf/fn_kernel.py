"""
Functional rate laws for the network-free kernel (lazy_model): BioNetGen's global functions of observables and
parameters, with TotalRate; the code the kernels compile in for them; the host's evaluation of the same numbers.

How a functional rule fires
  - The observables the functions read are extra columns of the pattern-count table (one per observable: its weight
    on each species, from the engine), so every walker's pattern sums M hold their current values and the event
    update keeps them current exactly as it does the rules' pattern sums.
  - A rule's rate is f x (its count) / g as for a rate constant (BioNetGen: the function takes the place of the
    constant), or, with TotalRate, f itself whenever the rule has at least one match (BioNetGen's RateLaw.pm: the rate
    law gives the total rate; NFsim and RuleMonkey read it so; BioNetGen's networks ignore the keyword).
  - In fixed point: rate = round(count x f x 2^bits / g), computed in double precision from the exact count; the other
    rules keep their exact integer constants. A value that is negative or undefined gives rate 0 (as RuleMonkey; NFsim
    stops); a rate at or above 2^60 stops the walker with the overflow flag (the caller lowers the scale), so an
    unbounded function never wraps.
  - When an event changes an observable column, every rule whose function reads it is recomputed (o_ptr/o_rule), as
    the rules whose patterns it changed are (p_rule).
  - The evaluator is generated per model from the function expressions and uses dmath's elementary functions; the
    GPU kernels that contain it are compiled without fused multiply-add and without link-time optimisation
    (_cuda.kernel_nofma; under LTO the linker generates the final code and puts FMA back), so the CPU and the GPU
    compute the same bits and give the same trajectories.

MM, Sat and Hill (BioNetGen's old rate laws) are the same kind of law, read on the rule's own pattern sums (_special).
Not here: local functions (stage 4), time(), TFUN.
"""
import math
import numpy as np
from .. import bng_expr
from . import dmath

I32 = np.int32
FLIM60 = float(1 << 60)

# BioNetGen's built-in functions -> the dmath (or exact math) function the kernels call
_CALL = {"exp": "dexp", "ln": "dlog", "log": "dlog", "log10": "dlog10", "log2": "dlog2", "sqrt": "dsqrt", "abs": "math.fabs",
         "sin": "dsin", "cos": "dcos", "tan": "dtan", "asin": "dasin", "acos": "dacos", "atan": "datan",
         "sinh": "dsinh", "cosh": "dcosh", "tanh": "dtanh", "asinh": "dasinh", "acosh": "dacosh", "atanh": "datanh",
         "floor": "dfloor", "ceil": "dceil", "rint": "drint", "sign": "dsign"}
_PY = {"dexp": dmath.dexp, "dlog": dmath.dlog, "dlog10": dmath.dlog10, "dlog2": dmath.dlog2, "dsqrt": dmath.dsqrt,
       "math.fabs": math.fabs, "dsin": dmath.dsin, "dcos": dmath.dcos, "dtan": dmath.dtan, "dasin": dmath.dasin,
       "dacos": dmath.dacos, "datan": dmath.datan, "dsinh": dmath.dsinh, "dcosh": dmath.dcosh, "dtanh": dmath.dtanh,
       "dasinh": dmath.dasinh, "dacosh": dmath.dacosh, "datanh": dmath.datanh, "dfloor": dmath.dfloor,
       "dceil": dmath.dceil, "drint": dmath.drint, "dsign": dmath.dsign}


_HOST_DIV = [None]      # set while building the host's copy: division as IEEE (x / 0 = inf), as in the kernels


def _lit(v):
    v = float(v)
    return "NAN" if v != v else ("INF" if v == math.inf else ("(-INF)" if v == -math.inf else repr(v)))


def _hdiv(x, y):
    with np.errstate(all="ignore"):
        return float(np.float64(x) / np.float64(y))


def _src(a, obsvar, funvar, colvar=None, rxvar=None):
    """Python source of a parsed expression (bng_expr tree) with dmath's functions; obsvar(k), funvar(k), colvar(c)
    name the variables holding observable k, function k and pattern column c; rxvar(n) the rule's n-th reactant
    pattern's count (BioNetGen's reactant_n())."""
    kind = a[0]
    if kind == "col":
        return colvar(a[1])
    if kind == "rx":
        if rxvar is None:
            raise bng_expr.ExprError("reactant_%d() outside a rule's rate law" % a[1])
        return rxvar(a[1])
    if kind == "num":
        v = a[1]
        if v != v:
            return "NAN"
        if v in (math.inf, -math.inf):
            return "INF" if v > 0 else "(-INF)"
        return repr(float(v)) if v >= 0 else "(%r)" % float(v)
    if kind == "obs":
        return obsvar(a[1])
    if kind == "fun":
        return funvar(a[1])
    if kind == "un":
        x = _src(a[2], obsvar, funvar, colvar, rxvar)
        return "(-%s)" % x if a[1] == "-" else "(1.0 if %s == 0.0 else 0.0)" % x
    if kind == "bin":
        op, x, y = a[1], _src(a[2], obsvar, funvar, colvar, rxvar), _src(a[3], obsvar, funvar, colvar, rxvar)
        if op == "/" and _HOST_DIV[0]:
            return "%s(%s, %s)" % (_HOST_DIV[0], x, y)
        if op in "+-*/":
            return "(%s %s %s)" % (x, op, y)
        if op == "^":
            return "dpow(%s, %s)" % (x, y)
        if op == "&&":
            return "(1.0 if (%s != 0.0 and %s != 0.0) else 0.0)" % (x, y)
        if op == "||":
            return "(1.0 if (%s != 0.0 or %s != 0.0) else 0.0)" % (x, y)
        return "(1.0 if %s %s %s else 0.0)" % (x, op, y)
    name, args = a[1], [_src(x, obsvar, funvar, colvar, rxvar) for x in a[2]]
    if name == "if":
        return "(%s if %s != 0.0 else %s)" % (args[1], args[0], args[2])
    if name in ("min", "max"):
        out = args[0]
        for x in args[1:]:
            out = "d%s2(%s, %s)" % (name, out, x)
        return out
    if name in ("sum", "avg"):
        s = "(" + " + ".join(args) + ")"
        return s if name == "sum" else "(%s / %r)" % (s, float(len(args)))
    if name not in _CALL:
        raise bng_expr.ExprError("function %s is not supported in rate laws" % name)
    return "%s(%s)" % (_CALL[name], args[0])


def _cols(a, acc=None, kind="col"):
    """Pattern columns ("col", c) an expression reads directly (kind "rx": the reactant_n() it reads)."""
    acc = set() if acc is None else acc
    if a[0] == kind:
        acc.add(a[1])
    elif a[0] == "un":
        _cols(a[2], acc, kind)
    elif a[0] == "bin":
        _cols(a[2], acc, kind); _cols(a[3], acc, kind)
    elif a[0] == "call":
        for x in a[2]:
            _cols(x, acc, kind)
    return acc


def _special(kind, par, p1, p2):
    """BioNetGen's old rate laws as factors on the rule's count, read on its own pattern sums S = M[p1] (first reactant)
    and E = M[p2] (second), as for a network's species counts (the formulas net_bench checked against bngsim):
      Sat(k, K1[, K2]): k / ((K1 + S)(K2 + E)); Hill(V, Kh, h): V S^(h-1) / (Kh^h + S^h);
      MM(kcat, Km): kcat Sf / ((Km + Sf) S), Sf = ((S - Km - E) + sqrt((S - Km - E)^2 + 4 Km S)) / 2, the free substrate.
    They agree with BioNetGen's networks where each reactant pattern matches one species (BioNetGen evaluates them per
    pair of species; a network-free engine has only the sums: RuleMonkey's docs, MM)."""
    num = lambda v: ("num", float(v))
    S = ("col", p1)
    E = ("col", p2) if p2 >= 0 else None
    if kind == "Sat" and 2 <= len(par) <= (3 if E is not None else 2):
        den = ("bin", "+", num(par[1]), S)
        if len(par) == 3:
            den = ("bin", "*", den, ("bin", "+", num(par[2]), E))
        return ("bin", "/", num(par[0]), den)
    if kind == "Hill" and len(par) == 3:
        V, Kh, h = par
        return ("bin", "/", ("bin", "*", num(V), ("bin", "^", S, num(h - 1.0))), ("bin", "+", num(Kh ** h), ("bin", "^", S, num(h))))
    if kind == "MM" and len(par) == 2 and E is not None:
        kcat, Km = par
        d = ("bin", "-", ("bin", "-", S, num(Km)), E)
        Sf = ("bin", "*", num(0.5), ("bin", "+", d, ("call", "sqrt", [("bin", "+", ("bin", "*", d, d), ("bin", "*", num(4.0 * Km), S))])))
        return ("bin", "/", ("bin", "*", num(kcat), Sf), ("bin", "*", ("bin", "+", num(Km), Sf), S))
    raise bng_expr.ExprError("rate law %s%s is not supported" % (kind, tuple(par)))


class FnLaws:
    """The functional rate laws of a model's kept rules.

    model: rbengine.Model; env: parameter values; keep: engine rule of each kernel rule; obs_first: the first pattern
    column free for observables (the rules' columns come first); p1, p2: each kernel rule's pattern columns."""

    def __init__(self, model, env, keep, obs_first, p1=None, p2=None):
        self.model, self.env = model, env
        obs_names = [o[0] for o in model.observables]
        fnames = list(model.functions)
        self.fnames = fnames
        trees, busy = {}, set()

        def tree(fn):
            if fn in trees:
                return trees[fn]
            if fn in busy:
                raise bng_expr.ExprError("function %s refers to itself" % fn)
            busy.add(fn)
            f = model.functions[fn]
            if f["args"]:
                raise bng_expr.ExprError("local function %s (arguments %s): not supported yet" % (fn, f["args"]))

            def resolve(name, called):
                if name.startswith("reactant_") and name[9:].isdigit():   # the rule's N-th reactant pattern's count
                    return ("rx", int(name[9:]))
                if name in fnames:
                    tree(name)
                    return ("fun", fnames.index(name))
                if name in obs_names:
                    return ("obs", obs_names.index(name))
                if name in env:
                    return ("num", float(env[name]))
                if name in ("time", "t"):
                    raise bng_expr.ExprError("time-dependent rate laws (time()) are not supported")
                return None
            t = bng_expr.parse(f["expr"], resolve)
            busy.discard(fn)
            trees[fn] = t
            return t

        def deps(root):
            order, seen = [], set()

            def visit(name):
                if name in seen:
                    return
                seen.add(name)
                for k in bng_expr.refs(trees[name], "fun"):
                    visit(fnames[k])
                order.append(name)
            for k in bng_expr.refs(root, "fun"):
                visit(fnames[k])
            return order

        self.laws = []                  # per rate law: (root expression, functions in evaluation order, observables, columns)
        self.rules = []                 # (kernel rule, rate law, TotalRate)
        law_of = {}
        for kr, er in enumerate(keep):
            rl = model.rules[er].ratelaw
            kind = rl["type"]
            if kind == "Ele":
                continue
            if kind == "Function":
                if rl["args"]:
                    raise bng_expr.ExprError("rule %s: local function rate law: not supported yet" % model.rules[er].name)
                tree(rl["name"])
                key = ("f", rl["name"])
                root = ("fun", fnames.index(rl["name"]))
            elif kind in ("MM", "Sat", "Hill"):
                if rl["totalrate"]:
                    raise bng_expr.ExprError("rule %s: TotalRate with %s" % (model.rules[er].name, kind))
                par = [float(bng_expr.parse(str(v), lambda name, called: ("num", float(env[name])) if name in env else None)[1]) for v in rl["constants"]]
                key = ("s", kr)
                root = _special(kind, par, int(p1[kr]), int(p2[kr]) if p2 is not None else -1)
            else:
                raise bng_expr.ExprError("rule %s: rate law %s is not supported" % (model.rules[er].name, kind))
            order = deps(root)
            rx = set(_cols(root, kind="rx"))
            for n in order:
                rx |= _cols(trees[n], kind="rx")
            pc = {1: int(p1[kr]), 2: int(p2[kr]) if p2 is not None else -1}
            if rx:                                     # reactant_n(): a law of its own per rule (the rule's columns)
                if any(n not in pc or pc[n] < 0 for n in rx):
                    raise bng_expr.ExprError("rule %s: reactant_n() beyond its reactant patterns" % model.rules[er].name)
                key = key + (kr,)
            if key not in law_of:
                obs = set(bng_expr.refs(root, "obs"))
                for n in order:
                    obs |= bng_expr.refs(trees[n], "obs")
                cols = set(_cols(root)) | {pc[n] for n in rx}
                law_of[key] = len(self.laws)
                self.laws.append((root, order, sorted(obs), sorted(cols), {n: pc[n] for n in rx}))
            self.rules.append((kr, law_of[key], bool(rl["totalrate"])))
        self.trees = trees
        self.obs = sorted(set().union(*[set(l[2]) for l in self.laws])) if self.laws else []
        self.col = {o: obs_first + j for j, o in enumerate(self.obs)}           # observable -> pattern column
        R = len(keep)
        self.r_fn = np.full(R, -1, I32)                                         # (rate law << 1) | TotalRate, or -1
        for kr, q, tr in self.rules:
            self.r_fn[kr] = (q << 1) | int(tr)

    def extend(self, R):
        """Kernel rules added after the start (local rate laws' classes) have no functional rate law."""
        if len(self.r_fn) < R:
            self.r_fn = np.concatenate([self.r_fn, np.full(R - len(self.r_fn), -1, I32)])

    @property
    def n_obs(self):
        return len(self.obs)

    def tables(self, P, g, p1=None, p2=None):
        """(r_fn, r_g, o_ptr, o_rule): per rule its rate law (or -1) and its g (float); per pattern column the rules to
        recompute when it changes, besides the one p_rule names: those whose function reads it, and, where kernel rules
        share a column (a local rate law's classes: one column of a pattern serves every class of the other), the
        others that use it."""
        dep = [set() for _ in range(P)]
        for kr, q, tr in self.rules:
            for o in self.laws[q][2]:
                dep[self.col[o]].add(kr)
        if p1 is not None:
            from . import rule_kernel as rk
            pr = rk.pattern_rules(p1, p2, P)
            for r in range(len(p1)):
                for c in (int(p1[r]), int(p2[r])):
                    if c >= 0 and pr[c] != r:
                        dep[c].add(r)
        o_ptr = np.zeros(P + 1, I32)
        o_ptr[1:] = np.cumsum([len(d) for d in dep])
        o_rule = np.array([r for d in dep for r in sorted(d)] or [0], I32)
        return (np.ascontiguousarray(self.r_fn), np.ascontiguousarray(np.asarray(g, np.float64)), o_ptr, o_rule)

    # ---- host side: the same numbers as the kernels
    def _env(self):
        env = {"math": math, "INF": math.inf, "NAN": math.nan, "np": np, "_hdiv": _hdiv}
        for n in dmath.NAMES:
            env[n] = getattr(dmath, n)
        return env

    def value(self, law, colval):
        """Rate law `law`'s value, computed as the kernels do; colval(c) gives pattern column c's sum."""
        root, order, obs, cols, rx = self.laws[law]
        env = self._env()
        ov = lambda o: repr(float(colval(self.col[o])))
        cv = lambda c: repr(float(colval(c)))
        rv = lambda n: repr(float(colval(rx[n])))
        vals = {}
        _HOST_DIV[0] = "_hdiv"
        try:
            for name in order:
                k = self.fnames.index(name)
                vals[k] = eval(_src(self.trees[name], ov, lambda f: _lit(vals[f]), cv, rv), env)
            return eval(_src(root, ov, lambda f: _lit(vals[f]), cv, rv), env)
        except (ValueError, OverflowError, ZeroDivisionError):     # Python's math raises where the kernels give NaN
            return math.nan
        finally:
            _HOST_DIV[0] = None

    def rule_rate(self, kr, count, colval, g):
        """A functional rule's rate (in rate units, not fixed point) at the given count and pattern sums."""
        q = int(self.r_fn[kr])
        if count == 0:                     # no matches: the rule cannot fire (the kernels check this first too)
            return 0.0
        v = self.value(q >> 1, colval)
        if not (v > 0.0):
            return 0.0
        if q & 1:
            return v if count > 0 else 0.0
        return count * v / g

    # ---- kernel side
    def source(self):
        """fnval(q, M, i) (rate law q's value from walker i's pattern sums) and fnrate(q, tr, a, M, i, g, invs) (a
        rule's fixed-point rate as a double, before rounding), as module source (decorated by the caller)."""
        L = ["def fnval_nofma(q, M, i):"]
        for q, (root, order, obs, cols, rx) in enumerate(self.laws):
            L.append("    %s q == %d:" % ("if" if q == 0 else "elif", q))
            for o in obs:
                L.append("        o%d = F(M[U(i), U(%d)])" % (o, self.col[o]))
            for c in cols:
                L.append("        c%d = F(M[U(i), U(%d)])" % (c, c))
            names = (lambda o: "o%d" % o, lambda f: "f%d" % f, lambda c: "c%d" % c, lambda n: "c%d" % rx[n])
            for name in order:
                k = self.fnames.index(name)
                L.append("        f%d = %s" % (k, _src(self.trees[name], *names)))
            L.append("        return %s" % _src(root, *names))
        L.append("    return 0.0")
        L += ["", "",
              "def fnrate(q, tr, a, M, i, g, invs):",
              "    v = fnval_nofma(q, M, i)",
              "    if not (v > 0.0):                 # negative, zero or undefined: the rule does not fire",
              "        return 0.0",
              "    if tr != 0:                        # TotalRate: the value is the rule's whole rate",
              "        if a == UZERO:",
              "            return 0.0",
              "        return v / invs",
              "    if a == UZERO:                     # no matches: the rule cannot fire (whatever the value, even inf)",
              "        return 0.0",
              "    return (F(a) * v) / (g * invs)",
              ""]
        return "\n".join(L)


def module_source(fn, deco):
    """dmath's functions, fnval and fnrate as module text, each wrapped by `deco` (the module's device-function or
    inline-function decorator name)."""
    import inspect
    parts = ["INF = math.inf", "NAN = math.nan", "FLIM60 = %r" % FLIM60]
    for name, val in vars(dmath).items():
        if name.startswith("_") and name.upper() == name and isinstance(val, float):
            parts.append("%s = %r" % (name, val))
    for name in dmath.NAMES:
        parts.append(inspect.getsource(getattr(dmath, name)).replace("_i32(", "np.int32("))
        parts.append("%s = %s(%s)" % (name, deco, name))
    parts.append(fn.source())
    parts.append("fnval_nofma = %s(fnval_nofma)" % deco)
    parts.append("fnrate = %s(fnrate)" % deco)
    if deco == "_D":                    # a GPU module (rule_kernel._MOD_GPU): its kernels, made by _K, contain the evaluator
        parts.append(_K_NOFMA)
    return "\n".join(parts) + "\n"


FN_TABLES = "r_fn, r_g, o_ptr, o_rule"

# Appended to a generated GPU module that holds the evaluator: the module's kernel decorator _K (cuda.jit with the
# module's options: cache, lineinfo, max_registers) is wrapped so that the kernels it makes are compiled without
# link-time optimisation and without fused multiply-add (ezgillespz._cuda.kernel_nofma). The text is part of the module,
# so kernels cached on disk before this (linked with LTO) are not loaded again.
_K_NOFMA = '''
from ezgillespz._cuda import kernel_nofma as _kernel_nofma
_K_lto = _K


def _K(f):                             # this module's kernels contain the functional-rate evaluator (floating point that
    return _kernel_nofma(_K_lto(f))    # has to round as on the CPU): no link-time optimisation, no fused multiply-add
'''


def install_nofma():
    """Compile GPU kernels whose final code NVVM generates (no link-time optimisation) without fused multiply-add
    (ezgillespz._cuda.install_nofma). The kernels that contain the evaluator are compiled so: kernel_nofma, through the
    _K of their generated module (_K_NOFMA)."""
    from .._cuda import install_nofma as install
    install()
