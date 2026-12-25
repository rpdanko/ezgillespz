"""
Reaction networks and the reaction-centred kernels.

NetModel reads a BioNetGen .net file (parameters, species, reactions, groups/observables and functions) and lays
it out as the flat integer arrays every kernel in this package reads. It also chooses the 64-bit fixed-point
scale (set_scale), builds the lookup tables for functional rate laws, and computes exact float64 propensities on
the host for checks.

The reaction-centred kernels are a GPU port of bngsim's exact SSA for large networks: Gillespie's direct method
with a dependency graph (recompute only the reactions a firing affects) and a sum tree over the propensities,
one GPU thread per walker, every walker's counts, propensities and tree in GPU memory. Propensities are exact
64-bit fixed-point integers, so tree updates are exact additions and the reaction choice is exact.
  CpuEngine / GpuEngine     first version (build)
  CpuEngine2 / GpuEngine2   optimised version (build2): presence bitmap, batched tree updates, root in a register

Also here: choose_scale (fixed-point scale from a short CPU pilot), bngsim helpers used as the CPU reference in
the benchmarks, and small utilities (Tee, pick_device, zmax, seeds_for).

Originally the library half of net_bench.py; the benchmark itself is benchmarks/net_bench.py.
"""
import argparse, json, math, os, platform, re, subprocess, sys, time, traceback, warnings
os.environ.setdefault("NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS", "0")
import numpy as np
from . import _inputs
import numba as nb
from ._cuda import cuda
from . import species_kernel as sk
from . import compact_kernel as ck
from . import bng_expr as bx

HERE = os.path.dirname(os.path.abspath(__file__))
U = np.uint64
F = np.float32
T = np.float64
GAMMA, M1, M2 = U(0x9E3779B97F4A7C15), U(0xBF58476D1CE4E5B9), U(0x94D049BB133111EB)
S30, S27, S31, S32, S40 = U(30), U(27), U(31), U(32), U(40)
M32, UZERO, LIMIT = U(0xFFFFFFFF), U(0), U(1 << 62)
HALF, INV24 = F(0.5), F(2.0 ** -24)
OVERFLOW = -(1 << 40)
I64 = np.int64
COUNTOVER, CMAX = sk.COUNTOVER, sk.CMAX              # a count past 2^31 - 1: flag "count" (audit 1 Dec 2026 A2)

# Rate-constant rounding (14 Oct 2026; a trap first found in the RDME engine):
# set_scale runs K = round(k 2^bits), and every kernel then simulates K / 2^bits exactly and identically on GPU and CPU,
# so no identity check can see a constant that the common scale rounds badly (a small k on a model with a large total
# rate: kappa2 / Omega^2 at Omega 800, 2^30 -> +1.66e-4 moved Schlogl fronts by 8-15 x their noise). set_scale now lists
# each constant's relative error (rate_errors) and flags the largest (rate_rounding, as before) above RATE_TOL: a
# RateRoundingWarning, or RateRoundingError with model.rounding = "raise". K and the walkers are unchanged. The same
# tolerance as rule_kernel.RATE_TOL (whose kernels give such a rule its own shift instead). NET_RATE_TOL=off turns it off.
# Flagged, not corrected: the network kernels simulate the rounded constant (docs/KNOWN_ISSUES.md #34).
_tol = os.environ.get("NET_RATE_TOL", "1e-6").strip().lower()
RATE_TOL = float("inf") if _tol in ("off", "inf", "none") else float(_tol)


class RateRoundingWarning(UserWarning):
    """A rate constant is rounded by more than the model's rate_tol on the fixed-point scale (NetModel.set_scale)."""


class RateRoundingError(ArithmeticError):
    """The same, with model.rounding = "raise". Not a ValueError on purpose: the scale searches (choose_scale,
    WeightedEnsemble._set_scale) read a ValueError from set_scale as "this scale is too coarse" and try another."""


# BioNetGen's built-in functions (muParser) that may appear in a parameter expression, by the name the .net uses.
def _bng_if(c, a, b):
    return a if c else b                                 # both branches are evaluated: parameters only, no side effects


_PARAM_FUNCS = {"_exp": math.exp, "_ln": math.log, "_log": math.log, "_log2": math.log2, "_log10": math.log10,
                "_sqrt": math.sqrt, "_abs": abs, "_min": min, "_max": max, "_sign": lambda x: float((x > 0) - (x < 0)),
                "_rint": lambda x: float(np.rint(x)), "_if": _bng_if,
                "_sin": math.sin, "_cos": math.cos, "_tan": math.tan, "_asin": math.asin, "_acos": math.acos,
                "_atan": math.atan, "_sinh": math.sinh, "_cosh": math.cosh, "_tanh": math.tanh,
                "_asinh": math.asinh, "_acosh": math.acosh, "_atanh": math.atanh}
_PARAM_FUNC_NAMES = {k[1:]: k for k in _PARAM_FUNCS}


class _UnsupportedFunction(Exception):
    pass


def _pvalue(a):
    """Value of an unfolded bng_expr tree of numbers, with Python floats and math (no eval: audit 1 Dec 2026 A1)."""
    kind = a[0]
    if kind == "num":
        return a[1]
    if kind == "un":
        x = _pvalue(a[2])
        return -x if a[1] == "-" else (1.0 if x == 0 else 0.0)
    if kind == "bin":
        op, x, y = a[1], _pvalue(a[2]), _pvalue(a[3])
        if op == "+": return x + y
        if op == "-": return x - y
        if op == "*": return x * y
        if op == "/": return x / y
        if op == "^": return x ** y
        if op == "&&": return 1.0 if (x != 0 and y != 0) else 0.0
        if op == "||": return 1.0 if (x != 0 or y != 0) else 0.0
        return 1.0 if {"==": x == y, "!=": x != y, ">": x > y, "<": x < y, ">=": x >= y, "<=": x <= y}[op] else 0.0
    if kind == "call":
        if a[1] not in _PARAM_FUNC_NAMES:
            raise _UnsupportedFunction(a[1])
        return _PARAM_FUNCS[_PARAM_FUNC_NAMES[a[1]]](*[_pvalue(x) for x in a[2]])
    raise ValueError("not a constant expression")


def param_value(expr, lookup):
    """The value of a parameter expression in BioNetGen's grammar (bng_expr), as a finite float.

    lookup(name) gives a parameter's value, or raises NameError (not defined yet). Nothing in the text is run as
    Python: names are resolved only through lookup, calls only to BioNetGen's built-in functions (_PARAM_FUNCS).
    Raises NameError (unknown name), _UnsupportedFunction (another call), ValueError (anything else)."""
    def resolve(nm, called):
        if called:
            raise _UnsupportedFunction(nm)
        try:
            return ("num", float(lookup(nm)))
        except NameError:
            if nm in ("_pi", "_e"):                      # BioNetGen's constants, when no parameter has the name
                return None
            raise

    def call(nm, args):                                  # a call of a name bng_expr does not know
        raise _UnsupportedFunction(nm)
    try:
        v = _pvalue(bx.parse(expr, resolve, call, fold_constants=False))
    except (NameError, _UnsupportedFunction):
        raise
    except bx.ExprError as e:
        raise ValueError("cannot read %r (%s)" % (expr.strip(), e)) from None
    except (ArithmeticError, ValueError, TypeError) as e:
        raise ValueError("cannot evaluate %r (%s: %s)" % (expr.strip(), type(e).__name__, e)) from None
    if isinstance(v, complex) or not math.isfinite(float(v)):
        raise ValueError("%r is not a finite real number (%r)" % (expr.strip(), v))
    return float(v)


# ----------------------------------------------------------------------------- model
SCALE_MIN, SCALE_MAX = -66, 149     # fixed-point scales the float32 clock factor holds (set_scale; sweep 1 Dec K1 / K2)


def _first_repeat(names):
    seen = set()
    for x in names:
        if x in seen:
            return x
        seen.add(x)
    return None


class NetModel:
    """A BioNetGen .net network, laid out for the kernels.

    Rate laws: constants (mass action), and functions of observables as BioNetGen defines them in the
    functions block (the function's value takes the place of the rate constant and multiplies the
    reactant counts). The old Sat and Hill forms are rewritten as such functions. Functions of time are
    not handled.

    For a reaction with a functional rate law, rfun[j] is the index of its rate expression in rate_fn
    (reactions with the same expression share one); rfun[j] is -1 for a constant rate law. Only the
    generated-code and compact kernels evaluate functions.
    """

    def __init__(self, text, name="model", params=None):
        """params: {parameter name: value} replacing the value the file gives that parameter; parameters defined from
        it follow, as if the file had been edited. A name the file does not define, a non-number or a non-finite value
        is an error. self.params: every parameter's value, in the file's order."""
        self.name = name

        bare = "\n".join(l.split("#")[0] for l in text.splitlines())    # a "# begin species" comment is no block

        def block(n):
            m = re.search(r"begin %s\b(.*?)end %s\b" % (n, n), bare, re.S)
            if not m:
                return []
            rows = [l.split("#")[0].strip() for l in m.group(1).strip().splitlines()]
            return [l for l in rows if l]

        env = {"p__pi": math.pi, "p__e": math.e}         # parameter values by "p_" + name

        def lookup(nm):
            try:
                return env["p_" + nm]
            except KeyError:
                raise NameError(nm) from None

        def ev(expr):                                    # BioNetGen's grammar, never Python's eval (audit 1 Dec A1, sweep B7)
            try:
                return param_value(expr, lookup)
            except ValueError as e:
                raise ValueError("%s: %s" % (name, e)) from None
        self._ev = ev
        pending = [l.split(None, 2) for l in block("parameters")]
        _dup = _first_repeat([r[1] for r in pending])     # the later line silently won (audit 1 Dec)
        if _dup is not None:
            raise ValueError("%s: parameter %s is defined twice" % (name, _dup))
        over = {}
        if params:                                       # overrides by name; the text is not edited
            names = [r[1] for r in pending]
            unknown = sorted(set(params) - set(names))
            if unknown:
                raise ValueError("%s: params names %s, not a parameter of this model (it has: %s%s)"
                                 % (name, ", ".join(map(str, unknown)), ", ".join(names[:30]), ", ..." * (len(names) > 30)))
            for nm, v in params.items():
                try:
                    f = float(v)
                except (TypeError, ValueError):
                    f = math.nan
                if isinstance(v, (bool, str)) or not math.isfinite(f):
                    raise ValueError("%s: params[%r] must be a finite number, got %r" % (name, nm, v))
                over[nm] = f
        order = [r[1] for r in pending]
        while pending:                                   # parameters may refer to each other
            left = []
            for row in pending:
                try:
                    env["p_" + row[1]] = over[row[1]] if row[1] in over else ev(row[2])
                except NameError:
                    left.append(row)
                except ValueError as e:
                    raise ValueError("parameter %s: %s" % (row[1], e)) from None
                except _UnsupportedFunction as e:
                    raise ValueError("%s: parameter %s calls %s(), which is not one of BioNetGen's built-in functions "
                                     "the reader evaluates (%s)" % (name, row[1], e.args[0],
                                                                    ", ".join(sorted(_PARAM_FUNC_NAMES)))) from None
            if len(left) == len(pending):
                raise ValueError("cannot evaluate parameters: %s" % [r[1] for r in left][:5])
            pending = left
        self.params = {nm: env["p_" + nm] for nm in order}
        sp = [l.split(None, 2) for l in block("species")]
        self.species = [r[1].lstrip("$") for r in sp]
        _dup = _first_repeat(self.species)
        if _dup is not None:
            raise ValueError("%s: species %s is listed twice" % (name, _dup))
        self.fixed = np.array([r[1].startswith("$") for r in sp], bool)
        self.x0_raw = np.array([ev(r[2]) for r in sp])
        bad = [i for i, v in enumerate(self.x0_raw) if not (math.isfinite(v) and 0 <= np.rint(v) < 1 << 31)]
        if bad:                                          # int32 counts: refuse what they cannot hold, never wrap
            raise ValueError("%s: starting amount of species %s is %r: amounts must be finite, >= 0 and below 2^31 "
                             "(%d species out of range)" % (name, self.species[bad[0]], float(self.x0_raw[bad[0]]), len(bad)))
        self.x0 = np.rint(self.x0_raw).astype(np.int32)
        self.ns = len(sp)
        self.groups = {}
        for l in block("groups"):
            parts = l.split(None, 2)
            w = np.zeros(self.ns)
            for item in (parts[2].split(",") if len(parts) > 2 else []):
                c, _, s = item.rpartition("*")
                if not 1 <= int(s) <= self.ns:            # -1 counted the last species; past the end raised IndexError
                    raise ValueError("%s: group %s: species index %s is not a species (1..%d)" % (name, parts[1], s, self.ns))
                w[int(s) - 1] += float(c) if c else 1.0
            self.groups[parts[1]] = w

        # ---- functions: parsed on first use, so only those a rate law reaches are kept, in dependency order
        fdefs = {}
        for l in block("functions"):
            parts = l.split(None, 2)
            fname, _, fargs = parts[1].partition("(")
            if fargs.rstrip(")").strip():
                raise ValueError("%s: function %s takes arguments; only global functions are handled" % (name, fname))
            fdefs[fname] = parts[2]
        self.obs_w, self.obs_names, self.fun_ast, self.fun_names = [], [], [], []
        obs_index, fun_index, parsing = {}, {}, set()

        def use_obs(key, label, w):
            if key not in obs_index:
                if not np.all(w == np.rint(w)):
                    raise ValueError("%s: observable %s has non-integer weights" % (name, label))
                obs_index[key] = len(self.obs_w); self.obs_w.append(np.rint(w).astype(np.int64)); self.obs_names.append(label)
            return ("obs", obs_index[key])

        def resolve(nm, called):
            if "p_" + nm in env and not called:
                return ("num", env["p_" + nm])
            if nm in self.groups:
                return use_obs(nm, nm, self.groups[nm])
            if nm in fdefs:
                if nm not in fun_index:
                    if nm in parsing:
                        raise ValueError("%s: function %s refers to itself" % (name, nm))
                    parsing.add(nm)
                    ast = bx.parse(fdefs[nm], resolve)
                    parsing.discard(nm)
                    if ast[0] == "num":                      # a constant: inlined at every call, never registered
                        fun_index[nm] = ast
                    else:
                        fun_index[nm] = len(self.fun_ast); self.fun_ast.append(ast); self.fun_names.append(nm)
                k = fun_index[nm]
                return k if isinstance(k, tuple) else ("fun", k)
            if "p_" + nm in env:
                return ("num", env["p_" + nm])
            return None

        def species_obs(s):
            w = np.zeros(self.ns); w[s] = 1.0
            return use_obs(("species", s), self.species[s], w)

        def special(law, rs):
            """The old Sat and Hill rate laws as functions (the value multiplies the reactant counts, as for any function)."""
            kind, par = law[0], [bx.parse(v, resolve) for v in law[1:]]
            if any(p[0] != "num" for p in par) or not rs:
                raise ValueError("%s: cannot read rate law %r" % (name, " ".join(law)))
            if kind == "Sat" and 2 <= len(par) <= len(rs) + 1:          # k / ((K1 + S1)(K2 + S2)...)
                den = None
                for K_, s in zip(par[1:], rs):
                    term = ("bin", "+", K_, species_obs(s))
                    den = term if den is None else ("bin", "*", den, term)
                return bx.fold(("bin", "/", par[0], den))
            if kind == "Hill" and len(par) == 3:                        # Vmax S^(h-1) / (Kh^h + S^h)
                S = species_obs(rs[0]); V, Kh, h = par
                return bx.fold(("bin", "/", ("bin", "*", V, ("bin", "^", S, ("bin", "-", h, ("num", 1.0)))),
                                ("bin", "+", ("bin", "^", Kh, h), ("bin", "^", S, h))))
            if kind == "MM" and len(par) == 2 and len(rs) == 2 and rs[0] != rs[1]:
                # BioNetGen: rate = kcat E Sf / (Km + Sf), Sf the free substrate, 2 Sf = (S - Km - E) + sqrt((S - Km - E)^2 + 4 Km S).
                # Written as a factor on S*E like any function: kcat Sf / ((Km + Sf) S).
                S, E = species_obs(rs[0]), species_obs(rs[1]); kcat, Km = par
                d = ("bin", "-", ("bin", "-", S, Km), E)
                Sf = ("bin", "*", ("num", 0.5), ("bin", "+", d, ("call", "sqrt", [("bin", "+", ("bin", "*", d, d),
                      ("bin", "*", ("bin", "*", ("num", 4.0), Km), S))])))
                return bx.fold(("bin", "/", ("bin", "*", kcat, Sf), ("bin", "*", ("bin", "+", Km, Sf), S)))
            raise ValueError("%s: rate law %r is not supported" % (name, " ".join(law)))

        self.rates, self.reactants, self.products, self.rate_fn, rfun, fn_index = [], [], [], [], [], {}
        vfree = []
        def species_list(field, line, what):
            # BioNetGen's species indices: 1..ns, and 0 for no species (a source or a sink). Anything else was
            # dropped (-1: the reaction fired and changed nothing) or raised a raw IndexError (audit 1 Dec A5).
            out = []
            for v in field.split(","):
                try:
                    i = int(v)
                except ValueError:
                    raise ValueError("%s: reaction %s: %s %r is not a species index" % (name, line, what, v)) from None
                if not 0 <= i <= self.ns:
                    raise ValueError("%s: reaction %s: %s index %d is not a species (species are 1..%d, 0 for none)"
                                     % (name, line, what, i, self.ns))
                if i > 0:
                    out.append(i - 1)
            return out

        for l in block("reactions"):
            _, rs, ps, expr = l.split(None, 3)
            rs_listed = species_list(rs, l.split()[0], "reactant")
            # Two parameter-name conventions of the development engine (its net_bench): a rate that is exactly a
            # parameter named inst_* is an INSTANTANEOUS reaction (fires as soon as enabled), which these kernels do
            # not have - read as a constant it would run complexation at a finite rate, a different model, silently;
            # nv_* is a VOLUME-FREE rate, not rescaled by a growing cell (growth.volume_classes gives it class 0).
            if re.fullmatch(r"inst_\w*", expr.strip()):
                raise ValueError("%s: reaction %s has the rate %s: an instantaneous reaction (inst_*), which the "
                                 "package's kernels do not support; read as a constant it would be a different model "
                                 "(docs/KNOWN_ISSUES.md)" % (name, l.split()[0], expr.strip()))
            vfree.append(bool(re.fullmatch(r"nv_\w*", expr.strip())))
            try:
                ast = ("num", ev(expr))
            except Exception:
                law = expr.split()
                try:
                    ast = special(law, rs_listed) if law[0] in ("Sat", "Hill", "MM", "Arrhenius", "FunctionProduct") else bx.parse(expr, resolve)
                except bx.ExprError as e:
                    raise ValueError("%s: %s" % (name, e)) from None
            if ast[0] == "num":
                self.rates.append(ast[1]); rfun.append(-1)
            else:
                key = repr(ast)
                if key not in fn_index:
                    fn_index[key] = len(self.rate_fn); self.rate_fn.append(ast)
                self.rates.append(0.0); rfun.append(fn_index[key])
            self.reactants.append(sorted(rs_listed))
            self.products.append(sorted(species_list(ps, l.split()[0], "product")))
        self.rates = np.array(self.rates)
        self.volume_free = np.array(vfree, bool)          # rate is a parameter named nv_*: not rescaled with the volume
        self.rfun = np.array(rfun, np.int32)
        self.nr = len(self.rates)
        self.nfn, self.nobs = len(self.rate_fn), len(self.obs_w)
        self.has_functions = self.nfn > 0
        if (self.rates < 0).any() or not np.isfinite(self.rates).all():
            raise ValueError("%s: a rate constant is negative or not finite" % name)
        # which functions and observables each rate expression needs (through functions that call functions),
        # and so which species can change its value
        fun_funs, fun_obs = [], []
        for ast in self.fun_ast:
            ff, oo = set(bx.refs(ast, "fun")), set(bx.refs(ast, "obs"))
            for f in sorted(ff):
                oo |= fun_obs[f]; ff = ff | fun_funs[f]
            fun_funs.append(ff); fun_obs.append(oo)
        self.fn_funs, self.fn_obs, self.fn_species = [], [], []
        for ast in self.rate_fn:
            ff, oo = set(bx.refs(ast, "fun")), set(bx.refs(ast, "obs"))
            for f in sorted(ff):
                oo |= fun_obs[f]; ff = ff | fun_funs[f]
            self.fn_funs.append(sorted(ff)); self.fn_obs.append(sorted(oo))
            self.fn_species.append(sorted({int(s) for o in oo for s in np.nonzero(self.obs_w[o])[0]}))
        # Tables: a rate expression that reads one or two observables is tabulated over their values (see
        # _build_tables), so the kernels look its fixed-point rate up instead of evaluating it.
        self.use_tables, self.table_min, self.table_max = True, 4096, 65536
        self.table2_max = 1 << 20                         # most entries in a table over two observables
        self.obs_hint = np.array([float(self.x0 @ w) for w in self.obs_w])     # largest value seen of each observable
        self._layout()
        self.layout2()

    def _layout(self):
        ns, nr = self.ns, self.nr
        rp, ri, sp, si, sv = [0], [], [0], [], []
        users = [[] for _ in range(ns)]                   # species -> reactions that read it
        changed = []
        for j in range(nr):
            ri += self.reactants[j]; rp.append(len(ri))
            readers = set(self.reactants[j])
            if self.rfun[j] >= 0:                         # a functional rate also reads the species in its observables
                readers |= set(self.fn_species[self.rfun[j]])
            for s in readers:
                users[s].append(j)
            net = {}
            for s in self.reactants[j]: net[s] = net.get(s, 0) - 1
            for s in self.products[j]: net[s] = net.get(s, 0) + 1
            ch = sorted(s for s, d in net.items() if d != 0 and not self.fixed[s])
            changed.append(ch)
            for s in ch:
                si.append(s); sv.append(net[s])
            sp.append(len(si))
        self._dep_src, self._dep = (changed, users), None   # dependency graph: built on first use (dp, di)
        self.rp, self.ri = np.array(rp, np.int32), np.array(ri or [0], np.int32)
        self.sp, self.si, self.sv = np.array(sp, np.int32), np.array(si or [0], np.int32), np.array(sv or [0], np.int32)

    def layout2(self):
        """For the optimised kernel: each species' reactions with the *other* reactant named, so that a
        reaction whose partner is absent can be skipped without touching the walker's memory.
        partner >= 0: the other reactant; -1: no other reactant; -2: the same species twice;
        -3: three or more reactants (computed with the general formula, never skipped)."""
        lists = [[] for _ in range(self.ns)]
        for q, rs in enumerate(self.reactants):
            if len(rs) == 1:
                lists[rs[0]].append((q, -1))
            elif len(rs) == 2 and rs[0] == rs[1]:
                lists[rs[0]].append((q, -2))
            elif len(rs) == 2:
                lists[rs[0]].append((q, rs[1])); lists[rs[1]].append((q, rs[0]))
            elif len(rs) >= 3:                          # -3: use the general formula
                for sp_ in set(rs):
                    lists[sp_].append((q, -3))
        up, uq, upart = [0], [], []
        for s in range(self.ns):
            for q, pt in sorted(lists[s]):
                uq.append(q); upart.append(pt)
            up.append(len(uq))
        self.up, self.uq, self.upart = np.array(up, np.int32), np.array(uq or [0], np.int32), np.array(upart or [0], np.int32)
        self.nwords = (self.ns + 63) // 64

    rate_tol = None                                   # None: RATE_TOL (1e-6); per model: model.rate_tol = 1e-4
    rounding = "warn"                                 # "warn" | "raise" | "ignore" a constant rounded above rate_tol
    subunit = "raise"                                 # "raise" | "up": a positive constant below one unit (set_scale)
    subunit_q = ()                                    # reactions whose constant set_scale rounded up to one unit

    def set_scale(self, bits, rounding=None, subunit=None):
        """Fixed point: propensities are stored in units of 2^-bits events per unit time. K = round(k 2^bits); the
        kernels simulate K / 2^bits exactly. rate_errors: (reaction index, its text, k, K, K / (k 2^bits) - 1) for every
        constant, worst first; rate_rounding the largest |error|. Above rate_tol (RATE_TOL) it is flagged as
        `rounding` (default the model's: "warn") says. K and the walkers do not depend on the flag: a flagged constant
        is documented (docs/KNOWN_ISSUES.md #34), not corrected. rate_rounding covers constant rate laws only;
        functional rates are rounded per state (floor(f 2^bits + 1/2)). A constant at or above 2^62 on this scale
        raises OverflowError (an ArithmeticError, so the scale searches do not read it as "too coarse").

        A positive constant with k 2^bits < 1/2 (K would be 0) raises ValueError, unless `subunit` (default the model's
        own setting, "raise") is "up": its K is then 1 unit, the reaction is listed in subunit_q, and only a thinned
        engine (make_engine(..., thin=True)) runs the model - thinning keeps a firing through K = 1 with probability
        k 2^bits, so the constant is exact to ~1e-19 (ezgillespz.thinning); make_engine refuses thin=False. With every
        K >= 1 at this scale, subunit changes nothing (same K, same tables, same walkers)."""
        mode = self.subunit if subunit is None else subunit
        if mode not in ("raise", "up"):
            raise ValueError("subunit: 'raise' or 'up'")
        if not (SCALE_MIN <= int(bits) <= SCALE_MAX):
            # sweep 1 Dec K1 / K2: the clock divides by float32(tot) * float32(2^-bits). From 2^150 on that factor is 0
            # (every walker ran 0 events, unflagged); below 2^-66 a total near 2^62 passes float32's max and the clock
            # step is 0 (every walker, and prepare(), looped forever). An ArithmeticError, so scale searches stop here.
            raise OverflowError("%s: fixed-point scale 2^%d is outside the kernels' clock range 2^%d .. 2^%d (the rates "
                                "are too small or too large in this time unit): rescale time (multiply every rate "
                                "constant by a power of 10 and divide the times by it)" % (self.name, int(bits),
                                                                                          SCALE_MIN, SCALE_MAX))
        self.scale_bits = int(bits)
        K = np.rint(self.rates * 2.0 ** bits)
        big = np.flatnonzero(K >= 2.0 ** 62)
        if len(big):                                  # was: the uint64 cast below made a constant >= 2^64 zero, silently
            j = int(big[0])
            raise OverflowError("%s: fixed-point scale 2^%d puts the constant of reaction %d (%s), k = %.10g, at or above "
                                "2^62, the kernels' limit on the total rate (and the uint64 constant would wrap at 2^64): "
                                "use a coarser scale (fewer bits)" % (self.name, self.scale_bits, j + 1,
                                                                      self.reaction_text(j), self.rates[j]))
        z0 = [j for j in range(len(K)) if not self.reactants[j] and self.rates[j] > 0]
        # sweep 1 Dec K7: the zero-order constants are a part of the total in every state; constants each < 2^62 whose
        # sum passed 2^64 wrapped unflagged in the unguarded kernels (other sums depend on the state: #35, guard=True)
        if z0 and sum(int(K[j]) for j in z0) >= 1 << 62:
            raise OverflowError("%s: fixed-point scale 2^%d puts the sum of the %d zero-order constants at or above "
                                "2^62, the kernels' limit on the total rate (the sum would wrap at 2^64 unflagged): use "
                                "a coarser scale (fewer bits)" % (self.name, self.scale_bits, len(z0)))
        sub = np.flatnonzero((self.rates > 0) & (K < 1))
        if len(sub) and mode != "up":
            raise ValueError("fixed-point scale 2^%d cannot hold the smallest rate constant (%d constants below one "
                             "unit; set_scale(..., subunit='up') with make_engine(..., thin=True) keeps them exact)"
                             % (bits, len(sub)))
        K[sub] = 1.0                                  # rounded UP to one unit; thinning makes them exact
        self.subunit_q = tuple(int(j) for j in sub)
        self.K = K.astype(np.uint64)                  # zero for reactions with a functional rate law
        self.fscale = float(2.0 ** bits)              # a function's value times this, rounded, is its fixed-point rate
        self._build_tables()
        nz = self.rates > 0
        nz[sub] = False                               # sub-unit constants: listed in subunit_q, run only thinned
        self.rate_rounding = float(np.max(np.abs(K[nz] / 2.0 ** bits / self.rates[nz] - 1.0))) if nz.any() else 0.0
        q = np.flatnonzero(nz)
        e = K[q] / 2.0 ** bits / self.rates[q] - 1.0
        self.rate_errors = [(int(j), self.reaction_text(j), float(self.rates[j]), int(K[j]), float(x))
                            for j, x in sorted(zip(q, e), key=lambda t: -abs(t[1]))]
        self.check_rounding(rounding, stacklevel=3)

    def reaction_text(self, j):
        nm = lambda ss: " + ".join(self.species[s] for s in ss) or "0"
        return "%s -> %s" % (nm(self.reactants[j]), nm(self.products[j]))

    def check_rounding(self, rounding=None, stacklevel=2):
        """Flag the worst rounded constant of the current scale if its relative error exceeds rate_tol: warn
        (RateRoundingWarning), raise (RateRoundingError) or ignore, by `rounding` or else the model's own setting."""
        mode = rounding or self.rounding
        if mode not in ("warn", "raise", "ignore"):
            raise ValueError("rounding: 'warn', 'raise' or 'ignore'")
        tol = RATE_TOL if self.rate_tol is None else float(self.rate_tol)
        if mode == "ignore" or not self.rate_rounding > tol:
            return
        j, txt, k, Kj, err = self.rate_errors[0]
        msg = ("%s: fixed-point scale 2^%d rounds the constant of reaction %d (%s), k = %.10g, to %d / 2^%d: relative "
               "error %+.3e (rate_tol %.0e). Every kernel simulates the rounded constant, exactly and identically on GPU "
               "and CPU. A finer scale (less headroom; each bit halves the error) or constants exact in binary avoid it; "
               "the rule-level kernels give such a constant its own shift"
               % (self.name, self.scale_bits, j + 1, txt, k, Kj, self.scale_bits, err, tol))
        if mode == "raise":
            raise RateRoundingError(msg)
        warnings.warn(msg, RateRoundingWarning, stacklevel=stacklevel)

    def _dependencies(self):
        """(dp, di): the reactions whose propensity a firing of j can change (CSR). Built on first use: no kernel reads
        it; fceri_gamma's is 64 M entries (257 MB, 8 s of a 12 s load)."""
        if self._dep is None:
            changed, users = self._dep_src
            dp, di = [0], []
            for j in range(self.nr):
                aff = sorted({q for s in changed[j] for q in users[s]})
                di += aff; dp.append(len(di))
            self._dep = (np.array(dp, np.int32), np.array(di or [0], np.int32))
        return self._dep

    dp = property(lambda self: self._dependencies()[0])
    di = property(lambda self: self._dependencies()[1])
    mean_dependents = property(lambda self: len(self._dependencies()[1]) / max(self.nr, 1) if self.nr else 0.0)
    max_dependents = property(lambda self: int(np.diff(self._dependencies()[0]).max()) if self.nr else 0)

    def tree(self, bshift):
        """Level offsets for a sum tree with 2^bshift children per node. Level 0 holds the propensities."""
        if self.has_functions:
            raise ValueError("the reaction-centred kernels do not handle functional rate laws; use the generated or the compact kernel")
        if self.nr == 0:                              # sweep 1 Dec K3: n stayed 0 and the loop below never ended
            raise ValueError("%s has no reactions: the reaction-centred kernel needs at least one (the compact and "
                             "species-centred kernels return x0)" % self.name)
        B = 1 << bshift
        sizes, n = [self.nr], self.nr
        while True:
            n = (n + B - 1) // B
            sizes.append(n)
            if n == 1:
                break
        off, padded, pos = [], [], 0
        for l, n in enumerate(sizes):
            off.append(pos)
            padded.append(n if l == len(sizes) - 1 else ((n + B - 1) // B) * B)   # pad so every node has B children
            pos += padded[-1]
        self.padded = np.array(padded, np.int64)
        return np.array(off, np.int64), np.array(sizes, np.int64), len(sizes) - 1, pos

    def propensities(self, X):
        """Exact float64 propensities, BioNetGen convention, for checks on the host."""
        X = np.atleast_2d(np.asarray(X, dtype=np.float64)); out = np.empty((len(X), self.nr))
        fv = self.function_values(X) if self.has_functions else None
        for j in range(self.nr):
            a = np.full(len(X), self.rates[j]) if self.rfun[j] < 0 else fv[self.rfun[j]].copy()
            prev, m = -1, 0
            for s in self.reactants[j]:
                m = m + 1 if s == prev else 0
                prev = s
                a = a * np.maximum(X[:, s] - m, 0.0)
            out[:, j] = a
        return out

    def note_states(self, X):
        """Record the largest value each observable takes in these states; the tables are sized from it at the next set_scale."""
        if self.nobs:
            X = np.atleast_2d(np.asarray(X, dtype=np.float64))
            self.obs_hint = np.maximum(self.obs_hint, np.array([float((X @ w).max()) for w in self.obs_w]))

    def set_tables(self, on):
        """Switch the lookup tables on or off (off: every functional rate is evaluated in double precision in the kernel)."""
        self.use_tables = bool(on)
        self._build_tables()

    def _build_tables(self):
        """Lookup tables for rate expressions that read one or two observables.
        ft_obs[k], ft_obs2[k]: the observables expression k is tabulated over (-1: none / no second one);
        ft_len[k], ft_len2[k]: the table's length along each; ft_off[k]: where the table starts in FT.
        One observable:  FT[ft_off[k] + v]                    is the fixed-point rate when the observable equals v.
        Two observables: FT[ft_off[k] + v * ft_len2[k] + v2]  likewise for the pair (v, v2).
        An entry is the expression's value times the scale, rounded; zero if negative or undefined; LIMIT if out of
        range. Values beyond a table are evaluated in the kernel, as are expressions of three or more observables and
        pairs whose table would exceed table2_max entries."""
        nfn = getattr(self, "nfn", 0)
        m1 = max(nfn, 1)
        self.ft_obs = np.full(m1, -1, np.int32); self.ft_off = np.zeros(m1, np.int64); self.ft_len = np.zeros(m1, np.int32)
        self.ft_obs2 = np.full(m1, -1, np.int32); self.ft_len2 = np.zeros(m1, np.int32)
        parts, pos = [], 0

        def length(o, factor, extra, least, most):
            n = least
            while n < factor * self.obs_hint[o] + extra and n < most:
                n *= 2
            return n
        for k in range(nfn):
            oo = self.fn_obs[k]
            if not self.use_tables or len(oo) not in (1, 2):
                continue
            if len(oo) == 1:
                n1, n2 = length(oo[0], 4, 64, self.table_min, self.table_max), 1
            else:
                for factor, extra in ((2.0, 32), (1.25, 8)):               # a generous margin first, a tight one if that is too large
                    n1 = length(oo[0], factor, extra, min(32, self.table_max), self.table_max)
                    n2 = length(oo[1], factor, extra, min(32, self.table_max), self.table_max)
                    if n1 * n2 <= self.table2_max:
                        break
                if n1 * n2 > self.table2_max:
                    continue
            n = n1 * n2
            with np.errstate(all="ignore"):
                obs = [np.zeros(n) for _ in range(self.nobs)]
                obs[oo[0]] = np.repeat(np.arange(n1, dtype=np.float64), n2)
                if len(oo) == 2:
                    obs[oo[1]] = np.tile(np.arange(n2, dtype=np.float64), n1)
                fun = []
                for ast in self.fun_ast:
                    fun.append(np.broadcast_to(np.asarray(bx.evaluate(ast, obs, fun), dtype=np.float64), (n,)))
                v = np.broadcast_to(np.asarray(bx.evaluate(self.rate_fn[k], obs, fun), dtype=np.float64), (n,)) * self.fscale
                t = np.zeros(n, np.uint64)
                ok = (v > 0) & (v < 4.0e18)
                t[ok] = (v[ok] + 0.5).astype(np.uint64)
                t[v >= 4.0e18] = LIMIT
            self.ft_obs[k], self.ft_off[k], self.ft_len[k] = oo[0], pos, n1
            if len(oo) == 2:
                self.ft_obs2[k], self.ft_len2[k] = oo[1], n2
            parts.append(t); pos += n
        self.FT = np.concatenate(parts) if parts else np.zeros(1, np.uint64)

    def function_values(self, X):
        """Value of every functional rate expression for each state (one array per expression); negative or undefined values count as zero."""
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        with np.errstate(all="ignore"):
            obs = [X @ w for w in self.obs_w]
            fun = []
            for ast in self.fun_ast:
                fun.append(np.broadcast_to(np.asarray(bx.evaluate(ast, obs, fun), dtype=np.float64), (len(X),)))
            out = []
            for ast in self.rate_fn:
                v = np.broadcast_to(np.asarray(bx.evaluate(ast, obs, fun), dtype=np.float64), (len(X),))
                out.append(np.where(v > 0, v, 0.0))
        return out

    def rate_code(self, ks, obs_src, det=False):
        """Source lines that compute g<k>, the float64 value of rate expression k, for each k in ks.
        obs_src(o) is the source text for observable o as a float64. det: transcendental functions and powers by
        nf.dmath (bng_expr.source det=True; the kernel's globals must hold nf.dmath.compiled(...))."""
        ks = list(ks)
        need_f = sorted({f for k in ks for f in self.fn_funs[k]})
        need_o = sorted({o for k in ks for o in self.fn_obs[k]})
        lines = ["o%d = %s" % (o, obs_src(o)) for o in need_o]
        pre = []                                          # temporaries w<n>, numbered across the whole block
        for f in need_f:                                  # index order is dependency order
            n0 = len(pre); src = bx.source(self.fun_ast[f], pre, det)
            lines += pre[n0:] + ["f%d = %s" % (f, src)]
        for k in ks:
            n0 = len(pre); src = bx.source(self.rate_fn[k], pre, det)
            lines += pre[n0:] + ["g%d = %s" % (k, src)]
        return lines

    def arrays(self):
        return (self.K, self.rp, self.ri, self.sp, self.si, self.sv, self.dp, self.di)


# ----------------------------------------------------------------------------- kernels
def _prop(i, q, X, K, rp, ri):
    """Propensity of reaction q for walker i: K * x * (x-1) ... as an exact 64-bit integer."""
    a = K[q]
    prev = -1
    m = 0
    for e in range(rp[q], rp[q + 1]):
        s = ri[e]
        if s == prev:
            m += 1
        else:
            m = 0
            prev = s
        x = X[i, s] - m
        if x <= 0:
            return UZERO
        a = a * U(x)
    return a




U1 = U(1)
S6, M63 = 6, 63


def build2(jit, mulhi=None, clz=None):
    """Optimised walker: same algorithm and same random numbers as build(), with three changes.
      1. After a firing, only the reactions of the species that changed are visited, and a reaction whose
         other reactant is absent (now, and before this firing) is skipped on a bitmap test: its rate was
         zero and stays zero.
      2. Tree updates are batched: changes under the same parent node are summed in registers and written once.
      3. The total rate (the tree's root) stays in a register for the whole launch."""

    prop = jit(_prop)
    nlog = jit(sk.make_nlog_clz(clz) if clz is not None else sk._nlog)
    if mulhi is None:
        mulhi = jit(sk._mulhi)

    def init2(i, X, W, P, K, rp, ri, nr, ns, nwords, off, sizes, nlev, bshift):
        for w in range(nwords):
            P[i, w] = UZERO
        for sidx in range(ns):
            if X[i, sidx] > 0:
                P[i, sidx >> S6] |= (U1 << U(sidx & M63))
        for q in range(nr):
            W[i, q] = prop(i, q, X, K, rp, ri)
        nchild = 1 << bshift
        for l in range(nlev):
            for idx in range(sizes[l], ((sizes[l] + nchild - 1) >> bshift) << bshift):
                W[i, off[l] + idx] = UZERO
        for l in range(1, nlev + 1):
            for g in range(sizes[l]):
                acc = UZERO
                base = off[l - 1] + (g << bshift)
                for c in range(nchild):
                    acc += W[i, base + c]
                W[i, off[l] + g] = acc

    def push2(i, W, off, nlev, bshift, p2, a2, p3, a3):
        W[i, off[2] + p2] += a2
        if nlev >= 4:
            n3 = p2 >> bshift
            if n3 != p3:
                if p3 >= 0:
                    W[i, off[3] + p3] += a3
                p3 = n3
                a3 = UZERO
            a3 += a2
        return p3, a3
    push2 = jit(push2)

    def push1(i, W, off, nlev, bshift, p1, a1, p2, a2, p3, a3):
        W[i, off[1] + p1] += a1
        if nlev >= 3:
            n2 = p1 >> bshift
            if n2 != p2:
                if p2 >= 0:
                    p3, a3 = push2(i, W, off, nlev, bshift, p2, a2, p3, a3)
                p2 = n2
                a2 = UZERO
            a2 += a1
        return p2, a2, p3, a3
    push1 = jit(push1)

    def walk2(i, X, W, P, s, tau, CNT, do_count, K, rp, ri, sp, si, sv, up, uq, upart, off, nlev, bshift, invs):
        t = T(0.0)
        ev = 0
        mx = UZERO
        top = off[nlev]
        tot = W[i, top]
        while True:
            if tot == UZERO:
                break
            if tot >= LIMIT:
                ev = OVERFLOW
                break
            if tot > mx:
                mx = tot
            s = s + GAMMA
            z = s
            z = (z ^ (z >> S30)) * M1
            z = (z ^ (z >> S27)) * M2
            z1 = z ^ (z >> S31)
            t = t + T(nlog(z1 >> S40) / (F(tot) * invs))
            if t > tau:
                break
            s = s + GAMMA
            z = s
            z = (z ^ (z >> S30)) * M1
            z = (z ^ (z >> S27)) * M2
            z2 = z ^ (z >> S31)
            r = mulhi(z2, tot)
            g = 0
            l = nlev
            while l > 0:
                base = off[l - 1] + (g << bshift)
                c = 0
                v = W[i, base]
                while r >= v:
                    r -= v
                    c += 1
                    v = W[i, base + c]
                g = (g << bshift) + c
                l -= 1
            j = g
            # fire; keep the presence bitmap current; remember species that just ran out. Two registers hold them;
            # when a firing empties more than two (ng > 2), the partner-absent skip below is turned off for this
            # firing - skipping is only a shortcut (the rate it would write is zero), so this changes no walker
            # except those that used to keep a stale positive rate (adversarial review 16 Nov 2026).
            g0 = -1
            g1 = -1
            ng = 0
            cbad = 0
            for p in range(sp[j], sp[j + 1]):
                sidx = si[p]
                before = X[i, sidx]
                after = I64(before) + I64(sv[p])
                if after > CMAX:                         # store 2^31 - 1, flag COUNTOVER, stop (audit 1 Dec 2026 A2)
                    cbad = 1
                    after = CMAX
                X[i, sidx] = after
                if (before == 0) != (after == 0):
                    P[i, sidx >> S6] ^= (U1 << U(sidx & M63))
                    if after == 0:
                        if ng == 0:
                            g0 = sidx
                        else:
                            g1 = sidx
                        ng += 1
            if cbad != 0:
                ev = COUNTOVER
                tot = UZERO
                break
            # refresh the reactions of each changed species, skipping those whose partner is absent
            p1 = -1
            a1 = UZERO
            p2 = -1
            a2 = UZERO
            p3 = -1
            a3 = UZERO
            droot = UZERO
            for p in range(sp[j], sp[j + 1]):
                sidx = si[p]
                xs = X[i, sidx]
                for e in range(up[sidx], up[sidx + 1]):
                    pt = upart[e]
                    if pt >= 0:
                        if ((P[i, pt >> S6] >> U(pt & M63)) & U1) == UZERO:
                            if pt != g0 and pt != g1 and ng <= 2:
                                continue                      # partner absent before and after: rate stays zero
                            a = UZERO
                        elif xs <= 0:
                            a = UZERO
                        else:
                            a = K[uq[e]] * U(xs) * U(X[i, pt])
                    elif pt == -1:
                        a = K[uq[e]] * U(xs) if xs > 0 else UZERO
                    elif pt == -2:
                        a = K[uq[e]] * U(xs) * U(xs - 1) if xs > 1 else UZERO
                    else:
                        a = prop(i, uq[e], X, K, rp, ri)
                    q = uq[e]
                    old = W[i, q]
                    if a != old:
                        d = a - old
                        W[i, q] = a
                        droot += d
                        if nlev >= 2:
                            n1 = q >> bshift
                            if n1 != p1:
                                if p1 >= 0:
                                    p2, a2, p3, a3 = push1(i, W, off, nlev, bshift, p1, a1, p2, a2, p3, a3)
                                p1 = n1
                                a1 = UZERO
                            a1 += d
            if p1 >= 0:
                p2, a2, p3, a3 = push1(i, W, off, nlev, bshift, p1, a1, p2, a2, p3, a3)
            if p2 >= 0:
                p3, a3 = push2(i, W, off, nlev, bshift, p2, a2, p3, a3)
            if p3 >= 0:
                W[i, off[3] + p3] += a3
            tot += droot
            if do_count != 0:
                CNT[i, j] += 1
            ev += 1
        W[i, top] = tot
        return s, ev, mx

    return jit(init2), jit(walk2)


_COMPILED = {}






def cpu_kernels2(unsigned=True):
    key = ("cpu2", bool(unsigned))
    if key not in _COMPILED:
        build = sk.unsigned_builder(globals(), "build2")[0] if unsigned else build2
        init2, walk2 = build(nb.njit(error_model="numpy"), mulhi=sk.cpu_intrinsics()[1])

        @nb.njit(parallel=True, error_model="numpy")
        def run_init(X, W, P, K, rp, ri, nr, ns, nwords, off, sizes, nlev, bshift):
            for i in nb.prange(X.shape[0]):
                init2(i, X, W, P, K, rp, ri, nr, ns, nwords, off, sizes, nlev, bshift)

        @nb.njit(parallel=True, error_model="numpy")
        def run_walk(X, W, P, S, EV, MX, tau, CNT, do_count, K, rp, ri, sp, si, sv, up, uq, upart, off, nlev, bshift, invs):
            for i in nb.prange(X.shape[0]):
                s, ev, mx = walk2(i, X, W, P, S[i], tau, CNT, do_count, K, rp, ri, sp, si, sv, up, uq, upart, off, nlev, bshift, invs)
                S[i] = s
                EV[i] += ev
                if mx > MX[i]:
                    MX[i] = mx
        _COMPILED[key] = (run_init, run_walk)
    return _COMPILED[key]


class CpuEngine2:
    """The optimised kernel on CPU."""

    def __init__(self, model, bshift=6, unsigned=True):
        """unsigned: unsigned array indices (identical walkers, faster; species_kernel.unsigned_builder)."""
        self.m, self.bshift = model, bshift
        self.unsigned = bool(unsigned)
        self.off, self.sizes, self.nlev, self.nnodes = model.tree(bshift)
        if self.nlev > 4:
            raise ValueError("tree too deep for the batched kernel; use more children per node")
        self._init, self._walk = cpu_kernels2(self.unsigned)

    def rebuild(self, X):
        m = self.m
        W = np.empty((len(X), self.nnodes), np.uint64); P = np.empty((len(X), m.nwords), np.uint64)
        self._init(X, W, P, m.K, m.rp, m.ri, m.nr, m.ns, m.nwords, self.off, self.sizes, self.nlev, self.bshift)
        return W, P

    def segment(self, X, seed, tau, chunks=1, count=False):
        """Run every row of X (n, ns) for time tau; returns the dict ezgillespz.make_engine describes (check out["flag"]).
        seed picks the random numbers of every walker: the same seed, X and tau give the same walkers. In a loop of
        segments use a new seed for each call (seed + step): reusing one replays the same numbers every step and
        gives the wrong law, with no error (audit 1 Dec A4)."""
        _inputs.segment_args(X, self.m.ns, tau, chunks)
        m = self.m
        X = np.ascontiguousarray(X, dtype=np.int32).copy(); n = len(X)
        S = seeds_for(n, seed); EV = np.zeros(n, np.int64); MX = np.zeros(n, np.uint64)
        CNT = np.zeros((n, m.nr) if count else (1, 1), np.int32)
        t0 = time.perf_counter()
        W, P = self.rebuild(X)
        t_init = time.perf_counter() - t0
        t0 = time.perf_counter()
        with sk.parallel_chunks(n):
            for _ in range(chunks):
                self._walk(X, W, P, S, EV, MX, tau / chunks, CNT, int(count), m.K, m.rp, m.ri, m.sp, m.si, m.sv, m.up, m.uq,
                           m.upart, self.off, self.nlev, self.bshift, F(2.0 ** -m.scale_bits))
        dt = time.perf_counter() - t0
        W2, P2 = self.rebuild(X)
        ok = EV >= 0                                     # a flagged walker stopped mid-way (audit 1 Dec 2026 A2)
        return {"X": X, "W": W, "events": EV, "max_total": MX, "counts": CNT, "seconds": dt, "init_seconds": t_init,
                "consistent": bool((W[ok] == W2[ok]).all() and (P[ok] == P2[ok]).all()), "flag": sk.flag_of(EV)}


def _build_rc_bm_tables(model, nwords32, use_u16_uq):
    """Build 2-level 32-bit-word bitmap-indexed partner tables for GpuEngine2.

    Separates non-partner edges (pt < 0) from partner edges (pt >= 0) and indexes partner
    edges by (species, 32-species word) with 32-bit bitmasks so dead partners (X[pt] == 0)
    are skipped in O(active_partners) via hardware ctz + popcount.
    """
    ns = int(model.ns)
    nsum = (nwords32 + 31) // 32
    q_dtype = np.uint16 if use_u16_uq else np.int32

    un_ptr = np.empty(ns + 1, dtype=np.int32)
    un_pt_list = []
    un_q_list = []

    s_wmask = np.zeros(ns * nsum, dtype=np.uint32)
    wb_base = np.zeros(ns * nsum, dtype=np.uint32)
    wb_smask = []
    wb_info = []
    bm_q_list = []
    dup_ptr_list = [0]
    dup_q_list = []

    up = model.up
    uq = model.uq
    upart = model.upart

    for s in range(ns):
        un_ptr[s] = len(un_q_list)
        e0, e1 = int(up[s]), int(up[s + 1])
        by_w = {}
        for e in range(e0, e1):
            pt = int(upart[e])
            q = int(uq[e])
            if pt < 0:
                un_pt_list.append(pt)
                un_q_list.append(q)
            else:
                w = pt >> 5
                b = pt & 31
                wd = by_w.get(w)
                if wd is None:
                    by_w[w] = {b: [q]}
                else:
                    ql = wd.get(b)
                    if ql is None:
                        wd[b] = [q]
                    else:
                        ql.append(q)
        for ws in range(nsum):
            wb_base[s * nsum + ws] = len(wb_smask)
            w_lo = ws << 5
            w_hi = min(w_lo + 32, nwords32)
            wm = 0
            for w in range(w_lo, w_hi):
                wd = by_w.get(w)
                if wd is None:
                    continue
                wm |= (1 << (w - w_lo))
                smask = 0
                has_dup = False
                bits_sorted = sorted(wd.keys())
                for b in bits_sorted:
                    smask |= (1 << b)
                    if len(wd[b]) > 1:
                        has_dup = True
                wb_smask.append(smask)
                if not has_dup:
                    e_lo = len(bm_q_list)
                    for b in bits_sorted:
                        bm_q_list.append(wd[b][0])
                    wb_info.append(e_lo)
                else:
                    d_lo = len(dup_ptr_list) - 1
                    for b in bits_sorted:
                        dup_q_list.extend(wd[b])
                        dup_ptr_list.append(len(dup_q_list))
                    wb_info.append(0x80000000 | d_lo)
            s_wmask[s * nsum + ws] = wm
    un_ptr[ns] = len(un_q_list)

    wb_tbl = np.empty((max(len(wb_smask), 1), 2), dtype=np.uint32)
    if wb_smask:
        wb_tbl[:, 0] = np.asarray(wb_smask, dtype=np.uint32)
        wb_tbl[:, 1] = np.asarray(wb_info, dtype=np.uint32)
    else:
        wb_tbl.fill(0)

    z_rx = [q for q, rs in enumerate(model.reactants) if len(rs) == 0]
    out = {
        "nsum": nsum,
        "has_dup": len(dup_q_list) > 0,
        "n_zrx": len(z_rx),
        "z_rx": np.asarray(z_rx if z_rx else [0], dtype=q_dtype),
        "un_ptr": un_ptr,
        "un_pt": np.asarray(un_pt_list if un_pt_list else [0], dtype=np.int16),
        "un_q": np.asarray(un_q_list if un_q_list else [0], dtype=q_dtype),
        "s_wmask": s_wmask,
        "wb_base": wb_base,
        "wb_tbl": wb_tbl,
        "bm_q": np.asarray(bm_q_list if bm_q_list else [0], dtype=q_dtype),
        "dup_ptr": np.asarray(dup_ptr_list, dtype=np.uint32),
        "dup_q": np.asarray(dup_q_list if dup_q_list else [0], dtype=q_dtype),
    }
    return out


def _emit_metal_rc_msl(model, bshift, off, sizes, nlev, nnodes, tpb):
    """Emit a Metal-specialized MSL source for GpuEngine2 (init2 + walk2).

    Uses Metal-intrinsic Apple Silicon hardware features with 100.00% bit-identity vs CpuEngine2:
      - Track 8 AGX bit-exact math: 32-bit `_nlog_rawE` + `_u35_to_f32`, `_u64_to_f32_lt62`,
        `clkscale_eff = float32(clkscale * 2^-30 / invs)`, `_f32_clock_ticks`, `(ulong)(uint)` u32mul
      - `[[function_constant(0)]]` for `DO_COUNT` (strips count branch & CNT indexing when False)
      - `setBytes` inline `constant RcScalars&` (zero device buffer overhead)
      - `constant` / `const device` static tables with packed `upq` (`upart|uq`) and `sisv` (`sv|si`)
      - 128B row-aligned `W` (`w_stride`) with `ulong4` vectorized tree descent (4x fewer loads/branches)
      - Bank-conflict-free transposed `threadgroup` SRAM caching:
          * `tgP` for 32-bit presence bitmap when `nwords32 >= 3` (avoiding local-array stack spills)
          * `tgX` / `tgW` for small networks when total SRAM fits comfortably at high occupancy
          * register-cached top tree level when `sizes[nlev - 1] == 2`
    """
    import os
    ns = int(model.ns)
    nr = int(model.nr)
    nwords = int(model.nwords)
    nwords32 = max((ns + 31) // 32, 1)
    nchild = 1 << bshift
    w_stride = ((int(nnodes) + 15) // 16) * 16

    use_agx = os.environ.get("EZG_METAL_RC_AGX", "1") != "0"
    use_pack_upq = os.environ.get("EZG_METAL_RC_PACK_UPQ", "auto").strip().lower()
    use_pack_sisv = os.environ.get("EZG_METAL_RC_PACK", "1") != "0"
    use_vec4 = (os.environ.get("EZG_METAL_RC_VEC4", "1") != "0") and (bshift >= 2)
    use_tgx = os.environ.get("EZG_METAL_RC_TGX", "0") == "1"
    pmode_env = os.environ.get("EZG_METAL_RC_PMODE", "auto").strip().lower()
    tbl_as_env = os.environ.get("EZG_METAL_RC_TBL_AS", "auto").strip().lower()
    tpb_env = os.environ.get("EZG_METAL_RC_TPB", "").strip()
    bm_disp_env = os.environ.get("EZG_METAL_RC_BMDISPATCH", "auto").strip().lower()

    eff_tpb = int(tpb_env) if tpb_env else (min(int(tpb), 64) if ns <= 64 else int(tpb))
    if pmode_env in ("reg32", "tg32", "dev"):
        p_mode = pmode_env
        if p_mode == "tg32" and nwords32 * eff_tpb * 4 > 31744:
            for cand in (128, 64, 32):
                if cand <= eff_tpb and nwords32 * cand * 4 <= 31744:
                    eff_tpb = cand
                    break
            else:
                p_mode = "dev"
    else:
        if nwords32 <= 16:
            p_mode = "reg32"
        else:
            p_mode = "dev"
            for cand in (eff_tpb, 128, 64, 32):
                if cand <= eff_tpb and nwords32 * cand * 4 <= 31744:
                    eff_tpb = cand
                    p_mode = "tg32"
                    break
            else:
                if nwords32 * eff_tpb * 4 <= 31744:
                    p_mode = "tg32"

    # Optional SRAM caching of X for small networks (opt-in via EZG_METAL_RC_TGX=1; off by default: L1 beats tgX)
    tg_bytes_used = (nwords32 * eff_tpb * 4) if p_mode == "tg32" else 0
    cache_x_tg = False
    cache_w_tg = False
    if use_tgx and 16 < ns <= 64:
        need = ns * 4 * eff_tpb
        if tg_bytes_used + need <= 18432:
            cache_x_tg = True
            tg_bytes_used += need

    # Register-cache top level when it has only 2 nodes (e.g. erk_activation: [65,2,1], multisite_phos: [7680,120,2,1])
    reg_top2 = (nlev in (2, 3)) and (int(sizes[nlev - 1]) == 2)
    # Compact internal tree offsets for reg_top2 when nlev == 2 and group 1 has a single reaction (no unused 64-entry L1 pad)
    if reg_top2 and nlev == 2 and int(sizes[0]) == nchild + 1 and use_vec4:
        off_l = [0, ((nr + 3) // 4) * 4, ((nr + 3) // 4) * 4 + 2]
        w_stride = ((off_l[2] + 1 + 15) // 16) * 16
    else:
        off_l = [int(off[l]) for l in range(nlev + 1)]

    use_u32_K = (len(model.K) > 0 and int(model.K.max()) < (1 << 32))
    use_i16_upart = ns <= 32767
    use_u16_uq = nr <= 65535
    use_u16_si = ns <= 65535
    use_i16_sv = (len(model.sv) == 0 or (int(model.sv.min()) >= -32768 and int(model.sv.max()) <= 32767))
    use_u16_ri = ns <= 65535
    if use_pack_upq == "auto":
        # Pack (upart, uq) for small/medium networks where partners are often present;
        # keep separate for huge sparse networks (ns > 512) where 90%+ of edges skip on 2-byte upart alone.
        pack_upq = (ns <= 512) and use_i16_upart and use_u16_uq
    else:
        pack_upq = (use_pack_upq != "0") and use_i16_upart and use_u16_uq
    pack_sisv = use_pack_sisv and use_u16_si and use_i16_sv
    max_up_deg = int(np.diff(model.up).max()) if len(model.up) > 1 else 0
    if bm_disp_env == "auto":
        use_bm_disp = (p_mode in ("reg32", "tg32")) and (3 <= nwords32 <= 128) and (max_up_deg >= 16)
    else:
        use_bm_disp = (bm_disp_env != "0") and (p_mode in ("reg32", "tg32")) and (3 <= nwords32 <= 128)

    tables = [
        ("K", model.K.astype(np.uint32) if use_u32_K else model.K, "uint" if use_u32_K else "ulong"),
        ("rp", model.rp, "int"),
        ("ri", model.ri.astype(np.uint16) if use_u16_ri else model.ri, "ushort" if use_u16_ri else "int"),
        ("sp", model.sp, "int"),
    ]
    if pack_sisv:
        sisv_arr = ((model.sv.astype(np.int16).view(np.uint16).astype(np.uint32) << 16)
                    | model.si.astype(np.uint16).astype(np.uint32))
        tables.append(("sisv", sisv_arr, "uint"))
    else:
        tables.append(("si", model.si.astype(np.uint16) if use_u16_si else model.si, "ushort" if use_u16_si else "int"))
        tables.append(("sv", model.sv.astype(np.int16) if use_i16_sv else model.sv, "short" if use_i16_sv else "int"))

    bm_meta = None
    all_un_m1 = False
    has_un_gen = True
    pack_un_pq = False
    if use_bm_disp:
        bm_meta = _build_rc_bm_tables(model, nwords32, use_u16_uq)
        q_mt = "ushort" if use_u16_uq else "int"
        n_un = int(bm_meta["un_ptr"][ns])
        un_pt_active = bm_meta["un_pt"][:n_un]
        all_un_m1 = (n_un == 0) or bool((un_pt_active == -1).all())
        has_un_gen = (n_un > 0) and bool((un_pt_active < -2).any())
        pack_un_pq = (not all_un_m1) and use_u16_uq
        tables.append(("un_ptr", bm_meta["un_ptr"], "int"))
        if all_un_m1:
            tables.append(("un_q", bm_meta["un_q"], q_mt))
        elif pack_un_pq:
            un_pq_arr = ((bm_meta["un_pt"].astype(np.int16).view(np.uint16).astype(np.uint32) << 16)
                         | bm_meta["un_q"].astype(np.uint16).astype(np.uint32))
            tables.append(("un_pq", un_pq_arr, "uint"))
        else:
            tables.append(("un_pt", bm_meta["un_pt"], "short"))
            tables.append(("un_q", bm_meta["un_q"], q_mt))
        tables.append(("s_wmask", bm_meta["s_wmask"], "uint"))
        tables.append(("wb_base", bm_meta["wb_base"], "uint"))
        tables.append(("wb_tbl", bm_meta["wb_tbl"], "uint2"))
        tables.append(("bm_q", bm_meta["bm_q"], q_mt))
        if bm_meta["n_zrx"] > 0:
            tables.append(("z_rx", bm_meta["z_rx"], q_mt))
        if bm_meta["has_dup"]:
            tables.append(("dup_ptr", bm_meta["dup_ptr"], "uint"))
            tables.append(("dup_q", bm_meta["dup_q"], q_mt))
    else:
        tables.append(("up", model.up, "int"))
        if pack_upq:
            upq_arr = ((model.upart.astype(np.int16).view(np.uint16).astype(np.uint32) << 16)
                       | model.uq.astype(np.uint16).astype(np.uint32))
            tables.append(("upq", upq_arr, "uint"))
        else:
            tables.append(("uq", model.uq.astype(np.uint16) if use_u16_uq else model.uq, "ushort" if use_u16_uq else "int"))
            tables.append(("upart", model.upart.astype(np.int16) if use_i16_upart else model.upart, "short" if use_i16_upart else "int"))

    blob = bytearray()
    t_off = {}
    for nm, arr, _mt in tables:
        while len(blob) % 8:
            blob.append(0)
        t_off[nm] = len(blob)
        blob += np.ascontiguousarray(arr).tobytes()

    if tbl_as_env == "constant":
        tbl_as = "constant"
    elif tbl_as_env in ("const_device", "device"):
        tbl_as = "const device"
    else:
        tbl_as = "constant" if len(blob) <= 65536 else "const device"

    # Build tree descent code
    compact_top2 = reg_top2 and (nlev == 2) and int(sizes[0]) == nchild + 1 and use_vec4
    descent_lines = ["        uint g = 0u;"]
    if cache_w_tg:
        descent_lines.append("        { uint c = 0u; ulong v = tgW[lid];")
        descent_lines.append("          while (r >= v) { r -= v; ++c; v = tgW[c * %du + lid]; }" % eff_tpb)
        descent_lines.append("          g = c; }")
    elif compact_top2:
        # Exact 2-group tree where group 1 has a single reaction (e.g. erk_activation: nr=65, bshift=6)
        descent_lines.append("        if (r >= top0) { g = %du; } else {" % nchild)
        descent_lines.append("          device ulong4* row4 = (device ulong4*)(Wi + %du);" % off_l[0])
        descent_lines.append("          uint c = 0u;")
        descent_lines.append("          while (true) {")
        descent_lines.append("              ulong4 q4 = row4[c >> 2u];")
        descent_lines.append("              ulong s01 = q4.x + q4.y;")
        descent_lines.append("              ulong s23 = q4.z + q4.w;")
        descent_lines.append("              ulong s4 = s01 + s23;")
        descent_lines.append("              if (r < s4) {")
        descent_lines.append("                  if (r >= s01) { r -= s01; c += 2u; if (r >= q4.z) { r -= q4.z; c += 1u; } }")
        descent_lines.append("                  else { if (r >= q4.x) { r -= q4.x; c += 1u; } }")
        descent_lines.append("                  break;")
        descent_lines.append("              }")
        descent_lines.append("              r -= s4; c += 4u;")
        descent_lines.append("          }")
        descent_lines.append("          g = c; }")
    else:
        for lv in range(nlev, 0, -1):
            lv_off = off_l[lv - 1]
            if reg_top2 and lv == nlev:
                descent_lines.append("        if (r >= top0) { r -= top0; g = 1u; }")
                continue
            if use_vec4:
                if lv == nlev:
                    descent_lines.append("        { device ulong4* row4 = (device ulong4*)(Wi + %du);" % lv_off)
                else:
                    descent_lines.append("        { device ulong4* row4 = (device ulong4*)(Wi + (%du + (g << %du)));" % (lv_off, bshift))
                descent_lines.append("          uint c = 0u;")
                descent_lines.append("          while (true) {")
                descent_lines.append("              ulong4 q4 = row4[c >> 2u];")
                descent_lines.append("              ulong s01 = q4.x + q4.y;")
                descent_lines.append("              ulong s23 = q4.z + q4.w;")
                descent_lines.append("              ulong s4 = s01 + s23;")
                descent_lines.append("              if (r < s4) {")
                descent_lines.append("                  if (r >= s01) { r -= s01; c += 2u; if (r >= q4.z) { r -= q4.z; c += 1u; } }")
                descent_lines.append("                  else { if (r >= q4.x) { r -= q4.x; c += 1u; } }")
                descent_lines.append("                  break;")
                descent_lines.append("              }")
                descent_lines.append("              r -= s4; c += 4u;")
                descent_lines.append("          }")
            else:
                if lv == nlev:
                    descent_lines.append("        { device ulong* row = Wi + %du;" % lv_off)
                else:
                    descent_lines.append("        { device ulong* row = Wi + (%du + (g << %du));" % (lv_off, bshift))
                descent_lines.append("          uint c = 0u; ulong v = row[0];")
                descent_lines.append("          while (r >= v) { r -= v; v = row[++c]; }")
            if lv == nlev:
                descent_lines.append("          g = c; }")
            else:
                descent_lines.append("          g = (g << %du) + c; }" % bshift)
    descent_code = "\n".join(descent_lines)

    off_defs = "\n".join("constant uint OFF%d = %du;" % (l, off_l[l]) for l in range(nlev + 1))
    top_val = off_l[nlev]

    need_lid = (p_mode == "tg32") or cache_x_tg or cache_w_tg
    lid_param = ",\n    uint lid [[thread_position_in_threadgroup]]" if need_lid else ""
    tg_decls = []
    if p_mode == "tg32":
        tg_decls.append("    threadgroup uint tgP[%d];" % (nwords32 * eff_tpb))
    if cache_x_tg:
        tg_decls.append("    threadgroup int tgX[%d];" % (ns * eff_tpb))
    if cache_w_tg:
        tg_decls.append("    threadgroup ulong tgW[%d];" % (nr * eff_tpb))
    tg_decl = "\n".join(tg_decls)

    nsum = bm_meta["nsum"] if use_bm_disp else 0

    def _ps_set_word(w_expr, val_expr, indent="        "):
        if nsum == 1:
            return (f"{indent}if ({val_expr} != 0u) ps0 |= (1u << ({w_expr}));\n"
                    f"{indent}else ps0 &= ~(1u << ({w_expr}));")
        lines = [f"{indent}uint _ws = ({w_expr}) >> 5u; uint _wb = 1u << (({w_expr}) & 31u);"]
        for ws in range(nsum):
            kw = "if" if ws == 0 else "else if"
            lines.append(f"{indent}{kw} (_ws == {ws}u) {{ if ({val_expr} != 0u) ps{ws} |= _wb; else ps{ws} &= ~_wb; }}")
        return "\n".join(lines)

    def _ps_init_bit(w_expr, val_expr):
        if nsum == 1:
            return f"        if ({val_expr} != 0u) ps0 |= (1u << ({w_expr}));"
        ls = [f"        if ({val_expr} != 0u) {{ uint _ws = ({w_expr}) >> 5u; uint _wb = 1u << (({w_expr}) & 31u);"]
        for ws in range(nsum):
            kw = "if" if ws == 0 else "else if"
            ls.append(f"            {kw} (_ws == {ws}u) ps{ws} |= _wb;")
        ls.append("        }")
        return "\n".join(ls)

    if p_mode == "reg32" and nwords32 == 1:
        p_load = "    uint _pb0 = (uint)Pi[0];"
        p_flip = "                _pb0 ^= (1u << (uint)(sidx & 31));"
        p_test = "((_pb0 >> (uint)(pt & 31)) & 1u) == 0u"
        p_store = "    Pi[0] = (ulong)_pb0;"
    elif p_mode == "reg32" and nwords32 == 2:
        p_load = "    ulong pw0 = Pi[0]; uint _pb0 = (uint)pw0; uint _pb1 = (uint)(pw0 >> 32);"
        p_flip = "                if ((sidx & 32) == 0) _pb0 ^= (1u << (uint)(sidx & 31)); else _pb1 ^= (1u << (uint)(sidx & 31));"
        p_test = "((((pt & 32) == 0 ? _pb0 : _pb1) >> (uint)(pt & 31)) & 1u) == 0u"
        p_store = "    Pi[0] = (ulong)_pb0 | ((ulong)_pb1 << 32);"
    elif p_mode == "reg32":
        if use_bm_disp:
            ps_decl = "    " + " ".join(f"uint ps{ws} = 0u;" for ws in range(nsum))
            p_load = (
                f"    uint pr[{nwords32}];\n{ps_decl}\n"
                f"    for (uint w = 0u; w < {nwords}u; ++w) {{\n"
                f"        ulong pw = Pi[w];\n"
                f"        uint lo = (uint)pw;\n"
                f"        uint w0 = 2u * w;\n"
                f"        pr[w0] = lo;\n"
                + _ps_init_bit("w0", "lo") + "\n"
                f"        if (w0 + 1u < {nwords32}u) {{\n"
                f"            uint hi = (uint)(pw >> 32);\n"
                f"            pr[w0 + 1u] = hi;\n"
                + _ps_init_bit("w0 + 1u", "hi") + "\n"
                f"        }}\n"
                f"    }}"
            )
            p_flip = (
                "                uint _w = (uint)(sidx >> 5);\n"
                "                uint _nw = pr[_w] ^ (1u << (uint)(sidx & 31));\n"
                "                pr[_w] = _nw;\n"
                + _ps_set_word("_w", "_nw", "                ")
            )
        else:
            p_load = ("    uint pr[%d];\n"
                      "    for (uint w = 0u; w < %du; ++w) {\n"
                      "        ulong pw = Pi[w];\n"
                      "        pr[2u * w] = (uint)pw;\n"
                      "        if (2u * w + 1u < %du) pr[2u * w + 1u] = (uint)(pw >> 32);\n"
                      "    }") % (nwords32, nwords, nwords32)
            p_flip = "                pr[sidx >> 5] ^= (1u << (uint)(sidx & 31));"
        p_test = "((pr[pt >> 5] >> (uint)(pt & 31)) & 1u) == 0u"
        p_store = ("    for (uint w = 0u; w < %du; ++w) {\n"
                   "        ulong lo = (ulong)pr[2u * w];\n"
                   "        ulong hi = (2u * w + 1u < %du) ? (ulong)pr[2u * w + 1u] : 0UL;\n"
                   "        Pi[w] = lo | (hi << 32);\n"
                   "    }") % (nwords, nwords32)
    elif p_mode == "tg32":
        if use_bm_disp:
            ps_decl = "    " + " ".join(f"uint ps{ws} = 0u;" for ws in range(nsum))
            p_load = (
                f"{ps_decl}\n"
                f"    for (uint w = 0u; w < {nwords}u; ++w) {{\n"
                f"        ulong pw = Pi[w];\n"
                f"        uint lo = (uint)pw;\n"
                f"        uint w0 = 2u * w;\n"
                f"        tgP[w0 * {eff_tpb}u + lid] = lo;\n"
                + _ps_init_bit("w0", "lo") + "\n"
                f"        if (w0 + 1u < {nwords32}u) {{\n"
                f"            uint hi = (uint)(pw >> 32);\n"
                f"            tgP[(w0 + 1u) * {eff_tpb}u + lid] = hi;\n"
                + _ps_init_bit("w0 + 1u", "hi") + "\n"
                f"        }}\n"
                f"    }}"
            )
            p_flip = (
                f"                uint _w = (uint)(sidx >> 5);\n"
                f"                uint _nw = tgP[_w * {eff_tpb}u + lid] ^ (1u << (uint)(sidx & 31));\n"
                f"                tgP[_w * {eff_tpb}u + lid] = _nw;\n"
                + _ps_set_word("_w", "_nw", "                ")
            )
        else:
            p_load = ("    for (uint w = 0u; w < %du; ++w) {\n"
                      "        ulong pw = Pi[w];\n"
                      "        tgP[(2u * w) * %du + lid] = (uint)pw;\n"
                      "        if (2u * w + 1u < %du) tgP[(2u * w + 1u) * %du + lid] = (uint)(pw >> 32);\n"
                      "    }") % (nwords, eff_tpb, nwords32, eff_tpb)
            p_flip = "                tgP[(uint)(sidx >> 5) * %du + lid] ^= (1u << (uint)(sidx & 31));" % eff_tpb
        p_test = "((tgP[(uint)(pt >> 5) * %du + lid] >> (uint)(pt & 31)) & 1u) == 0u" % eff_tpb
        p_store = ("    for (uint w = 0u; w < %du; ++w) {\n"
                   "        ulong lo = (ulong)tgP[(2u * w) * %du + lid];\n"
                   "        ulong hi = (2u * w + 1u < %du) ? (ulong)tgP[(2u * w + 1u) * %du + lid] : 0UL;\n"
                   "        Pi[w] = lo | (hi << 32);\n"
                   "    }") % (nwords, eff_tpb, nwords32, eff_tpb)
    else:
        p_load = ""
        p_flip = "                Pi[sidx >> 6] ^= (1UL << (uint)(sidx & 63));"
        p_test = "((Pi[pt >> 6] >> (uint)(pt & 63)) & 1UL) == 0UL"
        p_store = ""

    state_load_lines = [p_load] if p_load else []
    state_store_lines = [p_store] if p_store else []
    if cache_x_tg:
        state_load_lines.append("    for (uint s0 = 0u; s0 < %du; ++s0) tgX[s0 * %du + lid] = Xi[s0];" % (ns, eff_tpb))
        state_store_lines.append("    for (uint s0 = 0u; s0 < %du; ++s0) Xi[s0] = tgX[s0 * %du + lid];" % (ns, eff_tpb))
    if cache_w_tg:
        state_load_lines.append("    for (uint q0 = 0u; q0 < %du; ++q0) tgW[q0 * %du + lid] = Wi[q0];" % (nr, eff_tpb))
        state_store_lines.append("    for (uint q0 = 0u; q0 < %du; ++q0) Wi[q0] = tgW[q0 * %du + lid];" % (nr, eff_tpb))
    if reg_top2:
        top_off_nm = "OFF%d" % (nlev - 1)
        state_load_lines.append("    ulong top0 = Wi[%s];" % top_off_nm)
        state_store_lines.append("    Wi[%s] = top0; Wi[%s + 1u] = tot - top0;" % (top_off_nm, top_off_nm))

    x_rd = (lambda idx: "tgX[(uint)(%s) * %du + lid]" % (idx, eff_tpb)) if cache_x_tg else (lambda idx: "Xi[%s]" % idx)
    w_rd = (lambda idx: "tgW[(uint)(%s) * %du + lid]" % (idx, eff_tpb)) if cache_w_tg else (lambda idx: "Wi[%s]" % idx)
    k_rd = (lambda idx: "(ulong)K[%s]" % idx) if use_u32_K else (lambda idx: "K[%s]" % idx)

    if nlev == 1 or cache_w_tg:
        upd_decl = upd_step = upd_flush = ""
    elif reg_top2 and nlev == 2:
        upd_decl = ""
        upd_step = "\n                    if ((q >> %d) == 0) top0 += d;" % bshift
        upd_flush = ""
    elif reg_top2 and nlev == 3:
        upd_decl = "        int p1 = -1; ulong a1 = 0UL;"
        upd_step = (
            "\n                    int n1 = q >> %d;\n"
            "                    if (n1 != p1) {\n"
            "                        if (p1 >= 0) {\n"
            "                            Wi[OFF1 + (uint)p1] += a1;\n"
            "                            if ((p1 >> %d) == 0) top0 += a1;\n"
            "                        }\n"
            "                        p1 = n1; a1 = 0UL;\n"
            "                    }\n"
            "                    a1 += d;"
        ) % (bshift, bshift)
        upd_flush = (
            "        if (p1 >= 0) {\n"
            "            Wi[OFF1 + (uint)p1] += a1;\n"
            "            if ((p1 >> %d) == 0) top0 += a1;\n"
            "        }"
        ) % bshift
    elif nlev == 2:
        upd_decl = "        int p1 = -1; ulong a1 = 0UL;"
        upd_step = (
            "\n                    int n1 = q >> %d;\n"
            "                    if (n1 != p1) {\n"
            "                        if (p1 >= 0) Wi[OFF1 + (uint)p1] += a1;\n"
            "                        p1 = n1; a1 = 0UL;\n"
            "                    }\n"
            "                    a1 += d;"
        ) % bshift
        upd_flush = "        if (p1 >= 0) Wi[OFF1 + (uint)p1] += a1;"
    elif nlev == 3:
        upd_decl = "        int p1 = -1; ulong a1 = 0UL; int p2 = -1; ulong a2 = 0UL;"
        upd_step = (
            "\n                    int n1 = q >> %d;\n"
            "                    if (n1 != p1) {\n"
            "                        if (p1 >= 0) {\n"
            "                            Wi[OFF1 + (uint)p1] += a1;\n"
            "                            int n2 = p1 >> %d;\n"
            "                            if (n2 != p2) {\n"
            "                                if (p2 >= 0) Wi[OFF2 + (uint)p2] += a2;\n"
            "                                p2 = n2; a2 = 0UL;\n"
            "                            }\n"
            "                            a2 += a1;\n"
            "                        }\n"
            "                        p1 = n1; a1 = 0UL;\n"
            "                    }\n"
            "                    a1 += d;"
        ) % (bshift, bshift)
        upd_flush = (
            "        if (p1 >= 0) {\n"
            "            Wi[OFF1 + (uint)p1] += a1;\n"
            "            int n2 = p1 >> %d;\n"
            "            if (n2 != p2) {\n"
            "                if (p2 >= 0) Wi[OFF2 + (uint)p2] += a2;\n"
            "                p2 = n2; a2 = 0UL;\n"
            "            }\n"
            "            a2 += a1;\n"
            "        }\n"
            "        if (p2 >= 0) Wi[OFF2 + (uint)p2] += a2;"
        ) % bshift
    else:
        upd_decl = "        int p1 = -1; ulong a1 = 0UL; int p2 = -1; ulong a2 = 0UL; int p3 = -1; ulong a3 = 0UL;"
        upd_step = (
            "\n                    int n1 = q >> %d;\n"
            "                    if (n1 != p1) {\n"
            "                        if (p1 >= 0) {\n"
            "                            Wi[OFF1 + (uint)p1] += a1;\n"
            "                            int n2 = p1 >> %d;\n"
            "                            if (n2 != p2) {\n"
            "                                if (p2 >= 0) {\n"
            "                                    Wi[OFF2 + (uint)p2] += a2;\n"
            "                                    int n3 = p2 >> %d;\n"
            "                                    if (n3 != p3) {\n"
            "                                        if (p3 >= 0) Wi[OFF3 + (uint)p3] += a3;\n"
            "                                        p3 = n3; a3 = 0UL;\n"
            "                                    }\n"
            "                                    a3 += a2;\n"
            "                                }\n"
            "                                p2 = n2; a2 = 0UL;\n"
            "                            }\n"
            "                            a2 += a1;\n"
            "                        }\n"
            "                        p1 = n1; a1 = 0UL;\n"
            "                    }\n"
            "                    a1 += d;"
        ) % (bshift, bshift, bshift)
        upd_flush = (
            "        if (p1 >= 0) {\n"
            "            Wi[OFF1 + (uint)p1] += a1;\n"
            "            int n2 = p1 >> %d;\n"
            "            if (n2 != p2) {\n"
            "                if (p2 >= 0) {\n"
            "                    Wi[OFF2 + (uint)p2] += a2;\n"
            "                    int n3 = p2 >> %d;\n"
            "                    if (n3 != p3) {\n"
            "                        if (p3 >= 0) Wi[OFF3 + (uint)p3] += a3;\n"
            "                        p3 = n3; a3 = 0UL;\n"
            "                    }\n"
            "                    a3 += a2;\n"
            "                }\n"
            "                p2 = n2; a2 = 0UL;\n"
            "            }\n"
            "            a2 += a1;\n"
            "        }\n"
            "        if (p2 >= 0) {\n"
            "            Wi[OFF2 + (uint)p2] += a2;\n"
            "            int n3 = p2 >> %d;\n"
            "            if (n3 != p3) {\n"
            "                if (p3 >= 0) Wi[OFF3 + (uint)p3] += a3;\n"
            "                p3 = n3; a3 = 0UL;\n"
            "            }\n"
            "            a3 += a2;\n"
            "        }\n"
            "        if (p3 >= 0) Wi[OFF3 + (uint)p3] += a3;"
        ) % (bshift, bshift, bshift)

    # Fused level-0 + level-1 initialization (avoids re-reading all nr leaves from device memory)
    init_body_lines = []
    if compact_top2:
        # Exact 2-group tree where group 0 has nchild leaves and group 1 has 1 leaf (q = nchild)
        init_body_lines.append(
            f"    ulong acc0 = 0UL;\n"
            f"    for (int q = 0; q < {nchild}; ++q) {{\n"
            f"        ulong a = prop_fast(q, Xi, K, rp, ri);\n"
            f"        Wi[q] = a;\n"
            f"        acc0 += a;\n"
            f"    }}\n"
            f"    ulong a_last = prop_fast({nchild}, Xi, K, rp, ri);\n"
            f"    Wi[{nchild}] = a_last;\n"
            f"    Wi[{off_l[1]}u] = acc0;\n"
            f"    Wi[{off_l[1] + 1}u] = a_last;\n"
            f"    Wi[{off_l[2]}u] = acc0 + a_last;"
        )
    else:
        sz1 = int(sizes[1])
        full_g = nr >> bshift
        rem = nr - (full_g << bshift)
        if full_g > 0:
            init_body_lines.append(
                f"    for (uint g = 0u; g < {full_g}u; ++g) {{\n"
                f"        ulong acc = 0UL;\n"
                f"        uint q0 = g << {bshift}u;\n"
                f"        for (uint c = 0u; c < {nchild}u; ++c) {{\n"
                f"            ulong a = prop_fast((int)(q0 + c), Xi, K, rp, ri);\n"
                f"            Wi[q0 + c] = a;\n"
                f"            acc += a;\n"
                f"        }}\n"
                f"        Wi[{off_l[1]}u + g] = acc;\n"
                f"    }}"
            )
        if rem > 0:
            q0 = full_g << bshift
            init_body_lines.append(
                f"    {{\n"
                f"        ulong acc = 0UL;\n"
                f"        for (uint c = 0u; c < {rem}u; ++c) {{\n"
                f"            ulong a = prop_fast((int)({q0}u + c), Xi, K, rp, ri);\n"
                f"            Wi[{q0}u + c] = a;\n"
                f"            acc += a;\n"
                f"        }}\n"
                f"        for (uint c = {rem}u; c < {nchild}u; ++c) Wi[{q0}u + c] = 0UL;\n"
                f"        Wi[{off_l[1]}u + {full_g}u] = acc;\n"
                f"    }}"
            )
        elif nr == 0:
            init_body_lines.append(f"    Wi[{off_l[1]}u] = 0UL;")
        # Pad & sum upper levels lv = 2..nlev
        for lv in range(1, nlev):
            sz = int(sizes[lv])
            padded = ((sz + nchild - 1) >> bshift) << bshift
            if sz < padded:
                init_body_lines.append(
                    "    for (uint idx = %du; idx < %du; ++idx) Wi[%du + idx] = 0UL;" % (sz, padded, off_l[lv])
                )
        for lv in range(2, nlev + 1):
            sz = int(sizes[lv])
            prev_off = off_l[lv - 1]
            cur_off = off_l[lv]
            init_body_lines.append(
                "    for (uint g = 0u; g < %du; ++g) {\n"
                "        ulong acc = 0UL;\n"
                "        device ulong* base = Wi + (%du + (g << %du));\n"
                "        for (uint c = 0u; c < %du; ++c) acc += base[c];\n"
                "        Wi[%du + g] = acc;\n"
                "    }" % (sz, prev_off, bshift, nchild, cur_off)
            )

    k_t = "uint" if use_u32_K else "ulong"
    ri_t = "ushort" if use_u16_ri else "int"
    tbl_ptr_decls = "\n".join(
        "    %s %s* %s = (%s %s*)(tbl + %dUL);" % (tbl_as, mt, nm, tbl_as, mt, t_off[nm])
        for nm, _arr, mt in tables
    )

    if use_agx:
        c32 = ", ".join(str(int(v)) for v in sk.NLOG_C)
        n32 = ", ".join(str(int(v)) for v in sk.NLOG_N)
        ln2 = int(sk.NLOG_LN2)
        a3 = int(sk.NLOG_A3)
        clock_helpers = (
            f"constant int _NLOG_C32[64] = {{{c32}}};\n"
            f"constant int _NLOG_N32[64] = {{{n32}}};\n"
            "static inline float _u35_to_f32(ulong x) {\n"
            "    uint2 v = as_type<uint2>(x);\n"
            "    uint shifted = (v.y << 29) | (v.x >> 3) | ((v.x & 7u) != 0u ? 1u : 0u);\n"
            "    return (v.y == 0u) ? (float)v.x : ((float)shifted * 8.0f);\n"
            "}\n"
            "static inline float _nlog_rawE(ulong k) {\n"
            "    uint x = ((uint)k << 1) | 1u;\n"
            "    uint e = 31u - metal::clz(x);\n"
            "    uint m = x << (30u - e);\n"
            "    uint j = (m >> 24) & 63u;\n"
            "    int mp = (int)(((ulong)m * (ulong)(uint)_NLOG_C32[j] + 536870912UL) >> 30);\n"
            "    int t = mp - 1073741824;\n"
            f"    int q = {a3} + ((2 - t) >> 2);\n"
            "    q = (-536870912) + (int)(((long)t * (long)q + 536870912L) >> 30);\n"
            "    q = 1073741824 + (int)(((long)t * (long)q + 536870912L) >> 30);\n"
            "    int lnm = (int)(((long)t * (long)q + 536870912L) >> 30) + _NLOG_N32[j];\n"
            f"    long E = (((long)(25u - e) * {ln2}L + 512L) >> 10) - (long)lnm;\n"
            "    if (E < 1L) E = 1L;\n"
            "    return _u35_to_f32((ulong)E);\n"
            "}\n"
            "static inline float _u64_to_f32_lt62(ulong x) {\n"
            "    uint2 v = as_type<uint2>(x);\n"
            "    if (v.y == 0u) return (float)v.x;\n"
            "    uint lz = metal::clz(v.y);\n"
            "    uint sh = 32u - lz;\n"
            "    uint hi32 = (v.y << lz) | (v.x >> sh);\n"
            "    uint sticky = ((v.x << lz) != 0u) ? 1u : 0u;\n"
            "    float f = (float)(hi32 | sticky);\n"
            "    return as_type<float>(as_type<uint>(f) + (sh << 23));\n"
            "}\n"
            "static inline long _f32_clock_ticks(float _clkt) {\n"
            "    float f = ((_clkt < 4611686018427387904.0f) ? _clkt : 4611686018427387904.0f) + 0.5f;\n"
            "    uint bits = as_type<uint>(f);\n"
            "    int sh = (int)(bits >> 23) - 150;\n"
            "    uint mant = (bits & 0x7FFFFFu) | 0x800000u;\n"
            "    if (sh >= 0) return (long)((ulong)mant << (uint)sh);\n"
            "    return (long)((sh > -24) ? (mant >> (uint)(-sh)) : 0u);\n"
            "}\n"
        )
        clock_step = (
            "        float _clkt = (_nlog_rawE(z1 >> 40UL) / _u64_to_f32_lt62(tot)) * clkscale_eff;\n"
            "        t += _f32_clock_ticks(_clkt);"
        )
        u32c = "(ulong)(uint)"
    else:
        c_str = ", ".join("%dL" % int(x) for x in sk.NLOG_C)
        n_str = ", ".join("%dL" % int(x) for x in sk.NLOG_N)
        clock_helpers = (
            f"constant long NLOG_C[64] = {{{c_str}}};\n"
            f"constant long NLOG_N[64] = {{{n_str}}};\n"
            "static inline float nlog_fast(ulong k) {\n"
            "    uint x = ((uint)k << 1u) | 1u;\n"
            "    uint e = 31u - clz(x);\n"
            "    long m = (long)x << (30u - e);\n"
            "    uint j = (uint)((m >> 24) & 63L);\n"
            "    long mp = ((m * NLOG_C[j]) + 536870912L) >> 30;\n"
            "    long t = mp - 1073741824L;\n"
            "    long q = 357913941L + (((t * -268435456L) + 536870912L) >> 30);\n"
            "    q = -536870912L + (((t * q) + 536870912L) >> 30);\n"
            "    q = 1073741824L + (((t * q) + 536870912L) >> 30);\n"
            "    long lnm = (((t * q) + 536870912L) >> 30) + NLOG_N[j];\n"
            "    long E = ((((long)(25u - e) * 762123384786L) + 512L) >> 10) - lnm;\n"
            "    if (E < 1L) E = 1L;\n"
            "    return ((float)E) * 9.313225746154785e-10f;\n"
            "}\n"
        )
        clock_step = (
            "        float _clkt = (nlog_fast(z1 >> 40UL) / (((float)tot) * invs)) * clkscale;\n"
            "        t += (long)(((_clkt < 4.611686018427388e+18f) ? _clkt : 4.611686018427388e+18f) + 0.5f);"
        )
        u32c = "(ulong)"

    if pack_sisv:
        fire_loop = (
            "        for (int p = p_lo; p < p_hi; ++p) {\n"
            "            uint svp = sisv[p];\n"
            "            int sidx = (int)(svp & 0xFFFFu);\n"
            "            int before = %s;\n"
            "            int after = before + (int)((int)svp >> 16);\n"
            "            %s = after;\n"
            "            if ((before == 0) != (after == 0)) {\n"
            "%s\n"
            "                if (after == 0) {\n"
            "                    if (ng == 0) g0 = sidx; else g1 = sidx;\n"
            "                    ng += 1;\n"
            "                }\n"
            "            }\n"
            "        }"
        ) % (x_rd("sidx"), x_rd("sidx"), p_flip)
        sidx_upd = "int sidx = (int)(sisv[p] & 0xFFFFu);"
    else:
        fire_loop = (
            "        for (int p = p_lo; p < p_hi; ++p) {\n"
            "            int sidx = (int)si[p];\n"
            "            int before = %s;\n"
            "            int after = before + (int)sv[p];\n"
            "            %s = after;\n"
            "            if ((before == 0) != (after == 0)) {\n"
            "%s\n"
            "                if (after == 0) {\n"
            "                    if (ng == 0) g0 = sidx; else g1 = sidx;\n"
            "                    ng += 1;\n"
            "                }\n"
            "            }\n"
            "        }"
        ) % (x_rd("sidx"), x_rd("sidx"), p_flip)
        sidx_upd = "int sidx = (int)si[p];"

    prop_call = (
        f"prop_fast_tg(q, tgX, lid, {eff_tpb}u, K, rp, ri)"
        if cache_x_tg
        else "prop_fast(q, Xi, K, rp, ri)"
    )

    if pack_upq:
        dep_body = (
            "                uint pq = upq[e];\n"
            "                int pt = (int)((int)pq >> 16);\n"
            "                int q = (int)(pq & 0xFFFFu);\n"
            "                ulong a;\n"
            "                if (pt >= 0) {\n"
            f"                    if ({p_test}) {{\n"
            "                        if (ng == 0 || (ng <= 2 && pt != g0 && pt != g1)) continue;\n"
            "                        a = 0UL;\n"
            "                    } else {\n"
            f"                        a = (xs > 0) ? ({k_rd('q')} * {u32c}xs * {u32c}({x_rd('pt')})) : 0UL;\n"
            "                    }\n"
            "                } else if (pt == -1) {\n"
            f"                    a = (xs > 0) ? ({k_rd('q')} * {u32c}xs) : 0UL;\n"
            "                } else if (pt == -2) {\n"
            f"                    a = (xs > 1) ? ({k_rd('q')} * {u32c}xs * {u32c}(xs - 1)) : 0UL;\n"
            "                } else {\n"
            f"                    a = {prop_call};\n"
            "                }"
        )
    else:
        dep_body = (
            "                int pt = (int)upart[e];\n"
            "                int q;\n"
            "                ulong a;\n"
            "                if (pt >= 0) {\n"
            f"                    if ({p_test}) {{\n"
            "                        if (ng == 0 || (ng <= 2 && pt != g0 && pt != g1)) continue;\n"
            "                        q = (int)uq[e];\n"
            "                        a = 0UL;\n"
            "                    } else {\n"
            "                        q = (int)uq[e];\n"
            f"                        a = (xs > 0) ? ({k_rd('q')} * {u32c}xs * {u32c}({x_rd('pt')})) : 0UL;\n"
            "                    }\n"
            "                } else {\n"
            "                    q = (int)uq[e];\n"
            "                    if (pt == -1) {\n"
            f"                        a = (xs > 0) ? ({k_rd('q')} * {u32c}xs) : 0UL;\n"
            "                    } else if (pt == -2) {\n"
            f"                        a = (xs > 1) ? ({k_rd('q')} * {u32c}xs * {u32c}(xs - 1)) : 0UL;\n"
            "                    } else {\n"
            f"                        a = {prop_call};\n"
            "                    }\n"
            "                }"
        )

    if use_bm_disp:
        p_word_rd = (lambda w_expr: f"tgP[({w_expr}) * {eff_tpb}u + lid]") if p_mode == "tg32" else (lambda w_expr: f"pr[{w_expr}]")
        gs_decls = "        " + " ".join(f"uint gs{ws} = 0u;" for ws in range(nsum))
        g_setup = [
            "        uint g0_w = 0xFFFFFFFFu, g0_bit = 0u, g1_w = 0xFFFFFFFFu, g1_bit = 0u;",
            gs_decls,
            "        if (ng != 0) {",
            "            if (ng <= 2) {",
            "                g0_w = (uint)g0 >> 5u; g0_bit = 1u << ((uint)g0 & 31u);",
        ]
        if nsum == 1:
            g_setup.append("                gs0 |= (1u << g0_w);")
        else:
            g_setup.append("                uint _ws0 = g0_w >> 5u; uint _wb0 = 1u << (g0_w & 31u);")
            for ws in range(nsum):
                kw = "if" if ws == 0 else "else if"
                g_setup.append(f"                {kw} (_ws0 == {ws}u) gs{ws} |= _wb0;")
        g_setup.append("                if (ng == 2) {")
        g_setup.append("                    g1_w = (uint)g1 >> 5u; g1_bit = 1u << ((uint)g1 & 31u);")
        if nsum == 1:
            g_setup.append("                    gs0 |= (1u << g1_w);")
        else:
            g_setup.append("                    uint _ws1 = g1_w >> 5u; uint _wb1 = 1u << (g1_w & 31u);")
            for ws in range(nsum):
                kw = "if" if ws == 0 else "else if"
                g_setup.append(f"                    {kw} (_ws1 == {ws}u) gs{ws} |= _wb1;")
        g_setup.append("                }")
        g_setup.append("            } else {")
        for ws in range(nsum):
            g_setup.append(f"                gs{ws} = 0xFFFFFFFFu;")
        g_setup.append("            }")
        g_setup.append("        }")

        dup_branch = ""
        if bm_meta["has_dup"]:
            dup_branch = (
                "                            } else {\n"
                "                                uint d_lo = blk.y & 0x7FFFFFFFu;\n"
                "                                while (act != 0u) {\n"
                "                                    uint b = (uint)ctz(act);\n"
                "                                    act &= act - 1u;\n"
                "                                    uint slot = d_lo + (uint)popcount(blk.x & ((1u << b) - 1u));\n"
                "                                    ulong xprod = 0UL;\n"
                "                                    if (xs > 0) {\n"
                "                                        int pt = (int)((w << 5u) + b);\n"
                f"                                        int xpt = {x_rd('pt')};\n"
                f"                                        if (xpt > 0) xprod = {u32c}xs * {u32c}xpt;\n"
                "                                    }\n"
                "                                    for (uint dk = dup_ptr[slot], dke = dup_ptr[slot + 1u]; dk < dke; ++dk) {\n"
                "                                        int q = (int)dup_q[dk];\n"
                f"                                        ulong a = (xprod != 0UL) ? ({k_rd('q')} * xprod) : 0UL;\n"
                f"                                        ulong old = {w_rd('q')};\n"
                "                                        if (a != old) {\n"
                "                                            ulong d = a - old;\n"
                f"                                            {w_rd('q')} = a;\n"
                f"                                            droot += d;{upd_step}\n"
                "                                        }\n"
                "                                    }\n"
                "                                }\n"
                "                            }\n"
            )
            uniq_hdr = "                            if ((blk.y & 0x80000000u) == 0u) {\n"
            uniq_end = dup_branch
        else:
            uniq_hdr = "                            {\n"
            uniq_end = "                            }\n"

        ws_blocks = []
        for ws in range(nsum):
            ws_idx = f"(uint)sidx * {nsum}u + {ws}u" if nsum > 1 else "(uint)sidx"
            w_expr = f"({ws}u << 5u) + wb" if nsum > 1 else "wb"
            ws_blocks.append(
                f"            {{\n"
                f"                uint swm = s_wmask[{ws_idx}];\n"
                f"                uint aw = swm & (ps{ws} | gs{ws});\n"
                f"                if (aw != 0u) {{\n"
                f"                    uint base = wb_base[{ws_idx}];\n"
                f"                    while (aw != 0u) {{\n"
                f"                        uint wb = (uint)ctz(aw);\n"
                f"                        aw &= aw - 1u;\n"
                f"                        uint bidx = base + (uint)popcount(swm & ((1u << wb) - 1u));\n"
                f"                        uint2 blk = wb_tbl[bidx];\n"
                f"                        uint w = {w_expr};\n"
                f"                        uint pw = {p_word_rd('w')};\n"
                f"                        if (ng != 0) {{\n"
                f"                            if (ng <= 2) {{\n"
                f"                                if (w == g0_w) pw |= g0_bit;\n"
                f"                                if (w == g1_w) pw |= g1_bit;\n"
                f"                            }} else {{\n"
                f"                                pw = 0xFFFFFFFFu;\n"
                f"                            }}\n"
                f"                        }}\n"
                f"                        uint act = blk.x & pw;\n"
                f"                        if (act != 0u) {{\n"
                + uniq_hdr +
                f"                                uint e_lo = blk.y;\n"
                f"                                while (act != 0u) {{\n"
                f"                                    uint b = (uint)ctz(act);\n"
                f"                                    act &= act - 1u;\n"
                f"                                    int q = (int)bm_q[e_lo + (uint)popcount(blk.x & ((1u << b) - 1u))];\n"
                f"                                    ulong a = 0UL;\n"
                f"                                    if (xs > 0) {{\n"
                f"                                        int pt = (int)((w << 5u) + b);\n"
                f"                                        int xpt = {x_rd('pt')};\n"
                f"                                        if (xpt > 0) a = {k_rd('q')} * {u32c}xs * {u32c}xpt;\n"
                f"                                    }}\n"
                f"                                    ulong old = {w_rd('q')};\n"
                f"                                    if (a != old) {{\n"
                f"                                        ulong d = a - old;\n"
                f"                                        {w_rd('q')} = a;\n"
                f"                                        droot += d;{upd_step}\n"
                f"                                    }}\n"
                f"                                }}\n"
                + uniq_end +
                f"                        }}\n"
                f"                    }}\n"
                f"                }}\n"
                f"            }}"
            )

        if all_un_m1:
            un_walk_loop = (
                "            for (int e = un_ptr[sidx], eh = un_ptr[sidx + 1]; e < eh; ++e) {\n"
                "                int q = (int)un_q[e];\n"
                f"                ulong a = (xs > 0) ? ({k_rd('q')} * {u32c}xs) : 0UL;\n"
                f"                ulong old = {w_rd('q')};\n"
                "                if (a != old) {\n"
                "                    ulong d = a - old;\n"
                f"                    {w_rd('q')} = a;\n"
                f"                    droot += d;{upd_step}\n"
                "                }\n"
                "            }\n"
            )
        else:
            un_load = (
                "                uint _upq = un_pq[e];\n"
                "                int pt = (int)((int)_upq >> 16);\n"
                "                int q = (int)(_upq & 0xFFFFu);\n"
                if pack_un_pq else
                "                int pt = (int)un_pt[e];\n"
                "                int q = (int)un_q[e];\n"
            )
            if not has_un_gen:
                un_calc = (
                    f"                ulong a = (pt == -1) ? ((xs > 0) ? ({k_rd('q')} * {u32c}xs) : 0UL)\n"
                    f"                                     : ((xs > 1) ? ({k_rd('q')} * {u32c}xs * {u32c}(xs - 1)) : 0UL);\n"
                )
            else:
                un_calc = (
                    "                ulong a;\n"
                    "                if (pt == -1) {\n"
                    f"                    a = (xs > 0) ? ({k_rd('q')} * {u32c}xs) : 0UL;\n"
                    "                } else if (pt == -2) {\n"
                    f"                    a = (xs > 1) ? ({k_rd('q')} * {u32c}xs * {u32c}(xs - 1)) : 0UL;\n"
                    "                } else {\n"
                    f"                    a = {prop_call};\n"
                    "                }\n"
                )
            un_walk_loop = (
                "            for (int e = un_ptr[sidx], eh = un_ptr[sidx + 1]; e < eh; ++e) {\n"
                + un_load + un_calc +
                f"                ulong old = {w_rd('q')};\n"
                "                if (a != old) {\n"
                "                    ulong d = a - old;\n"
                f"                    {w_rd('q')} = a;\n"
                f"                    droot += d;{upd_step}\n"
                "                }\n"
                "            }\n"
            )

        dep_loop_code = (
            "\n".join(g_setup) + "\n"
            "        for (int p = p_lo; p < p_hi; ++p) {\n"
            f"            {sidx_upd}\n"
            f"            int xs = {x_rd('sidx')};\n"
            + un_walk_loop
            + "\n".join(ws_blocks) + "\n"
            "        }"
        )
    else:
        dep_loop_code = (
            "        for (int p = p_lo; p < p_hi; ++p) {\n"
            f"            {sidx_upd}\n"
            f"            int xs = {x_rd('sidx')};\n"
            "            int e_lo = up[sidx], e_hi = up[sidx + 1];\n"
            "            for (int e = e_lo; e < e_hi; ++e) {\n"
            f"{dep_body}\n"
            f"                ulong old = {w_rd('q')};\n"
            "                if (a != old) {\n"
            "                    ulong d = a - old;\n"
            f"                    {w_rd('q')} = a;\n"
            f"                    droot += d;{upd_step}\n"
            "                }\n"
            "            }\n"
            "        }"
        )

    prop_tg_fn = ""
    if cache_x_tg:
        prop_tg_fn = (
            f"static inline ulong prop_fast_tg(int q, threadgroup const int* tgX, uint lid, uint stride, "
            f"{tbl_as} {k_t}* K, {tbl_as} int* rp, {tbl_as} {ri_t}* ri) {{\n"
            f"    ulong a = {k_rd('q')};\n"
            "    int prev = -1;\n"
            "    int m = 0;\n"
            "    int e0 = rp[q], e1 = rp[q + 1];\n"
            "    for (int e = e0; e < e1; ++e) {\n"
            "        int s = (int)ri[e];\n"
            "        if (s == prev) { m += 1; } else { m = 0; prev = s; }\n"
            "        int x = tgX[(uint)s * stride + lid] - m;\n"
            "        if (x <= 0) return 0UL;\n"
            f"        a *= {u32c}x;\n"
            "    }\n"
            "    return a;\n"
            "}\n"
        )

    use_sparse_init = use_bm_disp and (os.environ.get("EZG_METAL_RC_SPARSE_INIT", "1") != "0")
    if use_sparse_init:
        init_reg_top2 = reg_top2 and (nlev == 3)
        def _tree_add(q_expr, d_expr, indent):
            if nlev == 1:
                return f"{indent}tot += {d_expr};"
            if nlev == 2:
                return f"{indent}Wi[OFF1 + ((uint)({q_expr}) >> {bshift}u)] += {d_expr};\n{indent}tot += {d_expr};"
            if nlev == 3:
                if init_reg_top2:
                    return (
                        f"{indent}{{ uint _g1 = (uint)({q_expr}) >> {bshift}u;\n"
                        f"{indent}  Wi[OFF1 + _g1] += {d_expr};\n"
                        f"{indent}  if ((_g1 >> {bshift}u) == 0u) top0 += {d_expr};\n"
                        f"{indent}  tot += {d_expr}; }}"
                    )
                return (
                    f"{indent}{{ uint _g1 = (uint)({q_expr}) >> {bshift}u;\n"
                    f"{indent}  Wi[OFF1 + _g1] += {d_expr};\n"
                    f"{indent}  Wi[OFF2 + (_g1 >> {bshift}u)] += {d_expr};\n"
                    f"{indent}  tot += {d_expr}; }}"
                )
            return (
                f"{indent}{{ uint _g1 = (uint)({q_expr}) >> {bshift}u;\n"
                f"{indent}  uint _g2 = _g1 >> {bshift}u;\n"
                f"{indent}  Wi[OFF1 + _g1] += {d_expr};\n"
                f"{indent}  Wi[OFF2 + _g2] += {d_expr};\n"
                f"{indent}  Wi[OFF3 + (_g2 >> {bshift}u)] += {d_expr};\n"
                f"{indent}  tot += {d_expr}; }}"
            )

        init_tg_decl = f"    threadgroup uint tgP[{nwords32 * eff_tpb}];\n" if p_mode == "tg32" else ""
        init_lid_param = ",\n    uint lid [[thread_position_in_threadgroup]]" if p_mode == "tg32" else ""
        init_p_rd = (lambda w_expr: f"tgP[({w_expr}) * {eff_tpb}u + lid]") if p_mode == "tg32" else (lambda w_expr: f"pr[{w_expr}]")
        init_p_wr = (lambda w_expr, v_expr: f"tgP[({w_expr}) * {eff_tpb}u + lid] = {v_expr};") if p_mode == "tg32" else (lambda w_expr, v_expr: f"pr[{w_expr}] = {v_expr};")
        init_pr_decl = f"    uint pr[{nwords32}];\n" if p_mode == "reg32" else ""
        init_ps_decl = "    " + " ".join(f"uint ps{ws} = 0u;" for ws in range(nsum)) + "\n"

        def _init_ps_set(w_expr, v_expr, indent):
            if nsum == 1:
                return f"{indent}if ({v_expr} != 0u) ps0 |= (1u << ({w_expr}));"
            ls = [f"{indent}if ({v_expr} != 0u) {{ uint _ws = ({w_expr}) >> 5u; uint _wb = 1u << (({w_expr}) & 31u);"]
            for ws in range(nsum):
                kw = "if" if ws == 0 else "else if"
                ls.append(f"{indent}    {kw} (_ws == {ws}u) ps{ws} |= _wb;")
            ls.append(f"{indent}}}")
            return "\n".join(ls)

        zrx_code = ""
        if bm_meta["n_zrx"] > 0:
            zrx_code = (
                f"    for (uint zi = 0u; zi < {bm_meta['n_zrx']}u; ++zi) {{\n"
                "        int q = (int)z_rx[zi];\n"
                f"        ulong a = {k_rd('q')};\n"
                "        if (a != 0UL) {\n"
                "            Wi[q] = a;\n"
                + _tree_add("q", "a", "            ") + "\n"
                "        }\n"
                "    }\n"
            )

        init_dup_branch = ""
        if bm_meta["has_dup"]:
            init_dup_branch = (
                "                            } else {\n"
                "                                uint d_lo = blk.y & 0x7FFFFFFFu;\n"
                "                                while (act != 0u) {\n"
                "                                    uint b = (uint)ctz(act);\n"
                "                                    act &= act - 1u;\n"
                "                                    uint slot = d_lo + (uint)popcount(blk.x & ((1u << b) - 1u));\n"
                "                                    int pt = (int)((w << 5u) + b);\n"
                f"                                    ulong xprod = {u32c}xs * {u32c}Xi[pt];\n"
                "                                    for (uint dk = dup_ptr[slot], dke = dup_ptr[slot + 1u]; dk < dke; ++dk) {\n"
                "                                        int q = (int)dup_q[dk];\n"
                f"                                        ulong a = {k_rd('q')} * xprod;\n"
                "                                        if (a != 0UL) {\n"
                "                                            Wi[q] = a;\n"
                + _tree_add("q", "a", "                                            ") + "\n"
                "                                        }\n"
                "                                    }\n"
                "                                }\n"
                "                            }\n"
            )
            init_uniq_hdr = "                            if ((blk.y & 0x80000000u) == 0u) {\n"
            init_uniq_end = init_dup_branch
        else:
            init_uniq_hdr = "                            {\n"
            init_uniq_end = "                            }\n"

        if all_un_m1:
            init_un_loop = (
                f"                for (int e = un_ptr[sidx], eh = un_ptr[sidx + 1]; e < eh; ++e) {{\n"
                f"                    int q = (int)un_q[e];\n"
                f"                    ulong a = {k_rd('q')} * {u32c}xs;\n"
                f"                    if (a != 0UL) {{ Wi[q] = a;\n"
                + _tree_add("q", "a", "                        ") + "\n"
                f"                    }}\n"
                f"                }}\n"
            )
        else:
            init_un_load = (
                f"                    uint _upq = un_pq[e];\n"
                f"                    int pt = (int)((int)_upq >> 16);\n"
                f"                    int q = (int)(_upq & 0xFFFFu);\n"
                if pack_un_pq else
                f"                    int pt = (int)un_pt[e];\n"
                f"                    int q = (int)un_q[e];\n"
            )
            init_un_else = (
                "" if not has_un_gen else
                f"                    }} else {{\n"
                f"                        ulong a = prop_fast(q, Xi, K, rp, ri);\n"
                f"                        ulong old = Wi[q];\n"
                f"                        if (a != old) {{\n"
                f"                            ulong d = a - old;\n"
                f"                            Wi[q] = a;\n"
                + _tree_add("q", "d", "                            ") + "\n"
                f"                        }}\n"
            )
            init_un_loop = (
                f"                for (int e = un_ptr[sidx], eh = un_ptr[sidx + 1]; e < eh; ++e) {{\n"
                + init_un_load +
                f"                    if (pt == -1) {{\n"
                f"                        ulong a = {k_rd('q')} * {u32c}xs;\n"
                f"                        if (a != 0UL) {{ Wi[q] = a;\n"
                + _tree_add("q", "a", "                            ") + "\n"
                f"                        }}\n"
                f"                    }} else if (pt == -2) {{\n"
                f"                        if (xs > 1) {{\n"
                f"                            ulong a = {k_rd('q')} * {u32c}xs * {u32c}(xs - 1);\n"
                f"                            if (a != 0UL) {{ Wi[q] = a;\n"
                + _tree_add("q", "a", "                                ") + "\n"
                f"                            }}\n"
                f"                        }}\n"
                + init_un_else +
                f"                    }}\n"
                f"                }}\n"
            )

        init_outer_blocks = []
        for ws0 in range(nsum):
            inner_ws_blocks = []
            for ws in range(ws0, nsum):
                ws_idx = f"(uint)sidx * {nsum}u + {ws}u" if nsum > 1 else "(uint)sidx"
                w_expr = f"({ws}u << 5u) + wb" if nsum > 1 else "wb"
                aw_clip = "aw &= (~0u << wb0);\n                    " if ws == ws0 else ""
                inner_ws_blocks.append(
                    f"                {{\n"
                    f"                    uint swm = s_wmask[{ws_idx}];\n"
                    f"                    uint aw = swm & ps{ws};\n"
                    f"                    {aw_clip}if (aw != 0u) {{\n"
                    f"                        uint base = wb_base[{ws_idx}];\n"
                    f"                        while (aw != 0u) {{\n"
                    f"                            uint wb = (uint)ctz(aw);\n"
                    f"                            aw &= aw - 1u;\n"
                    f"                            uint bidx = base + (uint)popcount(swm & ((1u << wb) - 1u));\n"
                    f"                            uint2 blk = wb_tbl[bidx];\n"
                    f"                            uint w = {w_expr};\n"
                    f"                            uint pw = {init_p_rd('w')};\n"
                    f"                            if (w == w0) pw &= (b0 < 31u) ? (~0u << (b0 + 1u)) : 0u;\n"
                    f"                            uint act = blk.x & pw;\n"
                    f"                            if (act != 0u) {{\n"
                    + init_uniq_hdr +
                    f"                                uint e_lo = blk.y;\n"
                    f"                                while (act != 0u) {{\n"
                    f"                                    uint b = (uint)ctz(act);\n"
                    f"                                    act &= act - 1u;\n"
                    f"                                    int q = (int)bm_q[e_lo + (uint)popcount(blk.x & ((1u << b) - 1u))];\n"
                    f"                                    int pt = (int)((w << 5u) + b);\n"
                    f"                                    ulong a = {k_rd('q')} * {u32c}xs * {u32c}Xi[pt];\n"
                    f"                                    if (a != 0UL) {{\n"
                    f"                                        Wi[q] = a;\n"
                    + _tree_add("q", "a", "                                        ") + "\n"
                    f"                                    }}\n"
                    f"                                }}\n"
                    + init_uniq_end +
                    f"                            }}\n"
                    f"                        }}\n"
                    f"                    }}\n"
                    f"                }}"
                )
            w0_expr = f"({ws0}u << 5u) + wb0" if nsum > 1 else "wb0"
            init_outer_blocks.append(
                f"    {{\n"
                f"        uint m_ws = ps{ws0};\n"
                f"        while (m_ws != 0u) {{\n"
                f"            uint wb0 = (uint)ctz(m_ws);\n"
                f"            m_ws &= m_ws - 1u;\n"
                f"            uint w0 = {w0_expr};\n"
                f"            uint pw0 = {init_p_rd('w0')};\n"
                f"            while (pw0 != 0u) {{\n"
                f"                uint b0 = (uint)ctz(pw0);\n"
                f"                pw0 &= pw0 - 1u;\n"
                f"                int sidx = (int)((w0 << 5u) + b0);\n"
                f"                int xs = Xi[sidx];\n"
                + init_un_loop
                + "\n".join(inner_ws_blocks) + "\n"
                f"            }}\n"
                f"        }}\n"
                f"    }}"
            )

        k_zero_code = """kernel void k_zero(
    device ulong4* W4 [[buffer(0)]],
    constant ulong& n4 [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    ulong idx = (ulong)gid * 4UL;
    if (idx + 3UL < n4) {
        W4[idx] = ulong4(0UL);
        W4[idx + 1UL] = ulong4(0UL);
        W4[idx + 2UL] = ulong4(0UL);
        W4[idx + 3UL] = ulong4(0UL);
    } else {
        for (ulong k = idx; k < n4; ++k) W4[k] = ulong4(0UL);
    }
}
"""
        def _scan32_code(var, base_expr, lim_expr, indent):
            if ns % 4 == 0:
                return (
                    f"{indent}uint {var} = 0u;\n"
                    f"{indent}{{ uint _s = {base_expr}; uint _e = {lim_expr}; uint _b = 0u;\n"
                    f"{indent}  for (; _s + 3u < _e; _s += 4u, _b += 4u) {{\n"
                    f"{indent}      int4 _v = *(device const int4*)(Xi + _s);\n"
                    f"{indent}      if (_v.x > 0) {var} |= (1u << _b);\n"
                    f"{indent}      if (_v.y > 0) {var} |= (1u << (_b + 1u));\n"
                    f"{indent}      if (_v.z > 0) {var} |= (1u << (_b + 2u));\n"
                    f"{indent}      if (_v.w > 0) {var} |= (1u << (_b + 3u));\n"
                    f"{indent}  }}\n"
                    f"{indent}  for (; _s < _e; ++_s, ++_b) if (Xi[_s] > 0) {var} |= (1u << _b); }}"
                )
            if ns % 2 == 0:
                return (
                    f"{indent}uint {var} = 0u;\n"
                    f"{indent}{{ uint _s = {base_expr}; uint _e = {lim_expr}; uint _b = 0u;\n"
                    f"{indent}  for (; _s + 1u < _e; _s += 2u, _b += 2u) {{\n"
                    f"{indent}      int2 _v = *(device const int2*)(Xi + _s);\n"
                    f"{indent}      if (_v.x > 0) {var} |= (1u << _b);\n"
                    f"{indent}      if (_v.y > 0) {var} |= (1u << (_b + 1u));\n"
                    f"{indent}  }}\n"
                    f"{indent}  for (; _s < _e; ++_s, ++_b) if (Xi[_s] > 0) {var} |= (1u << _b); }}"
                )
            return (
                f"{indent}uint {var} = 0u;\n"
                f"{indent}for (uint sidx = {base_expr}; sidx < {lim_expr}; ++sidx) if (Xi[sidx] > 0) {var} |= (1u << (sidx - ({base_expr})));"
            )

        init_top_decl = "    ulong top0 = 0UL;\n" if init_reg_top2 else ""
        init_top_store = "    Wi[OFF2] = top0; Wi[OFF2 + 1u] = tot - top0;\n" if init_reg_top2 else ""
        k_init_code = (
            f"kernel void k_init(\n"
            f"    device int* X [[buffer(0)]],\n"
            f"    device ulong* W [[buffer(1)]],\n"
            f"    device ulong* P [[buffer(2)]],\n"
            f"    {tbl_as} uchar* tbl [[buffer(3)]],\n"
            f"    constant RcScalars& scl [[buffer(4)]],\n"
            f"    uint gid [[thread_position_in_grid]]{init_lid_param})\n"
            f"{{\n"
            f"{init_tg_decl}"
            f"    if ((long)gid >= scl.nwalkers) return;\n"
            f"    device int* Xi = X + (long)gid * {ns}L;\n"
            f"    device ulong* Wi = W + (long)gid * {w_stride}L;\n"
            f"    device ulong* Pi = P + (long)gid * {nwords}L;\n"
            f"{tbl_ptr_decls}\n"
            f"{init_pr_decl}{init_ps_decl}"
            f"    for (uint w = 0u; w < {nwords}u; ++w) {{\n"
            f"        uint s0 = w << 6u;\n"
            f"        uint s1 = min(s0 + 32u, {ns}u);\n"
            + _scan32_code("lo", "s0", "s1", "        ") + "\n"
            f"        uint w0 = 2u * w;\n"
            f"        {init_p_wr('w0', 'lo')}\n"
            + _init_ps_set("w0", "lo", "        ") + "\n"
            f"        uint hi = 0u;\n"
            f"        if (w0 + 1u < {nwords32}u) {{\n"
            f"            uint s2 = min(s0 + 64u, {ns}u);\n"
            + _scan32_code("hi_v", "s0 + 32u", "s2", "            ") + "\n"
            f"            hi = hi_v;\n"
            f"            {init_p_wr('w0 + 1u', 'hi')}\n"
            + _init_ps_set("w0 + 1u", "hi", "            ") + "\n"
            f"        }}\n"
            f"        Pi[w] = (ulong)lo | ((ulong)hi << 32);\n"
            f"    }}\n"
            f"    ulong tot = 0UL;\n"
            f"{init_top_decl}"
            f"{zrx_code}"
            + "\n".join(init_outer_blocks) + "\n"
            f"{init_top_store}"
            f"    Wi[{top_val}u] = tot;\n"
            f"}}\n"
        )
    else:
        k_zero_code = ""
        k_init_code = (
            f"kernel void k_init(\n"
            f"    device int* X [[buffer(0)]],\n"
            f"    device ulong* W [[buffer(1)]],\n"
            f"    device ulong* P [[buffer(2)]],\n"
            f"    {tbl_as} uchar* tbl [[buffer(3)]],\n"
            f"    constant RcScalars& scl [[buffer(4)]],\n"
            f"    uint gid [[thread_position_in_grid]])\n"
            f"{{\n"
            f"    if ((long)gid >= scl.nwalkers) return;\n"
            f"    device int* Xi = X + (long)gid * {ns}L;\n"
            f"    device ulong* Wi = W + (long)gid * {w_stride}L;\n"
            f"    device ulong* Pi = P + (long)gid * {nwords}L;\n"
            f"{tbl_ptr_decls}\n"
            f"    for (uint w = 0u; w < {nwords}u; ++w) {{\n"
            f"        uint s0 = w << 6u;\n"
            f"        uint s1 = min(s0 + 64u, {ns}u);\n"
            f"        ulong pw = 0UL;\n"
            f"        for (uint sidx = s0; sidx < s1; ++sidx) {{\n"
            f"            if (Xi[sidx] > 0) pw |= (1UL << (sidx - s0));\n"
            f"        }}\n"
            f"        Pi[w] = pw;\n"
            f"    }}\n"
            f"{chr(10).join(init_body_lines)}\n"
            f"}}\n"
        )

    msl = f"""#include <metal_stdlib>
using namespace metal;

constant long _fc_do_count [[function_constant(0)]];
{off_defs}

struct RcScalars {{
    long nwalkers;
    long tauticks;
    float invs;
    float clkscale;
    float clkscale_eff;
    uint _pad0;
}};

{clock_helpers}
static inline ulong prop_fast(int q, device const int* Xi, {tbl_as} {k_t}* K, {tbl_as} int* rp, {tbl_as} {ri_t}* ri) {{
    int e0 = rp[q], e1 = rp[q + 1];
    int deg = e1 - e0;
    if (deg == 2) {{
        int s0 = (int)ri[e0];
        int x0 = Xi[s0];
        if (x0 <= 0) return 0UL;
        int s1 = (int)ri[e0 + 1];
        int x1 = (s1 == s0) ? (x0 - 1) : Xi[s1];
        if (x1 <= 0) return 0UL;
        return {k_rd('q')} * {u32c}x0 * {u32c}x1;
    }}
    if (deg == 1) {{
        int x0 = Xi[(int)ri[e0]];
        if (x0 <= 0) return 0UL;
        return {k_rd('q')} * {u32c}x0;
    }}
    if (deg == 0) return {k_rd('q')};
    int s0 = (int)ri[e0];
    int x0 = Xi[s0];
    if (x0 <= 0) return 0UL;
    ulong a = {k_rd('q')} * {u32c}x0;
    int prev = s0;
    int m = 0;
    for (int e = e0 + 1; e < e1; ++e) {{
        int s = (int)ri[e];
        if (s == prev) {{
            m += 1;
        }} else {{
            m = 0;
            prev = s;
        }}
        int x = Xi[s] - m;
        if (x <= 0) return 0UL;
        a *= {u32c}x;
    }}
    return a;
}}
{prop_tg_fn}
{k_zero_code}{k_init_code}

kernel void k_walk(
    device int* X [[buffer(0)]],
    device ulong* W [[buffer(1)]],
    device ulong* P [[buffer(2)]],
    device ulong* S [[buffer(3)]],
    device long* EV [[buffer(4)]],
    device ulong* MX [[buffer(5)]],
    device int* CNT [[buffer(6)]],
    {tbl_as} uchar* tbl [[buffer(7)]],
    constant RcScalars& scl [[buffer(8)]],
    uint gid [[thread_position_in_grid]]{lid_param})
{{
{tg_decl}
    if ((long)gid >= scl.nwalkers) return;
    device int* Xi = X + (long)gid * {ns}L;
    device ulong* Wi = W + (long)gid * {w_stride}L;
    device ulong* Pi = P + (long)gid * {nwords}L;
{tbl_ptr_decls}
    ulong s = S[gid];
    float invs = scl.invs;
    float clkscale = scl.clkscale;
    float clkscale_eff = scl.clkscale_eff;
    long tauticks = scl.tauticks;
    long t = 0L;
    long ev = 0L;
    ulong mx = 0UL;
    ulong tot = Wi[{top_val}u];
    (void)invs; (void)clkscale; (void)clkscale_eff;
{chr(10).join(state_load_lines)}
    while (true) {{
        if (tot == 0UL) break;
        if (tot >= 0x4000000000000000UL) {{
            ev = -1099511627776L;
            break;
        }}
        if (tot > mx) mx = tot;
        s += 0x9E3779B97F4A7C15UL;
        ulong z = s;
        z = (z ^ (z >> 30UL)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27UL)) * 0x94D049BB133111EBUL;
        ulong z1 = z ^ (z >> 31UL);
{clock_step}
        if (t > tauticks) break;
        s += 0x9E3779B97F4A7C15UL;
        z = s;
        z = (z ^ (z >> 30UL)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27UL)) * 0x94D049BB133111EBUL;
        ulong z2 = z ^ (z >> 31UL);
        ulong r = mulhi(z2, tot);
{descent_code}
        int j = (int)g;
        int g0 = -1, g1 = -1, ng = 0;
        int p_lo = sp[j], p_hi = sp[j + 1];
{fire_loop}
{upd_decl}
        ulong droot = 0UL;
{dep_loop_code}
{upd_flush}
        tot += droot;
        if (_fc_do_count != 0L) {{
            CNT[(long)gid * {max(nr, 1)}L + (long)j] += 1;
        }}
        ev += 1L;
    }}
    Wi[{top_val}u] = tot;
{chr(10).join(state_store_lines)}
    S[gid] = s;
    EV[gid] += ev;
    if (mx > MX[gid]) MX[gid] = mx;
}}
"""
    return msl, bytes(blob), eff_tpb, p_mode, w_stride, use_sparse_init


class _MetalRcPair:
    """Specialized Metal GpuKernelPair for GpuEngine2 (cached per model/tree/tpb)."""

    def __init__(self, backend, msl, blob, eff_tpb, w_stride, sparse_init=False):
        import struct, threading
        from ._metal import MetalKernel

        sig_init = [("X", "array", "int", "i"), ("W", "array", "ulong", "Q"), ("P", "array", "ulong", "Q"),
                    ("tbl", "array", "uchar", "B"), ("scl", "array", "uchar", "B")]
        sig_walk = [("X", "array", "int", "i"), ("W", "array", "ulong", "Q"), ("P", "array", "ulong", "Q"),
                    ("S", "array", "ulong", "Q"), ("EV", "array", "long", "q"), ("MX", "array", "ulong", "Q"),
                    ("CNT", "array", "int", "i"), ("tbl", "array", "uchar", "B"), ("scl", "array", "uchar", "B")]
        self.sparse_init = bool(sparse_init)
        self.k_zero = MetalKernel(msl, "k_zero", [("W4", "array", "ulong", "Q"), ("n4", "array", "uchar", "B")]) if self.sparse_init else None
        self.k_init = MetalKernel(msl, "k_init", sig_init)
        self.k_walk = MetalKernel(msl, "k_walk", sig_walk, fc=((0, 0),))
        self.tbl = backend.to_device(np.frombuffer(blob, np.uint8))
        self._eff_tpb = int(eff_tpb)
        self.w_stride = int(w_stride)
        self._pack = struct.pack
        self._launch_lock = threading.RLock()

    def _pack_scalars(self, scalars):
        from ._py2msl import clock_scale, clock_threshold
        tau = float(scalars.get("tau", 1.0))
        cs = clock_scale(tau)
        invs = float(scalars["invs"])
        with np.errstate(over="ignore"):
            cs_eff = float(np.float32(float(cs) * (2.0 ** -30) / invs))
        return self._pack("<qqfffI",
                          int(scalars["nwalkers"]), clock_threshold(tau),
                          invs, float(cs), cs_eff, 0)

    def _zero_op(self, dW, nw):
        n4 = (int(nw) * self.w_stride) >> 2
        z_tpb = 256
        z_groups = max(1, (n4 + 4 * z_tpb - 1) // (4 * z_tpb))
        return {
            "pipe": self.k_zero.pipeline(),
            "groups": z_groups,
            "tpb": z_tpb,
            "arrays": [dW],
            "inline_bytes": self._pack("<Q", n4),
            "inline_idx": 1,
            "repeat": 1,
        }

    def launch_init(self, blocks, tpb, arrays, scalars):
        from ._metal import dispatch_batch
        nw = int(scalars["nwalkers"])
        with self._launch_lock:
            sbytes = self._pack_scalars(scalars)
            bufs = [arrays["X"], arrays["W"], arrays["P"], self.tbl]
            if self.sparse_init:
                i_tpb = self._eff_tpb
                i_groups = (nw + i_tpb - 1) // i_tpb
                ops = [
                    self._zero_op(arrays["W"], nw),
                    {
                        "pipe": self.k_init.pipeline(),
                        "groups": i_groups,
                        "tpb": i_tpb,
                        "arrays": bufs,
                        "inline_bytes": sbytes,
                        "inline_idx": len(bufs),
                        "repeat": 1,
                    },
                ]
                dispatch_batch(ops, single_encoder=True)
            else:
                self.k_init.dispatch_inline(blocks, tpb, bufs, sbytes, len(bufs))

    def launch_walk(self, blocks, tpb, arrays, scalars):
        eff_tpb = self._eff_tpb
        eff_blocks = (int(scalars["nwalkers"]) + eff_tpb - 1) // eff_tpb
        fc = ((0, 1 if int(scalars.get("do_count", 0)) != 0 else 0),)
        with self._launch_lock:
            sbytes = self._pack_scalars(scalars)
            bufs = [arrays["X"], arrays["W"], arrays["P"], arrays["S"],
                    arrays["EV"], arrays["MX"], arrays["CNT"], self.tbl]
            self.k_walk.dispatch_inline(eff_blocks, eff_tpb, bufs, sbytes, len(bufs), fc=fc)

    def launch_walk_chunks(self, blocks, tpb, arrays, scalars, chunks):
        from ._metal import dispatch_batch
        eff_tpb = self._eff_tpb
        eff_blocks = (int(scalars["nwalkers"]) + eff_tpb - 1) // eff_tpb
        fc = ((0, 1 if int(scalars.get("do_count", 0)) != 0 else 0),)
        with self._launch_lock:
            sbytes = self._pack_scalars(scalars)
            bufs = [arrays["X"], arrays["W"], arrays["P"], arrays["S"],
                    arrays["EV"], arrays["MX"], arrays["CNT"], self.tbl]
            dispatch_batch([{
                "pipe": self.k_walk.pipeline(fc=fc),
                "groups": eff_blocks,
                "tpb": eff_tpb,
                "arrays": bufs,
                "inline_bytes": sbytes,
                "inline_idx": len(bufs),
                "repeat": int(chunks),
            }], single_encoder=True)

    def launch_tiled_segment(self, tiles, init_tpb, chunks=1):
        """Run (k_zero + k_init + chunks * k_walk) for all walker tiles inside ONE Metal command buffer."""
        from ._metal import dispatch_batch
        eff_tpb = self._eff_tpb
        i_tpb = eff_tpb if self.sparse_init else init_tpb
        p_init = self.k_init.pipeline()
        ops = []
        with self._launch_lock:
            for tn, i_arrs, w_arrs, scalars in tiles:
                fc = ((0, 1 if int(scalars.get("do_count", 0)) != 0 else 0),)
                p_walk = self.k_walk.pipeline(fc=fc)
                sbytes = self._pack_scalars(scalars)
                i_bufs = [i_arrs["X"], i_arrs["W"], i_arrs["P"], self.tbl]
                w_bufs = [w_arrs["X"], w_arrs["W"], w_arrs["P"], w_arrs["S"],
                          w_arrs["EV"], w_arrs["MX"], w_arrs["CNT"], self.tbl]
                i_groups = (tn + i_tpb - 1) // i_tpb
                w_groups = (tn + eff_tpb - 1) // eff_tpb
                if self.sparse_init:
                    ops.append(self._zero_op(i_arrs["W"], tn))
                ops.append({
                    "pipe": p_init,
                    "groups": i_groups,
                    "tpb": i_tpb,
                    "arrays": i_bufs,
                    "inline_bytes": sbytes,
                    "inline_idx": len(i_bufs),
                    "repeat": 1,
                })
                ops.append({
                    "pipe": p_walk,
                    "groups": w_groups,
                    "tpb": eff_tpb,
                    "arrays": w_bufs,
                    "inline_bytes": sbytes,
                    "inline_idx": len(w_bufs),
                    "repeat": int(chunks),
                })
            dispatch_batch(ops, single_encoder=True)


def _build_metal_rc_pair(backend, model, bshift, off, sizes, nlev, nnodes, tpb):
    import hashlib, os
    from ._backend import _CACHE

    env_sig = tuple(os.environ.get(k, "") for k in (
        "EZG_METAL_RC_AGX", "EZG_METAL_RC_PACK", "EZG_METAL_RC_PACK_UPQ", "EZG_METAL_RC_VEC4",
        "EZG_METAL_RC_TGX", "EZG_METAL_RC_PMODE", "EZG_METAL_RC_TBL_AS", "EZG_METAL_RC_TPB",
        "EZG_METAL_RC_BMDISPATCH", "EZG_METAL_RC_SPARSE_INIT",
    ))
    h = hashlib.blake2b(digest_size=16)
    h.update(("%d|%d|%d|%d|%d|" % (model.ns, model.nr, model.nwords, bshift, int(tpb))).encode())
    for a in (model.K, model.rp, model.ri, model.sp, model.si, model.sv, model.up, model.uq, model.upart, off, sizes):
        h.update(np.ascontiguousarray(a).tobytes())
    key = ("metal_rc_v4", model.scale_bits, bshift, int(tpb), env_sig, h.hexdigest())
    pair = _CACHE.get(key)
    if pair is None:
        msl, blob, eff_tpb, _p_mode, w_stride, sparse_init = _emit_metal_rc_msl(model, bshift, off, sizes, nlev, nnodes, tpb)
        pair = _MetalRcPair(backend, msl, blob, eff_tpb, w_stride, sparse_init=sparse_init)
        _CACHE[key] = pair
    return pair


class GpuEngine2:
    """The optimised reaction-centred kernel on a GPU (CUDA or Metal; see ezgillespz._backend).

    bngsim's dependency graph and sum tree, one thread per walker.  The device functions come from build2 and
    are compiled by the backend; this class holds the tree layout, the buffers and the launch.
    """

    def __init__(self, model, bshift=6, tpb=128, backend=None, unsigned=None, reuse_workspace=False):
        """unsigned: unsigned array indices (identical walkers); default on under CUDA, off under Metal."""
        from ._backend import GpuKernelSpec, KernelSpec, get_backend
        self.backend = backend or get_backend("auto")
        if self.backend is None:
            from ._backend import no_gpu_error
            raise no_gpu_error()
        self.m, self.bshift, self.tpb = model, bshift, tpb
        self.off, self.sizes, self.nlev, self.nnodes = model.tree(bshift)
        if self.nlev > 4:
            raise ValueError("tree too deep for the batched kernel; use more children per node")
        import threading
        self.reuse_workspace = bool(reuse_workspace)
        self._workspace = None
        self._workspace_lock = threading.RLock()
        m = self.m
        self.unsigned = (getattr(self.backend, "name", "") == "cuda") if unsigned is None else bool(unsigned)

        if self.backend.name == "metal" and sk.CLOCK != "libm" and "_SOURCE" not in globals():
            self._kernels = _build_metal_rc_pair(self.backend, m, bshift, self.off, self.sizes,
                                                 self.nlev, self.nnodes, tpb)
            self._w_stride = self._kernels.w_stride
            return

        self._w_stride = self.nnodes
        jit, build = self.backend.device_function, build2
        if self.unsigned:
            build, src = sk.unsigned_builder(globals(), "build2")
            jit = sk.jit_with_source(jit, src)
        _native_popc, native_mulhi = getattr(self.backend, "integer_intrinsics", lambda: (None, None))()
        native_clz = getattr(self.backend, "clz_intrinsic", lambda: None)()
        init2, walk2 = build(jit, native_mulhi, native_clz)

        tables = [("K", m.K), ("rp", m.rp), ("ri", m.ri), ("sp", m.sp), ("si", m.si), ("sv", m.sv),
                  ("up", m.up), ("uq", m.uq), ("upart", m.upart),
                  ("off", self.off), ("sizes", self.sizes)]
        all_scalars = {"nr": np.int64, "ns": np.int64, "nwords": np.int64, "nlev": np.int64,
                       "bshift": np.int64, "tau": np.float64, "do_count": np.int64, "invs": np.float32}
        arrays = {"X": (np.int32, m.ns), "W": (np.uint64, self.nnodes), "P": (np.uint64, m.nwords)}
        walk_arrays = dict(arrays)
        walk_arrays.update({"S": (np.uint64, None), "EV": (np.int64, None), "MX": (np.uint64, None),
                             "CNT": (np.int32, max(m.nr, 1))})
        gbl = dict(globals())

        def taken(fn):
            code = getattr(fn, "py_func", getattr(fn, "fn", fn)).__code__   # real CUDA: .py_func; simulator and Metal: .fn
            return {nm: all_scalars[nm] for nm in code.co_varnames[:code.co_argcount] if nm in all_scalars}

        init = KernelSpec("k_init", init2, scalars=taken(init2), tables=tables, arrays=arrays,
                          subs={"i": None}, module_globals=gbl)
        walk = KernelSpec("k_walk", walk2, scalars=taken(walk2), tables=tables, arrays=walk_arrays,
                          subs={"i": None, "s": "S"},
                          writeback=[("set", "S", 0), ("add", "EV", 1), ("max", "MX", 2)],
                          module_globals=gbl)
        self._kernels = self.backend.build(GpuKernelSpec(
            ("reaction2", bshift, self.unsigned),       # code only: the model's tables are per engine
            self.backend.finish_spec(init), self.backend.finish_spec(walk)))

    def bytes_per_walker(self):
        return self.nnodes * 8 + self.m.ns * 4 + self.m.nwords * 8 + 32

    def segment(self, X, seed, tau, chunks=1, count=False):
        """Run every row of X (n, ns) for time tau; returns the dict ezgillespz.make_engine describes (check out["flag"]).
        seed picks the random numbers of every walker: the same seed, X and tau give the same walkers. In a loop of
        segments use a new seed for each call (seed + step): reusing one replays the same numbers every step and
        gives the wrong law, with no error (audit 1 Dec A4)."""
        _inputs.segment_args(X, self.m.ns, tau, chunks)
        if not self.reuse_workspace:
            return self._segment(X, seed, tau, chunks, count)
        with self._workspace_lock:
            return self._segment(X, seed, tau, chunks, count)

    def release(self):
        """Drop the one retained exact-walker-count workspace, if enabled."""
        # Serialize with segments that may still be using the retained buffers.
        with self._workspace_lock:
            self._workspace = None

    @staticmethod
    def _copy_into(dst, src):
        src = np.ascontiguousarray(src)
        if hasattr(dst, "copy_to_device"):
            dst.copy_to_device(src)
        else:
            dst.copy_from(src)

    def _choose_tile_n(self, n):
        """Choose SLC-friendly walker tile size on Metal so StorageModePrivate (W, P) fits in SLC."""
        import os
        n = int(n)
        if (getattr(self.backend, "name", "") != "metal"
                or not hasattr(self._kernels, "launch_tiled_segment")
                or n <= 128):
            return n
        raw = os.environ.get("EZG_METAL_RC_TILE", "auto").strip().lower()
        if raw in ("off", "0", "none", "false"):
            return n
        eff_tpb = getattr(self._kernels, "_eff_tpb", self.tpb)
        if raw != "auto":
            try:
                tn = max(eff_tpb, (int(raw) // eff_tpb) * eff_tpb)
                return min(n, tn)
            except ValueError:
                return n
        scratch_bpw = getattr(self, "_w_stride", self.nnodes) * 8 + self.m.nwords * 8
        total_scratch = n * scratch_bpw
        # Only tile when untiled scratch would exceed 1 GiB (preventing paging/OOM while keeping
        # >=8192 walkers per tile to saturate M5 Pro GPU cores).
        if n <= 8192 or total_scratch <= 1024 * 1024 * 1024:
            return n
        tn = 16384 if (16384 * scratch_bpw <= 1024 * 1024 * 1024 and n > 16384) else 8192
        return min(n, max(eff_tpb, tn))

    def _workspace_for(self, X, S, count):
        be, m, n = self.backend, self.m, len(X)
        tile_n = self._choose_tile_n(n)
        reuse = self.reuse_workspace and not count
        if reuse and self._workspace is not None and self._workspace["n"] == n and self._workspace.get("tile_n") == tile_n:
            ws = self._workspace
            self._copy_into(ws["X"], X)
            self._copy_into(ws["S"], S)
            if hasattr(ws["EV"], "zero"):
                ws["EV"].zero()
                ws["MX"].zero()
            else:
                self._copy_into(ws["EV"], ws["zero_EV"])
                self._copy_into(ws["MX"], ws["zero_MX"])
            return ws

        # Allocate a replacement locally so an allocation error leaves the previous workspace releasable.
        alloc_scratch = getattr(be, "scratch_array", be.device_array)
        dEV = be.device_array(n, np.int64)
        dMX = be.device_array(n, np.uint64)
        dC = be.device_array((n, m.nr) if count else (1, 1), np.int32)
        if hasattr(dEV, "zero"):
            dEV.zero(); dMX.zero(); dC.zero()
            zero_EV = zero_MX = None
        else:
            zero_EV = np.zeros(n, np.int64)
            zero_MX = np.zeros(n, np.uint64)
            self._copy_into(dEV, zero_EV)
            self._copy_into(dMX, zero_MX)
            self._copy_into(dC, np.zeros((n, m.nr) if count else (1, 1), np.int32))
        ws = {"n": n, "tile_n": tile_n,
              "X": be.to_device(X), "W": alloc_scratch((tile_n, getattr(self, "_w_stride", self.nnodes)), np.uint64),
              "P": alloc_scratch((tile_n, m.nwords), np.uint64), "S": be.to_device(S),
              "EV": dEV, "MX": dMX, "CNT": dC,
              "zero_EV": zero_EV, "zero_MX": zero_MX}
        if reuse:
            self._workspace = ws
        return ws

    def _segment(self, X, seed, tau, chunks=1, count=False):
        be, m, n = self.backend, self.m, len(X)
        X = np.ascontiguousarray(X, dtype=np.int32)
        if n == 0:
            return {"X": X.copy(), "events": np.zeros(0, np.int64), "max_total": np.zeros(0, np.uint64),
                    "counts": np.zeros((0, m.nr) if count else (1, 1), np.int32),
                    "seconds": 0.0, "init_seconds": 0.0, "flag": None}
        ws = self._workspace_for(X, seeds_for(n, seed), count)
        dX, dW, dP, dS, dEV, dMX, dC = (ws[k] for k in ("X", "W", "P", "S", "EV", "MX", "CNT"))
        tile_n = int(ws.get("tile_n", n))
        reuse = self.reuse_workspace and not count

        def scalars(nw, chunk_tau, count_flag):
            return {"nr": m.nr, "ns": m.ns, "nwords": m.nwords, "nlev": self.nlev,
                    "bshift": self.bshift, "invs": np.float32(F(2.0 ** -m.scale_bits)),
                    "tau": float(chunk_tau), "do_count": int(count_flag), "nwalkers": nw}

        if tile_n < n and hasattr(self._kernels, "launch_tiled_segment"):
            tiles = []
            for base in range(0, n, tile_n):
                tn = min(tile_n, n - base)
                s_X = dX[base:base + tn]
                s_S, s_EV, s_MX = dS[base:base + tn], dEV[base:base + tn], dMX[base:base + tn]
                s_C = dC[base:base + tn] if count else dC
                i_arrs = dict(X=s_X, W=dW, P=dP)
                w_arrs = dict(X=s_X, W=dW, P=dP, S=s_S, EV=s_EV, MX=s_MX, CNT=s_C)
                tiles.append((tn, i_arrs, w_arrs, scalars(tn, tau / chunks, count)))
            t0 = time.perf_counter()
            self._kernels.launch_tiled_segment(tiles, self.tpb, chunks=chunks)
            be.synchronize()
            dt = time.perf_counter() - t0
            t_init = 0.0
        else:
            blocks = (n + self.tpb - 1) // self.tpb
            be.synchronize()
            t0 = time.perf_counter()
            self._kernels.launch_init(blocks, self.tpb, dict(X=dX, W=dW, P=dP), scalars(n, tau / chunks, count))
            be.synchronize()
            t_init = time.perf_counter() - t0
            t0 = time.perf_counter()
            arrays = dict(X=dX, W=dW, P=dP, S=dS, EV=dEV, MX=dMX, CNT=dC)
            if chunks > 1 and hasattr(self._kernels, "launch_walk_chunks"):
                self._kernels.launch_walk_chunks(blocks, self.tpb, arrays, scalars(n, tau / chunks, count), chunks)
            else:
                for _ in range(chunks):
                    self._kernels.launch_walk(blocks, self.tpb, arrays, scalars(n, tau / chunks, count))
            be.synchronize()
            dt = time.perf_counter() - t0

        def take(arr):
            return arr.take_host() if (not reuse and hasattr(arr, "take_host")) else arr.copy_to_host()

        EV = take(dEV)
        return {"X": take(dX), "events": EV, "max_total": take(dMX),
                "counts": take(dC) if count else np.zeros((1, 1), np.int32),
                "seconds": dt, "init_seconds": t_init, "flag": sk.flag_of(EV)}


class CpuEngine(CpuEngine2):
    """The first reaction-centred engine's name, kept for callers: CpuEngine2 gives its walkers bit for bit
    (6 models x bshift 2, 4 x count on / off), 1.1-1.7x faster. bshift is accepted and ignored."""

    def __init__(self, model, bshift=2):
        CpuEngine2.__init__(self, model, 6)




def seeds_for(n, seed):
    return np.random.default_rng(_inputs.check_seed(seed)).integers(1, 2 ** 63 - 1, size=n, dtype=np.int64).astype(np.uint64)


def check_tree(model, engine, X, W):
    """Rebuild every walker's propensities and tree from its counts; compare with the maintained ones."""
    n = len(X)
    W2 = np.zeros_like(W)
    engine._init(X, W2, model.K, model.rp, model.ri, model.nr, engine.off, engine.sizes, engine.nlev, engine.bshift)
    return bool((W == W2).all())


PILOT_COARSER_BITS = 8                                    # choose_scale: each repeat of an overflowed pilot is this much coarser
PILOT_EVENTS = 1 << 24                                    # choose_scale: events per pilot walker before a capped pilot stops


def choose_scale(model, tau, headroom_bits=5, make_engine=None, rounding=None, pilot_events=PILOT_EVENTS, cap_first=False):
    """Pick the fixed-point scale from a short CPU pilot: the largest total rate seen, plus headroom. The pilot's coarse
    scale is never flagged for rounding; the chosen one is, as `rounding` (default: the model's setting) says.

    The pilot starts 16 bits above the total rate at x0. A model that outgrows that within tau (growth: a total rate
    10^5-10^7 x its start) overflows it; the same pilot (same walkers, seed, tau, engine) is then repeated
    PILOT_COARSER_BITS coarser at a time, down to the coarsest scale that still holds the smallest constant, and only
    an overflow there raises OverflowError. A pilot that does not overflow at the first scale gives the same result
    as before, bit for bit. The final rule (peak + headroom, capped so every constant stays below 2^62) is unchanged.

    Event budget: a coarser pilot can run for a very long time, since its walkers stop only
    at 2^62 or a count past 2^31 - 1. The repeated pilots run on capped copies of the CPU walkers (pilotcap): a walker
    stops after pilot_events events (default PILOT_EVENTS) and the pilot raises OverflowError. cap_first=True caps the
    first pilot too. A walker under the cap is the package's own walker, bit for bit, so a pilot that stays under it gives
    the same scale as before. pilot_events=None: no cap (the uncapped walkers, as before). A make_engine pilot is never
    capped."""
    a0 = model.propensities(model.x0)[0].sum()
    bits = 62 - 16 - int(math.ceil(math.log2(max(a0, 1e-300))))
    kmax = float(model.rates.max()) if model.nr else 0.0
    bmax = 61 - int(math.floor(math.log2(kmax))) if kmax > 0 else 10 ** 6    # finest scale keeping every constant < 2^62
    bits = min(bits, bmax, SCALE_MAX)                     # (a0 ~ 0 at x0, or a quiet pilot, gave scales that zeroed them)
    if kmax == 0 and not model.has_functions:            # every constant 0 (sweep part 4 N5: OverflowError 34): nothing
        model.set_scale(0, rounding=rounding)            # fires at any scale
        return 0.0, 0.0
    while True:                                           # pilot scale: generous headroom, coarse rates
        try:
            model.set_scale(bits, rounding="ignore"); break
        except ValueError:
            bits += 1
    first = bits
    if pilot_events is not None and int(pilot_events) < 1:
        raise ValueError("choose_scale: pilot_events must be at least 1, or None for no cap; got %r" % (pilot_events,))
    while True:
        cap = None if (make_engine or pilot_events is None or (bits == first and not cap_first)) else int(pilot_events)
        if cap is not None:
            from . import pilotcap
        if make_engine:
            eng = make_engine(model)
        elif model.has_functions:
            eng = (pilotcap.module("compact", cap) if cap else ck).CpuEngine5(model, ck.capacity_for(model.ns, model.ns))
        else:
            eng = (pilotcap.module("network", cap).CpuEngine2 if cap else CpuEngine2)(model, 6 if model.tree(6)[2] <= 4 else 8)
        out = eng.segment(np.tile(model.x0, (64, 1)), 99, tau, 1)
        if not (out["events"] < 0).any():
            break
        if sk.flag_of(out["events"]) == "count":         # no scale clears it (audit 1 Dec 2026 A2)
            raise OverflowError("pilot run: a species count passed 2^31 - 1 within tau = %g, which the kernels' int32 "
                                "counts cannot hold (no fixed-point scale changes that); shorten tau, or rescale the "
                                "model's amounts" % tau)
        if cap is not None and pilotcap.capped(out["events"]):
            raise OverflowError("pilot run at 2^%d passed its event budget (pilot_events = %d per walker) within tau = %g%s; "
                                "shorten tau, or raise pilot_events (None: no cap)" % (bits, cap, tau, "" if bits == first else
                                " (the pilot at 2^%d overflowed the fixed-point range)" % first))
        nxt = bits - PILOT_COARSER_BITS                  # overflowed: the same pilot, coarser, but never so coarse
        while nxt < bits:                                 # that the smallest constant rounds to zero
            try:
                model.set_scale(nxt, rounding="ignore"); break
            except ValueError:
                nxt += 1
        if nxt >= bits:
            raise OverflowError("pilot run overflowed the fixed-point range (first pilot at 2^%d, last at 2^%d; no "
                                "coarser scale holds the smallest rate constant)" % (first, bits))
        bits = nxt
    if model.has_functions and out.get("X") is not None:
        model.note_states(out["X"])                       # sizes the function tables
    peak = float(out["max_total"].max()) / 2.0 ** model.scale_bits
    bits = min(62 - headroom_bits - int(math.ceil(math.log2(max(peak, 1e-300)))), bmax, SCALE_MAX)
    model.set_scale(bits, rounding=rounding)
    return peak, float(out["events"].mean())


# ----------------------------------------------------------------------------- bngsim (CPU competitor)
def bngsim_run(net_path, t_end, n_rep, threads, stats=False, seed=1):
    """n_rep independent bngsim SSA runs from the model's initial state, through its replicate driver."""
    import bngsim
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = bngsim.Model.from_net(net_path)
        sim = bngsim.Simulator(model, method="ssa", reaction_stats=True) if stats else bngsim.Simulator(model, method="ssa")
        t0 = time.perf_counter()
        res = sim.run_replicates(n_rep, t_span=(0.0, t_end), n_points=2, seed=seed, num_processors=threads)
        dt = time.perf_counter() - t0
    res = res if isinstance(res, list) else [res]
    final = np.array([r.species[-1] for r in res])
    out = {"seconds": dt, "final": final, "backend": str(res[0].ssa_diagnostics.get("propensity_backend", "?"))}
    if stats:
        out["counts"] = np.array([np.asarray(r.reaction_firing_counts)[-1] for r in res])
    return out


def _bngsim_worker(job):
    """Runs in its own process: `per` bngsim SSA runs of length t_end, each from a state bngsim itself has
    evolved for t_pre (untimed), timed after warm-up; and the same call with a near-zero time span, which
    measures bngsim's fixed cost per call."""
    net_path, t_end, per, seed, t_pre = job
    import bngsim
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = bngsim.Model.from_net(net_path)
        sim = bngsim.Simulator(model, method="ssa")
        sim.run(t_span=(0.0, t_end * 1e-3), n_points=2, seed=1); model.reset()

        def loop(span, start):
            dt = 0.0
            for r in range(per):
                model.reset()
                if start > 0:
                    sim.run(t_span=(0.0, start), n_points=2, seed=seed + 7919 + r)
                t0 = time.perf_counter()
                res = sim.run(t_span=(start, start + span), n_points=2, seed=seed + r)
                dt += time.perf_counter() - t0
            return dt, str(res.ssa_diagnostics.get("propensity_backend", "?"))
        dt, backend = loop(t_end, t_pre)
        overhead = min(loop(t_end * 1e-9, 0.0)[0], loop(t_end * 1e-9, 0.0)[0])
    return dt, overhead, backend


def _pool(fn, jobs):
    if len(jobs) == 1:
        return [fn(jobs[0])]
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    with ProcessPoolExecutor(len(jobs), mp_context=mp.get_context("spawn")) as ex:
        return list(ex.map(fn, jobs))


def bngsim_parallel(net_path, t_end, per, procs, seed=1, t_pre=0.0):
    """bngsim on `procs` cores at once, one process each. Returns replicates per second of pure simulation
    (fixed per-call cost removed), summed over processes, and the same with that cost left in."""
    outs = _pool(_bngsim_worker, [(net_path, t_end, per, seed + 1000 * k, t_pre) for k in range(procs)])
    net = sum(per / max(dt - ov, 0.25 * dt) for dt, ov, _ in outs)
    gross = sum(per / dt for dt, ov, _ in outs)
    return {"replicates_per_s": net, "replicates_per_s_gross": gross, "backend": outs[0][2],
            "call_overhead_ms": 1e3 * float(np.mean([ov for _, ov, _ in outs])) / per}


def _bngsim_stats_worker(job):
    net_path, t_pre, span, n, seed = job
    import bngsim
    finals, counts = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = bngsim.Model.from_net(net_path)
        sim = bngsim.Simulator(model, method="ssa", reaction_stats=True)
        for r in range(n):
            model.reset()
            if t_pre > 0:
                sim.run(t_span=(0.0, t_pre), n_points=2, seed=seed + 7919 + r)
            res = sim.run(t_span=(t_pre, t_pre + span), n_points=2, seed=seed + r)
            finals.append(np.asarray(res.species[-1], dtype=np.float64))
            counts.append(np.asarray(res.reaction_firing_counts, dtype=np.float64)[-1])
    return np.array(finals), np.array(counts)


def bngsim_segment_stats(net_path, t_pre, span, n_rep, procs, seed=1):
    """n_rep bngsim replicates of one segment that starts after t_pre: final counts and that segment's firing counts."""
    procs = max(1, min(procs, n_rep)); per = int(math.ceil(n_rep / procs))
    outs = _pool(_bngsim_stats_worker, [(net_path, t_pre, span, per, seed + 100003 * k) for k in range(procs)])
    return {"final": np.concatenate([o[0] for o in outs]), "counts": np.concatenate([o[1] for o in outs])}


# ----------------------------------------------------------------------------- main
class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, *a):
        line = " ".join(str(x) for x in a)
        print(line, flush=True)
        self.f.write(line + "\n"); self.f.flush()


def pick_device(want):
    """Select a CUDA device: by index ('0', 1), or by part of its name ('5070', 'RTX'); None prefers a '5060'. An
    all-digit string is an index only when there is a device with that index, so a model number such as '5070' is
    matched against the names instead of failing with IndexError. Returns (index, names)."""
    names = []
    for d in list(cuda.gpus):
        n = getattr(d, "name", "simulated device")
        names.append(n.decode() if isinstance(n, bytes) else str(n))
    idx = 0
    if want is not None and str(want).isdigit() and int(want) < len(names):
        idx = int(want)
    else:
        for i, n in enumerate(names):
            if (want or "5060").lower() in n.lower():
                idx = i; break
    cuda.select_device(idx)
    return idx, names


def zmax(a, b):
    """Largest |z| between two sets of replicate rows (columns = quantities), ignoring constant columns."""
    ma, mb = a.mean(0), b.mean(0)
    se = np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b))
    ok = se > 0
    z = np.zeros(len(ma)); z[ok] = (ma[ok] - mb[ok]) / se[ok]
    return z, ok
