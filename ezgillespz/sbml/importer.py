"""
SBML models for ezgillespz's exact kernels: libsbml reads the model, and it becomes a BioNetGen .net network
(ezgillespz.NetModel) that every engine of the package runs, plus the events and rules the network cannot hold.

What maps onto what
  species          a species whose amount can change (by reactions, events or as a boundary species set by an
                   event) is a state species; constant species are numbers. Boundary species are never changed by
                   reactions (left out of the stoichiometry). Initial amount, or initial concentration x compartment
                   size; it must be a whole number of molecules
  kinetic law      SBML's rate in substance/time is a propensity here (the discrete stochastic reading every SBML
                   stochastic simulator uses, as in the SBML Test Suite's stochastic cases). A species symbol means its
                   amount if hasOnlySubstanceUnits, else amount / compartment size. Each law is tested against mass
                   action: law(x) = c * prod_reactants x (x-1) ... (falling factorials, BioNetGen's convention) at 64
                   random states (relative error <= 1e-9, and zero wherever the falling factorial is zero). A law that
                   passes becomes a rate constant c; one that does not becomes a BioNetGen function of the species'
                   amounts, divided by the reactants' falling factorial (the kernels multiply it back), which the
                   package's generated and compact kernels evaluate exactly as for any functional rate law
  parameters       global and local parameters, compartment sizes, initial assignments of them: numbers, inlined
  function defs    expanded where they are called
  assignment rules a species or parameter defined by a rule is substituted into the laws that use it and computed
                   for the output; rate rules and algebraic rules are not supported (an error names them)
  events           a trigger "time >= T" (or > T) with constant T is a time event: the run is cut at T and the
                   assignments applied to every walker (exact: the process is Markov). Any other trigger without
                   `time` is a state event, fired by the walker right after the reaction that makes it true
                   (ezgillespz.sbml.events). Event delays, priorities and non-persistent triggers are not supported
  not supported    time in a kinetic law, non-integer stoichiometry, stoichiometry math,
                   fast reactions, variable compartments, the distrib and other packages

    from ezgillespz import sbml
    sm = sbml.load_sbml("model.xml")
    sm.model                   # the ezgillespz.NetModel
    print(sm.report())         # how each reaction and event was read
"""
import math, os

import numpy as np

try:
    import libsbml
except ImportError as _e:                                  # an optional dependency: pip install ezgillespz[sbml]
    raise ImportError("ezgillespz.sbml needs python-libsbml (pip install python-libsbml, or ezgillespz[sbml])") from _e

from ..network import NetModel


class SbmlError(ValueError):
    pass


# ----------------------------------------------------------------------------- expressions
# A small tree, independent of libsbml once read:
#   ("num", v) | ("name", id) | ("time",) | ("op", "+"|"-"|"*"|"/"|"^", [args]) | ("neg", a)
#   | ("call", fname, [args]) | ("rel", "<"|"<="|">"|">="|"=="|"!=", a, b) | ("and"|"or", [args]) | ("not", a)
#   | ("pw", [(value, cond), ...], otherwise)
_REL = {"AST_RELATIONAL_EQ": "==", "AST_RELATIONAL_NEQ": "!=", "AST_RELATIONAL_GT": ">", "AST_RELATIONAL_GEQ": ">=",
        "AST_RELATIONAL_LT": "<", "AST_RELATIONAL_LEQ": "<="}
_FUN1 = {"AST_FUNCTION_EXP": "exp", "AST_FUNCTION_LN": "ln", "AST_FUNCTION_ABS": "abs", "AST_FUNCTION_FLOOR": "floor",
         "AST_FUNCTION_CEILING": "ceil", "AST_FUNCTION_SIN": "sin", "AST_FUNCTION_COS": "cos", "AST_FUNCTION_TAN": "tan",
         "AST_FUNCTION_SINH": "sinh", "AST_FUNCTION_COSH": "cosh", "AST_FUNCTION_TANH": "tanh"}
_TYPES = {getattr(libsbml, k): k for k in dir(libsbml) if k.startswith(("AST_",)) and isinstance(getattr(libsbml, k), int)}


def _tree(node, fdefs, what):
    t = _TYPES.get(node.getType(), str(node.getType()))
    kids = [node.getChild(i) for i in range(node.getNumChildren())]
    rec = lambda n: _tree(n, fdefs, what)
    if node.isNumber():
        return ("num", float(node.getValue()))
    if t == "AST_NAME_TIME":
        return ("time",)
    if t == "AST_NAME_AVOGADRO":
        return ("num", 6.02214076e23)
    if t == "AST_NAME":
        return ("name", node.getName())
    if t == "AST_CONSTANT_PI":
        return ("num", math.pi)
    if t == "AST_CONSTANT_E":
        return ("num", math.e)
    if t == "AST_CONSTANT_TRUE":
        return ("num", 1.0)
    if t == "AST_CONSTANT_FALSE":
        return ("num", 0.0)
    if t == "AST_PLUS":
        return ("op", "+", [rec(k) for k in kids]) if kids else ("num", 0.0)
    if t == "AST_TIMES":
        return ("op", "*", [rec(k) for k in kids]) if kids else ("num", 1.0)
    if t == "AST_MINUS":
        return ("neg", rec(kids[0])) if len(kids) == 1 else ("op", "-", [rec(k) for k in kids])
    if t == "AST_DIVIDE":
        return ("op", "/", [rec(k) for k in kids])
    if t in ("AST_POWER", "AST_FUNCTION_POWER"):
        return ("op", "^", [rec(k) for k in kids])
    if t == "AST_FUNCTION_ROOT":
        deg, arg = (rec(kids[0]), rec(kids[1])) if len(kids) == 2 else (("num", 2.0), rec(kids[0]))
        return ("op", "^", [arg, ("op", "/", [("num", 1.0), deg])])
    if t == "AST_FUNCTION_LOG":
        if len(kids) == 2:
            return ("op", "/", [("call", "ln", [rec(kids[1])]), ("call", "ln", [rec(kids[0])])])
        return ("op", "/", [("call", "ln", [rec(kids[0])]), ("num", math.log(10.0))])
    if t in _FUN1:
        return ("call", _FUN1[t], [rec(kids[0])])
    if t in _REL:
        if len(kids) != 2:
            raise SbmlError("%s: a relation of %d arguments" % (what, len(kids)))
        return ("rel", _REL[t], rec(kids[0]), rec(kids[1]))
    if t == "AST_LOGICAL_AND":
        return ("and", [rec(k) for k in kids])
    if t == "AST_LOGICAL_OR":
        return ("or", [rec(k) for k in kids])
    if t == "AST_LOGICAL_NOT":
        return ("not", rec(kids[0]))
    if t == "AST_FUNCTION_PIECEWISE":
        pieces = [(rec(kids[i]), rec(kids[i + 1])) for i in range(0, len(kids) - 1, 2)]
        other = rec(kids[-1]) if len(kids) % 2 else ("num", float("nan"))
        return ("pw", pieces, other)
    if t == "AST_FUNCTION":
        name = node.getName()
        if name not in fdefs:
            raise SbmlError("%s: unknown function %r" % (what, name))
        args, body = fdefs[name]
        return _subst(body, dict(zip(args, [rec(k) for k in kids])))
    raise SbmlError("%s: the math construct %s is not supported" % (what, t))


def _split_net(e):
    """(f, g) if the law e is f - g, or a product / quotient with exactly one such factor (c * (f - g), (f - g) / c,
    as models write a reversible net flux in a compartment); else None. The other factors are taken as they are."""
    if e[0] == "op" and e[1] == "-" and len(e[2]) == 2:
        return e[2][0], e[2][1]
    if e[0] == "op" and e[1] == "*":
        parts = [_split_net(a) for a in e[2]]
        hit = [k for k, p in enumerate(parts) if p is not None]
        if len(hit) != 1:
            return None
        k = hit[0]
        f, g = parts[k]
        return (("op", "*", e[2][:k] + [f] + e[2][k + 1:]), ("op", "*", e[2][:k] + [g] + e[2][k + 1:]))
    if e[0] == "op" and e[1] == "/" and len(e[2]) == 2:
        p = _split_net(e[2][0])
        if p is not None:
            return ("op", "/", [p[0], e[2][1]]), ("op", "/", [p[1], e[2][1]])
    return None


def _subst(e, m):
    """e with each ("name", id) in m replaced by m[id]."""
    k = e[0]
    if k == "name":
        return m.get(e[1], e)
    if k in ("num", "time"):
        return e
    if k == "op":
        return ("op", e[1], [_subst(a, m) for a in e[2]])
    if k in ("neg", "not"):
        return (k, _subst(e[1], m))
    if k == "call":
        return ("call", e[1], [_subst(a, m) for a in e[2]])
    if k == "rel":
        return ("rel", e[1], _subst(e[2], m), _subst(e[3], m))
    if k in ("and", "or"):
        return (k, [_subst(a, m) for a in e[1]])
    if k == "pw":
        return ("pw", [(_subst(v, m), _subst(c, m)) for v, c in e[1]], _subst(e[2], m))
    raise AssertionError(k)


def _names(e, out=None):
    out = set() if out is None else out
    k = e[0]
    if k == "name":
        out.add(e[1])
    elif k == "time":
        out.add("<time>")
    elif k == "op" or k == "call":
        for a in e[2]:
            _names(a, out)
    elif k in ("neg", "not"):
        _names(e[1], out)
    elif k == "rel":
        _names(e[2], out); _names(e[3], out)
    elif k in ("and", "or"):
        for a in e[1]:
            _names(a, out)
    elif k == "pw":
        for v, c in e[1]:
            _names(v, out); _names(c, out)
        _names(e[2], out)
    return out


_NP = {"exp": np.exp, "ln": np.log, "abs": np.abs, "floor": np.floor, "ceil": np.ceil, "sin": np.sin, "cos": np.cos,
       "tan": np.tan, "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh}


def evaluate(e, env):
    """Value of e with names from env (numbers or NumPy arrays, broadcast)."""
    k = e[0]
    if k == "num":
        return e[1]
    if k == "name":
        return env[e[1]]
    if k == "time":
        return env["<time>"]
    if k == "neg":
        return -evaluate(e[1], env)
    if k == "op":
        vals = [evaluate(a, env) for a in e[2]]
        r = vals[0]
        for v in vals[1:]:
            with np.errstate(divide="ignore", invalid="ignore"):
                r = r + v if e[1] == "+" else r - v if e[1] == "-" else r * v if e[1] == "*" else r / v if e[1] == "/" else np.power(r, v)
        return r
    if k == "call":
        with np.errstate(divide="ignore", invalid="ignore"):
            return _NP[e[1]](evaluate(e[2][0], env))
    if k == "rel":
        a, b = evaluate(e[2], env), evaluate(e[3], env)
        return {"<": np.less, "<=": np.less_equal, ">": np.greater, ">=": np.greater_equal, "==": np.equal, "!=": np.not_equal}[e[1]](a, b) * 1.0
    if k == "and":
        r = 1.0
        for a in e[1]:
            r = r * (evaluate(a, env) != 0)
        return r * 1.0
    if k == "or":
        r = 0.0
        for a in e[1]:
            r = np.maximum(r, (evaluate(a, env) != 0) * 1.0)
        return r
    if k == "not":
        return (evaluate(e[1], env) == 0) * 1.0
    if k == "pw":
        out = evaluate(e[2], env)
        for v, c in reversed(e[1]):
            out = np.where(evaluate(c, env) != 0, evaluate(v, env), out)
        return out
    raise AssertionError(k)


def bng_text(e, name_of):
    """e as a BioNetGen expression; name_of(id) gives the text for a name (an observable, a number)."""
    k = e[0]
    if k == "num":
        return repr(float(e[1])) if e[1] >= 0 else "(%r)" % float(e[1])
    if k == "name":
        return name_of(e[1])
    if k == "time":
        raise SbmlError("time in a kinetic law is not supported yet")
    if k == "neg":
        return "(-%s)" % bng_text(e[1], name_of)
    if k == "op":
        return "(" + (" %s " % e[1]).join(bng_text(a, name_of) for a in e[2]) + ")"
    if k == "call":
        return "%s(%s)" % (e[1], bng_text(e[2][0], name_of))
    if k == "rel":
        return "(%s %s %s)" % (bng_text(e[2], name_of), e[1], bng_text(e[3], name_of))
    if k in ("and", "or"):
        return "(" + (" && " if k == "and" else " || ").join(bng_text(a, name_of) for a in e[1]) + ")"
    if k == "not":
        return "(!%s)" % bng_text(e[1], name_of)
    if k == "pw":
        out = bng_text(e[2], name_of)
        for v, c in reversed(e[1]):
            out = "if(%s, %s, %s)" % (bng_text(c, name_of), bng_text(v, name_of), out)
        return out
    raise AssertionError(k)


# ----------------------------------------------------------------------------- the model
class Event:
    def __init__(self, eid, kind, trigger, assigns, T=None, initial_value=True):
        self.id, self.kind, self.trigger, self.assigns, self.T, self.initial_value = eid, kind, trigger, assigns, T, initial_value

    def __repr__(self):
        return "Event(%s, %s%s, %d assignments)" % (self.id, self.kind, "" if self.T is None else " at t=%g" % self.T, len(self.assigns))


class SbmlModel:
    """An SBML model read for the exact kernels. model: the NetModel; state: SBML ids of its species in order;
    events: Event list (time events sorted by time); outputs computed by values()."""

    def __init__(self, src):
        doc = libsbml.readSBMLFromFile(src) if os.path.exists(src) else libsbml.readSBMLFromString(src)
        errs = [doc.getError(i) for i in range(doc.getNumErrors()) if doc.getError(i).getSeverity() >= libsbml.LIBSBML_SEV_ERROR]
        if errs:
            raise SbmlError("libsbml: " + "; ".join(e.getMessage().strip() for e in errs[:3]))
        m = doc.getModel()
        if m is None:
            raise SbmlError("no model in the document")
        self.source = src if os.path.exists(src) else "<string>"
        self.name = m.getId() or "sbml"
        self.notes = []
        for plugin in range(doc.getNumPlugins()):
            p = doc.getPlugin(plugin)
            nm = p.getPackageName() if p is not None else "core"
            if nm in ("comp", "distrib", "multi", "arrays", "spatial", "qual", "dyn") and doc.isPackageEnabled(nm):
                raise SbmlError("SBML package %r is used by the model and not supported" % nm)
        fdefs = {}
        for fd in m.getListOfFunctionDefinitions():
            lam = fd.getMath()
            args = [lam.getChild(i).getName() for i in range(lam.getNumChildren() - 1)]
            fdefs[fd.getId()] = (args, _tree(lam.getChild(lam.getNumChildren() - 1), fdefs, "function %s" % fd.getId()))
        T = lambda node, what: _tree(node, fdefs, what)

        # ---- numbers: parameters, compartments; rules and initial assignments over them
        num = {}
        for p in m.getListOfParameters():
            num[p.getId()] = p.getValue() if p.isSetValue() else float("nan")
        for c in m.getListOfCompartments():
            if not c.getConstant():
                raise SbmlError("compartment %s changes size: not supported" % c.getId())
            num[c.getId()] = c.getSize() if c.isSetSize() else 1.0
            if not c.isSetSize():
                self.notes.append("compartment %s has no size: taken as 1" % c.getId())
        self.rules = {}
        for r in m.getListOfRules():
            if r.isAssignment():
                self.rules[r.getVariable()] = T(r.getMath(), "rule for %s" % r.getVariable())
            else:
                raise SbmlError("%s for %s: only assignment rules are supported" % (r.getElementName(), getattr(r, "getVariable", lambda: "?")()))
        species = list(m.getListOfSpecies())
        sp_ids = [s.getId() for s in species]
        self.sp_comp = {s.getId(): s.getCompartment() for s in species}
        self.sp_hosu = {s.getId(): bool(s.getHasOnlySubstanceUnits()) for s in species}
        init = {}
        for s in species:
            if s.isSetInitialAmount():
                init[s.getId()] = s.getInitialAmount()
            elif s.isSetInitialConcentration():
                init[s.getId()] = s.getInitialConcentration() * num[s.getCompartment()]
            else:
                init[s.getId()] = float("nan")
        ia = {a.getSymbol(): T(a.getMath(), "initial assignment of %s" % a.getSymbol()) for a in m.getListOfInitialAssignments()}
        for _ in range(len(ia) + 1):                    # in dependency order (a few passes)
            for sym, e in ia.items():
                try:
                    v = float(evaluate(e, self._env(num, init)))
                except KeyError:
                    continue
                if sym in init:
                    init[sym] = v if self.sp_hosu[sym] else v * num[self.sp_comp[sym]]
                else:
                    num[sym] = v
        self.num = num

        # ---- events (read first: they decide which species are state species)
        self.events = []
        targets = set()
        for e in m.getListOfEvents():
            eid = e.getId() or "event%d" % len(self.events)
            if e.isSetDelay():
                raise SbmlError("event %s has a delay: not supported" % eid)
            if e.isSetPriority():
                raise SbmlError("event %s has a priority: not supported" % eid)
            trig = e.getTrigger()
            if hasattr(trig, "isSetPersistent") and trig.isSetPersistent() and not trig.getPersistent():
                raise SbmlError("event %s: non-persistent trigger not supported" % eid)
            iv = trig.getInitialValue() if hasattr(trig, "isSetInitialValue") and trig.isSetInitialValue() else True
            te = T(trig.getMath(), "trigger of %s" % eid)
            assigns = [(a.getVariable(), T(a.getMath(), "assignment to %s" % a.getVariable())) for a in e.getListOfEventAssignments()]
            for v, _e in assigns:
                if v not in sp_ids:
                    raise SbmlError("event %s assigns %s: only species can be assigned" % (eid, v))
                targets.add(v)
            Tt = None
            if te[0] == "rel" and te[1] in (">=", ">") and te[2] == ("time",) and "<time>" not in _names(te[3]) and not (_names(te[3]) & set(sp_ids)):
                Tt = float(evaluate(te[3], self._env(num, init)))
            elif te[0] == "rel" and te[1] in ("<=", "<") and te[3] == ("time",) and not (_names(te[2]) & set(sp_ids)):
                Tt = float(evaluate(te[2], self._env(num, init)))
            if Tt is not None:
                self.events.append(Event(eid, "time", te, assigns, T=Tt, initial_value=iv))
            elif "<time>" in _names(te):
                raise SbmlError("event %s: a trigger mixing time and species is not supported" % eid)
            else:
                self.events.append(Event(eid, "state", te, assigns, initial_value=iv))
        self.events.sort(key=lambda ev: (ev.kind != "time", ev.T if ev.T is not None else 0.0))

        # ---- state species
        self.state, self.const = [], {}
        for s in species:
            sid = s.getId()
            if sid in self.rules:
                continue
            if s.getConstant() and not s.getBoundaryCondition() and sid not in targets:
                self.const[sid] = init[sid]; continue
            if s.getConstant() and s.getBoundaryCondition() and sid not in targets:
                self.const[sid] = init[sid]; continue
            self.state.append(sid)
        idx = {sid: k for k, sid in enumerate(self.state)}
        self.idx = idx
        x0 = []
        for sid in self.state:
            v = init[sid]
            if not np.isfinite(v) or abs(v - round(v)) > 1e-9 or v < 0:
                raise SbmlError("species %s starts at %r molecules: must be a whole number >= 0" % (sid, v))
            x0.append(int(round(v)))
        self.x0 = np.array(x0, np.int64)
        boundary = {s.getId() for s in species if s.getBoundaryCondition()}
        self.boundary = boundary

        # ---- reactions
        self.reactions = []                              # (id, reactants [k...], products [k...], kind, c or law, note)
        fns = []
        used_obs = set()
        rng = np.random.default_rng(20261011)
        for r in m.getListOfReactions():
            rid = r.getId()
            if r.isSetFast() and r.getFast():
                raise SbmlError("reaction %s is fast: not supported" % rid)
            kl = r.getKineticLaw()
            if kl is None or kl.getMath() is None:
                raise SbmlError("reaction %s has no kinetic law" % rid)
            local = {}
            for p in list(kl.getListOfParameters()) + (list(kl.getListOfLocalParameters()) if hasattr(kl, "getListOfLocalParameters") else []):
                local[p.getId()] = p.getValue()
            law = T(kl.getMath(), "kinetic law of %s" % rid)
            law = self._inline(law, local)
            if "<time>" in _names(law):
                raise SbmlError("reaction %s: time in the kinetic law is not supported yet" % rid)
            rs, ps = [], []
            for lst, out in ((r.getListOfReactants(), rs), (r.getListOfProducts(), ps)):
                for sr in lst:
                    sid = sr.getSpecies()
                    if sr.isSetStoichiometryMath() if hasattr(sr, "isSetStoichiometryMath") else False:
                        raise SbmlError("reaction %s: stoichiometry math not supported" % rid)
                    st = sr.getStoichiometry() if sr.isSetStoichiometry() else 1.0
                    if abs(st - round(st)) > 1e-12 or st < 0:
                        raise SbmlError("reaction %s: stoichiometry %g of %s is not a whole number" % (rid, st, sid))
                    if sid in boundary or sid in self.const:
                        continue
                    if sid in self.rules:
                        raise SbmlError("reaction %s changes %s, which a rule defines" % (rid, sid))
                    out += [idx[sid]] * int(round(st))
            rs.sort(); ps.sort()
            txt = libsbml.formulaToL3String(kl.getMath())
            fg = _split_net(law) if r.getReversible() else None
            if fg is not None:
                # a reversible reaction with a net law f - g (also c * (f - g), (f - g) / c): two channels, rs -> ps
                # at f and ps -> rs at g (sweep 16 Nov front-ends 1: read as one channel at f - g, the reverse flux
                # was clamped to 0)
                halves = [(rid, rs, ps, fg[0], txt + "  [forward part]"),
                          (rid + "_rev", ps, rs, fg[1], txt + "  [reverse part]")]
                self.notes.append("reaction %s is reversible with law f - g: split into %s (f) and %s_rev (g)" % (rid, rid, rid))
            else:
                halves = [(rid, rs, ps, law, txt)]
            for hid, hrs, hps, hlaw, htxt in halves:
                self._add_reaction(hid, hrs, hps, hlaw, htxt, bool(r.getReversible()), fns, used_obs, rng)
        self.functions = fns
        self.used_obs = sorted(used_obs)
        self.model = NetModel(self.net_text(), self.name)
        self.time_events = [e for e in self.events if e.kind == "time"]
        self.state_events = [e for e in self.events if e.kind == "state"]

    # ---- helpers
    def _env(self, num, amounts):
        env = dict(num)
        for sid, a in amounts.items():
            env[sid] = a if self.sp_hosu.get(sid, True) else a / num[self.sp_comp[sid]]
        return env

    def _inline(self, e, local):
        """Local parameters, then rules (repeatedly, rules may use rules), then global numbers inlined; species
        names stay names."""
        e = _subst(e, {k: ("num", v) for k, v in local.items()})
        for _ in range(len(self.rules) + 1):
            if not (_names(e) & set(self.rules)):
                break
            e = _subst(e, self.rules)
        sp = set(self.sp_comp)
        e = _subst(e, {k: ("num", v) for k, v in self.num.items() if k not in sp})
        e = _subst(e, {k: ("num", v if self.sp_hosu[k] else v / self.num[self.sp_comp[k]]) for k, v in self.const.items()})
        left = _names(e) - sp - {"<time>"}
        if left:
            raise SbmlError("unknown names %s" % sorted(left))
        return e

    def _law_fn(self, law):
        """law as a function of an (n, S) array of state amounts."""
        def f(X):
            env = {}
            for sid, k in self.idx.items():
                a = X[:, k].astype(np.float64)
                env[sid] = a if self.sp_hosu[sid] else a / self.num[self.sp_comp[sid]]
            v = evaluate(law, env)
            return np.broadcast_to(np.asarray(v, np.float64), (len(X),)).copy()
        return f

    def _mass_action(self, f, rs, rng):
        """c if f(x) = c * prod falling factorials of the reactants at 64 random states (and the start), else None."""
        S = len(self.state)
        X = np.concatenate([rng.integers(0, 8, (24, S)), rng.integers(0, 60, (24, S)), rng.integers(0, 5000, (16, S)),
                            self.x0[None, :]]).astype(np.int64)
        h = np.ones(len(X))
        prev, mlt = None, 0
        for k in rs:
            mlt = mlt + 1 if k == prev else 0
            prev = k
            h = h * np.maximum(X[:, k] - mlt, 0)
        v = f(X)
        if not np.isfinite(v).all():
            return None
        star = np.zeros(S, np.int64)
        for k in rs:
            star[k] += 1
        hs = 1.0
        for k in set(rs):
            hs *= math.factorial(rs.count(k))
        c = float(f(star[None, :])[0]) / hs
        err = np.abs(v - c * h)
        tol = 1e-9 * np.maximum(np.abs(v), np.abs(c * h)) + 1e-300
        return c if (err <= tol).all() else None

    def _add_reaction(self, rid, rs, ps, law, txt, reversible, fns, used_obs, rng):
        f = self._law_fn(law)
        c = self._mass_action(f, rs, rng)
        if c is not None:
            if c < 0:
                raise SbmlError("reaction %s: negative rate constant %g" % (rid, c))
            if c == 0:
                self.notes.append("reaction %s has rate 0: left out" % rid)
                return
            self.reactions.append((rid, rs, ps, "mass action", c, txt))
            return
        self._refuse_negative_law(rid, f, txt, reversible)   # irreversible too (sweep 1 Dec B2): never clamp to 0
        self._refuse_firing_without_reactants(rid, f, rs, txt)
        h = self._ff_text(rs)
        body = bng_text(law, self._obs_name(used_obs))
        expr = body if not rs else "(%s) / (%s)" % (body, h(self._obs_name(used_obs)))
        fns.append(expr)
        self.reactions.append((rid, rs, ps, "function", "f%d" % len(fns), txt))

    def _refuse_negative_law(self, rid, f, txt, reversible=True):
        """A functional law (reversible and not of the form f - g, or irreversible) that is < 0 somewhere: its net flux
        runs backwards there, which one channel cannot carry (the propensity would be clamped to 0). Checked at the start
        state and at random states; refused by name."""
        S = len(self.state)
        rng = np.random.default_rng(20261128)
        X = np.concatenate([rng.integers(0, 8, (24, S)), rng.integers(0, 60, (24, S)), rng.integers(0, 5000, (16, S)),
                            self.x0[None, :]]).astype(np.int64)
        with np.errstate(all="ignore"):
            v = f(X)
        bad = np.nonzero(v < 0)[0]
        if len(bad):
            x = X[bad[0]]
            at = {self.state[k]: int(x[k]) for k in range(S)}
            if reversible:
                raise SbmlError("reaction %s is reversible and its law '%s' is negative (%.4g at %s): write the law as "
                                "forward - reverse (it is then split into two channels) or as two irreversible reactions"
                                % (rid, txt, v[bad[0]], at))
            raise SbmlError("reaction %s is irreversible but its law '%s' is negative (%.4g at %s), which one channel "
                            "cannot carry (it would be clamped to 0): mark it reversible with the law written as "
                            "forward - reverse (it is then split into two channels), or write two irreversible reactions"
                            % (rid, txt, v[bad[0]], at))

    def _refuse_firing_without_reactants(self, rid, f, rs, txt):
        """A functional law is stored as law / (falling factorial of the reactants), so it must be 0 wherever the
        reactants are not all present: a law > 0 there (e.g. 'C*k*A*A' for 2A -> ..., which is k/V at A = 1) is a
        channel that fires without its reactants -- not a CTMC on the non-negative integers -- and its stored
        propensity would be inf * 0 = NaN. Checked at random states with one reactant at a time set one copy short
        (and at 0), plus the start state made short the same way; refused by name."""
        if not rs:
            return
        S = len(self.state)
        rng = np.random.default_rng(20261111)                # its own draws: the mass-action test's stay as they were
        X = np.concatenate([rng.integers(0, 8, (24, S)), rng.integers(0, 60, (24, S)), rng.integers(0, 5000, (16, S)),
                            self.x0[None, :]]).astype(np.int64)
        need = np.zeros(S, np.int64)
        for k in rs:
            need[k] += 1
        short = []
        for k in sorted(set(rs)):
            for a in sorted({0, int(need[k]) - 1}):
                Y = X.copy()
                Y[:, k] = a
                short.append(Y)
        short = np.concatenate(short)
        with np.errstate(all="ignore"):
            v = f(short)
        bad = np.nonzero(v > 0)[0]
        if len(bad):
            x = short[bad[0]]
            raise SbmlError("reaction %s: law > 0 where its reactants are not all present (law '%s' = %.4g at %s): it "
                            "would fire without them; write it with falling factorials, e.g. A * (A - 1/size) for a "
                            "dimer in concentrations" % (rid, txt, v[bad[0]], {self.state[k]: int(x[k]) for k in set(rs)}))

    def _obs_name(self, used):
        def name_of(sid):
            if sid not in self.idx:
                raise SbmlError("name %s in a functional law" % sid)
            used.add(sid)
            o = "obs_%s" % sid
            return o if self.sp_hosu[sid] else "(%s / %r)" % (o, float(self.num[self.sp_comp[sid]]))
        return name_of

    def _ff_text(self, rs):
        def h(name_of):
            parts, prev, mlt = [], None, 0
            for k in rs:
                mlt = mlt + 1 if k == prev else 0
                prev = k
                sid = self.state[k]
                name_of(sid)
                o = "obs_%s" % sid
                parts.append(o if mlt == 0 else "(%s - %d)" % (o, mlt))
            return " * ".join(parts)
        return h

    def net_text(self):
        out = ["# from SBML: %s" % self.source, "begin parameters", "end parameters"]
        if self.functions:
            out += ["begin functions"] + ["    %d f%d() %s" % (j + 1, j + 1, fx) for j, fx in enumerate(self.functions)] + ["end functions"]
        out.append("begin species")
        out += ["    %d %s() %d" % (k + 1, sid, self.x0[k]) for k, sid in enumerate(self.state)]
        out += ["end species", "begin reactions"]
        for j, (rid, rs, ps, kind, c, _txt) in enumerate(self.reactions):
            out.append("    %d %s %s %s" % (j + 1, ",".join(str(k + 1) for k in rs) or "0", ",".join(str(k + 1) for k in ps) or "0",
                                            ("%.17g" % c) if kind == "mass action" else c))
        out.append("end reactions")
        if self.used_obs:
            out += ["begin groups"] + ["    %d obs_%s %d" % (g + 1, sid, self.idx[sid] + 1) for g, sid in enumerate(self.used_obs)] + ["end groups"]
        return "\n".join(out) + "\n"

    # ---- values for output and events
    def env_of(self, X, t=None):
        """Every SBML species (amount and concentration) for (n, S) state amounts X: {id: amount array}, rules applied."""
        n = len(X)
        amt = {sid: X[:, k].astype(np.float64) for sid, k in self.idx.items()}
        for sid, v in self.const.items():
            amt[sid] = np.full(n, float(v))
        env = dict(self.num)
        for sid, a in amt.items():
            env[sid] = a if self.sp_hosu[sid] else a / self.num[self.sp_comp[sid]]
        if t is not None:
            env["<time>"] = t
        for _ in range(len(self.rules) + 1):
            for v, e in self.rules.items():
                try:
                    val = np.broadcast_to(np.asarray(evaluate(e, env), np.float64), (n,)).copy()
                except KeyError:
                    continue
                env[v] = val
                if v in self.sp_comp:
                    amt[v] = val if self.sp_hosu[v] else val * self.num[self.sp_comp[v]]
        return amt, env

    def values(self, X, var, concentration=False, t=None):
        """An output variable (species, or a parameter or rule) for (n, S) state amounts X."""
        amt, env = self.env_of(np.asarray(X), t)
        if var in amt:
            a = amt[var]
            return a / self.num[self.sp_comp[var]] if concentration else a
        if var in env:
            return np.broadcast_to(np.asarray(env[var], np.float64), (len(X),))
        raise SbmlError("no variable %s" % var)

    def apply(self, event, X, t=None):
        """Apply an event's assignments (values from the state at the trigger) to the walkers X (n, S) in place."""
        amt, env = self.env_of(X, t)
        new = []
        for v, e in event.assigns:
            val = np.broadcast_to(np.asarray(evaluate(e, env), np.float64), (len(X),))
            a = val if self.sp_hosu[v] else val * self.num[self.sp_comp[v]]
            if not np.all(np.abs(a - np.rint(a)) < 1e-9) or (a < 0).any():
                raise SbmlError("event %s sets %s to a value that is not a whole number of molecules" % (event.id, v))
            new.append((self.idx[v], np.rint(a).astype(X.dtype)))
        for k, a in new:
            X[:, k] = a

    def report(self):
        lines = ["%s: %d state species (%s), %d constants, %d reactions (%d mass action, %d functional), %d time events, %d state events, %d rules"
                 % (self.name, len(self.state), ", ".join(self.state), len(self.const), len(self.reactions),
                    sum(r[3] == "mass action" for r in self.reactions), sum(r[3] == "function" for r in self.reactions),
                    len(self.time_events), len(self.state_events), len(self.rules))]
        for rid, rs, ps, kind, c, txt in self.reactions:
            lines.append("    %-10s %s -> %s   %-11s %s   (law: %s)" % (rid, "+".join(self.state[k] for k in rs) or "0",
                         "+".join(self.state[k] for k in ps) or "0", kind, ("%.6g" % c) if kind == "mass action" else self.functions[int(c[1:]) - 1], txt))
        for e in self.events:
            lines.append("    event %s: %s" % (e.id, e))
        lines += ["    note: " + n for n in self.notes]
        return "\n".join(lines)


def load_sbml(src):
    return SbmlModel(src)
