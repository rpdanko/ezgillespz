"""
BioNetGen's local functions (rate laws that depend on the matched species or molecule) for the Rust engine.

A rule's rate law is local when it is a Function with arguments (%x tags: on a whole reactant pattern, the species it
matches; on a molecule, that molecule) or a FunctionProduct (two such functions, one per reactant). Each function is
expanded into an expression whose leaves are numbers and local values: an observable applied to a tag, Obs(x),
evaluated on the species (pattern tag) or rooted at the molecule (molecule tag), as BioNetGen's Observable::evaluate.
The expression must depend on one reactant pattern only (a FunctionProduct: one per function); it becomes a factor
on that pattern, compiled to a small stack program the engine runs on each match (model.rs, Factor::eval).

Not handled (refused): a local function that also reads a global observable or a global function of observables
(mixed scope), and a single function whose tags are on both reactant patterns.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
from .. import bng_expr

BIN = {"+": 0, "-": 1, "*": 2, "/": 3, "^": 4, "<": 5, ">": 6, "<=": 7, ">=": 8, "==": 9, "!=": 10, "&&": 11, "||": 12}
CALL = {"exp": 0, "ln": 1, "log": 1, "log10": 2, "log2": 3, "sqrt": 4, "abs": 5, "floor": 6, "ceil": 7, "rint": 8,
        "sign": 9, "sin": 10, "cos": 11, "tan": 12, "asin": 13, "acos": 14, "atan": 15, "sinh": 16, "cosh": 17,
        "tanh": 18, "asinh": 19, "acosh": 20, "atanh": 21}


class LocalError(ValueError):
    pass


def _number(text, env):
    try:
        return float(text)
    except (TypeError, ValueError):
        t = bng_expr.parse(str(text), lambda n, c: ("num", float(env[n])) if n in env else None)
        if t[0] != "num":
            raise LocalError("cannot evaluate %r" % text)
        return t[1]


def params(model):
    env = {}
    for k, v in model.params.items():
        env[k] = _number(v, env)
    return env


def is_local(rule):
    rl = rule.ratelaw
    return (rl["type"] == "Function" and bool(rl["args"])) or rl["type"] == "FunctionProduct"


def factors(model, rule, env=None):
    """The rule's local rate law as [(pattern, expression tree)], or None if it has none."""
    if not is_local(rule):
        return None
    env = params(model) if env is None else env
    rl = rule.ratelaw
    parts = [(rl["name"], rl["args"])] if rl["type"] == "Function" else [(rl["name1"], rl["args1"]), (rl["name2"], rl["args2"])]
    obs_names = [o[0] for o in model.observables]
    out = []
    for fname, args in parts:
        tags = {}
        for aid, atype, value in args:
            if value not in rule.tags:
                raise LocalError("rule %s: argument %s refers to %s, not a reactant pattern or molecule" % (rule.name, aid, value))
            tags[aid] = rule.tags[value]
        tree = _expand(model, fname, [("tag", t) for t in [tags[a] for a, _, _ in args]], env, obs_names, rule.name, 0)
        pats = set()
        _tag_patterns(tree, pats)
        if len(pats) > 1:
            raise LocalError("rule %s: a local function of tags on both reactant patterns (not a product of one per pattern)" % rule.name)
        out.append((pats.pop() if pats else 0, tree))
    return out


def _tag_patterns(a, acc):
    if a[0] == "loc":
        acc.add(a[2][0])
    elif a[0] == "un":
        _tag_patterns(a[2], acc)
    elif a[0] == "bin":
        _tag_patterns(a[2], acc); _tag_patterns(a[3], acc)
    elif a[0] == "call":
        for x in a[2]:
            _tag_patterns(x, acc)


def _expand(model, fname, actual, env, obs_names, rname, depth):
    """Function fname applied to actual arguments (nodes ("tag", tag)): its expression with formal arguments bound."""
    if depth > 32:
        raise LocalError("rule %s: functions nested too deep" % rname)
    if fname not in model.functions:
        raise LocalError("rule %s: unknown function %s" % (rname, fname))
    f = model.functions[fname]
    if len(f["args"]) != len(actual):
        raise LocalError("rule %s: function %s takes %d arguments" % (rname, fname, len(f["args"])))
    bind = dict(zip(f["args"], actual))

    def resolve(name, called):
        if name in bind:
            return bind[name]
        if name in env:
            return ("num", float(env[name]))
        if name in model.functions and not model.functions[name]["args"]:
            t = _expand(model, name, [], env, obs_names, rname, depth + 1)
            if _has(t, ("loc", "obs")):
                raise LocalError("rule %s: local function reads %s, a global function of observables (mixed scope)" % (rname, name))
            return t
        if name in obs_names:
            raise LocalError("rule %s: local function reads observable %s globally (mixed scope)" % (rname, name))
        if name in ("time", "t"):
            raise LocalError("time() in a local function")
        return None

    def call(name, args):
        if name in obs_names:
            if len(args) != 1 or args[0][0] != "tag":
                raise LocalError("rule %s: observable %s applied to something other than a tag" % (rname, name))
            return ("loc", obs_names.index(name), args[0][1])
        if name in model.functions:
            if not all(a[0] == "tag" for a in args):
                raise LocalError("rule %s: function %s called with an expression for a tag" % (rname, name))
            return _expand(model, name, args, env, obs_names, rname, depth + 1)
        return None

    return bng_expr.parse(f["expr"], resolve, call)


def _has(a, kinds):
    if a[0] in kinds:
        return True
    if a[0] == "un":
        return _has(a[2], kinds)
    if a[0] == "bin":
        return _has(a[2], kinds) or _has(a[3], kinds)
    if a[0] == "call":
        return any(_has(x, kinds) for x in a[2])
    return False


def compile_factor(p, tree):
    """(pattern, program [(op, value)], locals [(observable, molecule or -1)]) for the engine."""
    locals_, prog = [], []

    def loc(oi, tag):
        key = (oi, tag[1] if len(tag) == 2 else -1)
        if key not in locals_:
            locals_.append(key)
        return locals_.index(key)

    def emit(a):
        k = a[0]
        if k == "num":
            prog.append(("c", float(a[1])))
        elif k == "loc":
            prog.append(("v", float(loc(a[1], a[2]))))
        elif k == "tag":
            raise LocalError("a tag used as a number")
        elif k == "un":
            emit(a[2]); prog.append(("neg", 0.0) if a[1] == "-" else ("not", 0.0))
        elif k == "bin":
            emit(a[2]); emit(a[3]); prog.append(("bin", float(BIN[a[1]])))
        elif k == "call":
            name, args = a[1], a[2]
            if name == "if":
                for x in args:
                    emit(x)
                prog.append(("if", 0.0))
            elif name in ("min", "max"):
                for x in args:
                    emit(x)
                prog.append((name, float(len(args))))
            elif name in ("sum", "avg"):
                emit(args[0])
                for x in args[1:]:
                    emit(x); prog.append(("bin", 0.0))
                if name == "avg":
                    prog.append(("c", float(len(args)))); prog.append(("bin", 3.0))
            elif name in CALL:
                emit(args[0]); prog.append(("call", float(CALL[name])))
            else:
                raise LocalError("function %s in a local rate law" % name)
        else:
            raise LocalError("cannot compile %r" % (a,))
    emit(tree)
    return p, prog, locals_


def rule_local_json(model, rule, env=None):
    fs = factors(model, rule, env)
    if fs is None:
        return None
    out = []
    for p, tree in fs:
        p, prog, locals_ = compile_factor(p, tree)
        out.append({"p": p, "prog": [[o, v] for o, v in prog], "locals": [[oi, mi] for oi, mi in locals_]})
    return {"factors": out}
