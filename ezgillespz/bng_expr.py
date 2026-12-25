"""
BioNetGen function expressions: parse, evaluate on the host, and emit Python source for the kernels.

Grammar (as BioNetGen writes it in .net files): numbers, names, calls, parentheses, the operators
+ - * / ^ (and **), comparisons == != > < >= <=, logic && || !, and if(condition, a, b).
A comparison or a logical operator gives 1.0 or 0.0. Unary minus binds less tightly than ^.

A parsed expression is a nested tuple:
    ("num", value) | ("obs", k) | ("fun", k) | ("un", op, a) | ("bin", op, a, b) | ("call", name, [args])
Names are resolved while parsing by a function supplied by the model loader, which turns a
parameter into ("num", value), an observable into ("obs", k) and a function into ("fun", k).
"""
import math, re
import numpy as np

_TOKEN = re.compile(r"\s*(?:(\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)|([A-Za-z_]\w*)|(\*\*|&&|\|\||==|!=|>=|<=|[-+*/^()<>!,]))")

# name -> (number of arguments, Python source template, NumPy function); None for "any number, at least 1"
CALLS = {
    "exp": (1, "math.exp(%s)", np.exp), "ln": (1, "math.log(%s)", np.log), "log": (1, "math.log(%s)", np.log),
    "log10": (1, "math.log10(%s)", np.log10), "log2": (1, "(math.log(%s) / 0.6931471805599453)", np.log2),
    "sqrt": (1, "math.sqrt(%s)", np.sqrt), "abs": (1, "math.fabs(%s)", np.abs),
    "sin": (1, "math.sin(%s)", np.sin), "cos": (1, "math.cos(%s)", np.cos), "tan": (1, "math.tan(%s)", np.tan),
    "asin": (1, "math.asin(%s)", np.arcsin), "acos": (1, "math.acos(%s)", np.arccos), "atan": (1, "math.atan(%s)", np.arctan),
    "sinh": (1, "math.sinh(%s)", np.sinh), "cosh": (1, "math.cosh(%s)", np.cosh), "tanh": (1, "math.tanh(%s)", np.tanh),
    "asinh": (1, "math.asinh(%s)", np.arcsinh), "acosh": (1, "math.acosh(%s)", np.arccosh), "atanh": (1, "math.atanh(%s)", np.arctanh),
    "floor": (1, "math.floor(%s)", np.floor), "ceil": (1, "math.ceil(%s)", np.ceil),
    "rint": (1, "math.floor(%s + 0.5)", lambda a: np.floor(a + 0.5)),
    "sign": (1, None, np.sign), "min": (None, None, None), "max": (None, None, None), "if": (3, None, None),
}


# With det=True (the CPU and CUDA kernels): the transcendental functions and a power that is not written as a product
# are the deterministic double-precision ones of nf.dmath (IEEE + - * / only, compiled without FMA), so the CPU and the
# GPU compute the same bits; the kernel's globals must hold dmath's functions compiled for its target
# (nf.dmath.compiled). sqrt, fabs, floor, ceil are exact or correctly rounded on both and stay as they are.
DET_CALLS = {"exp": "dexp", "ln": "dlog", "log": "dlog", "log10": "dlog10", "log2": "dlog2",
             "sin": "dsin", "cos": "dcos", "tan": "dtan", "asin": "dasin", "acos": "dacos", "atan": "datan",
             "sinh": "dsinh", "cosh": "dcosh", "tanh": "dtanh", "asinh": "dasinh", "acosh": "dacosh", "atanh": "datanh"}


class ExprError(ValueError):
    pass


def parse(text, resolve, call=None, fold_constants=True):
    """Parse `text`. resolve(name, is_call) returns the node for a model name, or None if the name is unknown.
    call(name, args) (optional) returns the node for a call of a model name with arguments (BioNetGen's local
    functions and observables applied to a tag), or None if it is not one. With fold_constants=False the tree is
    returned unfolded (network.param_value evaluates it with Python's math, as the parameter reader always has)."""
    toks, pos = [], 0
    text = text.strip()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m:
            raise ExprError("cannot read %r at position %d" % (text, pos))
        pos = m.end()
        if m.group(2) in ("and", "or"):                         # BioNetGen's XML writes && and || as words
            toks.append(("op", "&&" if m.group(2) == "and" else "||"))
            continue
        toks.append(("num", float(m.group(1))) if m.group(1) else ("name", m.group(2)) if m.group(2) else ("op", m.group(3)))
    k = [0]

    def peek():
        return toks[k[0]] if k[0] < len(toks) else ("end", None)

    def take(kind=None, val=None):
        t = peek()
        if (kind and t[0] != kind) or (val and t[1] != val):
            raise ExprError("unexpected %r in %r" % (t[1], text))
        k[0] += 1
        return t

    def is_op(*vals):
        t = peek()
        return t[0] == "op" and t[1] in vals

    def level(sub, ops):
        def f():
            a = sub()
            while is_op(*ops):
                op = take()[1]
                a = ("bin", op, a, sub())
            return a
        return f

    def atom():
        t = peek()
        if t[0] == "num":
            take()
            return ("num", t[1])
        if is_op("("):
            take()
            a = expr()
            take("op", ")")
            return a
        if t[0] == "name":
            take()
            name, args, called = t[1], [], False
            if is_op("("):
                take(); called = True
                if not is_op(")"):
                    args.append(expr())
                    while is_op(","):
                        take(); args.append(expr())
                take("op", ")")
            if called and args and name not in CALLS and call is not None:
                node = call(name, args)
                if node is not None:
                    return node
            if called and args:                                  # a call with arguments: built-in
                if name not in CALLS:
                    raise ExprError("unknown function %s(...) in %r" % (name, text))
                n = CALLS[name][0]
                if n is not None and n != len(args):
                    raise ExprError("%s takes %d argument(s) in %r" % (name, n, text))
                return ("call", name, args)
            if name == "time":
                raise ExprError("time-dependent rate laws (time()) are not supported")
            node = resolve(name, called)
            if node is None:
                if name == "_pi": return ("num", math.pi)
                if name == "_e": return ("num", math.e)
                raise ExprError("unknown name %r in %r" % (name, text))
            return node
        raise ExprError("unexpected %r in %r" % (t[1], text))

    def power():
        a = atom()
        if is_op("^", "**"):
            take()
            return ("bin", "^", a, unary())                       # right-associative; the exponent may carry a sign
        return a

    def unary():
        if is_op("-", "+", "!"):
            op = take()[1]
            a = unary()
            return a if op == "+" else ("un", op, a)
        return power()

    mul = level(unary, ("*", "/"))
    add = level(mul, ("+", "-"))
    cmp_ = level(add, ("==", "!=", ">=", "<=", ">", "<"))
    and_ = level(cmp_, ("&&",))
    expr = level(and_, ("||",))
    out = expr()
    if k[0] != len(toks):
        raise ExprError("unexpected %r in %r" % (peek()[1], text))
    return fold(out) if fold_constants else out


def fold(a):
    """Evaluate constant sub-expressions."""
    kind = a[0]
    if kind not in ("un", "bin", "call"):                # leaves: num, obs, fun (and the lazy kernel's col, rx)
        return a
    if kind == "un":
        x = fold(a[2]); out = ("un", a[1], x); kids = [x]
    elif kind == "bin":
        x, y = fold(a[2]), fold(a[3]); out = ("bin", a[1], x, y); kids = [x, y]
    else:
        kids = [fold(x) for x in a[2]]; out = ("call", a[1], kids)
    if all(x[0] == "num" for x in kids):
        with np.errstate(all="ignore"):
            return ("num", float(evaluate(out, None, None)))
    return out


def refs(a, kind, acc=None):
    """Indices of the observables (kind "obs") or functions ("fun") an expression names directly."""
    acc = set() if acc is None else acc
    if a[0] == kind:
        acc.add(a[1])
    elif a[0] == "un":
        refs(a[2], kind, acc)
    elif a[0] == "bin":
        refs(a[2], kind, acc); refs(a[3], kind, acc)
    elif a[0] == "call":
        for x in a[2]:
            refs(x, kind, acc)
    return acc


def evaluate(a, obs, fun):
    """Value of an expression with NumPy: obs[k] and fun[k] are arrays (one entry per state) or numbers."""
    kind = a[0]
    if kind == "num":
        return a[1]
    if kind == "obs":
        return obs[a[1]]
    if kind == "fun":
        return fun[a[1]]
    if kind == "un":
        x = evaluate(a[2], obs, fun)
        return -x if a[1] == "-" else np.where(np.asarray(x) == 0, 1.0, 0.0)
    if kind == "bin":
        op = a[1]; x = np.asarray(evaluate(a[2], obs, fun), dtype=np.float64); y = np.asarray(evaluate(a[3], obs, fun), dtype=np.float64)
        if op == "+": return x + y
        if op == "-": return x - y
        if op == "*": return x * y
        if op == "/": return x / y
        if op == "^": return np.power(x, y)
        if op == "&&": return np.where((x != 0) & (y != 0), 1.0, 0.0)
        if op == "||": return np.where((x != 0) | (y != 0), 1.0, 0.0)
        c = {"==": x == y, "!=": x != y, ">": x > y, "<": x < y, ">=": x >= y, "<=": x <= y}[op]
        return np.where(c, 1.0, 0.0)
    name = a[1]; args = [np.asarray(evaluate(x, obs, fun), dtype=np.float64) for x in a[2]]
    if name == "if":
        return np.where(args[0] != 0, args[1], args[2])
    if name in ("min", "max"):
        out = args[0]
        for x in args[1:]:
            out = np.minimum(out, x) if name == "min" else np.maximum(out, x)
        return out
    return CALLS[name][2](args[0])


def source(a, pre=None, det=False):
    """Python source for an expression, for Numba (CPU and CUDA). Observables are o<k>, functions f<k>, all float64.
    With a list `pre`, a power with a whole-number exponent from 2 to 4 is written as a product; if its base is not
    a plain name, an assignment of the base to a temporary is appended to `pre` (to be emitted before the expression).
    det: the transcendental functions and other powers by nf.dmath (DET_CALLS, dpow) instead of math (libm on the
    CPU, libdevice on the GPU, which differ in the last bit)."""
    kind = a[0]
    if kind == "num":
        v = a[1]
        if v != v: return "NAN"
        if v in (math.inf, -math.inf): return "INF" if v > 0 else "(-INF)"
        return repr(float(v)) if v >= 0 else "(%r)" % float(v)
    if kind == "obs":
        return "o%d" % a[1]
    if kind == "fun":
        return "f%d" % a[1]
    if kind == "un":
        x = source(a[2], pre, det)
        return "(-%s)" % x if a[1] == "-" else "(1.0 if %s == 0.0 else 0.0)" % x
    if kind == "bin":
        if a[1] == "^" and pre is not None and a[3][0] == "num" and a[3][1] in (2.0, 3.0, 4.0):
            x = source(a[2], pre, det)
            if a[2][0] not in ("obs", "fun", "num"):
                pre.append("w%d = %s" % (len(pre), x))
                x = "w%d" % (len(pre) - 1)
            return "(%s)" % " * ".join([x] * int(a[3][1]))
        op, x, y = a[1], source(a[2], pre, det), source(a[3], pre, det)
        if op in "+-*/":
            return "(%s %s %s)" % (x, op, y)
        if op == "^":
            return ("dpow(%s, %s)" if det else "math.pow(%s, %s)") % (x, y)
        if op == "&&":
            return "(1.0 if (%s != 0.0 and %s != 0.0) else 0.0)" % (x, y)
        if op == "||":
            return "(1.0 if (%s != 0.0 or %s != 0.0) else 0.0)" % (x, y)
        return "(1.0 if %s %s %s else 0.0)" % (x, op, y)
    name, args = a[1], [source(x, pre, det) for x in a[2]]
    if name == "if":
        return "(%s if %s != 0.0 else %s)" % (args[1], args[0], args[2])
    if name in ("min", "max", "sign"):
        # NaN propagates, as in evaluate's np.minimum / np.maximum / np.sign (sweep 1 Dec B3): Python's min / max
        # return an argument by position when one is NaN, so host (tables, prepare) and kernel disagreed. Each
        # argument is used twice, so one that is not a plain name goes to a temporary when `pre` is given.
        def hold(x, node):
            if pre is not None and node[0] not in ("obs", "fun", "num"):
                pre.append("w%d = %s" % (len(pre), x))
                return "w%d" % (len(pre) - 1)
            return x
        if name == "sign":
            x = hold(args[0], a[2][0])
            return "(1.0 if %s > 0.0 else (-1.0 if %s < 0.0 else (0.0 if %s == 0.0 else NAN)))" % (x, x, x)
        cmp = "<=" if name == "min" else ">="
        out, node = args[0], a[2][0]
        for x, xn in zip(args[1:], a[2][1:]):
            o, y = hold(out, node), hold(x, xn)
            out, node = "(%s if %s %s %s else (%s if %s %s %s else NAN))" % (o, o, cmp, y, y, y, cmp, o), ("expr",)
        return out
    if name in ("floor", "ceil", "rint"):
        # Numba's math.floor / math.ceil return int64, which wraps to -2^63 for an argument >= 2^63 (sweep 29 Nov
        # K1): a float-valued form. |x| >= 2^52 is already whole, inf / NaN stay; below that the value is unchanged.
        # rint is floor(x + 0.5) as before (and as the host's np.floor(x + 0.5)).
        x = args[0] if name != "rint" else "(%s + 0.5)" % args[0]
        if pre is not None and (a[2][0][0] not in ("obs", "fun", "num") or name == "rint"):
            pre.append("w%d = %s" % (len(pre), x))
            x = "w%d" % (len(pre) - 1)
        inner = ("math.ceil(%s)" if name == "ceil" else "math.floor(%s)") % x
        return "(%s if not (math.fabs(%s) < 4503599627370496.0) else float(%s))" % (x, x, inner)
    if det and name in DET_CALLS:
        return "%s(%s)" % (DET_CALLS[name], args[0])
    return CALLS[name][1] % args[0]
