"""
Walkers that move: every walker has its own position in the plane, swims straight between events, and its rates depend
on a field read where it is now. Exact: no time step enters the law.

Between two events a walker's position is a known straight line, so its rates change in time in a known way, different
for every walker (a piecewise-deterministic Markov process; Davis 1984). Waiting times are drawn by thinning (Lewis &
Shedler 1979; Ogata 1981):

  * over a stretch of at most `window` time units the walker stays inside a known box; INTERVAL ARITHMETIC on the rate
    law's own expression gives a bound on every rate over that box, whatever the law (nothing to derive by hand);
  * a candidate event is drawn from the bounds' total. Past the end of the stretch: the walker moves to its end and
    draws again (the exponential has no memory). Otherwise the walker moves to the candidate's time, the rates are
    computed THERE, and the candidate is kept as reaction q with probability rate_q(now) / bound, or dropped.

`window` changes the speed, never the law. A walker that stands still has constant rates and needs no window.

    import ezgillespz as gg
    from ezgillespz import moving
    m = gg.NetModel(net_text, "swimmer")                # an observable named Food appears in the rate laws
    mo = moving.Motion({"Food": "100*exp(x/1000)"},     # Food is read from this field at the walker's (x, y)
                       speed=20.0, moving="Run()",      # it moves while the count of species Run() is > 0
                       turns=[3])                       # reaction 3 (0-based) gives it a new uniform heading
    P = moving.start(1000, seed=1)                      # x, y, heading of each walker
    moving.prepare(m, mo, X, P)                         # the fixed-point scale
    out = moving.make_engine(m, mo, "gpu").segment(X, P, seed=1, tau=60.0)        # out["X"], out["P"], ...

A field observable is declared in the network like any other (give it a species of its own that no reaction touches);
its count is ignored, the field's value is used. Fields are expressions in x and y in BioNetGen's function grammar.

Arithmetic as in the generated kernel (codegen_kernel): fixed-point propensities in uint64, integer choice, splitmix64.
Rates, bounds and positions are double precision built from IEEE + - * / and nf.dmath, compiled without fused
multiply-add, so the CPU and CUDA engines give the same walkers bit for bit. If an actual rate ever exceeded its bound
the walker is flagged ("bound"); nothing is clipped silently.

Not covered: turning while moving (rotational diffusion), walls, walkers that change the field or meet each other, and
the Metal and HIP backends (refused with a message).
"""
import math, time
import numpy as np
import numba as nb

from . import _inputs, bng_expr as bx, codegen_kernel as cg, species_kernel as sk
from .codegen_timevar import _term_h
from .species_kernel import seeds_for, _nlog

I32, I64, U64, F64 = np.int32, np.int64, np.uint64, np.float64
BOUND = -(1 << 41)                       # events value of a walker whose rate passed its bound (sk.OVERFLOW is -(1 << 40))
INFLATE = 1.0 + 2.0 ** -30               # the bounds' margin over the rounding of the interval arithmetic
_MONO = {"exp", "ln", "log", "log10", "log2", "sqrt", "atan", "sinh", "tanh", "asinh", "floor", "ceil", "rint", "sign"}


class Motion:
    """How the walkers move and what they read.

    fields   {observable name: expression in x and y}
    speed    distance per time unit while moving
    moving   species (name or index): the walker moves while its count is > 0. None: always.
    turns    reactions (0-based) that give a new heading, uniform on the circle
    log      reactions (0-based) whose firings are recorded: time, x, y, heading after it, reaction
    window   longest stretch one bound covers (time units)"""

    def __init__(self, fields, speed, moving=None, turns=(), log=(), window=0.2):
        if not fields:
            raise ValueError("Motion: no field given; without one the rates do not depend on position")
        if not (np.isfinite(speed) and speed >= 0):
            raise ValueError("Motion: speed must be finite and >= 0, got %r" % (speed,))
        if not (np.isfinite(window) and window > 0):
            raise ValueError("Motion: window must be finite and > 0, got %r" % (window,))
        self.fields, self.speed, self.moving = dict(fields), float(speed), moving
        self.turns, self.log, self.window = tuple(turns), tuple(log), float(window)


def start(n, seed, x=0.0, y=0.0, heading=None):
    """(n, 3) float64: x, y, heading (radians). heading None: uniform on the circle."""
    P = np.zeros((n, 3))
    P[:, 0], P[:, 1] = x, y
    P[:, 2] = np.random.default_rng([_inputs.check_seed(seed), 0x6D6F7665]).uniform(0, 2 * math.pi, n) if heading is None else heading
    return P


# ----------------------------------------------------------------------------- what the source needs from the model
class _Plan:
    def __init__(self, model, motion):
        m, mo = model, motion
        if getattr(m, "nr", 0) < 1:
            raise ValueError("moving: the network has no reactions")
        names = [str(o) for o in m.obs_names]           # the observables the rate laws reach, as the kernels number them
        px, py = ("obs", m.nobs), ("obs", m.nobs + 1)
        self.fields = {}
        for name, text in mo.fields.items():
            if name not in names:
                raise ValueError("moving: no observable named %r in the network (it has %s)" % (name, ", ".join(names)))
            self.fields[names.index(name)] = bx.parse(
                str(text), lambda nm, called: None if called else {"x": px, "y": py}.get(nm))
        self.px, self.py = m.nobs, m.nobs + 1
        if mo.moving is None:
            self.mv = None
        elif isinstance(mo.moving, str):
            sp = [str(s) for s in m.species]
            if mo.moving not in sp:
                raise ValueError("moving: no species named %r in the network" % (mo.moving,))
            self.mv = sp.index(mo.moving)
        else:
            self.mv = int(mo.moving)
            if not 0 <= self.mv < m.ns:
                raise ValueError("moving: species %d of %d" % (self.mv, m.ns))
        for q in mo.turns + mo.log:
            if isinstance(q, bool) or int(q) != q or not 0 <= q < m.nr:
                raise ValueError("moving: reactions are numbered 0..%d, got %r" % (m.nr - 1, q))
        used = {o for k in set(int(k) for k in m.rfun if k >= 0) for o in m.fn_obs[k]}
        if not used & set(self.fields):
            raise ValueError("moving: no rate law reads %s" % ", ".join(mo.fields))


# ----------------------------------------------------------------------------- interval arithmetic, as source
class _Intervals:
    """Emits source that bounds expressions over the box. An expression that does not depend on the position is one
    value (lo and hi are the same name) and costs what it costs in the plain kernel."""

    def __init__(self, out, pad):
        self.out, self.pad, self.n = out, pad, 0
        self.obs, self.fun = {}, {}                    # index -> (lo, hi) source names

    def line(self, s):
        self.out.append(self.pad + s)

    def new(self, lo, hi=None):
        k = self.n
        self.n += 1
        self.line("l%d = %s" % (k, lo))
        if hi is None:
            return "l%d" % k, "l%d" % k
        self.line("h%d = %s" % (k, hi))
        return "l%d" % k, "h%d" % k

    def hull(self, vals):
        vals = list(dict.fromkeys(vals))
        names = []
        for v in vals:
            names.append(self.new(v)[0])
        k = self.n
        self.n += 1
        self.line("l%d = %s" % (k, names[0])); self.line("h%d = %s" % (k, names[0]))
        for v in names[1:]:
            self.line("if %s < l%d: l%d = %s" % (v, k, k, v))
            self.line("if %s > h%d: h%d = %s" % (v, k, k, v))
        return "l%d" % k, "h%d" % k

    def point(self, node, kids):
        """A node whose children are all single values: the kernel's own source for it, on their names."""
        sub = [("obs", "@%d" % i) for i in range(len(kids))]
        if node[0] == "un":
            a = ("un", node[1], sub[0])
        elif node[0] == "bin":
            keep = node[3] if node[1] == "^" and node[3][0] == "num" else sub[1]       # x^2 stays a product
            a = ("bin", node[1], sub[0], keep)
        else:
            a = ("call", node[1], sub)
        pre = []
        src = _named(a, kids, pre)
        for p in pre:
            self.line(p)
        return self.new(src)

    def eval(self, a):
        kind = a[0]
        if kind == "num":
            s = bx.source(a)
            return s, s
        if kind == "obs":
            return self.obs[a[1]]
        if kind == "fun":
            return self.fun[a[1]]
        kids = [self.eval(x) for x in (a[2:] if kind != "call" else a[2])]
        if all(lo == hi for lo, hi in kids):
            return self.point(a, [lo for lo, _ in kids])
        if kind == "un":
            lo, hi = kids[0]
            return self.new("-%s" % hi, "-%s" % lo) if a[1] == "-" else self.new("0.0", "1.0")
        return self.binary(a, kids) if kind == "bin" else self.call(a[1], kids)

    def binary(self, a, kids):
        op, (al, ah), (bl, bh) = a[1], kids[0], kids[1]
        if op == "+":
            return self.new("%s + %s" % (al, bl), "%s + %s" % (ah, bh))
        if op == "-":
            return self.new("%s - %s" % (al, bh), "%s - %s" % (ah, bl))
        if op == "*":
            return self.hull("%s * %s" % (p, q) for p in (al, ah) for q in (bl, bh))
        if op == "/":
            lo, hi = self.hull("%s / %s" % (p, q) for p in (al, ah) for q in (bl, bh))
            if bl == bh:
                return lo, hi
            self.line("if %s <= 0.0 and %s >= 0.0:" % (bl, bh))          # the divisor can be 0: no bound
            self.line("    %s = -INF; %s = INF" % (lo, hi))
            return lo, hi
        if op == "^":
            e = a[3]
            if e[0] == "num" and e[1] == int(e[1]) and abs(e[1]) < 1024:
                n = int(e[1])
                f = [_named(("bin", "^", ("obs", "@0"), ("num", float(n))), [v], None) for v in (al, ah)]
                lo, hi = self.hull(f)
                if n % 2 == 0 and n > 0:
                    self.line("if %s <= 0.0 and %s >= 0.0: %s = 0.0" % (al, ah, lo))
                if n < 0:
                    self.line("if %s <= 0.0 and %s >= 0.0:" % (al, ah))
                    self.line("    %s = -INF; %s = INF" % (lo, hi))
                return lo, hi
            lo, hi = self.hull("dpow(%s, %s)" % (p, q) for p in (al, ah) for q in (bl, bh))
            self.line("if not (%s > 0.0 or (%s == 0.0 and %s > 0.0)):" % (al, al, bl))     # x^y = exp(y ln x), x > 0
            self.line("    %s = -INF; %s = INF" % (lo, hi))
            return lo, hi
        return self.new("0.0", "1.0")                                     # comparisons, && and ||

    def call(self, name, kids):
        al, ah = kids[0]
        if name == "if":
            (cl, ch), (tl, th), (fl, fh) = kids
            if cl == ch:
                return self.new("(%s if %s != 0.0 else %s)" % (tl, cl, fl), "(%s if %s != 0.0 else %s)" % (th, cl, fh))
            return self.hull([tl, th, fl, fh])
        if name in ("min", "max"):
            c = "<" if name == "min" else ">"
            lo, hi = al, ah
            for bl, bh in kids[1:]:
                lo, hi = self.new("(%s if %s %s %s else %s)" % (lo, lo, c, bl, bl), "(%s if %s %s %s else %s)" % (hi, hi, c, bh, bh))
            return lo, hi
        if name in _MONO:
            f = []
            for v in (al, ah):
                pre = []
                f.append(_named(("call", name, [("obs", "@0")]), [v], pre))
                for p in pre:
                    self.line(p)
                f[-1] = self.new(f[-1])[0]
            lo, hi = self.new(*f)
            if name in ("ln", "log", "log10", "log2", "sqrt"):
                self.line("if not (%s %s 0.0):" % (al, ">=" if name == "sqrt" else ">"))
                self.line("    %s = -INF; %s = INF" % (lo, hi))
            return lo, hi
        if name in ("abs", "cosh"):
            lo, hi = self.hull(_named(("call", name, [("obs", "@0")]), [v], []) for v in (al, ah))
            self.line("if %s <= 0.0 and %s >= 0.0: %s = %s" % (al, ah, lo, "0.0" if name == "abs" else "1.0"))
            return lo, hi
        if name in ("sin", "cos"):                                        # |f'| <= 1: the middle value +- half the width
            mid = self.new("0.5 * (%s + %s)" % (al, ah))[0]
            r = self.new("0.5 * (%s - %s)" % (ah, al))[0]
            v = self.new(("dsin(%s)" if name == "sin" else "dcos(%s)") % mid)[0]
            lo, hi = self.new("%s - %s" % (v, r), "%s + %s" % (v, r))
            self.line("if %s < -1.0: %s = -1.0" % (lo, lo))
            self.line("if %s > 1.0: %s = 1.0" % (hi, hi))
            return lo, hi
        raise ValueError("moving: %s() of something that depends on the position has no bound rule here" % name)


def _named(a, names, pre):
    """bx.source(det=True) with observable "@i" written as names[i]."""
    def sub(b):
        if b[0] == "obs":
            return ("obs", 900000 + int(b[1][1:]))
        if b[0] == "un":
            return ("un", b[1], sub(b[2]))
        if b[0] == "bin":
            return ("bin", b[1], sub(b[2]), sub(b[3]))
        if b[0] == "call":
            return ("call", b[1], [sub(x) for x in b[2]])
        return b
    tmp = None if pre is None else []
    src = bx.source(sub(a), tmp, True)

    def back(s):
        for i, nm in enumerate(names):
            s = s.replace("o%d" % (900000 + i), nm)
        return s
    if pre is not None:
        pre += [back(p) for p in tmp]
    return back(src)


# ----------------------------------------------------------------------------- the walker's source
def _obs_src(model, o):
    w = model.obs_w[o]
    parts = ["%r * x%d" % (float(w[s]), s) if w[s] != 1 else "x%d" % s for s in range(model.ns) if w[s] != 0]
    return "T(%s)" % (" + ".join(parts) if parts else "0.0")


def walker_source(model, motion):
    m, mo, plan = model, motion, _Plan(model, motion)
    ks = sorted({int(k) for k in m.rfun if k >= 0})
    need_f = sorted({f for k in ks for f in m.fn_funs[k]})
    need_o = sorted({o for k in ks for o in m.fn_obs[k]})
    flds = [o for o in need_o if o in plan.fields]
    L = ["def walker(X, P, CT, LG, LN, i, s, tau, t0):"]
    L += ["    x%d = X[i, %d]" % (k, k) for k in range(m.ns)]
    L += ["    n%d = 0" % q for q in range(m.nr)]
    L += ["    px = P[i, 0]", "    py = P[i, 1]", "    th = P[i, 2]", "    ux = dcos(th)", "    uy = dsin(th)",
          "    t = T(0.0)", "    ev = 0", "    nulls = 0", "    mx = UZERO", "    while t < tau:"]
    # ---- the stretch and its box
    L += ["        te = tau", "        vx = 0.0", "        vy = 0.0"]
    L += ["        if %s:" % ("True" if plan.mv is None else "x%d > 0" % plan.mv),
          "            vx = ux * SPEED", "            vy = uy * SPEED",
          "            if t + WINDOW < tau:", "                te = t + WINDOW"]
    for a in "xy":
        L += ["        %sl = p%s" % (a, a), "        %sh = p%s + v%s * (te - t)" % (a, a, a),
              "        if %sh < %sl:" % (a, a), "            sw = %sl" % a, "            %sl = %sh" % (a, a), "            %sh = sw" % a]
    # ---- bounds b<q> (fixed point) and their running sums c<q>
    iv = _Intervals(L, " " * 8)
    iv.obs[plan.px], iv.obs[plan.py] = ("xl", "xh"), ("yl", "yh")
    for o in need_o:
        iv.obs[o] = iv.eval(plan.fields[o]) if o in plan.fields else iv.new(_obs_src(m, o))
    for f in need_f:
        iv.fun[f] = iv.eval(m.fun_ast[f])
    for k in ks:
        _, hi = iv.eval(m.rate_fn[k])
        L += ["        v = %s * FSCALE * INFLATE" % hi,
              "        if not (v < FLIM):", "            ev = OVERFLOW", "            break",
              "        ku%d = UZERO" % k, "        if v > 0.0:", "            ku%d = U(v) + U(2)" % k]
    L += ["        ft = 0.0"]
    for q in range(m.nr):
        h = _term_h(m, q)
        kb = "K%d" % q if m.rfun[q] < 0 else "ku%d" % m.rfun[q]
        fh = "".join(" * T(%s)" % p for p in h.split(" * ")) if h else ""
        L += ["        c%d = %s%s%s" % (q, "" if q == 0 else "c%d + " % (q - 1), kb, " * " + h if h else ""),
              "        ft += T(%s)%s" % (kb, fh)]
    L += ["        if not (ft < FLIM):", "            ev = OVERFLOW", "            break",
          "        tot = c%d" % (m.nr - 1),
          "        if tot > mx:", "            mx = tot", "        tn = INF", "        if tot != UZERO:"]
    draw = lambda z, pad: [pad + l for l in ("s = s + GAMMA", "z = s", "z = (z ^ (z >> S30)) * M1",
                                             "z = (z ^ (z >> S27)) * M2", "%s = z ^ (z >> S31)" % z)]
    L += draw("z1", " " * 12) + ["            tn = t + T(nlog(z1 >> S40) / (F(tot) * INVS))",
                                 "        if tn >= te:",                  # nothing in this stretch
                                 "            px = px + vx * (te - t)", "            py = py + vy * (te - t)",
                                 "            t = te", "            continue",
                                 "        px = px + vx * (tn - t)", "        py = py + vy * (tn - t)", "        t = tn"]
    # ---- the rates here and now
    L += ["        o%d = px" % plan.px, "        o%d = py" % plan.py]
    for o in flds:
        pre = []
        src = bx.source(plan.fields[o], pre, True)
        L += ["        " + p for p in pre] + ["        fld%d = %s" % (o, src)]
    L += ["        " + l for l in m.rate_code(ks, lambda o: "fld%d" % o if o in plan.fields else _obs_src(m, o), True)]
    for k in ks:
        L += ["        kf%d = UZERO" % k, "        v = g%d * FSCALE" % k, "        if v > 0.0 and v < FLIM:",
              "            kf%d = U(v + 0.5)" % k,
              "        if v >= FLIM or kf%d > ku%d:" % (k, k), "            ev = BOUND", "            break"]
    L += draw("z2", " " * 8)
    L += ["        zl = z2 & M32", "        zh = z2 >> S32", "        tl = tot & M32", "        tg = tot >> S32",
          "        ll = zl * tl", "        lh = zl * tg", "        hl = zh * tl",
          "        r = zh * tg + (lh >> S32) + (hl >> S32) + (((ll >> S32) + (lh & M32) + (hl & M32)) >> S32)"]
    for q in range(m.nr):
        L.append("        d%d = %s%s" % (q, "" if q == 0 else "d%d + " % (q - 1), cg._term(m, q)))
    L += ["        if r >= d%d:" % (m.nr - 1), "            nulls += 1", "            continue", "        j = 0"]
    L += ["        j += int(r >= d%d)" % q for q in range(m.nr - 1)]
    cg._update_tree(m, 0, m.nr, 8, L)
    L += ["        ev += 1"] + ["        n%d += int(j == %d)" % (q, q) for q in range(m.nr)]
    if mo.turns:
        L += ["        if %s:" % " or ".join("j == %d" % q for q in sorted(set(mo.turns)))]
        L += draw("z3", " " * 12) + ["            th = TWOPI * ((T(z3 >> S11) + 0.5) * INV53)",
                                     "            ux = dcos(th)", "            uy = dsin(th)"]
    if mo.log:
        L += ["        if %s:" % " or ".join("j == %d" % q for q in sorted(set(mo.log))),
              "            k = LN[i]", "            if 5 * k + 4 < LG.shape[1]:"]
        L += ["                LG[i, 5 * k + %d] = %s" % kv for kv in enumerate(("t0 + t", "px", "py", "th", "T(j)"))]
        L += ["            LN[i] = k + 1"]
    L += ["    X[i, %d] = x%d" % (k, k) for k in range(m.ns)]
    L += ["    CT[i, %d] += n%d" % (q, q) for q in range(m.nr)]
    L += ["    P[i, 0] = px", "    P[i, 1] = py", "    P[i, 2] = th", "    return s, ev, mx, nulls"]
    return "\n".join(L)


def make_walker(model, motion, nlog=None, djit=None, dkey="cpu"):
    from .nf import dmath
    env = {"math": math, "F": cg.F, "T": cg.T, "U": cg.U, "GAMMA": cg.GAMMA, "M1": cg.M1, "M2": cg.M2, "S30": cg.S30,
           "S27": cg.S27, "S31": cg.S31, "S32": cg.S32, "S40": cg.S40, "S11": cg.U(11), "M32": cg.M32, "UZERO": cg.UZERO,
           "OVERFLOW": cg.OVERFLOW, "BOUND": BOUND, "INVS": cg.F(2.0 ** -model.scale_bits), "FSCALE": float(model.fscale),
           "FLIM": 4.0e18, "INFLATE": INFLATE, "NAN": math.nan, "INF": math.inf, "TWOPI": 2 * math.pi, "INV53": 2.0 ** -53,
           "SPEED": motion.speed, "WINDOW": motion.window, "nlog": nlog if nlog is not None else nb.njit(_nlog)}
    env.update(dmath.compiled(djit if djit is not None else nb.njit(error_model="numpy"), dkey))
    for q in range(model.nr):
        env["K%d" % q] = cg.U(int(model.K[q]))
    src = walker_source(model, motion)
    exec(src, env)
    fn = env["walker"]
    fn.__ezg_src__ = src
    fn.__ezg_env__ = {k: v for k, v in env.items() if k != "walker"}
    return fn


# ----------------------------------------------------------------------------- scale and arguments
def total_rate(model, motion, X, P):
    """Each walker's total event rate at its own position (host, double precision)."""
    plan = _Plan(model, motion)
    X, P = np.atleast_2d(np.asarray(X, F64)), np.atleast_2d(np.asarray(P, F64))
    with np.errstate(all="ignore"):
        obs = [X @ w for w in model.obs_w] + [P[:, 0], P[:, 1]]
        for o, ast in plan.fields.items():
            obs[o] = np.broadcast_to(np.asarray(bx.evaluate(ast, obs, None), F64), (len(X),))
        fun = []
        for ast in model.fun_ast:
            fun.append(np.broadcast_to(np.asarray(bx.evaluate(ast, obs, fun), F64), (len(X),)))
        tot = np.zeros(len(X))
        for q in range(model.nr):
            k = int(model.rfun[q])
            v = np.full(len(X), float(model.rates[q])) if k < 0 else np.broadcast_to(
                np.asarray(bx.evaluate(model.rate_fn[k], obs, fun), F64), (len(X),))
            v, prev, m = np.where(v > 0, v, 0.0), -1, 0
            for s in model.reactants[q]:
                m = m + 1 if s == prev else 0
                prev = s
                v = v * np.maximum(X[:, s] - m, 0)
            tot += v
    return tot


def prepare(model, motion, X, P, headroom_bits=12):
    """Set the model's fixed-point scale so that a total rate 2^headroom_bits times the largest at the start still
    fits (beyond it a walker is flagged "overflow", never wrapped). Returns the scale's bits."""
    top = float(total_rate(model, motion, X, P).max())
    if not (np.isfinite(top) and top > 0):
        raise ValueError("moving.prepare: the largest total rate at the start is %r" % (top,))
    bits = int(math.floor(61 - headroom_bits - math.log2(top)))
    model.set_scale(bits)
    return bits


def _args(model, X, P, tau, t0, log_cap):
    _inputs.segment_args(X, model.ns, tau)
    if not np.isfinite(t0):
        raise ValueError("segment: t0 must be a finite time, got %r" % (t0,))
    P = np.asarray(P)
    if P.shape != (len(X), 3) or not np.isfinite(P).all():
        raise ValueError("segment: P must be (n walkers, 3) finite numbers x, y, heading; got shape %s" % (P.shape,))
    if int(log_cap) != log_cap or log_cap < 1:
        raise ValueError("segment: log_cap must be a whole number >= 1, got %r" % (log_cap,))
    return np.array(X, I32, order="C"), np.array(P, F64, order="C")


def _result(model, motion, x0max, X, P, EV, NU, MX, CT, LG, LN, seconds):
    bad = EV <= BOUND
    if not bad.any():
        sk.count_wraps(x0max, X, EV, sk.max_gain(model))
    out = {"X": X, "P": P, "events": EV, "nulls": NU, "max_total": MX, "counts": CT, "seconds": seconds,
           "flag": "bound" if bad.any() else sk.flag_of(EV)}
    if motion.log:
        out["log"], out["logged"] = LG.reshape(len(X), -1, 5), LN
        if len(LN) and LN.max() > LG.shape[1] // 5 and out["flag"] is None:
            out["flag"] = "log"                                          # more firings than log_cap: the log is cut
    return out


# ----------------------------------------------------------------------------- engines
_CACHE = {}


def _key(where, model, motion):
    return (where, sk.CLOCK, model.scale_bits, walker_source(model, motion), np.asarray(model.K).tobytes(), motion.speed, motion.window)


class CpuMovingEngine:
    """Numba, all cores. segment(X, P, seed, tau, t0=0, chunks=1, log_cap=1024): X counts (n, ns), P (n, 3).
    Returns X, P, events, nulls (dropped candidates), counts (firings per reaction), flag (None if all is well);
    with Motion(log=...) also log (n, log_cap, 5: time, x, y, heading, reaction) and logged (rows used)."""

    def __init__(self, model, motion):
        self.m, self.motion = model, motion
        key = _key("cpu", model, motion)
        if key not in _CACHE:
            w = nb.njit(error_model="numpy")(make_walker(model, motion))

            @nb.njit(parallel=True, error_model="numpy")
            def run(X, P, S, EV, MX, NU, CT, LG, LN, tau, t0):
                for i in nb.prange(X.shape[0]):
                    if EV[i] >= 0:
                        s, ev, mx, nu = w(X, P, CT, LG, LN, i, S[i], tau, t0)
                        S[i] = s
                        NU[i] += nu
                        if ev < 0:
                            EV[i] = ev
                        else:
                            EV[i] += ev
                        if mx > MX[i]:
                            MX[i] = mx
            _CACHE[key] = run
        self._run = _CACHE[key]

    def segment(self, X, P, seed, tau, t0=0.0, chunks=1, log_cap=1024):
        X, P = _args(self.m, X, P, tau, t0, log_cap)
        n, x0max = len(X), X.max(axis=1)
        S, EV, MX, NU = seeds_for(n, seed), np.zeros(n, I64), np.zeros(n, U64), np.zeros(n, I64)
        CT, LN = np.zeros((n, self.m.nr), I64), np.zeros(n, I64)
        LG = np.zeros((n, 5 * log_cap if self.motion.log else 1))
        a = time.perf_counter()
        for c in range(chunks):
            self._run(X, P, S, EV, MX, NU, CT, LG, LN, float(tau) / chunks, float(t0) + c * (float(tau) / chunks))
        return _result(self.m, self.motion, x0max, X, P, EV, NU, MX, CT, LG, LN, time.perf_counter() - a)


class GpuMovingEngine:
    """CUDA; the CPU engine's walkers, bit for bit (same seed, tau and chunks). On a GPU that also drives a display,
    raise chunks so that one launch stays well under two seconds."""

    def __init__(self, model, motion, tpb=128, backend=None):
        from ._backend import GpuKernelSpec, KernelSpec, get_backend, no_gpu_error, refuse_hip
        self.backend = be = backend or get_backend("auto")
        if be is None:
            raise no_gpu_error()
        refuse_hip(be, "moving walkers (GpuMovingEngine)")
        if be.name == "metal":
            raise NotImplementedError("moving walkers have no Metal path yet; use device='cpu' here")
        self.m, self.motion, self.tpb = model, motion, tpb
        key = _key(be.name, model, motion) + (bool(motion.log),)
        if key not in _CACHE:
            w = make_walker(model, motion, be.device_function(_nlog), be.device_function, be.name)
            walk = KernelSpec(
                "kern", be.device_function(w), scalars={"tau": F64, "t0": F64}, tables=[],
                arrays={"X": (I32, model.ns), "P": (F64, 3), "S": (U64, None), "EV": (I64, None), "MX": (U64, None),
                        "NU": (I64, None), "CT": (I64, model.nr), "LG": (F64, 1), "LN": (I64, None)},
                subs={"i": None, "s": "S"},
                writeback=[("set", "S", 0), ("add_or_set", "EV", 1), ("max", "MX", 2), ("add", "NU", 3)],
                constants=w.__ezg_env__, module_globals=dict(cg.__dict__), skip_if_negative="EV", nofma=True)
            _CACHE[key] = be.build(GpuKernelSpec(key, None, be.finish_spec(walk)))
        self._kernels = _CACHE[key]

    def segment(self, X, P, seed, tau, t0=0.0, chunks=1, log_cap=1024):
        X, P = _args(self.m, X, P, tau, t0, log_cap)
        n, x0max = len(X), X.max(axis=1)
        be, host = self.backend, dict(X=X, P=P, S=seeds_for(n, seed), EV=np.zeros(n, I64), MX=np.zeros(n, U64),
                                      NU=np.zeros(n, I64), CT=np.zeros((n, self.m.nr), I64),
                                      LG=np.zeros((n, 5 * log_cap if self.motion.log else 1)), LN=np.zeros(n, I64))
        if n == 0:
            h = host
            return _result(self.m, self.motion, x0max, X, P, h["EV"], h["NU"], h["MX"], h["CT"], h["LG"], h["LN"], 0.0)
        dev = {k: be.to_device(v) for k, v in host.items()}
        be.synchronize(); a = time.perf_counter()
        for c in range(chunks):
            self._kernels.launch_walk((n + self.tpb - 1) // self.tpb, self.tpb, dev,
                                      {"tau": float(tau) / chunks, "t0": float(t0) + c * (float(tau) / chunks), "nwalkers": n})
        be.synchronize(); dt = time.perf_counter() - a
        h = {k: dev[k].copy_to_host() for k in dev if k != "S"}
        return _result(self.m, self.motion, x0max, h["X"], h["P"], h["EV"], h["NU"], h["MX"], h["CT"], h["LG"], h["LN"], dt)


def make_engine(model, motion, device="auto"):
    """device "cpu", "gpu", or "auto" (the GPU if there is a CUDA one)."""
    if device not in ("cpu", "gpu", "auto"):
        raise ValueError("device must be 'cpu', 'gpu' or 'auto', got %r" % (device,))
    if device == "auto":
        from ._backend import get_backend
        be = get_backend("auto")
        device = "gpu" if be is not None and be.name == "cuda" else "cpu"
    return CpuMovingEngine(model, motion) if device == "cpu" else GpuMovingEngine(model, motion)
