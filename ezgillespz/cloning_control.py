"""
ezgillespz.cloning_control - controlled cloning: CloneCurrent with a control h(x) on the walker's rates (a Doob-type
transform with a caller-given approximate eigenvector) and the exact reweighting, so the estimator targets the same
E[exp(s J_T)] as plain cloning for ANY positive control; only the spread of the clone weights changes. Also importable
as ezgillespz.cloning.Control / ezgillespz.cloning.CloneControl.

The control. The caller gives positive tables h_k(n), n = 0 .. NH-1, and groups of species: group g's factor is
h_k(sum of g's species); h(x) = prod over groups. The controlled walker fires channel j at state x with rate

    a~_j(x) = a_j(x) * g_j(x),   g_j(x) = [e^{s w_j}] * prod over the groups whose sum j changes (by +-1) of
                                          h(n_g + d) / h(n_g)

(the bracket with tilt_rates=True, the default: the Doob transform of the tilted generator, a_j e^{s w_j} h(x')/h(x);
tilt_rates=False is the plain a h(x')/h(x)). With h the Perron right eigenvector of the s-tilted generator and
tilt_rates=True, every clone's weight is e^{theta dt}. Implemented in integers: each ratio is a host table
G = round(2^24 g) clamped to [1, 2^30 - 1]; a channel's G is the product of its factors with floor((G1 G2) >> 24) after
each product (any deterministic integer G is a valid control: rounding costs optimality, never exactness);
a~_j = ceil(a_j G / 2^24) by an exact 128-bit product (ceil, so a~ > 0 wherever a > 0: the controlled law dominates the
plain one). A channel may change each controlled group's sum by 0 or +-1; others are refused.

The weight (exact, per resampling interval). The clone's log weight is

    l = s J  +  int (A~(x) - A(x)) dt  -  sum_jumps ln(a~_j(x) / a_j(x))  [+ psi(x_end) - psi(x_start), the twist]

with the walker's own integers: A~ - A = (tot~ - tot) 2^-scale exactly (both fixed-point totals, int64 difference),
times the walker's float64 sojourns; ln(a~/a) by `dlog` (IEEE + - * / only: range reduction by powers of 2, then
2 atanh u, 13 terms, relative error < 1e-16; no libm, so GPU = CPU). logw='interval' (default) keeps the products of
a~ and a over an interval's jumps (rescaled by exactly 2^-512 past 2^512) and takes one dlog per interval; logw='event'
takes one dlog per jump (same law; the two log weights differ by at most a few Q32 units). Summed per walker in
float64 in event order (nofma kernels), converted once per interval to Q32; s J stays CloneCurrent's trunc(s acc), and
the resampling is CloneEP's integer code on trunc(s acc) + LC. The twist (twist=True, default): psi(x) = sum over
groups of round(2^32 ln h_k(n_g)); an interval's weight is w e^{psi(x_end) - psi(x_start)}, which telescopes along
every lineage, so the target is a Feynman-Kac product with an initial potential e^{psi(x_0)} (one host resampling of
X0, the same integer code on both devices) and a final potential e^{-psi(x_T)} (a host log-mean-exp). hoist=True
(default) runs the per-jump log work once after the choice tree instead of in each leaf (bit-identical to hoist=False;
on the GPU the leaves diverge across a warp). The only approximations are those of plain cloning (Q32 log weights per
interval, float64 time, the walker's 24-bit exponential clock taken as exponential).

Identity: with h = 1 and tilt_rates=False every G is 2^24 exactly, so a~ = a, A~ = A, ln(a~/a) = 0 and psi = 0 (the end
potentials are skipped): the walker is CloneCurrent's walker for walker. GPU = CPU walker for walker.

Limits: J only (ep=True refused); mass action; counts < 65,536; CPU, CUDA, and Metal.

    from ezgillespz.cloning import Control, CloneControl, choose_bits
    choose_bits(model, 300)
    ctl = Control([h1, hV], {v: 0 for v in range(4)}, groups=[(1, [0, 1, 2, 3])])   # per-voxel table x a table on the total
    cc = CloneControl(model, weights=w, control=ctl, device="gpu")                  # tilt_rates=True, twist=True
    out = cc.run(X0, s=-0.1, Nc=1000, R=400, T=4.0, dtau=0.005, seed=1)             # CloneEP.run's outputs
    out["theta_mid"]                                     # per replicate: the second half's increments / its length

examples/clone_control_schlogl.py builds h from the exact Perron vectors of one Schlogl voxel and one volume.
"""
VERSION = "clone_control 3 (3 Nov 2026): hoist=True (default): the fired leaf of the choice tree only copies its q, p (integers) to qs, ps; the log work (dlog per event, or the interval products) runs once after the tree, where the warp has reconverged (C0; bit-identical to hoist=False = clone_control 2, frozen as clone_control_v2.py). " \
          "clone_control 2 (3 Nov 2026): logw='interval' (default): prod a~/a as two float64 products with exact 2^512 " \
          "renormalisation, one dlog per interval (C1, same law); jumps with a~ == a skipped (C2); logw='event' = " \
          "clone_control 1 bit for bit. 1 (1 Nov 2026): CloneCurrent + a per-voxel product control (Doob-type, integer " \
          "rates) with the exact Radon-Nikodym reweighting; on ezgillespz.cloning 2"

import math
import time

import numpy as np
import numba as nb

from . import cloning as cl
from . import codegen_kernel as cg
from .cloning import (CloneCurrent, I64, LN, NLN, Q32, F, T, U, GAMMA, M1, M2, S30, S27, S31, S32, S40,
                                M32, UZERO, LIMIT, HALF, INV24, OVERFLOW, _nlog, _gpu_kernels, _cpu_resample,
                      weight_bits, dmax_for, set_words, seeds_for, spread_summary, CH)

QG = 24                                   # control factors in Q24
GONE = 1 << QG
GMAX = (1 << 30) - 1
LN2 = 0.6931471805599453
SQ2 = 1.4142135623730951


# ----------------------------------------------------------------------------- device helpers (plain arithmetic)
def gmul(a, b):
    """floor(a b / 2^24) clamped to [1, 2^30 - 1]; a, b < 2^30."""
    g = (a * b) >> U(24)
    if g < U(1):
        g = U(1)
    if g > U(1073741823):
        g = U(1073741823)
    return g


def cmul(p, g):
    """ceil(p g / 2^24) for p < 2^62, g < 2^32, by an exact 128-bit product; >= 2^62 saturates to 2^62 (flagged)."""
    ph = p >> S32
    pl = p & M32
    a = ph * g
    b = pl * g
    lo = (a << S32) + b
    c = U(1) if lo < b else U(0)
    hi = (a >> S32) + c
    if hi >= U(4194304):                                  # result >= 2^62
        return U(4611686018427387904)
    q = (hi << U(40)) | (lo >> U(24))
    if (lo & U(16777215)) != U(0):
        q = q + U(1)
    return q


def dlog(r):
    """ln r for r > 0 with + - * / only (same result on any IEEE device): r = 2^k m, m in [1/sqrt2, sqrt2],
    ln m = 2 atanh u, u = (m - 1) / (m + 1), |u| <= 0.1716: 13 odd terms, truncation < 1e-21. The 2^64 steps first
    (clone_control 2) end where the halving loops alone would (scaling by a power of 2 is exact): same m, same k."""
    k = 0
    m = r
    while m > 1.8446744073709552e19:
        m = m * 5.421010862427522e-20
        k += 64
    while m < 5.421010862427522e-20:
        m = m * 1.8446744073709552e19
        k -= 64
    while m > 1.4142135623730951:
        m = m * 0.5
        k += 1
    while m < 0.7071067811865476:
        m = m * 2.0
        k -= 1
    u = (m - 1.0) / (m + 1.0)
    u2 = u * u
    t = u
    acc = u
    n = 1.0
    for _ in range(13):
        t = t * u2
        n = n + 2.0
        acc = acc + t / n
    return 2.0 * acc + k * 0.6931471805599453


# ----------------------------------------------------------------------------- the control tables
class Control:
    """The control: tables h_k(n) > 0 (n = 0 .. len - 1; any lengths) and groups [(k, [species ...])]: group g's factor
    is h_k(sum of its species). h(x) = prod over groups of h_k(sum_g x). A species alone is a per-voxel table (the
    request's product of single-voxel eigenvectors: species_table={v: k} makes the singleton groups); a group of every
    voxel is a table on the total count (the one-volume eigenvector, the ring at D -> inf). A sum at or beyond the last
    entry reads the last entry: the control is held constant beyond the table (it is not switched off)."""

    def __init__(self, tables, species_table=None, groups=None):
        H = [np.asarray(h, np.float64) for h in tables]
        if not H or any(len(h) < 2 for h in H):
            raise ValueError("clone_control: tables must be non-empty, each of length >= 2")
        if any((h <= 0).any() or not np.isfinite(h).all() for h in H):
            raise ValueError("clone_control: h must be positive and finite")
        G = [(int(k), [int(v)]) for v, k in sorted((species_table or {}).items())] + \
            [(int(k), sorted(int(v) for v in vs)) for k, vs in (groups or [])]
        if not G or any(k < 0 or k >= len(H) or not vs for k, vs in G):
            raise ValueError("clone_control: a group maps to a missing table, or is empty")
        self.H, self.groups = H, G
        self.NHk = [len(h) for h in H]
        self.off = np.concatenate([[0], np.cumsum(self.NHk)]).astype(np.int64)
        GU, GD, LH = [], [], []
        for l in (np.log(h) for h in H):
            gu = np.full(len(l), GONE, np.int64); gd = np.full(len(l), GONE, np.int64)
            gu[:-1] = np.clip(np.round(np.exp(l[1:] - l[:-1]) * GONE), 1, GMAX).astype(np.int64)       # up from n
            gd[1:] = np.clip(np.round(np.exp(l[:-1] - l[1:]) * GONE), 1, GMAX).astype(np.int64)        # down from n
            GU.append(gu); GD.append(gd)
            LH.append(np.round((l - l[0]) * Q32).astype(np.int64))    # psi = round(2^32 ln h) (Q32): the twist
        self.GU, self.GD, self.LH = np.concatenate(GU), np.concatenate(GD), np.concatenate(LH)
        if np.abs(self.LH).max() >= (1 << 52):
            raise ValueError("clone_control: |ln h| too large for the Q32 twist")
        self.clamped = int(((self.GU == 1) | (self.GU == GMAX) | (self.GD == 1) | (self.GD == GMAX)).sum())

    def psi(self, X):
        """psi(x) = sum over groups of round(2^32 ln h_k(sum_g x)) (int64, Q32) for each row of X."""
        X = np.asarray(X, np.int64)
        out = np.zeros(len(X), np.int64)
        for k, vs in self.groups:
            n = np.minimum(X[:, vs].sum(1), self.NHk[k] - 1)
            out += self.LH[self.off[k] + n]
        return out

    @classmethod
    def ones(cls, species, NH=2):
        return cls([np.ones(NH)], {int(v): 0 for v in species})


def tilt_table(model, weights, s, tilt_rates):
    """TW_j = round(2^24 e^{s w_j}) clamped (1 for every channel when tilt_rates is off or s w_j = 0)."""
    w = np.zeros(model.nr) if weights is None else np.asarray(weights, np.float64)
    if not tilt_rates:
        return np.full(model.nr, GONE, np.int64)
    return np.clip(np.round(np.exp(s * w) * GONE), 1, GMAX).astype(np.int64)


# ----------------------------------------------------------------------------- the walker source
def walker_source_control(model, W, ctl, tilt_rates, twist=True, logw="interval", hoist=True):
    """The controlled walker (stored style) from codegen_kernel.walker_source's propensity expressions, choice and
    update tree; returns (source, CT layout). logw='event': lc -= dlog(a~/a) at every jump with a~ != a (clone_control
    1's walker bit for bit: dlog(1) is exactly 0); 'interval': rn, rd = the products of a~ and a over those jumps (float64,
    rescaled by exactly 2^-512 past 2^512, rk counts the rescalings), one dlog(rn / rd) + rk ln 2 when the walk ends.
    hoist=True (clone_control 3): the leaf sets qs, ps = q<j>, p<j> and the same float64 work runs after the tree, on
    every lane at once (the leaves diverge across a warp: 24 inlined copies ran one after another); the operations on
    lc, rn, rd and their order are unchanged, so hoist=True = hoist=False bit for bit."""
    if logw not in ("interval", "event"):
        raise ValueError("clone_control: logw is 'interval' or 'event'")
    base = cg.walker_source(model, "stored").split("\n")
    assert base[0] == "def walker(X, i, s, tau, FT):", "codegen_kernel.walker_source changed its signature"
    nr, ns = model.nr, model.ns
    exprs = []
    for j in range(nr):
        pre = "        c%d = " % j
        l = next(x for x in base if x.startswith(pre))
        e = l[len(pre):]
        if j > 0:
            assert e.startswith("c%d + " % (j - 1)), l
            e = e[len("c%d + " % (j - 1)):]
        exprs.append(e)
    NT = int(ctl.off[-1])
    OU, OD, OL, OT = 0, NT, 2 * NT, 3 * NT

    def gsum(vs):
        return "x%d" % vs[0] if len(vs) == 1 else "(" + " + ".join("x%d" % v for v in vs) + ")"

    def gidx(o, k, vs):
        e = gsum(vs); m = ctl.NHk[k] - 1
        return "CT[%d + (%s if %s < %d else %d)]" % (o + int(ctl.off[k]), e, e, m, m)
    fac = []
    for j in range(nr):
        ch = {}
        for p in range(model.sp[j], model.sp[j + 1]):
            v, d = int(model.si[p]), int(model.sv[p])
            ch[v] = ch.get(v, 0) + d
        f = []
        for k, vs in ctl.groups:
            d = sum(ch.get(v, 0) for v in vs)
            if d == 0:
                continue
            if d not in (1, -1):
                raise ValueError("clone_control: channel %d changes a controlled group's sum by %d (only +-1)" % (j + 1, d))
            f.append("U(%s)" % gidx(OU if d == 1 else OD, k, vs))
        if tilt_rates:
            f.append("U(CT[%d])" % (OT + j))
        if not f:
            g = "U(%d)" % GONE
        else:
            g = f[0]
            for x in f[1:]:
                g = "gmul(%s, %s)" % (g, x)
            if len(f) == 1:
                g = "gmul(%s, U(%d))" % (g, GONE)           # the clamp, applied to every factor alike
        fac.append(g)
    psi = " + ".join(gidx(OL, k, vs) for k, vs in ctl.groups) or "0"
    i_while = base.index("    while True:")
    i_tot = base.index("        tot = c%d" % (nr - 1))
    i_t = next(k for k, x in enumerate(base) if x.startswith("        t = t + T(nlog(z1 >> S40)"))
    assert base[i_t + 1] == "        if t > tau:" and base[i_t + 2] == "            break"
    i_end = base.index("        ev += 1")
    if nr > 1:
        i_tree = max(k for k, l in enumerate(base) if l.startswith("        j += int(r >= c")) + 1
    else:
        i_tree = base.index("        j = 0") + 1
    src = ["def walker(X, i, s, tau, FT, LN, CT):  # ctl"]
    for l in base[1:i_while]:
        src.append(l)
        if l == "    ev = 0":
            src += ["    sg = I64(0)  # ctl", "    lc = T(0.0)  # ctl"]
            if logw == "interval":
                src += ["    rn = T(1.0)  # ctl", "    rd = T(1.0)  # ctl", "    rk = 0  # ctl"]
            if hoist:
                src += ["    qs = UZERO  # ctl", "    ps = UZERO  # ctl"]
            if twist:
                src.append("    ps0 = I64(%s)  # ctl" % psi)
    src.append("    while True:")
    src.append("        ovf = 0  # ctl")
    src.append("        tp = UZERO  # ctl")
    for j in range(nr):
        src.append("        p%d = %s  # ctl" % (j, exprs[j]))
        src.append("        q%d = cmul(p%d, %s)  # ctl" % (j, j, fac[j]))
        src.append("        if q%d > QCAP:  # ctl" % j)
        src.append("            ovf = 1  # ctl")
        src.append("        tp = tp + p%d  # ctl" % j)
        src.append("        c%d = %sq%d  # ctl" % (j, ("c%d + " % (j - 1)) if j else "", j))
    for l in base[i_tot:i_t]:
        if l == "        if tot >= LIMIT:":
            src.append("        if tot >= LIMIT or tp >= LIMIT or ovf != 0:  # ctl")
        else:
            src.append(l)
    src += ["        dq = T(nlog(z1 >> S40) / (F(tot) * INVS))  # ctl",
            "        tn = t + dq  # ctl",
            "        dl = T(I64(tot) - I64(tp)) * INVD  # ctl",
            "        if tn > tau:  # ctl",
            "            lc = lc + dl * (tau - t)  # ctl",
            "            t = tn  # ctl",
            "            break  # ctl",
            "        lc = lc + dl * (tn - t)  # ctl",
            "        t = tn  # ctl"]
    src += base[i_t + 3:i_tree]
    tree = []
    _tree(model, W, 0, nr, 8, tree, logw, hoist)
    src += tree
    if hoist:
        src += _logwork("qs", "ps", logw, 8)
    src += base[i_end:-1]
    assert base[-1] == "    return s, ev, mx"
    if logw == "interval":
        src.append("    lc = lc - (dlog(rn / rd) + T(rk) * LN2C)  # ctl")
    if twist:
        src.append("    ps1 = I64(%s)  # ctl" % psi)
        src.append("    return s, ev, mx, sg, I64(lc * Q32F) + ps1 - ps0  # ctl")
    else:
        src.append("    return s, ev, mx, sg, I64(lc * Q32F)  # ctl")
    return "\n".join(src), dict(OU=OU, OD=OD, OL=OL, OT=OT, size=OT + nr)


def _logwork(q, p, logw, ind):
    """The fired jump's log-weight work on integers q (= a~) and p (= a): skipped when equal (C2)."""
    pad = " " * ind
    o = [pad + "if %s != %s:  # ctl" % (q, p)]
    if logw == "event":
        return o + [pad + "    lc = lc - dlog(T(%s) / T(%s))  # ctl" % (q, p)]
    return o + [pad + "    rn = rn * T(%s)  # ctl" % q, pad + "    rd = rd * T(%s)  # ctl" % p,
                pad + "    if rn > RBIG:  # ctl", pad + "        rn = rn * RSMALL  # ctl",
                pad + "        rk += 512  # ctl", pad + "    if rd > RBIG:  # ctl",
                pad + "        rd = rd * RSMALL  # ctl", pad + "        rk -= 512  # ctl"]


def _tree(model, W, lo, hi, ind, out, logw, hoist=False):
    pad = " " * ind
    if hi - lo == 1:
        j = lo
        ups = ["x%d += %d" % (model.si[p], model.sv[p]) for p in range(model.sp[j], model.sp[j + 1])]
        if int(W[j]) != 0:
            out.append(pad + "sg += I64(%d)  # ep" % int(W[j]))
        if hoist:
            out += [pad + "qs = q%d  # ctl" % j, pad + "ps = p%d  # ctl" % j]
        else:
            out += _logwork("q%d" % j, "p%d" % j, logw, ind)
        out += [pad + u for u in (ups or ["pass"])]
        return
    mid = (lo + hi) // 2
    out.append(pad + "if j < %d:" % mid)
    _tree(model, W, lo, mid, ind + 4, out, logw, hoist)
    out.append(pad + "else:")
    _tree(model, W, mid, hi, ind + 4, out, logw, hoist)


def strip_ctl(src):
    """The source minus every '# ctl' / '# ep' line (structure check only: the propensity lines are rewritten)."""
    return "\n".join(l for l in src.split("\n") if not l.endswith("# ctl") and not l.endswith("# ep"))


def _make(model, src, nr, dev=None):
    env = {"math": math, "F": F, "T": T, "U": U, "I64": I64, "GAMMA": GAMMA, "M1": M1, "M2": M2, "S30": S30, "S27": S27,
           "S31": S31, "S32": S32, "S40": S40, "M32": M32, "UZERO": UZERO, "LIMIT": LIMIT, "HALF": HALF, "INV24": INV24,
           "OVERFLOW": OVERFLOW, "INVS": F(2.0 ** -model.scale_bits), "INVD": T(2.0 ** -model.scale_bits), "NLN": NLN,
           "FSCALE": float(model.fscale), "FLIM": 4.0e18, "NAN": math.nan, "INF": math.inf, "Q32F": T(Q32),
           "QCAP": U(int(LIMIT) // max(nr, 1)),
           "RBIG": T(2.0 ** 512), "RSMALL": T(2.0 ** -512), "LN2C": T(LN2)}
    if dev is None:
        env.update(nlog=nb.njit(_nlog), gmul=nb.njit(gmul), cmul=nb.njit(cmul), dlog=nb.njit(dlog))
    else:
        env.update(nlog=dev(_nlog), gmul=dev(gmul), cmul=dev(cmul), dlog=dev(dlog))
    for q in range(model.nr):
        env["K%d" % q] = U(int(model.K[q]))
    exec(src, env)
    fn = env["walker"]
    fn.__ezg_src__ = src
    fn.__ezg_env__ = {k: v for k, v in env.items() if k != "walker"}
    return fn


# ----------------------------------------------------------------------------- the cloning class
class CloneControl(CloneCurrent):
    """CloneCurrent with a control (module docstring). control: a Control; tilt_rates: include e^{s w_j} in the
    controlled rates (the Doob form). run / propagate take s (the tilt table is rebuilt per s)."""

    def __init__(self, model, weights=None, control=None, tilt_rates=True, twist=True, ep=False, device="cpu", tpb=128,
                 logw="interval", hoist=True):
        if ep:
            raise ValueError("clone_control: ep=True is not handled (J only)")
        if control is None:
            raise ValueError("clone_control: give a Control (Control.ones(...) for h = 1)")
        if getattr(model, "K", None) is None:
            raise ValueError("clone_control: set the model's fixed-point scale first")
        if model.has_functions:
            raise ValueError("clone_control: mass action only")
        self.m, self.device, self.tpb, self.ep = model, device, tpb, False
        self.weights = None if weights is None else list(weights)
        self.W = cl.weight_literals(model, weights)
        # psi identically 0 (h = 1): the end potentials are 1 - skipped, so h = 1 is CloneCurrent bit for bit
        self.ctl, self.tilt_rates, self.twist = control, bool(tilt_rates), bool(twist) and bool(control.LH.any())
        self.logw, self.hoist = logw, bool(hoist)
        self.src, self.lay = walker_source_control(model, self.W, control, self.tilt_rates, self.twist, logw, self.hoist)
        self.CT = np.zeros(self.lay["size"], np.int64)
        NT = len(control.GU)
        self.CT[self.lay["OU"]:self.lay["OU"] + NT] = control.GU
        self.CT[self.lay["OD"]:self.lay["OD"] + NT] = control.GD
        self.CT[self.lay["OL"]:self.lay["OL"] + NT] = control.LH
        self._set_s(0.0)
        self.FT = np.ascontiguousarray(model.FT)
        self._metal_kern = None
        self._dCT = None
        t0 = time.perf_counter()
        if device == "cpu":
            w = nb.njit(error_model="numpy")(_make(model, self.src, model.nr))

            @nb.njit(parallel=True, error_model="numpy")
            def run(X, S, EV, MX, SG, LC, tau, FT, LNT, CT):
                for i in nb.prange(X.shape[0]):
                    s, ev, mx, sg, lc = w(X, i, S[i], tau, FT, LNT, CT)
                    S[i] = s
                    EV[i] += ev
                    if mx > MX[i]:
                        MX[i] = mx
                    SG[i] = sg
                    LC[i] = lc
            self._run = run
        else:
            from ._backend import GpuKernelSpec, KernelSpec, get_backend
            be = self.be = get_backend("auto" if device == "gpu" else device)
            if be is None:
                from ._backend import no_gpu_error
                raise no_gpu_error("clone_control")
            from ._backend import refuse_hip
            refuse_hip(be, "clone_control")
            if be.name == "metal":
                from . import _metal, _metal_cloning as _mc
                self._metal_kern = _mc.build_ctl_kernel(
                    model, self.W, control, self.lay, self.tilt_rates, self.twist, self.logw, self.hoist
                )
                _mc.get_resample_kernels()
                self._dCT = _metal.to_device(self.CT)
            else:
                self.cuda = be.cuda
                w = _make(model, self.src, model.nr, be.device_function)
                constants = {k: v for k, v in w.__ezg_env__.items() if k != "walker"}
                spec = KernelSpec(
                    "kern_ctl", be.device_function(w), scalars={"tau": np.float64},
                    tables=[("FT", self.FT), ("LN", LN), ("CT", self.CT)],
                    arrays={"X": (np.int32, model.ns), "S": (np.uint64, None), "EV": (np.int64, None),
                            "MX": (np.uint64, None), "SG": (np.int64, None), "LC": (np.int64, None)},
                    subs={"i": None, "s": "S"},
                    writeback=[("set", "S", 0), ("add", "EV", 1), ("max", "MX", 2), ("set", "SG", 3), ("set", "LC", 4)],
                    constants=constants, module_globals=dict(vars(cg)), nofma=True)
                key = ("clone_control", VERSION, model.scale_bits, self.src, model.K.tobytes())
                self._kernels = be.build(GpuKernelSpec(key, None, be.finish_spec(spec)))
                self._rk = _gpu_kernels(self.cuda)
                self._comb = _gpu_comb(self.cuda)
        self.compile_seconds = time.perf_counter() - t0

    def _set_s(self, s):
        self.s_ct = float(s)
        self.CT[self.lay["OT"]:self.lay["OT"] + self.m.nr] = tilt_table(self.m, self.weights, s, self.tilt_rates)

    def _push_ct(self):
        """This instance's CT (its control tables and the tilt for the current s) into the kernel pair's table slot:
        the backend caches the pair by source, and two controls with the same structure share one source."""
        if self._dCT is not None:
            self._dCT._mapped_view()[:] = self.CT
            return
        if hasattr(self._kernels, "set_table"):            # CUDA pair: per device (sweep 29 Nov G2)
            self._kernels.set_table("CT", self.CT)
        else:
            self._kernels.tables["CT"] = self.cuda.to_device(self.CT)

    def _launch(self, d, tau, n):
        self._kernels.launch_walk((n + self.tpb - 1) // self.tpb, self.tpb, d, {"tau": tau, "nwalkers": n})

    def propagate(self, X, seed, tau, s=0.0):
        self._set_s(s)
        X = np.ascontiguousarray(X, dtype=np.int32).copy(); n = len(X)
        S = seeds_for(n, seed); EV = np.zeros(n, np.int64); MX = np.zeros(n, np.uint64)
        SG = np.zeros(n, np.int64); LC = np.zeros(n, np.int64)
        if self.device == "cpu":
            self._run(X, S, EV, MX, SG, LC, tau, self.FT, LN, self.CT)
            return {"X": X, "S": S, "events": EV, "max_total": MX, "sigma": SG, "lc": LC}
        if self._metal_kern is not None:
            from . import _metal_cloning as _mc
            self._push_ct()
            return _mc.metal_propagate_ctl(self._metal_kern, self._dCT, X, S, float(tau), self.tpb)
        c = self.cuda
        self._push_ct()
        d = dict(X=c.to_device(X), S=c.to_device(S), EV=c.to_device(EV), MX=c.to_device(MX), SG=c.to_device(SG),
                 LC=c.to_device(LC))
        self._launch(d, tau, n)
        c.synchronize()
        return {"X": d["X"].copy_to_host(), "S": d["S"].copy_to_host(), "events": d["EV"].copy_to_host(),
                "max_total": d["MX"].copy_to_host(), "sigma": d["SG"].copy_to_host(), "lc": d["LC"].copy_to_host()}

    def run(self, X0, s, Nc, R, T, dtau, seed, corrected=False):
        """CloneEP.run with the control's log weight added per interval (module docstring); same outputs, warnings
        and corrected= (theta_corrected). T must be a whole number of intervals dtau."""
        self._set_s(s)
        W = R * Nc
        X0 = np.ascontiguousarray(X0, dtype=np.int32)
        assert X0.shape == (W, self.m.ns), "X0 must have R * Nc rows"
        if X0.max() >= NLN:
            raise ValueError("clone_control: a count is >= %d" % NLN)
        nint = cl.intervals(T, dtau, "CloneControl"); half = nint // 2
        B = I64(weight_bits(Nc)); dmax = dmax_for(int(B))
        ZK = np.stack([set_words(seed, k, R) for k in range(nint)])
        LMK = np.zeros((nint, R), np.int64); STK = np.zeros((nint, R), np.uint64)
        S = seeds_for(W, seed); EV = np.zeros(W, np.int64); MX = np.zeros(W, np.uint64)
        SG = np.zeros(W, np.int64); LC = np.zeros(W, np.int64)
        t0 = time.perf_counter()
        inc0 = np.zeros(R)
        if self.twist:
            # the twist's initial potential e^{psi(x0)}: one systematic resampling of X0 on the host (the same integer
            # code for both devices; resampling word set_words(seed, nint, R), unused by the intervals)
            Xr = np.empty_like(X0)
            LM0 = np.zeros(R, np.int64); ST0 = np.zeros(R, np.uint64)
            _cpu_resample(self.ctl.psi(X0), 1.0, Nc, R, B, dmax, set_words(seed, nint, R), X0, Xr, LM0, ST0)
            inc0 = LM0 / Q32 + np.log(ST0.astype(np.float64)) - float(B) * math.log(2.0) - math.log(Nc)
            X0 = Xr
        if self.device == "cpu":
            X = X0.copy(); Xn = np.empty_like(X)
            LM = np.zeros(R, np.int64); ST = np.zeros(R, np.uint64)
            for k in range(nint):
                self._run(X, S, EV, MX, SG, LC, dtau, self.FT, LN, self.CT)
                Lc = _cpu_comb(SG, LC, float(s))
                _cpu_resample(Lc, 1.0, Nc, R, B, dmax, ZK[k], X, Xn, LM, ST)
                LMK[k] = LM; STK[k] = ST
                X, Xn = Xn, X
        elif self._metal_kern is not None:
            from . import _metal_cloning as _mc
            self._push_ct()
            X, EV, MX, LMK, STK = _mc.metal_run_ctl(
                self._metal_kern, self._dCT, X0, S, float(s), Nc, R, nint, float(dtau), int(B), int(dmax), ZK, self.tpb
            )
        else:
            c = self.cuda
            k_logw, k_setmax, k_wscan, k_offsets, k_parent, k_gather = self._rk
            nch = (Nc + CH - 1) // CH
            self._push_ct()
            d = dict(X=c.to_device(X0), S=c.to_device(S), EV=c.to_device(EV), MX=c.to_device(MX), SG=c.to_device(SG),
                     LC=c.to_device(LC))
            dXn = c.device_array_like(d["X"])
            SGc = c.device_array(W, np.int64)
            L = c.device_array(W, np.int64); G = c.device_array(W, np.uint64)
            CMAX = c.device_array(R * nch, np.int64); CTOT = c.device_array(R * nch, np.uint64)
            COFF = c.device_array(R * nch, np.uint64)
            LM = c.device_array(R, np.int64); STOT = c.device_array(R, np.uint64)
            dLMK = c.to_device(LMK); dSTK = c.to_device(STK); dZK = c.to_device(ZK)
            PAR = c.device_array(W, np.int64)
            bw = (W + self.tpb - 1) // self.tpb; br = (R + 31) // 32
            for k in range(nint):
                self._launch(d, dtau, W)
                self._comb[bw, self.tpb](d["SG"], d["LC"], float(s), SGc)
                k_logw[R * nch, CH](SGc, 1.0, Nc, nch, L, CMAX)
                k_setmax[br, 32](CMAX, nch, LM, dLMK, k)
                k_wscan[R * nch, CH](L, LM, Nc, nch, B, dmax, G, CTOT)
                k_offsets[br, 32](CTOT, nch, COFF, STOT, dSTK, k)
                k_parent[bw, self.tpb](G, COFF, STOT, Nc, nch, dZK, k, PAR)
                k_gather[bw, self.tpb](d["X"], dXn, PAR)
                d["X"], dXn = dXn, d["X"]
            c.synchronize()
            X = d["X"].copy_to_host(); EV = d["EV"].copy_to_host(); MX = d["MX"].copy_to_host()
            LMK = dLMK.copy_to_host(); STK = dSTK.copy_to_host()
        secs = time.perf_counter() - t0
        inc = LMK / Q32 + np.log(STK.astype(np.float64)) - float(B) * math.log(2.0) - math.log(Nc)
        incF = np.zeros(R)
        if self.twist:                                   # the final potential e^{-psi(x_T)}, per replicate (host)
            ps = -self.ctl.psi(X).astype(np.float64) / Q32
            for r in range(R):
                q = ps[r * Nc:(r + 1) * Nc]; mq = q.max()
                incF[r] = mq + math.log(np.exp(q - mq).mean())
        out = {"lnZ": inc0 + inc.sum(0) + incF, "lnZ_half": inc0 + inc[:half].sum(0), "lnZ_ends": inc0 + incF,
               "theta_mid": inc[half:].sum(0) / (T - half * dtau),
               "events_per_clone": float(EV.sum()) / W, "X": X, "LMK": LMK, "STK": STK,
               "overflow": bool((EV < 0).any()) or cl.current_may_wrap(self.W, EV),
               "max_total": int(MX.max()), "seconds": secs}
        return cl.finish_run(out, "CloneControl", s, Nc, R, T, corrected)


@nb.njit(parallel=True)
def _cpu_comb(SG, LC, s):
    out = np.empty(SG.shape[0], np.int64)
    for i in nb.prange(SG.shape[0]):
        out[i] = I64(s * np.float64(SG[i])) + LC[i]
    return out


def _gpu_comb(cuda):
    from ._cuda import kernel_nofma
    from numba import int64 as nb_i64

    def k_comb(SG, LC, s, OUT):
        i = cuda.grid(1)
        if i < SG.shape[0]:
            OUT[i] = nb_i64(s * np.float64(SG[i])) + LC[i]
    return kernel_nofma(cuda.jit(k_comb))
