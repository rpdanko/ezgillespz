"""
gstore_lattice - rule-based molecules on a lattice, one molecule per site, rings included (EXPERIMENTAL: docs/GSTORE_LATTICE.md).

    from ezgillespz.nf import gstore_lattice as gl
    lm = gl.LatticeModel("rings.xml", shape=(60, 60), h=0.01, D={"L": 1.0, "R": 2.0})    # BioNetGen XML (writeXML)
    e = gl.Engine(lm, n=64, seed=1)                                                     # device="gpu": NVIDIA only
    e.run(0.01); e.sizes(w), e.rings(w), e.grid(w), e.counts(), e.flags()

The model is a continuous-time Markov chain, sampled exactly (no time step):
  move    a complex C takes one step as a rigid body at D(C) / h^2 per direction if every target site is free or its own;
          D(C) = min over its molecules of D, times size^-size_exponent (default 1/3)
  shift   a bonded molecule moves to a free site next to all its partners, at flex * D / h^2 (default flex 1)
  bind    A(a) + B(b) -> A(a!1).B(b!1): two NEIGHBOURING molecules of different complexes, at k N / z (N sites, z neighbours per
          site; k is the usual per-pair constant of the well-mixed model, halved per image for a symmetric rule)
  close   A(a).B(b) -> A(a!1).B(b!1): two neighbouring molecules of ONE complex, at k. **This k is the rate for two molecules
          that already touch, not the well-mixed ring constant.** This convention is proposed and may still change.
          one_bond_per_pair=True: never between two molecules already bonded to each other (by default they can get a second bond)
  others  unbinding, opening, state changes: the rule's rate, in place
Crowding and diffusion change the law, so results differ from the well-mixed store by design. With walls, or with every periodic
side even, a ring of an odd number of molecules cannot form.

Cost: every hop attempt is an event, 2 dim D / h^2 per molecule per unit time. Refused: rules that create or delete molecules,
seeds that are complexes or fixed. device="gpu" needs CUDA; there is no Metal version yet. GPU = CPU, walker for walker.
"""
import math
import os
import time
from fractions import Fraction

import numpy as np

from ezgillespz.nf import gstore_rings as gs
from ezgillespz.nf.gstore_rings import I32, I64, U, F, T, rk, Refused

VERSION = "gstore_lattice 2 (24 Dec 2026): option one_bond_per_pair; experimental"

C_RULE, C_BIND, C_CLOSE, C_HOP, C_FLEX = 1, 2, 3, 4, 5      # channel kinds
CNT = ("proposals", "moves", "flexes", "binds", "closes", "others", "nulls", "scanned")
DBITS = 20                                                   # D_type / max D as an integer over 2^20

STATE = "ST, PR, IMG, IPOS, NIMG, CUM, POS, OCC, BL, BP, NBD, QQ, MKS, STM, DIR, SEL, JS"
DIMS = "NM, NC, P, C, Z, invs"
STATIC = ("mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q, "
          "r_pat, r_act, r_nprod, r_bop, j_ptr, j_slot, j_end, o_ptr, o_code, o_a, o_b, at_msk, an_msk, "
          "s_cls, s_rank, p_cls, p_off, h_kind, h_arg, h_K, h_sh, h_L, t_ptr, t_mol, t_rank, t_D, q_n, q_c, fsize, NBR")

KSRC = '''
def upd(i, m, msk, ST, PR, IMG, IPOS, NIMG, NC, P, mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk,
        x_ptr, x_name, x_sm, x_bk, x_q, s_cls, s_rank, p_cls, p_off):
    """Re-test molecule m against the patterns in msk; touch a list only where membership flipped."""
    nc = I64(t_nc[I64(mtype[m])])
    for p in range(P):
        if ((msk >> U(p)) & U1) == UZERO:
            continue
        po = I64(p_off[p])
        for c in range(nc):
            s = m * NC + c
            if s_cls[s] != p_cls[p]:
                continue
            k = I64(IPOS[i, po + I64(s_rank[s])])
            now = match(i, p, s, ST, PR, NC, mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk,
                        x_ptr, x_name, x_sm, x_bk, x_q)
            if now == 1 and k < 0:
                n = I64(NIMG[i, p])
                IMG[i, po + n] = I32(s)
                IPOS[i, po + I64(s_rank[s])] = I32(n)
                NIMG[i, p] = I32(n + 1)
            elif now == 0 and k >= 0:
                n = I64(NIMG[i, p]) - 1
                last = I64(IMG[i, po + n])
                IMG[i, po + k] = I32(last)
                IPOS[i, po + I64(s_rank[last])] = I32(k)
                IMG[i, po + n] = -1
                IPOS[i, po + I64(s_rank[s])] = -1
                NIMG[i, p] = I32(n)


def bonded(i, m, PR, BL, BP, NBD, NC, mtype, t_nc, t_ptr):
    """Keep molecule m on the right side of its type's list BL: bonded molecules first, free ones after."""
    t = I64(mtype[m])
    nc = I64(t_nc[t])
    has = 0
    for c in range(nc):
        if PR[i, m * NC + c] >= 0:
            has = 1
            break
    k = I64(BP[i, m])
    n = I64(NBD[i, t])
    j = k
    if has == 1 and k >= n:
        j = n
        NBD[i, t] = I32(n + 1)
    elif has == 0 and k < n:
        j = n - 1
        NBD[i, t] = I32(n - 1)
    if j != k:
        b = I64(t_ptr[t])
        o = I64(BL[i, b + j])
        BL[i, b + j] = I32(m)
        BL[i, b + k] = I32(o)
        BP[i, m] = I32(j)
        BP[i, o] = I32(k)


def rates(i, NIMG, NBD, CUM, C, r_pat, h_kind, h_arg, h_K, h_sh, h_L, t_ptr, q_n):
    """Every channel's fixed-point proposal rate and the total."""
    ovf = 0
    g = UZERO
    for h in range(C):
        kd = I64(h_kind[h])
        q = I64(h_arg[h])
        if kd == 1:
            a = I64(NIMG[i, I64(r_pat[q, 0])])
        elif kd == 2 or kd == 3:
            p1 = I64(r_pat[q, 0])
            p2 = I64(r_pat[q, 1])
            n1 = I64(NIMG[i, p1])
            n2 = I64(NIMG[i, p2])
            a = n1 * I64(q_n[p2])
            b = n2 * I64(q_n[p1])
            if b < a:
                a = b
        elif kd == 4:
            a = I64(t_ptr[q + 1] - t_ptr[q])
        else:
            a = I64(NBD[i, q])
        ua = U(a)
        if ua > h_L[h]:
            ovf = 1
            ua = UZERO
        v = krate(ua, h_K[h], I64(h_sh[h]))
        CUM[i, h] = v
        g = g + v
    CUM[i, C] = g
    return ovf


def hop(i, s, m, PR, POS, OCC, BP, NBD, QQ, MKS, STM, NC, Z, mtype, t_nc, t_D, fsize, NBR):
    """Molecule m's hop clock rang: its complex tries one step. Returns (s, moved, molecules scanned)."""
    s = s + GAMMA
    d = I64(mulhi(mix(s), U(Z)))
    if BP[i, m] >= NBD[i, I64(mtype[m])]:                    # a free molecule: its own complex, accepted with probability 1
        x = I64(POS[i, m])
        y = I64(NBR[x * Z + d])
        if y < 0 or OCC[i, y] >= 0:
            return s, 0, I64(1)
        OCC[i, x] = -1
        OCC[i, y] = I32(m)
        POS[i, m] = I32(y)
        return s, 1, I64(1)
    s = s + GAMMA
    ud = mix(s) >> U(32)
    STM[i] = STM[i] + 2                                      # split_bfs marks with stamp and stamp + 1
    st = STM[i]
    QQ[i, 0] = I32(m)
    MKS[i, m] = st
    n = I64(1)
    k = I64(0)
    dmin = U(t_D[I64(mtype[m])])
    dsum = dmin
    while k < n:
        a = I64(QQ[i, k])
        k += 1
        nc = I64(t_nc[I64(mtype[a])])
        for c in range(nc):
            s1 = I64(PR[i, a * NC + c])
            if s1 < 0:
                continue
            b = s1 // NC
            if MKS[i, b] == st:
                continue
            MKS[i, b] = st
            QQ[i, n] = I32(b)
            n += 1
            db = U(t_D[I64(mtype[b])])
            if db < dmin:
                dmin = db
            dsum = dsum + db
        # accept iff ud / 2^32 < (dmin / dsum) n^-alpha; the right side only falls as the search goes on
        if ud * dsum >= dmin * fsize[n]:
            return s, 0, n
    for q in range(n):
        y = I64(NBR[I64(POS[i, I64(QQ[i, q])]) * Z + d])
        if y < 0:
            return s, 0, n
        o = I64(OCC[i, y])
        if o >= 0 and MKS[i, o] != st:
            return s, 0, n
    for q in range(n):
        OCC[i, I64(POS[i, I64(QQ[i, q])])] = -1
    for q in range(n):
        a = I64(QQ[i, q])
        y = I64(NBR[I64(POS[i, a]) * Z + d])
        POS[i, a] = I32(y)
        OCC[i, y] = I32(a)
    return s, 1, n


def flex(i, s, m, PR, POS, OCC, NC, Z, mtype, t_nc, NBR):
    """Bonded molecule m to a uniform neighbour site of its first partner, if free and next to every partner."""
    nc = I64(t_nc[I64(mtype[m])])
    y = I64(-1)
    s = s + GAMMA
    d = I64(mulhi(mix(s), U(Z)))
    for c in range(nc):
        s1 = I64(PR[i, m * NC + c])
        if s1 < 0:
            continue
        x = I64(POS[i, s1 // NC])
        if y < 0:
            y = I64(NBR[x * Z + d])
            if y < 0 or OCC[i, y] >= 0:
                return s, 0
        else:
            ok = 0
            for e in range(Z):
                if I64(NBR[x * Z + e]) == y:
                    ok = 1
                    break
            if ok == 0:
                return s, 0
    OCC[i, I64(POS[i, m])] = -1
    OCC[i, y] = I32(m)
    POS[i, m] = I32(y)
    return s, 1


def contact(i, s, r, close, PR, IMG, IPOS, NIMG, POS, OCC, QQ, MKS, STM, SEL, NM, NC, Z, mtype, t_nc, p_t, r_pat,
            s_cls, s_rank, p_cls, p_off, q_n, q_c, NBR):
    """A bind / close proposal: a uniform image of one side, a uniform neighbour site, a uniform component of the other
    side's class there; valid iff that is an image and the two molecules are in different (bind) / one (close) complex."""
    e = 0
    p1 = I64(r_pat[r, 0])
    p2 = I64(r_pat[r, 1])
    if I64(NIMG[i, p2]) * I64(q_n[p1]) < I64(NIMG[i, p1]) * I64(q_n[p2]):
        e = 1
        p1 = I64(r_pat[r, 1])
        p2 = I64(r_pat[r, 0])
    s = s + GAMMA
    a = I64(IMG[i, I64(p_off[p1]) + I64(mulhi(mix(s), U(I64(NIMG[i, p1]))))])
    s = s + GAMMA
    w = I64(mulhi(mix(s), U(Z * I64(q_n[p2]))))
    y = I64(NBR[I64(POS[i, a // NC]) * Z + w %% Z])
    if y < 0:
        return s, 0, I64(0)
    mb = I64(OCC[i, y])
    if mb < 0 or mtype[mb] != p_t[p2, 0]:
        return s, 0, I64(0)
    b = mb * NC + I64(q_c[p2 * NC + w // Z])
    if s_cls[b] != p_cls[p2] or IPOS[i, I64(p_off[p2]) + I64(s_rank[b])] < 0:
        return s, 0, I64(0)
    if ONEB == 1:                                            # one bond per pair: no second bond between two molecules
        if close == 1:
            if paired(i, a // NC, mb, PR, NC, mtype, t_nc) == 1:
                return s, 0, I64(0)
    STM[i] = STM[i] + 2
    split, nv = split_bfs(i, a // NC, mb, PR, QQ, MKS, STM[i], NM, NC, mtype, t_nc)
    if (split == 0) != (close == 1):
        return s, 0, nv
    SEL[i, e] = I32(a)
    SEL[i, 1 - e] = I32(b)
    return s, 1, nv


def walk(i, s, t, tau, cap, CN, %(state)s, %(dims)s, %(static)s):
    ev = I64(0)
    while ev < cap:
        tot = CUM[i, C]
        if tot >= LIMIT:
            return s, t, 2
        if tot == UZERO:
            return s, tau, 1
        s = s + GAMMA
        z1 = mix(s)
        t = t + T(nlog(z1 >> S40) / (F(tot) * invs))
        if t > tau:
            return s, tau, 1
        ev += 1
        CN[i, 0] += 1
        s = s + GAMMA
        rr = mulhi(mix(s), tot)
        h = 0
        while h < C - 1:
            v = CUM[i, h]
            if rr < v:
                break
            rr -= v
            h += 1
        kd = I64(h_kind[h])
        q = I64(h_arg[h])
        if kd == 4:
            b = I64(t_ptr[q])
            s = s + GAMMA
            m = I64(t_mol[b + I64(mulhi(mix(s), U(I64(t_ptr[q + 1]) - b)))])
            s, ok, nv = hop(i, s, m, PR, POS, OCC, BP, NBD, QQ, MKS, STM, NC, Z, mtype, t_nc, t_D, fsize, NBR)
            CN[i, 1] += ok
            CN[i, 7] += nv
            continue
        if kd == 5:
            s = s + GAMMA
            m = I64(BL[i, I64(t_ptr[q]) + I64(mulhi(mix(s), U(I64(NBD[i, q]))))])
            s, ok = flex(i, s, m, PR, POS, OCC, NC, Z, mtype, t_nc, NBR)
            CN[i, 2] += ok
            continue
        r = q
        if kd == 1:
            p = I64(r_pat[r, 0])
            s = s + GAMMA
            SEL[i, 0] = IMG[i, I64(p_off[p]) + I64(mulhi(mix(s), U(I64(NIMG[i, p]))))]
        else:
            s, ok, nv = contact(i, s, r, 1 if kd == 3 else 0, PR, IMG, IPOS, NIMG, POS, OCC, QQ, MKS, STM, SEL, NM, NC, Z,
                                mtype, t_nc, p_t, r_pat, s_cls, s_rank, p_cls, p_off, q_n, q_c, NBR)
            CN[i, 7] += nv
            if ok == 0:
                continue
        nj = I64(j_ptr[r + 1] - j_ptr[r])
        nt = I64(0)
        for e in range(nj):
            g = I64(j_ptr[r]) + e
            ss = I64(SEL[i, I64(j_slot[g])])
            if j_end[g] == 1:
                ss = I64(PR[i, ss])
            JS[i, e] = I32(ss)
            m = ss // NC
            dup = 0
            for k in range(nt):
                if I64(DIR[i, k]) == m:
                    dup = 1
                    break
            if dup == 0:
                DIR[i, nt] = I32(m)
                nt += 1
        nd = dirty(i, PR, DIR, NC, mtype, t_nc, nt)
        for e in range(I64(o_ptr[r]), I64(o_ptr[r + 1])):
            oc = o_code[e]
            s1 = I64(JS[i, I64(o_a[e])])
            if oc == 1:
                continue
            s2 = I64(JS[i, I64(o_b[e])])
            PR[i, s1] = I32(s2) if oc == 2 else I32(-1)
            PR[i, s2] = I32(s1) if oc == 2 else I32(-1)
        if r_act[r] == 2:
            bo = I64(o_ptr[r]) + I64(r_bop[r])
            s1 = I64(JS[i, I64(o_a[bo])])
            s2 = I64(JS[i, I64(o_b[bo])])
            STM[i] = STM[i] + 2
            split, nv = split_bfs(i, s1 // NC, s2 // NC, PR, QQ, MKS, STM[i], NM, NC, mtype, t_nc)
            CN[i, 7] += nv
            if (split == 0) != (r_nprod[r] == 1):            # wrong product count, the bond goes back
                PR[i, s1] = I32(s2)
                PR[i, s2] = I32(s1)
                CN[i, 6] += 1
                continue
        for e in range(I64(o_ptr[r]), I64(o_ptr[r + 1])):
            if o_code[e] == 1:
                ST[i, I64(JS[i, I64(o_a[e])])] = np.int8(o_b[e])
        for e in range(nd):
            upd(i, I64(DIR[i, e]), at_msk[r] if e < nt else an_msk[r], ST, PR, IMG, IPOS, NIMG, NC, P, mtype, c_name, t_nc,
                p_kind, p_t, p_cn, p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q, s_cls, s_rank, p_cls, p_off)
        if r_act[r] != 0:
            for e in range(nt):
                bonded(i, I64(DIR[i, e]), PR, BL, BP, NBD, NC, mtype, t_nc, t_ptr)
        CN[i, 3 if kd == 2 else (4 if kd == 3 else 5)] += 1
        if rates(i, NIMG, NBD, CUM, C, r_pat, h_kind, h_arg, h_K, h_sh, h_L, t_ptr, q_n) != 0:
            return s, t, 2
    return s, t, 0


def start(i, %(state)s, %(dims)s, %(static)s):
    full = U1 << U(P)
    full = full - U1
    for m in range(NM):
        upd(i, m, full, ST, PR, IMG, IPOS, NIMG, NC, P, mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk,
            x_ptr, x_name, x_sm, x_bk, x_q, s_cls, s_rank, p_cls, p_off)
        BL[i, I64(t_ptr[I64(mtype[m])]) + I64(t_rank[m])] = I32(m)
        BP[i, m] = I32(t_rank[m])
    return rates(i, NIMG, NBD, CUM, C, r_pat, h_kind, h_arg, h_K, h_sh, h_L, t_ptr, q_n)
''' % dict(state=STATE, dims=DIMS, static=STATIC)

_ARGS = "%s, %s, %s" % (STATE, DIMS, STATIC)
_CPU = '''
def cpu_walk(S, TM, FL, tau, cap, CN, %(a)s):
    for i in prange(S.shape[0]):
        if FL[i] == 0:
            s, t, f = walk(i, S[i], TM[i], tau, cap, CN, %(a)s)
            S[i] = s
            TM[i] = t
            FL[i] = f


def cpu_init(FL, %(a)s):
    for i in prange(FL.shape[0]):
        if start(i, %(a)s) != 0:
            FL[i] = 2
''' % dict(a=_ARGS)
_GPU = '''
def k_walk(S, TM, FL, tau, cap, CN, %(a)s):
    i = cuda.grid(1)
    if i < S.shape[0]:
        if FL[i] == 0:
            s, t, f = walk(i, S[i], TM[i], tau, cap, CN, %(a)s)
            S[i] = s
            TM[i] = t
            FL[i] = f
''' % dict(a=_ARGS)
_KERNELS = {}


def _env(jit, one=0):
    env = gs._env(jit, one=one)
    exec(KSRC, env)
    for f in ("upd", "bonded", "rates", "hop", "flex", "contact", "walk", "start"):
        env[f] = jit(env[f])
    return env


def cpu_kernels(one=0):
    key = ("cpu", int(one))
    if key not in _KERNELS:
        import numba as nb
        env = _env(nb.njit(error_model="numpy", _nrt=False), one)
        env["prange"] = nb.prange
        exec(_CPU, env)
        _KERNELS[key] = tuple(nb.njit(parallel=True, error_model="numpy", _nrt=False)(env[f]) for f in ("cpu_walk", "cpu_init"))
    return _KERNELS[key]


def gpu_kernel(one=0):
    key = ("gpu", int(one))
    if key not in _KERNELS:
        from numba import cuda
        env = _env(cuda.jit(device=True), one)
        env["cuda"] = cuda
        exec(_GPU, env)
        _KERNELS[key] = cuda.jit(env["k_walk"])
    return _KERNELS[key]


# ---------------------------------------------------------------------------------------------------- the model
class Lattice:
    """The geometry: shape (nx, ny[, nz]) sites, spacing h, periodic or walled sides, D per molecule type (length^2 / time)."""

    def __init__(self, base, shape, h, D, boundary="periodic", size_exponent=1 / 3, flex=1.0, x0=None):
        self.base = base
        self.shape = tuple(int(a) for a in shape) + (1,) * (3 - len(shape))
        self.h, self.D, self.boundary = float(h), {k: float(v) for k, v in D.items()}, boundary
        self.size_exponent, self.flex, self.x0 = float(size_exponent), float(flex), dict(x0 or {})
        types = [t for t, _ in base.molecules]
        if len(self.shape) != 3 or min(self.shape) < 1 or tuple(shape) != self.shape[:len(shape)]:
            raise Refused("lattice store: shape %r (2 or 3 whole numbers of sites)" % (shape,))
        if boundary not in ("periodic", "walls"):
            raise Refused("lattice store: boundary %r ('periodic' or 'walls')" % (boundary,))
        if boundary == "periodic" and 2 in self.shape:
            raise Refused("lattice store: a periodic side of 2 sites (both neighbours would be one site); use 1 or >= 3")
        if not (math.isfinite(self.h) and self.h > 0):
            raise Refused("lattice store: h must be > 0")
        if set(self.D) != set(types):
            raise Refused("lattice store: D must name every molecule type (%s), got %s" % (", ".join(types), ", ".join(self.D)))
        for k, v in list(self.D.items()) + [("size_exponent", self.size_exponent), ("flex", self.flex)]:
            if not (math.isfinite(v) and v >= 0):
                raise Refused("lattice store: %s = %r (must be >= 0)" % (k, v))
        self.dim = max(1, sum(a > 1 for a in self.shape))
        self.z = 2 * self.dim
        self.n_sites = int(np.prod(self.shape))
        amount = {t: n for t, n, _ in base.seeds}
        used = set()
        for s, co in self.x0.items():
            if s not in amount or len(co) != amount[s]:
                raise Refused("lattice store: x0 %r must be a seed (%s) with one site per molecule" % (s, ", ".join(amount)))
            for c in co:
                c = tuple(c) + (0,) * (3 - len(c))
                if any(int(a) != a or not 0 <= a < b for a, b in zip(c, self.shape)) or c in used:
                    raise Refused("lattice store: x0 site %r is outside the lattice or used twice" % (c,))
                used.add(c)
        self.x0 = {s: [tuple(c) + (0,) * (3 - len(c)) for c in co] for s, co in self.x0.items()}

    def hop_const(self, D):
        """D / h^2, rounded once from the numbers as written."""
        return float(Fraction(repr(float(D))) / Fraction(repr(self.h)) ** 2)


class LatticeModel:
    """The tables of a model on a lattice. model: a BioNetGen XML path (or a gstore_rings.XmlRules); one_bond_per_pair: see
    gstore_rings.GStoreModel; the rest: Lattice."""

    def __init__(self, model, shape, h, D, boundary="periodic", size_exponent=1 / 3, flex=1.0, x0=None, one_bond_per_pair=False):
        base = gs.XmlRules(model) if isinstance(model, (str, os.PathLike)) else model
        self.particles = P = Lattice(base, shape, h, D, boundary, size_exponent, flex, x0)
        self.model_id = base.model_id
        self.gm = gm = gs.GStoreModel(P.base, one_bond_per_pair=one_bond_per_pair)
        self.NM, self.NC, self.P = gm.NM, gm.NC, gm.P
        self.N, self.Z, self.dim = P.n_sites, P.z, P.dim
        self.shape = tuple(int(a) for a in P.shape)
        if self.NM > self.N:
            raise Refused("lattice store: %d molecules on %d sites" % (self.NM, self.N))
        if gm.P > 63:
            raise Refused("lattice store: %d patterns (63 at most)" % gm.P)
        tab = dict(gm.tab)
        # the molecules of each type, and each pattern's candidate components
        nT = len(gm.tnames)
        order = np.argsort(gm.mtype, kind="stable")
        cnt = np.bincount(gm.mtype, minlength=nT)
        tab["t_ptr"] = np.concatenate([[0], np.cumsum(cnt)]).astype(I32)
        tab["t_mol"] = order.astype(I32)
        rank = np.zeros(self.NM, I32)
        rank[order] = np.arange(self.NM) - tab["t_ptr"][gm.mtype[order]]
        tab["t_rank"] = rank
        q_n = np.zeros(gm.P, I32)
        q_c = np.zeros(gm.P * gm.NC, I32)
        for p in range(gm.P):
            t = int(tab["p_t"][p, 0])
            cs = [c for c in range(int(tab["t_nc"][t])) if tab["c_name"][t, c] == tab["p_cn"][p, 0]]
            q_n[p] = len(cs)
            q_c[p * gm.NC:p * gm.NC + len(cs)] = cs
        tab["q_n"], tab["q_c"] = q_n, q_c
        # diffusion: integers over the largest D; n^-alpha over 2^32
        D = np.array([P.D[t] for t in gm.tnames], float)
        dmax = float(D.max())
        t_D = np.zeros(nT, U)
        if dmax > 0:
            t_D[:] = np.rint(D / dmax * 2.0 ** DBITS).astype(U)
            if any(d > 0 and q == 0 for d, q in zip(D, t_D)):
                raise Refused("lattice store: a diffusion constant is under 2^-%d of the largest" % (DBITS + 1))
        tab["t_D"] = t_D
        n = np.arange(self.NM + 1, dtype=float)
        n[0] = 1.0
        tab["fsize"] = np.rint(n ** -P.size_exponent * 2.0 ** 32).astype(U)
        # channels: (kind, argument, rate per count, largest count)
        ch = []
        for r in range(gm.R):
            k = float(gm.k_eff[r])
            if k == 0:
                continue
            p1, p2 = gm.r_pat[r]
            size = [gm.p_off_list[p + 1] - gm.p_off_list[p] for p in (p1, p2)]
            if gm.r_kind[r] == gs.K_ONE:
                ch.append((C_RULE, r, k, size[0]))
            else:
                if gm.pkeys[p1][0] != gs.P_MOL or gm.pkeys[p2][0] != gs.P_MOL:
                    raise Refused("lattice store: rule %s binds through a bonded pattern" % gm.rule_names[r])
                close = gm.r_kind[r] == gs.K_RING
                f = float(self.Z) if close else float(self.N)          # z x k_ring, or z x k N / z
                ch.append((C_CLOSE if close else C_BIND, r, k * f, min(size[0] * int(q_n[p2]), size[1] * int(q_n[p1]))))
        for t in range(nT):
            h = P.hop_const(P.D[gm.tnames[t]])
            if h > 0 and cnt[t] > 0:
                ch.append((C_HOP, t, self.Z * h, int(cnt[t])))
                if P.flex > 0:
                    ch.append((C_FLEX, t, self.Z * h * P.flex, int(cnt[t])))
        self.channels, self.C = ch, len(ch)
        bound = sum(k * m for _, _, k, m in ch)
        self.bits = 62 - 2 - int(math.ceil(math.log2(max(bound, 2.0))))  # the total cannot pass 2^60
        K, SH, L, self.rounding = rk.rule_constants(np.array([c[2] for c in ch]), self.bits)
        self.invs = F(2.0 ** -self.bits)
        tab.update(h_kind=np.array([c[0] for c in ch], I32), h_arg=np.array([c[1] for c in ch], I32),
                   h_K=np.ascontiguousarray(K, U), h_sh=np.array(SH, I32), h_L=np.ascontiguousarray(L, U))
        tab["NBR"] = self._neighbours(P.boundary == "periodic")
        self.tab = tab

    def _neighbours(self, periodic):
        """NBR[x * Z + d]: site x's neighbour in direction d (-1 behind a wall); x = (i ny + j) nz + k."""
        n = self.shape
        co = np.stack(np.unravel_index(np.arange(self.N), n))
        axes = [a for a in range(3) if n[a] > 1] or [0]
        out = np.zeros((self.N, self.Z), I32)
        for q, a in enumerate(axes):
            for e, sg in enumerate((1, -1)):
                c = co.copy()
                c[a] += sg
                bad = (c[a] < 0) | (c[a] >= n[a])
                c[a] %= n[a]
                y = np.ravel_multi_index(tuple(c), n)
                out[:, 2 * q + e] = y if periodic else np.where(bad, -1, y)
        if self.N == 1:
            out[:] = -1
        return np.ascontiguousarray(out.reshape(-1))

    def places(self, n, seed):
        """(n, NM) starting sites: the x0 given, the other molecules uniform on the sites left."""
        P, gm = self.particles, self.gm
        fixed = -np.ones(self.NM, np.int64)
        m = 0
        for st, amount, _ in P.base.seeds:
            co = P.x0.get(st)
            if co is not None:
                fixed[m:m + int(amount)] = [np.ravel_multi_index(tuple(int(a) for a in c), self.shape) for c in co]
            m += int(amount)
        loose = np.nonzero(fixed < 0)[0]
        room = np.setdiff1d(np.arange(self.N), fixed[fixed >= 0])
        out = np.tile(fixed, (n, 1))
        if len(loose):
            rng = np.random.default_rng([67, int(seed)])
            for w in range(n):
                out[w, loose] = rng.choice(room, len(loose), replace=False)
        return out.astype(I32)

    def summary(self):
        P = self.particles
        return ("%s: %s sites %s h %g, %d molecules (%s; %.1f %% full), D %s, size exponent %g, flex %g; %d channels; "
                "fixed-point 2^%d, worst constant rounding %.1e%s"
                % (self.model_id, "x".join(str(a) for a in self.shape), P.boundary, P.h, self.NM,
                   " ".join("%s %d" % (t, int((self.gm.mtype == q).sum())) for t, q in self.gm.ti.items()),
                   100.0 * self.NM / self.N, " ".join("%s %g" % kv for kv in P.D.items()), P.size_exponent, P.flex, self.C,
                   self.bits, self.rounding, "; one bond per pair" if self.gm.one else ""))


# ---------------------------------------------------------------------------------------------------- the engine
class Engine:
    """n walkers of a LatticeModel. run(tau) advances every walker by tau. cap: events per walker
    per launch (a launch that stops on the cap resumes with the same words, so the cap never changes a trajectory)."""

    ARRAYS = ("S", "TM", "FL", "CN") + tuple(x.strip() for x in STATE.split(","))

    def __init__(self, model, n, seed=1, device="cpu", cap=None, tpb=64, places=None):
        self.lm = lm = model
        gm = lm.gm
        self.gm, self.n, self.device, self.tpb = gm, int(n), device, tpb
        self.cap = int(cap or (1 << 40 if device == "cpu" else 20000))
        n, NM, NC = self.n, lm.NM, lm.NC
        self.ST = np.tile(gm.st0, (n, 1))
        self.PR = -np.ones((n, NM * NC), I32)
        self.IMG = -np.ones((n, max(gm.NIMGS, 1)), I32)
        self.IPOS = -np.ones((n, max(gm.NIMGS, 1)), I32)
        self.NIMG = np.zeros((n, gm.P), I32)
        self.CUM = np.zeros((n, lm.C + 1), U)
        self.POS = np.ascontiguousarray(lm.places(n, seed) if places is None else places, I32)
        self.OCC = -np.ones((n, lm.N), I32)
        self.OCC[np.arange(n)[:, None], self.POS] = np.arange(NM, dtype=I32)
        self.BL = np.zeros((n, NM), I32)
        self.BP = np.zeros((n, NM), I32)
        self.NBD = np.zeros((n, len(gm.tnames)), I32)
        self.QQ = np.zeros((n, NM), I32)
        self.MKS = np.zeros((n, NM), I64)
        self.STM = np.zeros(n, I64)
        self.DIR = np.zeros((n, gm.DMAX), I32)
        self.SEL = np.zeros((n, 2), I32)
        self.JS = np.zeros((n, gm.CMAX), I32)
        self.S = rk.seeds_for(n, seed)
        self.TM = np.zeros(n, np.float64)
        self.FL = np.zeros(n, I32)
        self.CN = np.zeros((n, len(CNT)), I64)
        self.t = 0.0
        self.kernel_seconds = 0.0
        self._dims = (I64(NM), I64(NC), I64(gm.P), I64(lm.C), I64(lm.Z), lm.invs)
        self._static = tuple(lm.tab[k.strip()] for k in STATIC.split(","))
        self._names = [x.strip() for x in STATE.split(",")]
        cpu_kernels(gm.one)[1](self.FL, *[getattr(self, k) for k in self._names], *self._dims, *self._static)
        if device == "gpu":
            gs._need_cuda()
            from numba import cuda
            self._cuda = cuda
            self._d = {k: cuda.to_device(getattr(self, k)) for k in self.ARRAYS}
            self._dstatic = tuple(cuda.to_device(a) for a in self._static)

    def run(self, tau):
        """Advance by tau. TM is the time within this call; a waiting time cut off at tau is drawn afresh (memoryless)."""
        self.TM[:] = 0.0
        self.FL[self.FL == 1] = 0
        gpu = self.device == "gpu"
        if gpu:
            self._d["TM"].copy_to_device(self.TM)
            self._d["FL"].copy_to_device(self.FL)
        while True:
            t0 = time.perf_counter()
            if gpu:
                d = self._d
                gpu_kernel(self.gm.one)[(self.n + self.tpb - 1) // self.tpb, self.tpb](
                    d["S"], d["TM"], d["FL"], np.float64(tau), I64(self.cap), d["CN"],
                    *[d[k] for k in self._names], *self._dims, *self._dstatic)
                d["FL"].copy_to_host(self.FL)
            else:
                cpu_kernels(self.gm.one)[0](self.S, self.TM, self.FL, np.float64(tau), I64(self.cap), self.CN,
                                 *[getattr(self, k) for k in self._names], *self._dims, *self._static)
            self.kernel_seconds += time.perf_counter() - t0
            if not (self.FL == 0).any():
                break
        if gpu:
            for k in self.ARRAYS:
                self._d[k].copy_to_host(getattr(self, k))
        self.t += tau

    # .................................................................... reads
    def flags(self):
        return int((self.FL == 2).sum())

    def counts(self):
        return dict(zip(CNT, (int(x) for x in self.CN.sum(axis=0))))

    def bonds(self):
        return (self.PR >= 0).sum(axis=1) // 2

    def labels(self, w=0):
        """The complex of every molecule: its smallest member."""
        NM, NC = self.lm.NM, self.lm.NC
        lab = np.arange(NM)
        s = np.nonzero(self.PR[w] >= 0)[0]
        a, b = s // NC, self.PR[w][s] // NC
        while True:
            new = lab.copy()
            np.minimum.at(new, a, lab[b])
            new = new[new]
            if np.array_equal(new, lab):
                return lab
            lab = new

    def sizes(self, w=0):
        return np.unique(self.labels(w), return_counts=True)[1]

    def rings(self, w=0):
        """Independent cycles of walker w: bonds - molecules + complexes."""
        return int(self.bonds()[w]) - self.lm.NM + len(self.sizes(w))

    def grid(self, w=0):
        """The lattice of walker w: molecule index per site, -1 empty, shaped nx, ny, nz."""
        return self.OCC[w].reshape(self.lm.shape)

    def bytes_per_walker(self):
        return sum(getattr(self, k).nbytes for k in self.ARRAYS) // self.n
