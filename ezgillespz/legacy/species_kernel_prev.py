"""
PREVIOUS VERSION, kept only so the benchmark can compare against it: every bitmap scan here visits all
of a species' bitmap words. The current kernel is species_kernel.py.

Species-centred exact stochastic kernel (a partial-propensity direct method) for CPU and GPU.

Instead of one stored rate per reaction, each walker stores one number per species.
For species s with count x_s, the summed rate of the reactions it "owns" is

    G_s = x_s * ( U_s  +  H_s * (x_s - 1)  +  B_s )

  U_s  sum of rate constants of its one-reactant reactions            (fixed)
  H_s  sum of rate constants of its s + s reactions                   (fixed)
  B_s  sum over the two-reactant pairs it owns of  K_pair * x_partner  (kept per walker)

Every two-reactant pair is owned by exactly one of its two species (the one with more partners).
The G_s are the leaves of a sum tree. An event picks a species from the tree, then a reaction
inside that species' group by walking only the partners that are present, found by intersecting
a fixed bitmap of the species' partners with the walker's bitmap of present species.

After a firing, for each species whose count changed:
  - owners that are present and have it as a partner get B and G adjusted (found by bitmap too);
  - its own G is recomputed; if it has just appeared, its B is rebuilt from its present partners
    (B is not maintained while a species is absent, since G is zero whatever B is).
Reactions with no reactant or with three or more reactants get leaves of their own.

All rates are exact 64-bit fixed-point integers (BioNetGen convention), as in net_bench.py.
"""
import math, time
import numpy as np
import numba as nb
from .._cuda import cuda

U = np.uint64
F = np.float32
T = np.float64
GAMMA, M1, M2 = U(0x9E3779B97F4A7C15), U(0xBF58476D1CE4E5B9), U(0x94D049BB133111EB)
S30, S27, S31, S32, S40 = U(30), U(27), U(31), U(32), U(40)
M32, UZERO, U1, LIMIT = U(0xFFFFFFFF), U(0), U(1), U(1 << 62)
HALF, INV24 = F(0.5), F(2.0 ** -24)
C1, C2, C4, H01 = U(0x5555555555555555), U(0x3333333333333333), U(0x0F0F0F0F0F0F0F0F), U(0x0101010101010101)
SH1, SH2, SH4, SH56 = U(1), U(2), U(4), U(56)
OVERFLOW = -(1 << 40)
BADSEL = -(1 << 41)                 # a selection walked off the end of its list: an invariant was broken


# ----------------------------------------------------------------------------- static layout
class Layout3:
    """Fixed, walker-independent tables for the species-centred kernel, built from a NetModel
    (see net_bench.py) after its fixed-point scale has been chosen."""

    def __init__(self, m, bshift=6):
        ns, nr, K = m.ns, m.nr, m.K
        self.ns, self.nr, self.bshift = ns, nr, bshift
        self.nwords = nw = (ns + 63) // 64
        uni = [[] for _ in range(ns)]; homo = [[] for _ in range(ns)]
        pairs = {}; zero = []; gen = []
        for q, rs in enumerate(m.reactants):
            if len(rs) == 0: zero.append(q)
            elif len(rs) == 1: uni[rs[0]].append(q)
            elif len(rs) == 2 and rs[0] == rs[1]: homo[rs[0]].append(q)
            elif len(rs) == 2: pairs.setdefault((min(rs), max(rs)), []).append(q)
            else: gen.append(q)
        deg = np.zeros(ns, np.int64)
        for a, b in pairs:
            deg[a] += 1; deg[b] += 1
        owned = [[] for _ in range(ns)]            # owner -> [(partner, [reactions])]
        partner_of = [[] for _ in range(ns)]       # partner -> [(owner, [reactions])]
        for (a, b), qs in pairs.items():
            o, p = (a, b) if (deg[a], -a) >= (deg[b], -b) else (b, a)
            owned[o].append((p, qs)); partner_of[p].append((o, qs))

        def csr(lists):
            ptr, qq = [0], []
            for l in lists:
                qq += l; ptr.append(len(qq))
            return np.array(ptr, np.int32), np.array(qq or [0], np.int32)
        self.su_ptr, self.su_q = csr(uni)
        self.sh_ptr, self.sh_q = csr(homo)
        self.su_K = K[self.su_q] if any(uni) else np.zeros(1, np.uint64)
        self.sh_K = K[self.sh_q] if any(homo) else np.zeros(1, np.uint64)
        self.Uc = np.array([int(K[l].sum()) if l else 0 for l in uni], np.uint64)
        self.Hc = np.array([int(K[l].sum()) if l else 0 for l in homo], np.uint64)

        op, pK, prs, rq = [0], [], [0], []
        OWNB = np.zeros((ns, nw), np.uint64); OWNR = np.zeros((ns, nw), np.int32)
        for s in range(ns):
            for p, qs in sorted(owned[s]):
                pK.append(int(K[qs].sum())); rq += qs; prs.append(len(rq))
                OWNB[s, p >> 6] |= U(1) << U(p & 63)
            op.append(len(pK))
        tp, tK = [0], []
        PRTB = np.zeros((ns, nw), np.uint64); PRTR = np.zeros((ns, nw), np.int32)
        for s in range(ns):
            for o, qs in sorted(partner_of[s]):
                tK.append(int(K[qs].sum()))
                PRTB[s, o >> 6] |= U(1) << U(o & 63)
            tp.append(len(tK))
        for Bm, Rm in ((OWNB, OWNR), (PRTB, PRTR)):          # rank: set bits in earlier words
            cnt = np.zeros((ns, nw), np.int64)
            for w in range(nw):
                v = Bm[:, w].copy(); c = np.zeros(ns, np.int64)
                while v.any():
                    c += (v & U(1)).astype(np.int64); v >>= U(1)
                cnt[:, w] = c
            Rm[:, 1:] = np.cumsum(cnt, 1)[:, :-1]
        self.op, self.prs = np.array(op, np.int32), np.array(prs, np.int32)
        self.pK = np.array(pK or [0], np.uint64); self.rq = np.array(rq or [0], np.int32)
        self.rK = K[self.rq] if rq else np.zeros(1, np.uint64)
        self.tp = np.array(tp, np.int32); self.tK = np.array(tK or [0], np.uint64)
        self.OWNB, self.OWNR, self.PRTB, self.PRTR = OWNB, OWNR, PRTB, PRTR

        self.nz = len(zero)
        self.zq = np.array(zero or [0], np.int32); self.zK = K[self.zq] if zero else np.zeros(1, np.uint64)
        self.Zc = U(int(K[zero].sum())) if zero else U(0)
        self.ngen = len(gen)
        self.gq = np.array(gen or [0], np.int32)
        sg = [[] for _ in range(ns)]
        for gi, q in enumerate(gen):
            for s in set(m.reactants[q]):
                sg[s].append(gi)
        self.sg_ptr, self.sg_idx = csr(sg)

        self.nleaves = ns + 1 + self.ngen
        B_ = 1 << bshift
        sizes, n = [self.nleaves], self.nleaves
        while True:
            n = (n + B_ - 1) // B_
            sizes.append(n)
            if n == 1:
                break
        off, pos = [], 0
        for l, n in enumerate(sizes):
            off.append(pos)
            pos += n if l == len(sizes) - 1 else ((n + B_ - 1) // B_) * B_
        self.off, self.sizes, self.nlev, self.nnodes = np.array(off, np.int64), np.array(sizes, np.int64), len(sizes) - 1, pos
        if self.nlev > 4:
            raise ValueError("tree too deep; use more children per node")
        self.n_pairs = len(pK); self.max_group = int(np.diff(self.op).max()) if ns else 0
        self.m = m

    def static(self):
        """Arrays passed to the kernels, in the order walk3/init3 expect after the walker state."""
        m = self.m
        return (self.Uc, self.Hc, self.su_ptr, self.su_q, self.su_K, self.sh_ptr, self.sh_q, self.sh_K,
                self.op, self.pK, self.prs, self.rq, self.rK, self.OWNB, self.OWNR,
                self.tp, self.tK, self.PRTB, self.PRTR, self.zq, self.zK,
                self.gq, self.sg_ptr, self.sg_idx, m.K, m.rp, m.ri, m.sp, m.si, m.sv, self.off, self.sizes)

    def bytes_per_walker(self):
        return self.ns * 4 + self.nwords * 8 + self.ns * 8 + self.nnodes * 8 + 32


# ----------------------------------------------------------------------------- kernel pieces
def _popc(v):
    v = v - ((v >> SH1) & C1)
    v = (v & C2) + ((v >> SH2) & C2)
    v = (v + (v >> SH4)) & C4
    return (v * H01) >> SH56


def _mulhi(z, t):
    """floor(z * t / 2^64) for 64-bit unsigned z, t."""
    zl = z & M32
    zh = z >> S32
    tl = t & M32
    th = t >> S32
    ll = zl * tl
    lh = zl * th
    hl = zh * tl
    return zh * th + (lh >> S32) + (hl >> S32) + (((ll >> S32) + (lh & M32) + (hl & M32)) >> S32)


def _mix(s):
    z = s
    z = (z ^ (z >> S30)) * M1
    z = (z ^ (z >> S27)) * M2
    return z ^ (z >> S31)


def _prop(i, q, X, K, rp, ri):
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


def build3(jit):
    popc, mulhi, mix, prop = jit(_popc), jit(_mulhi), jit(_mix), jit(_prop)

    def scratch(i, c, X, P, nwords, op, pK, OWNB, OWNR):
        """B for species c from its present partners."""
        acc = UZERO
        for w in range(nwords):
            mk = OWNB[c, w]
            m = mk & P[i, w]
            while m != UZERO:
                lb = m & (~m + U1)
                below = lb - U1
                pt = (w << 6) + int(popc(below))
                k = op[c] + OWNR[c, w] + int(popc(mk & below))
                acc += pK[k] * U(X[i, pt])
                m ^= lb
        return acc
    scratch = jit(scratch)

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

    def setleaf(i, W, off, nlev, bshift, q, a, p1, a1, p2, a2, p3, a3, droot):
        """Set tree leaf q to a; batch the change for its ancestors."""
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
        return p1, a1, p2, a2, p3, a3, droot
    setleaf = jit(setleaf)

    def init3(i, X, P, B, W, ns, nwords, nz, ngen, Zc, bshift, nlev,
              Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, OWNB, OWNR,
              tp, tK, PRTB, PRTR, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv, off, sizes):
        for w in range(nwords):
            P[i, w] = UZERO
        for c in range(ns):
            if X[i, c] > 0:
                P[i, c >> 6] |= (U1 << U(c & 63))
        for c in range(ns):
            x = X[i, c]
            if x > 0:
                b = scratch(i, c, X, P, nwords, op, pK, OWNB, OWNR)
                B[i, c] = b
                W[i, c] = U(x) * (Uc[c] + Hc[c] * U(x - 1) + b)
            else:
                B[i, c] = UZERO
                W[i, c] = UZERO
        W[i, ns] = Zc
        for gi in range(ngen):
            W[i, ns + 1 + gi] = prop(i, gq[gi], X, K, rp, ri)
        nchild = 1 << bshift
        for l in range(nlev):
            for idx in range(sizes[l], ((sizes[l] + nchild - 1) >> bshift) << bshift):
                W[i, off[l] + idx] = UZERO
        for l in range(1, nlev + 1):
            for g in range(sizes[l]):
                acc = UZERO
                base = off[l - 1] + (g << bshift)
                for cidx in range(nchild):
                    acc += W[i, base + cidx]
                W[i, off[l] + g] = acc

    def walk3(i, X, P, B, W, s, tau, CNT, do_count, ns, nwords, nz, ngen, Zc, bshift, nlev, invs,
              Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, OWNB, OWNR,
              tp, tK, PRTB, PRTR, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv, off, sizes):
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
            z1 = mix(s)
            u = (F(z1 >> S40) + HALF) * INV24
            t = t + T(-F(math.log(u)) / (F(tot) * invs))
            if t > tau:
                break
            s = s + GAMMA
            r = mulhi(mix(s), tot)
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
            leaf = g
            s = s + GAMMA
            z3 = mix(s)
            # ---- pick the reaction inside the chosen group
            j = -1
            if leaf < ns:
                xs = X[i, leaf]
                xm = U(xs - 1)
                hx = Hc[leaf] * xm
                r2 = mulhi(z3, Uc[leaf] + hx + B[i, leaf])
                if r2 < Uc[leaf]:
                    for e in range(su_ptr[leaf], su_ptr[leaf + 1]):
                        if r2 < su_K[e]:
                            j = su_q[e]
                            break
                        r2 -= su_K[e]
                else:
                    r2 -= Uc[leaf]
                    if r2 < hx:
                        for e in range(sh_ptr[leaf], sh_ptr[leaf + 1]):
                            wq = sh_K[e] * xm
                            if r2 < wq:
                                j = sh_q[e]
                                break
                            r2 -= wq
                    else:
                        r2 -= hx
                        w = 0
                        while w < nwords and j < 0:
                            mk = OWNB[leaf, w]
                            m = mk & P[i, w]
                            while m != UZERO:
                                lb = m & (~m + U1)
                                below = lb - U1
                                pt = (w << 6) + int(popc(below))
                                k = op[leaf] + OWNR[leaf, w] + int(popc(mk & below))
                                xp = U(X[i, pt])
                                wgt = pK[k] * xp
                                if r2 < wgt:
                                    for e in range(prs[k], prs[k + 1]):
                                        wq = rK[e] * xp
                                        if r2 < wq:
                                            j = rq[e]
                                            break
                                        r2 -= wq
                                    break
                                r2 -= wgt
                                m ^= lb
                            w += 1
            elif leaf == ns:
                r2 = mulhi(z3, Zc)
                for e in range(nz):
                    if r2 < zK[e]:
                        j = zq[e]
                        break
                    r2 -= zK[e]
            else:
                j = gq[leaf - ns - 1]
            if j < 0:
                ev = BADSEL
                break
            # ---- fire; keep the presence bitmap current
            for p in range(sp[j], sp[j + 1]):
                c = si[p]
                before = X[i, c]
                after = before + sv[p]
                X[i, c] = after
                if (before == 0) != (after == 0):
                    P[i, c >> 6] ^= (U1 << U(c & 63))
            p1 = -1
            a1 = UZERO
            p2 = -1
            a2 = UZERO
            p3 = -1
            a3 = UZERO
            droot = UZERO
            # ---- each changed species, as a partner in groups owned by present species
            for p in range(sp[j], sp[j + 1]):
                c = si[p]
                dv = sv[p]
                mag = U(dv) if dv > 0 else U(-dv)
                for w in range(nwords):
                    mk = PRTB[c, w]
                    m = mk & P[i, w]
                    while m != UZERO:
                        lb = m & (~m + U1)
                        below = lb - U1
                        o = (w << 6) + int(popc(below))
                        k = tp[c] + PRTR[c, w] + int(popc(mk & below))
                        m ^= lb
                        chg = 0
                        app = 0
                        for p2_ in range(sp[j], sp[j + 1]):
                            if si[p2_] == o:
                                chg = 1
                                if X[i, o] - sv[p2_] == 0:
                                    app = 1
                        if app == 1:
                            continue                      # this owner has just appeared: rebuilt below
                        dB = tK[k] * mag
                        if dv > 0:
                            B[i, o] += dB
                        else:
                            B[i, o] -= dB
                        if chg == 0:
                            dG = U(X[i, o]) * dB
                            a = W[i, o] + dG if dv > 0 else W[i, o] - dG
                            p1, a1, p2, a2, p3, a3, droot = setleaf(i, W, off, nlev, bshift, o, a, p1, a1, p2, a2, p3, a3, droot)
            # ---- each changed species' own group
            for p in range(sp[j], sp[j + 1]):
                c = si[p]
                new = X[i, c]
                if new > 0:
                    if new - sv[p] == 0:
                        B[i, c] = scratch(i, c, X, P, nwords, op, pK, OWNB, OWNR)
                    a = U(new) * (Uc[c] + Hc[c] * U(new - 1) + B[i, c])
                else:
                    a = UZERO
                p1, a1, p2, a2, p3, a3, droot = setleaf(i, W, off, nlev, bshift, c, a, p1, a1, p2, a2, p3, a3, droot)
                for e in range(sg_ptr[c], sg_ptr[c + 1]):
                    gi = sg_idx[e]
                    a = prop(i, gq[gi], X, K, rp, ri)
                    p1, a1, p2, a2, p3, a3, droot = setleaf(i, W, off, nlev, bshift, ns + 1 + gi, a, p1, a1, p2, a2, p3, a3, droot)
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

    return jit(init3), jit(walk3)


_COMPILED = {}


def cpu_kernels3():
    if "cpu" not in _COMPILED:
        init3, walk3 = build3(nb.njit(error_model="numpy"))

        @nb.njit(parallel=True, error_model="numpy")
        def run_init(X, P, B, W, ns, nwords, nz, ngen, Zc, bshift, nlev,
                     Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, OWNB, OWNR,
                     tp, tK, PRTB, PRTR, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv, off, sizes):
            for i in nb.prange(X.shape[0]):
                init3(i, X, P, B, W, ns, nwords, nz, ngen, Zc, bshift, nlev,
                      Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, OWNB, OWNR,
                      tp, tK, PRTB, PRTR, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv, off, sizes)

        @nb.njit(parallel=True, error_model="numpy")
        def run_walk(X, P, B, W, S, EV, MX, tau, CNT, do_count, ns, nwords, nz, ngen, Zc, bshift, nlev, invs,
                     Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, OWNB, OWNR,
                     tp, tK, PRTB, PRTR, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv, off, sizes):
            for i in nb.prange(X.shape[0]):
                s, ev, mx = walk3(i, X, P, B, W, S[i], tau, CNT, do_count, ns, nwords, nz, ngen, Zc, bshift, nlev, invs,
                                  Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, OWNB, OWNR,
                                  tp, tK, PRTB, PRTR, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv, off, sizes)
                S[i] = s
                EV[i] += ev
                if mx > MX[i]:
                    MX[i] = mx
        _COMPILED["cpu"] = (run_init, run_walk)
    return _COMPILED["cpu"]


def gpu_kernels3():
    if "gpu" not in _COMPILED:
        init3, walk3 = build3(cuda.jit(device=True))

        @cuda.jit
        def k_init(X, P, B, W, ns, nwords, nz, ngen, Zc, bshift, nlev,
                   Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, OWNB, OWNR,
                   tp, tK, PRTB, PRTR, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv, off, sizes):
            i = cuda.grid(1)
            if i < X.shape[0]:
                init3(i, X, P, B, W, ns, nwords, nz, ngen, Zc, bshift, nlev,
                      Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, OWNB, OWNR,
                      tp, tK, PRTB, PRTR, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv, off, sizes)

        @cuda.jit
        def k_walk(X, P, B, W, S, EV, MX, tau, CNT, do_count, ns, nwords, nz, ngen, Zc, bshift, nlev, invs,
                   Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, OWNB, OWNR,
                   tp, tK, PRTB, PRTR, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv, off, sizes):
            i = cuda.grid(1)
            if i < X.shape[0]:
                s, ev, mx = walk3(i, X, P, B, W, S[i], tau, CNT, do_count, ns, nwords, nz, ngen, Zc, bshift, nlev, invs,
                                  Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, OWNB, OWNR,
                                  tp, tK, PRTB, PRTR, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv, off, sizes)
                S[i] = s
                EV[i] += ev
                if mx > MX[i]:
                    MX[i] = mx
        _COMPILED["gpu"] = (k_init, k_walk)
    return _COMPILED["gpu"]


def seeds_for(n, seed):
    return np.random.default_rng(seed).integers(1, 2 ** 63 - 1, size=n, dtype=np.int64).astype(np.uint64)


class CpuEngine3:
    def __init__(self, model, bshift=6):
        self.m = model
        self.L = Layout3(model, bshift)
        self._init, self._walk = cpu_kernels3()

    def rebuild(self, X):
        L = self.L; n = len(X)
        P = np.empty((n, L.nwords), np.uint64); B = np.empty((n, L.ns), np.uint64); W = np.empty((n, L.nnodes), np.uint64)
        self._init(X, P, B, W, L.ns, L.nwords, L.nz, L.ngen, L.Zc, L.bshift, L.nlev, *L.static())
        return P, B, W

    def consistent(self, X, P, B, W):
        """Stored bitmap, tree and (for present species) B against a rebuild from the counts."""
        P2, B2, W2 = self.rebuild(X)
        present = X > 0
        return bool((P == P2).all() and (W == W2).all() and (B[present] == B2[present]).all())

    def walk(self, X, P, B, W, S, EV, MX, tau, CNT, count):
        L = self.L
        self._walk(X, P, B, W, S, EV, MX, tau, CNT, int(count), L.ns, L.nwords, L.nz, L.ngen, L.Zc, L.bshift, L.nlev,
                   F(2.0 ** -self.m.scale_bits), *L.static())

    def segment(self, X, seed, tau, chunks=1, count=False):
        m = self.m
        X = np.ascontiguousarray(X, dtype=np.int32).copy(); n = len(X)
        S = seeds_for(n, seed); EV = np.zeros(n, np.int64); MX = np.zeros(n, np.uint64)
        CNT = np.zeros((n, m.nr) if count else (1, 1), np.int32)
        t0 = time.perf_counter()
        P, B, W = self.rebuild(X)
        t_init = time.perf_counter() - t0
        t0 = time.perf_counter()
        for _ in range(chunks):
            self.walk(X, P, B, W, S, EV, MX, tau / chunks, CNT, count)
        dt = time.perf_counter() - t0
        return {"X": X, "events": EV, "max_total": MX, "counts": CNT, "seconds": dt, "init_seconds": t_init,
                "consistent": self.consistent(X, P, B, W)}


class GpuEngine3:
    def __init__(self, model, bshift=6, tpb=128):
        self.m, self.tpb = model, tpb
        self.L = Layout3(model, bshift)
        self._init, self._walk = gpu_kernels3()
        self.dev = [cuda.to_device(np.ascontiguousarray(a)) for a in self.L.static()]

    def bytes_per_walker(self):
        return self.L.bytes_per_walker()

    def segment(self, X, seed, tau, chunks=1, count=False):
        m, L = self.m, self.L; n = len(X)
        dX = cuda.to_device(np.ascontiguousarray(X, dtype=np.int32))
        dP = cuda.device_array((n, L.nwords), np.uint64)
        dB = cuda.device_array((n, L.ns), np.uint64)
        dW = cuda.device_array((n, L.nnodes), np.uint64)
        dS = cuda.to_device(seeds_for(n, seed))
        dEV = cuda.to_device(np.zeros(n, np.int64)); dMX = cuda.to_device(np.zeros(n, np.uint64))
        dC = cuda.to_device(np.zeros((n, m.nr) if count else (1, 1), np.int32))
        blocks = (n + self.tpb - 1) // self.tpb
        cuda.synchronize()
        t0 = time.perf_counter()
        self._init[blocks, self.tpb](dX, dP, dB, dW, L.ns, L.nwords, L.nz, L.ngen, L.Zc, L.bshift, L.nlev, *self.dev)
        cuda.synchronize()
        t_init = time.perf_counter() - t0
        t0 = time.perf_counter()
        for _ in range(chunks):
            self._walk[blocks, self.tpb](dX, dP, dB, dW, dS, dEV, dMX, tau / chunks, dC, int(count), L.ns, L.nwords, L.nz,
                                         L.ngen, L.Zc, L.bshift, L.nlev, F(2.0 ** -m.scale_bits), *self.dev)
        cuda.synchronize()
        dt = time.perf_counter() - t0
        out = {"X": dX.copy_to_host(), "events": dEV.copy_to_host(), "max_total": dMX.copy_to_host(),
               "counts": dC.copy_to_host(), "seconds": dt, "init_seconds": t_init}
        del dP, dB, dW
        return out
