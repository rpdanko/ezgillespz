"""
Compact species-centred kernel: each walker stores only the species that are present.

Same method and same exact fixed-point arithmetic as species_kernel.py (one group rate per species,
G_s = x_s * (U_s + H_s*(x_s-1) + B_s), every two-reactant pair owned by one of its species). The
difference is where a walker's state lives. species_kernel.py keeps a count, a B and a tree leaf for
every species of the network; on a GPU, where tens of thousands of walkers are interleaved, each event
then reads and writes memory scattered over those arrays. Here a walker has a small table of slots,
one per present species:

    G[slot]        group rate of the species in the slot (0 for a free slot)
    BX[2*slot]     its B;   BX[2*slot+1]  its count
    SID[slot]      which species it is
    S1[block]      sum of G over each block of 16 slots
    SLOT[species]  slot + 1, or 0 if the species is absent
    P              presence bitmap with its one-bit-per-word summary (as in species_kernel.py)

Slots are kept dense: when a species runs out, the last slot moves into its place. An event picks a
block from S1, then a slot inside it, then a reaction inside that species' group. Reactions with no
reactant, or three or more, are kept apart (a constant and a short list GEN).

A walker that needs more slots than the capacity C is flagged (OVERCAP) and the run must be repeated
with a larger C.
"""
import math, time
import numpy as np
import numba as nb
from .._cuda import cuda
from ..species_kernel import (Layout3, _popc, _mulhi, _mix, seeds_for, U, F, T, GAMMA, S40, UZERO, U1, LIMIT,
                            HALF, INV24, OVERFLOW, BADSEL)

I64 = np.int64
OVERCAP = -(1 << 42)                # a walker ran out of slots
BLK = 4                             # log2 of slots per block


def flag_of(events):
    """Which failure, if any, a run's event counters carry (each walker is flagged at most once)."""
    ev = np.asarray(events)
    if not (ev < 0).any():
        return None
    m = int(ev.min())
    if m < OVERCAP // 2 + OVERCAP // 4:
        return "capacity"
    if m < BADSEL // 2 + BADSEL // 4:
        return "badsel"
    return "overflow"


class CapacityError(Exception):
    pass


# ----------------------------------------------------------------------------- kernel pieces
def build5(jit, popc=None):
    if popc is None:
        popc = jit(_popc)
    mulhi, mix = jit(_mulhi), jit(_mix)

    def scratch(i, c, BX, SLOT, P, nwords, pK, os_b, os_r, ow_m, ow_r):
        """B for species c from its present partners."""
        acc = UZERO
        for sw in range((nwords + 63) >> 6):
            sb = os_b[c, sw]
            hs = sb & P[i, nwords + sw]
            while hs != UZERO:
                lbs = hs & (~hs + U1)
                bel = lbs - U1
                w = (sw << 6) + I64(popc(bel))
                e = os_r[c, sw] + I64(popc(sb & bel))
                hs ^= lbs
                mk = ow_m[e]
                m = mk & P[i, w]
                while m != UZERO:
                    lb = m & (~m + U1)
                    below = lb - U1
                    pt = (w << 6) + I64(popc(below))
                    k = ow_r[e] + I64(popc(mk & below))
                    sl = I64(SLOT[i, pt]) - 1
                    acc += pK[k] * BX[i, 2 * sl + 1]
                    m ^= lb
        return acc
    scratch = jit(scratch)

    def prop5(i, q, BX, SLOT, K, rp, ri):
        """Rate of a general reaction (falling factorial for repeated reactants), counts looked up by slot."""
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
            sl = I64(SLOT[i, s])
            if sl == 0:
                return UZERO
            x = I64(BX[i, 2 * (sl - 1) + 1]) - m
            if x <= 0:
                return UZERO
            a = a * U(x)
        return a
    prop5 = jit(prop5)

    def init5(i, G, BX, SID, S1, SLOT, P, GEN, n, ns, nwords, nz, ngen, Zc, C,
              Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
              tp, tK, ps_b, ps_r, pw_m, pw_r, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv):
        """SID and the counts in BX are given for slots 0..n-1; everything else is built here."""
        nsw = (nwords + 63) >> 6
        for c in range(ns):
            SLOT[i, c] = 0
        for s in range(n):
            SLOT[i, SID[i, s]] = s + 1
        for w in range(nwords + nsw):
            P[i, w] = UZERO
        for s in range(n):
            c = SID[i, s]
            P[i, c >> 6] |= (U1 << U(c & 63))
        for w in range(nwords):
            if P[i, w] != UZERO:
                P[i, nwords + (w >> 6)] |= (U1 << U(w & 63))
        for b in range(C >> BLK):
            S1[i, b] = UZERO
        for s in range(n, C):
            G[i, s] = UZERO
            BX[i, 2 * s] = UZERO
            BX[i, 2 * s + 1] = UZERO
        tot = Zc
        for s in range(n):
            c = SID[i, s]
            x = BX[i, 2 * s + 1]
            b = scratch(i, c, BX, SLOT, P, nwords, pK, os_b, os_r, ow_m, ow_r)
            BX[i, 2 * s] = b
            g = x * (Uc[c] + Hc[c] * (x - U1) + b)
            G[i, s] = g
            S1[i, s >> BLK] += g
            tot += g
        for gi in range(ngen):
            a = prop5(i, gq[gi], BX, SLOT, K, rp, ri)
            GEN[i, gi] = a
            tot += a
        return tot

    def walk5(i, G, BX, SID, S1, SLOT, P, GEN, s, tot, n, tau, CNT, do_count, ns, nwords, nz, ngen, Zc, C, invs,
              Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
              tp, tK, ps_b, ps_r, pw_m, pw_r, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv):
        t = T(0.0)
        ev = 0
        mx = UZERO
        nsw = (nwords + 63) >> 6
        nb = C >> BLK
        while True:
            if tot == UZERO:
                break
            if tot >= LIMIT:
                ev = OVERFLOW
                tot = UZERO                              # a flagged walker stops for good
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
            s = s + GAMMA
            z3 = mix(s)
            # ---- pick the group, then the reaction inside it
            j = -1
            if r < Zc:
                r2 = mulhi(z3, Zc)
                for e in range(nz):
                    if r2 < zK[e]:
                        j = zq[e]
                        break
                    r2 -= zK[e]
            else:
                r -= Zc
                g = 0
                while g < ngen:
                    v = GEN[i, g]
                    if r < v:
                        j = gq[g]
                        break
                    r -= v
                    g += 1
                if j < 0:
                    b = 0
                    while b < nb:
                        v = S1[i, b]
                        if r < v:
                            break
                        r -= v
                        b += 1
                    sl = b << BLK
                    end = sl + (1 << BLK)
                    if b >= nb:
                        end = sl
                    while sl < end:
                        v = G[i, sl]
                        if r < v:
                            break
                        r -= v
                        sl += 1
                    if sl < end:
                        leaf = SID[i, sl]
                        xm = BX[i, 2 * sl + 1] - U1
                        hx = Hc[leaf] * xm
                        r2 = mulhi(z3, Uc[leaf] + hx + BX[i, 2 * sl])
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
                                done = 0
                                sw = 0
                                while sw < nsw and done == 0:
                                    sb = os_b[leaf, sw]
                                    hs = sb & P[i, nwords + sw]
                                    while hs != UZERO and done == 0:
                                        lbs = hs & (~hs + U1)
                                        bel = lbs - U1
                                        w = (sw << 6) + I64(popc(bel))
                                        e0 = os_r[leaf, sw] + I64(popc(sb & bel))
                                        hs ^= lbs
                                        mk = ow_m[e0]
                                        m = mk & P[i, w]
                                        while m != UZERO:
                                            lb = m & (~m + U1)
                                            below = lb - U1
                                            pt = (w << 6) + I64(popc(below))
                                            k = ow_r[e0] + I64(popc(mk & below))
                                            xp = BX[i, 2 * (I64(SLOT[i, pt]) - 1) + 1]
                                            wgt = pK[k] * xp
                                            if r2 < wgt:
                                                for e in range(prs[k], prs[k + 1]):
                                                    wq = rK[e] * xp
                                                    if r2 < wq:
                                                        j = rq[e]
                                                        break
                                                    r2 -= wq
                                                done = 1
                                                break
                                            r2 -= wgt
                                            m ^= lb
                                    sw += 1
            if j < 0:
                ev = BADSEL
                tot = UZERO
                break
            # ---- phase 1: counts; a slot for each species that appears; presence bits
            full = 0
            for p in range(sp[j], sp[j + 1]):
                c = si[p]
                sl = I64(SLOT[i, c])
                flip = 0
                if sl == 0:
                    if n >= C:
                        full = 1
                        break
                    SID[i, n] = c
                    BX[i, 2 * n] = UZERO
                    BX[i, 2 * n + 1] = U(sv[p])
                    n += 1
                    SLOT[i, c] = n
                    flip = 1
                else:
                    after = I64(BX[i, 2 * (sl - 1) + 1]) + sv[p]
                    BX[i, 2 * (sl - 1) + 1] = U(after)
                    if after == 0:
                        flip = 1
                if flip == 1:
                    w = c >> 6
                    pold = P[i, w]
                    pnew = pold ^ (U1 << U(c & 63))
                    P[i, w] = pnew
                    if (pold == UZERO) != (pnew == UZERO):
                        P[i, nwords + (w >> 6)] ^= (U1 << U(w & 63))
            if full == 1:
                ev = OVERCAP
                tot = UZERO
                break
            # ---- phase 2: each changed species, as a partner in groups owned by present species
            for p in range(sp[j], sp[j + 1]):
                c = si[p]
                dv = sv[p]
                mag = U(dv) if dv > 0 else U(-dv)
                for sw in range(nsw):
                    sb = ps_b[c, sw]
                    hs = sb & P[i, nwords + sw]
                    while hs != UZERO:
                        lbs = hs & (~hs + U1)
                        bel = lbs - U1
                        w = (sw << 6) + I64(popc(bel))
                        e0 = ps_r[c, sw] + I64(popc(sb & bel))
                        hs ^= lbs
                        mk = pw_m[e0]
                        m = mk & P[i, w]
                        while m != UZERO:
                            lb = m & (~m + U1)
                            below = lb - U1
                            o = (w << 6) + I64(popc(below))
                            k = pw_r[e0] + I64(popc(mk & below))
                            m ^= lb
                            so = I64(SLOT[i, o]) - 1
                            xo = BX[i, 2 * so + 1]
                            chg = 0
                            app = 0
                            for p2_ in range(sp[j], sp[j + 1]):
                                if si[p2_] == o:
                                    chg = 1
                                    if I64(xo) - sv[p2_] == 0:
                                        app = 1
                            if app == 1:
                                continue                      # this owner has just appeared: built in phase 3
                            dB = tK[k] * mag
                            if dv > 0:
                                BX[i, 2 * so] += dB
                            else:
                                BX[i, 2 * so] -= dB
                            if chg == 0:
                                dG = xo * dB
                                if dv > 0:
                                    G[i, so] += dG
                                    S1[i, so >> BLK] += dG
                                    tot += dG
                                else:
                                    G[i, so] -= dG
                                    S1[i, so >> BLK] -= dG
                                    tot -= dG
            # ---- phase 3: each changed species' own group
            for p in range(sp[j], sp[j + 1]):
                c = si[p]
                sl = I64(SLOT[i, c]) - 1
                x = BX[i, 2 * sl + 1]
                if x != UZERO:
                    if I64(x) - sv[p] == 0:
                        BX[i, 2 * sl] = scratch(i, c, BX, SLOT, P, nwords, pK, os_b, os_r, ow_m, ow_r)
                    a = x * (Uc[c] + Hc[c] * (x - U1) + BX[i, 2 * sl])
                else:
                    a = UZERO
                old = G[i, sl]
                if a != old:
                    d = a - old
                    G[i, sl] = a
                    S1[i, sl >> BLK] += d
                    tot += d
                for e in range(sg_ptr[c], sg_ptr[c + 1]):
                    gi = sg_idx[e]
                    a = prop5(i, gq[gi], BX, SLOT, K, rp, ri)
                    old = GEN[i, gi]
                    if a != old:
                        GEN[i, gi] = a
                        tot += a - old
            # ---- phase 4: free the slot of each species that ran out (the last slot moves into it)
            for p in range(sp[j], sp[j + 1]):
                c = si[p]
                sl = I64(SLOT[i, c]) - 1
                if BX[i, 2 * sl + 1] == UZERO:
                    last = n - 1
                    if sl != last:
                        cl = SID[i, last]
                        SID[i, sl] = cl
                        BX[i, 2 * sl] = BX[i, 2 * last]
                        BX[i, 2 * sl + 1] = BX[i, 2 * last + 1]
                        gl = G[i, last]
                        G[i, sl] = gl
                        G[i, last] = UZERO
                        if (sl >> BLK) != (last >> BLK):
                            S1[i, last >> BLK] -= gl
                            S1[i, sl >> BLK] += gl
                        SLOT[i, cl] = sl + 1
                    SLOT[i, c] = 0
                    n = last
            if do_count != 0:
                CNT[i, j] += 1
            ev += 1
        return s, ev, mx, tot, n

    return jit(init5), jit(walk5)


_COMPILED = {}


def cpu_kernels5():
    if "cpu" not in _COMPILED:
        init5, walk5 = build5(nb.njit(error_model="numpy"))

        @nb.njit(parallel=True, error_model="numpy")
        def run_init(G, BX, SID, S1, SLOT, P, GEN, TOT, N, ns, nwords, nz, ngen, Zc, C,
                     Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
                     tp, tK, ps_b, ps_r, pw_m, pw_r, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv):
            for i in nb.prange(G.shape[0]):
                TOT[i] = init5(i, G, BX, SID, S1, SLOT, P, GEN, N[i], ns, nwords, nz, ngen, Zc, C,
                               Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
                               tp, tK, ps_b, ps_r, pw_m, pw_r, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv)

        @nb.njit(parallel=True, error_model="numpy")
        def run_walk(G, BX, SID, S1, SLOT, P, GEN, TOT, N, S, EV, MX, tau, CNT, do_count, ns, nwords, nz, ngen, Zc, C, invs,
                     Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
                     tp, tK, ps_b, ps_r, pw_m, pw_r, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv):
            for i in nb.prange(G.shape[0]):
                s, ev, mx, tot, n = walk5(i, G, BX, SID, S1, SLOT, P, GEN, S[i], TOT[i], N[i], tau, CNT, do_count,
                                          ns, nwords, nz, ngen, Zc, C, invs,
                                          Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
                                          tp, tK, ps_b, ps_r, pw_m, pw_r, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv)
                S[i] = s
                EV[i] += ev
                TOT[i] = tot
                N[i] = n
                if mx > MX[i]:
                    MX[i] = mx
        _COMPILED["cpu"] = (run_init, run_walk)
    return _COMPILED["cpu"]


def gpu_kernels5():
    if "gpu" not in _COMPILED:
        @cuda.jit(device=True)
        def gpu_popc(v):
            return cuda.popc(v)                       # one instruction on the GPU
        init5, walk5 = build5(cuda.jit(device=True), gpu_popc)

        @cuda.jit
        def k_init(G, BX, SID, S1, SLOT, P, GEN, TOT, N, ns, nwords, nz, ngen, Zc, C,
                   Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
                   tp, tK, ps_b, ps_r, pw_m, pw_r, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv):
            i = cuda.grid(1)
            if i < G.shape[0]:
                TOT[i] = init5(i, G, BX, SID, S1, SLOT, P, GEN, N[i], ns, nwords, nz, ngen, Zc, C,
                               Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
                               tp, tK, ps_b, ps_r, pw_m, pw_r, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv)

        @cuda.jit
        def k_walk(G, BX, SID, S1, SLOT, P, GEN, TOT, N, S, EV, MX, tau, CNT, do_count, ns, nwords, nz, ngen, Zc, C, invs,
                   Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
                   tp, tK, ps_b, ps_r, pw_m, pw_r, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv):
            i = cuda.grid(1)
            if i < G.shape[0]:
                s, ev, mx, tot, n = walk5(i, G, BX, SID, S1, SLOT, P, GEN, S[i], TOT[i], N[i], tau, CNT, do_count,
                                          ns, nwords, nz, ngen, Zc, C, invs,
                                          Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
                                          tp, tK, ps_b, ps_r, pw_m, pw_r, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv)
                S[i] = s
                EV[i] += ev
                TOT[i] = tot
                N[i] = n
                if mx > MX[i]:
                    MX[i] = mx
        _COMPILED["gpu"] = (k_init, k_walk)
    return _COMPILED["gpu"]


# ----------------------------------------------------------------------------- host side
def capacity_for(present_max, ns, margin=1.5):
    """Slots per walker: the largest number of present species seen, with a margin, in whole blocks."""
    blk = 1 << BLK
    c = int(math.ceil(present_max * margin)) + blk
    c = min(c, ns)
    return max(blk, ((c + blk - 1) // blk) * blk)


class Common5:
    def _setup(self, model, C):
        self.m = model
        self.L = Layout3(model, 6)
        blk = 1 << BLK
        self.C = max(blk, ((int(C) + blk - 1) // blk) * blk)
        self.slot_dtype = np.uint8 if self.C <= 255 else np.uint16
        self.invs = F(2.0 ** -model.scale_bits)
        L = self.L
        self._static = tuple(np.ascontiguousarray(a) for a in L.static()[:-2])       # the last two are tree offsets, unused here
        self._scal = (L.ns, L.nwords, L.nz, L.ngen, L.Zc, self.C)

    def bytes_per_walker(self):
        L = self.L
        return (self.C * (8 + 16 + 4) + (self.C >> BLK) * 8 + L.ns * np.dtype(self.slot_dtype).itemsize
                + (L.nwords + L.nsw) * 8 + max(L.ngen, 1) * 8 + 8 + 4 + 8 + 8 + 8)

    def pack(self, X, rows=None):
        """Dense counts (distinct rows) -> slot tables (species ids, counts, number of slots), one walker per entry of `rows`."""
        C = self.C
        X = np.asarray(X)
        m = len(X)
        rr, cc = np.nonzero(X > 0)
        cnt = np.bincount(rr, minlength=m)
        if cnt.max(initial=0) > C:
            raise CapacityError("a starting state has %d species present; capacity is %d" % (cnt.max(), C))
        start = np.concatenate(([0], np.cumsum(cnt)[:-1]))
        pos = np.arange(len(rr)) - start[rr]
        SID = np.zeros((m, C), np.int32); CNT = np.zeros((m, C), np.int32)
        SID[rr, pos] = cc
        CNT[rr, pos] = X[rr, cc]
        N = cnt.astype(np.int32)
        if rows is not None:
            rows = np.asarray(rows)
            SID, CNT, N = SID[rows], CNT[rows], N[rows]
        return np.ascontiguousarray(SID), np.ascontiguousarray(CNT), np.ascontiguousarray(N)

    def _bx(self, CNT):
        """The kernel's B/count table from slot counts (B is filled in by the kernel)."""
        BX = np.zeros((CNT.shape[0], 2 * self.C), np.uint64)
        BX[:, 1::2] = CNT
        return BX

    def fit(self, SID, CNT):
        """Slot tables from a run with a different capacity, padded or trimmed to this engine's."""
        c = SID.shape[1]
        if c == self.C:
            return SID, CNT
        if c > self.C:
            return np.ascontiguousarray(SID[:, :self.C]), np.ascontiguousarray(CNT[:, :self.C])
        pad = ((0, 0), (0, self.C - c))
        return np.pad(SID, pad), np.pad(CNT, pad)

    def unpack(self, SID, CNT, N):
        """Slot tables -> dense counts."""
        n = len(N)
        X = np.zeros((n, self.L.ns), np.int32)
        mask = np.arange(SID.shape[1])[None, :] < N[:, None]
        rr, ss = np.nonzero(mask)
        X[rr, SID[rr, ss]] = CNT[rr, ss]
        return X


class CpuEngine5(Common5):
    def __init__(self, model, C):
        self._setup(model, C)
        self._init, self._walk = cpu_kernels5()

    def alloc(self, SID, BX, SLOT, N):
        L, C = self.L, self.C; n = len(N)
        G = np.zeros((n, C), np.uint64); S1 = np.zeros((n, C >> BLK), np.uint64)
        P = np.zeros((n, L.nwords + L.nsw), np.uint64); GEN = np.zeros((n, max(L.ngen, 1)), np.uint64)
        TOT = np.zeros(n, np.uint64)
        self._init(G, BX, SID, S1, SLOT, P, GEN, TOT, N, *self._scal, *self._static)
        return G, S1, P, GEN, TOT

    def walk(self, st, S, EV, MX, tau, CNT, count):
        G, BX, SID, S1, SLOT, P, GEN, TOT, N = st
        L = self.L
        self._walk(G, BX, SID, S1, SLOT, P, GEN, TOT, N, S, EV, MX, tau, CNT, int(count),
                   L.ns, L.nwords, L.nz, L.ngen, L.Zc, self.C, self.invs, *self._static)

    def state(self, X, rows=None):
        SID, CNT, N = self.pack(X, rows)
        return self.state_slots(SID, CNT, N)

    def state_slots(self, SID, CNT, N):
        SID = np.ascontiguousarray(SID, dtype=np.int32).copy(); N = np.ascontiguousarray(N, dtype=np.int32).copy()
        BX = self._bx(CNT)
        SLOT = np.empty((len(N), self.L.ns), self.slot_dtype)
        G, S1, P, GEN, TOT = self.alloc(SID, BX, SLOT, N)
        return [G, BX, SID, S1, SLOT, P, GEN, TOT, N]

    def consistent(self, st):
        """Everything the kernel maintains against a rebuild from the slot counts alone."""
        G, BX, SID, S1, SLOT, P, GEN, TOT, N = st
        C = self.C; n = len(N)
        mask = np.arange(C)[None, :] < N[:, None]
        X = self.unpack(SID, BX[:, 1::2].astype(np.int32), N)
        if not (BX[:, 1::2][mask] > 0).all():                      # every used slot holds a present species
            return False
        if (G[~mask] != 0).any():                                  # free slots carry no rate
            return False
        rr, ss = np.nonzero(mask)
        if not (SLOT[rr, SID[rr, ss]] == ss + 1).all() or (SLOT != 0).sum() != mask.sum():   # map and slots agree
            return False
        if not ((X > 0).sum(1) == N).all():                        # no species in two slots
            return False
        SID2 = SID.copy(); BX2 = BX.copy(); BX2[:, 0::2] = 0
        G2, S12, P2, GEN2, TOT2 = self.alloc(SID2, BX2, SLOT.copy(), N.copy())
        return bool((G == G2).all() and (S1 == S12).all() and (P == P2).all() and (GEN == GEN2).all()
                    and (BX[:, 0::2][mask] == BX2[:, 0::2][mask]).all() and (TOT == TOT2).all())

    def segment(self, X, seed, tau, chunks=1, count=False, rows=None, dense_out=True):
        SID, CNT, N = self.pack(X, rows)
        o = self.segment_slots(SID, CNT, N, seed, tau, chunks, count, check=True)
        o["X"] = self.unpack(o["SID"], o["CNT"], o["N"]) if (dense_out and o["flag"] is None) else None
        return o

    def segment_slots(self, SID, CNT, N, seed, tau, chunks=1, count=False, check=False):
        """One segment from slot tables (species ids, counts, slots used). Returns the same tables afterwards.
        check=True also verifies the kernel's stored state against a rebuild (for tests)."""
        m = self.m
        t0 = time.perf_counter()
        st = self.state_slots(SID, CNT, N)
        t_init = time.perf_counter() - t0
        n = len(st[-1])
        S = seeds_for(n, seed); EV = np.zeros(n, np.int64); MX = np.zeros(n, np.uint64)
        CN = np.zeros((n, m.nr) if count else (1, 1), np.int32)
        t0 = time.perf_counter()
        for _ in range(chunks):
            self.walk(st, S, EV, MX, tau / chunks, CN, count)
        dt = time.perf_counter() - t0
        flag = flag_of(EV)
        return {"SID": st[2], "CNT": st[1][:, 1::2].astype(np.int32), "N": st[8], "events": EV, "max_total": MX,
                "counts": CN, "seconds": dt, "init_seconds": t_init, "flag": flag,
                "present_max": int(st[8].max()) if n else 0, "consistent": (self.consistent(st) if flag is None else False) if check else None}


class GpuEngine5(Common5):
    def __init__(self, model, C, tpb=128):
        self._setup(model, C)
        self.tpb = tpb
        self._init, self._walk = gpu_kernels5()
        self.dev = [cuda.to_device(a) for a in self._static]

    def segment(self, X, seed, tau, chunks=1, count=False, rows=None, dense_out=True):
        SID, CNT, N = self.pack(X, rows)
        o = self.segment_slots(SID, CNT, N, seed, tau, chunks, count)
        o["X"] = self.unpack(o["SID"], o["CNT"], o["N"]) if (dense_out and o["flag"] is None) else None
        return o

    def segment_slots(self, SID, CNT, N, seed, tau, chunks=1, count=False):
        """One segment from slot tables (species ids, counts, slots used). Returns the same tables afterwards."""
        m, L, C = self.m, self.L, self.C
        n = len(N)
        dSID = cuda.to_device(np.ascontiguousarray(SID, dtype=np.int32)); dBX = cuda.to_device(self._bx(CNT))
        dN = cuda.to_device(np.ascontiguousarray(N, dtype=np.int32))
        dSLOT = cuda.device_array((n, L.ns), self.slot_dtype)
        dG = cuda.device_array((n, C), np.uint64); dS1 = cuda.device_array((n, C >> BLK), np.uint64)
        dP = cuda.device_array((n, L.nwords + L.nsw), np.uint64); dGEN = cuda.device_array((n, max(L.ngen, 1)), np.uint64)
        dTOT = cuda.device_array(n, np.uint64)
        dS = cuda.to_device(seeds_for(n, seed))
        dEV = cuda.to_device(np.zeros(n, np.int64)); dMX = cuda.to_device(np.zeros(n, np.uint64))
        dC = cuda.to_device(np.zeros((n, m.nr) if count else (1, 1), np.int32))
        blocks = (n + self.tpb - 1) // self.tpb
        cuda.synchronize()
        t0 = time.perf_counter()
        self._init[blocks, self.tpb](dG, dBX, dSID, dS1, dSLOT, dP, dGEN, dTOT, dN, *self._scal, *self.dev)
        cuda.synchronize()
        t_init = time.perf_counter() - t0
        t0 = time.perf_counter()
        for _ in range(chunks):
            self._walk[blocks, self.tpb](dG, dBX, dSID, dS1, dSLOT, dP, dGEN, dTOT, dN, dS, dEV, dMX, tau / chunks, dC, int(count),
                                         L.ns, L.nwords, L.nz, L.ngen, L.Zc, C, self.invs, *self.dev)
        cuda.synchronize()
        dt = time.perf_counter() - t0
        EV = dEV.copy_to_host(); N1 = dN.copy_to_host()
        out = {"SID": dSID.copy_to_host(), "CNT": dBX.copy_to_host()[:, 1::2].astype(np.int32), "N": N1,
               "events": EV, "max_total": dMX.copy_to_host(), "counts": dC.copy_to_host(), "seconds": dt,
               "init_seconds": t_init, "flag": flag_of(EV), "present_max": int(N1.max()) if n else 0}
        del dG, dBX, dSID, dS1, dSLOT, dP, dGEN
        return out
