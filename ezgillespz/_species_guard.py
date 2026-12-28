"""The species-centred kernel's exact uint64-wrap guard (species_kernel CpuEngine3 / GpuEngine3 guard=True; default off).

The species kernel keeps its total as a sum tree updated by deltas, so every node is the true sum mod 2^64 and the
OVERFLOW test (total >= 2^62) can read a wrapped value (KNOWN_ISSUES #35). With guard=True the walker is a patched copy
of walk3 / init3 implementing an exact guard:

  S1  the partner pass handles a reaction's stoichiometry entries with dv < 0 before those with dv > 0 (a static
      reorder at layout, stable within a sign); every final value is the same, so unflagged walkers are walk3's.
  S2  every value written is exact or flagged, and a flag needs a true value >= 2^62: static bounds per pair and per
      species (Python integers at layout), 31-bit split products, compares after each sum.
  S4  the sum of an event's positive leaf deltas is checked as it grows: flag at 2^62.
  S5  the initial tree is built with checked leaves and node sums; a failed check sets the root to 2^62, so the first
      loop test flags OVERFLOW.
  (C) counts=True (default): a count passing 2^31 - 1 flags OVERFLOW too (the int32 store would truncate it);
      counts=False drops that line and (C) is a hypothesis, as in Theorem 4.

A flag is raised during the event's update; the update is completed and the walker stops with OVERFLOW (events < 0)
before the next draw. Statement: OVERFLOW iff T(x') >= 2^62 (or a count >= 2^31 with counts=True); otherwise every
node, leaf and present owner's B is exact, and the walker is the unguarded walker bit for bit.

Not covered: walk3_grow (the growth path; same update order, not patched). The kernel text is the
checked prototype species_wrapguard 1.1 (md5 2fa6a5be; desktop RTX 5070 Ti at c5719a9: 48 PASS / 0 FAIL).
"""
import functools

import numba as nb
import numpy as np

from . import species_kernel as sk
from .species_kernel import (U, F, T, GAMMA, S31, S40, UZERO, U1, LIMIT, OVERFLOW, BADSEL,
                             Layout3, _STATIC_NAMES)

I64 = np.int64
M31 = U((1 << 31) - 1)
P31 = U(1 << 31)
CMAX = (1 << 31) - 1                       # the largest count (C) allows
ULIM1 = (1 << 62) - 1
BIG = U(1 << 63)                           # "never reached" for the static bounds


# ----------------------------------------------------------------------------- the layout: S1 + the static bounds
def _xmax_leaf(Uc, Hc):
    """Largest x in [0, 2^31 - 1] with x (Uc + Hc (x - 1)) <= 2^62 - 1 (Python integers; increasing in x)."""
    f = lambda x: x * (Uc + Hc * (x - 1)) if x > 0 else 0
    if f(CMAX) <= ULIM1:
        return CMAX
    lo, hi = 0, CMAX                                   # f(lo) <= ULIM1 < f(hi)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if f(mid) <= ULIM1:
            lo = mid
        else:
            hi = mid
    return lo


def _least_reaching(K):
    """Least integer n >= 1 with K n >= 2^62 (BIG if K = 0)."""
    K = int(K)
    if K == 0:
        return int(BIG)
    return max(1, -(-(1 << 62) // K))


def s1_order(entries):
    """S1: a reaction's stoichiometry entries [(species, dv), ...] with the decreases first, stable within a sign."""
    return [e for _, e in sorted(enumerate(entries), key=lambda ie: (int(ie[1][1]) > 0, ie[0]))]


def _exact_sums(m):
    """Layout3's sums in Python integers, in Layout3's own order: Uc, Hc per species, pK (owner order), tK (partner
    order), Zc. (Same pairing rule as Layout3: the species with more partners owns the pair.)"""
    ns = m.ns
    K = [int(k) for k in m.K]
    rfun = getattr(m, "rfun", np.full(m.nr, -1, np.int32))
    Ue, He = [0] * ns, [0] * ns
    pairs, Ze = {}, 0
    for q, rs in enumerate(m.reactants):
        if rfun[q] >= 0:
            continue
        if len(rs) == 0:
            Ze += K[q]
        elif len(rs) == 1:
            Ue[rs[0]] += K[q]
        elif len(rs) == 2 and rs[0] == rs[1]:
            He[rs[0]] += K[q]
        elif len(rs) == 2:
            pairs.setdefault((min(rs), max(rs)), []).append(q)
    deg = [0] * ns
    for a, b in pairs:
        deg[a] += 1; deg[b] += 1
    owned = [[] for _ in range(ns)]; partner_of = [[] for _ in range(ns)]
    for (a, b), qs in pairs.items():
        o, p = (a, b) if (deg[a], -a) >= (deg[b], -b) else (b, a)
        owned[o].append((p, qs)); partner_of[p].append((o, qs))
    pKe = [sum(K[q] for q in qs) for s in range(ns) for p, qs in sorted(owned[s])]
    tKe = [sum(K[q] for q in qs) for s in range(ns) for o, qs in sorted(partner_of[s])]
    return Ue, He, pKe, tKe, Ze


class Layout3S:
    """Layout3 plus the guard's static parts: the reordered stoichiometry (S1) and the bounds of S2.
    s1=False keeps the reaction's own order (the negative control of S1)."""

    def __init__(self, m, bshift=6, s1=True):
        self.L = L = Layout3(m, bshift, compact=False)       # the guard keeps a B entry and a leaf per species
        sp, si, sv = np.asarray(m.sp), np.asarray(m.si), np.asarray(m.sv)
        si2, sv2 = si.copy(), sv.copy()
        for q in range(m.nr if s1 else 0):
            a, b = int(sp[q]), int(sp[q + 1])
            ent = s1_order([(int(si[e]), int(sv[e])) for e in range(a, b)])
            si2[a:b] = [c for c, _ in ent]; sv2[a:b] = [d for _, d in ent]
        self.sp, self.si, self.sv = sp.astype(np.int32), si2.astype(np.int32), sv2.astype(np.int32)
        # the bounds from EXACT sums: Layout3 sums constants in uint64 (numpy), which wraps when a sum passes 2^64
        Ue, He, pKe, tKe, Ze = _exact_sums(m)
        self.Tsp = np.array([_xmax_leaf(Ue[s], He[s]) for s in range(L.ns)] or [0], np.int64)
        self.tKlim = np.array([_least_reaching(k) for k in tKe] or [_least_reaching(int(L.tK[0]))], np.uint64)
        self.pKlim = np.array([_least_reaching(k) for k in pKe] or [_least_reaching(int(L.pK[0]))], np.uint64)
        assert len(self.tKlim) == len(L.tK) and len(self.pKlim) == len(L.pK)
        if (np.asarray(m.K, np.uint64) > U(ULIM1)).any():
            raise ValueError("a rate constant is >= 2^62 at this scale, beyond what the exact wrap guard covers: use "
                             "fewer bits (model.set_scale)")
        self.Zbad = np.array([1 if Ze > ULIM1 else 0], np.int64)

    def static(self):
        """The package's static tables with sp / si / sv replaced by the S1 order, then the guard's tables."""
        st = list(self.L.static())
        i = _STATIC_NAMES.index("sp")
        st[i], st[i + 1], st[i + 2] = self.sp, self.si, self.sv
        return tuple(st) + (self.Tsp, self.tKlim, self.pKlim, self.Zbad)


STATIC_NAMES_G = list(_STATIC_NAMES) + ["Tsp", "tKlim", "pKlim", "Zbad"]


# ----------------------------------------------------------------------------- the kernel source
def build3g(jit, popc=None, counts=True, mulhi=None):
    """Compile the guarded init / walk with `jit` (numba.njit or the CUDA backend's device_function)."""
    if popc is None:
        popc = jit(sk._popc)
    if mulhi is None:
        mulhi = jit(sk._mulhi)
    mix, nlog = jit(sk._mix), jit(sk._nlog)
    CNTS = bool(counts)

    def split_ok(a, x):
        """True iff a x < 2^62, for a < 2^62 and x < 2^31; integer only."""
        hi = (a >> S31) * x + (((a & M31) * x) >> S31)
        return hi < P31
    split_ok = jit(split_ok)

    def propg(i, q, X, K, rp, ri):
        """(K prod (x_s)_m, bad): the counts gated first (an exact 0 never flags), then checked products."""
        prev = -1
        m = 0
        for e in range(rp[q], rp[q + 1]):
            s = ri[e]
            if s == prev:
                m += 1
            else:
                m = 0
                prev = s
            if X[i, s] - m <= 0:
                return UZERO, 0
        a = K[q]
        bad = 0
        prev = -1
        m = 0
        for e in range(rp[q], rp[q + 1]):
            s = ri[e]
            if s == prev:
                m += 1
            else:
                m = 0
                prev = s
            x = U(X[i, s] - m)
            if bad == 0 and not split_ok(a, x):
                bad = 1
            a = a * x
        return a, bad
    propg = jit(propg)

    def scratchg(i, c, X, P, nwords, pK, os_b, os_r, ow_m, ow_r, pKlim):
        """(B for species c from its present partners, bad): every term by its static bound, the sum by a compare."""
        acc = UZERO
        bad = 0
        for sw in range((nwords + 63) >> 6):
            sb = os_b[c, sw]
            hs = sb & P[i, nwords + sw]
            while hs != UZERO:
                lbs = hs & (~hs + U1)
                bel = lbs - U1
                w = (sw << 6) + int(popc(bel))
                e = os_r[c, sw] + int(popc(sb & bel))
                hs ^= lbs
                mk = ow_m[e]
                m = mk & P[i, w]
                while m != UZERO:
                    lb = m & (~m + U1)
                    below = lb - U1
                    pt = (w << 6) + int(popc(below))
                    k = ow_r[e] + int(popc(mk & below))
                    xp = U(X[i, pt])
                    if xp >= pKlim[k]:
                        bad = 1
                    acc += pK[k] * xp
                    if acc >= LIMIT:
                        bad = 1
                    m ^= lb
        return acc, bad
    scratchg = jit(scratchg)

    def leafg(x, c, Uc, Hc, b, Tsp):
        """(x (Uc + Hc (x - 1) + b), bad) for x >= 1, b < 2^62 (else flagged elsewhere)."""
        bad = 0
        if x > Tsp[c]:
            bad = 1
        xn = U(x)
        u = xn * (Uc[c] + Hc[c] * U(x - 1))
        if not split_ok(b, xn):
            bad = 1
        a = u + xn * b
        if a >= LIMIT:
            bad = 1
        return a, bad
    leafg = jit(leafg)

    # the tree helpers: the package's (copied: they are closures inside build3), unchanged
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

    def init3g(i, X, P, B, W, ns, nwords, nz, ngen, Zc, bshift, nlev,
               Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
               tp, tK, ps_b, ps_r, pw_m, pw_r, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv, off, sizes,
               Tsp, tKlim, pKlim, Zbad):
        """init3 with S5: every leaf and node sum checked; a failed check sets the root to 2^62."""
        bad = 0
        nsw = (nwords + 63) >> 6
        for w in range(nwords + nsw):
            P[i, w] = UZERO
        for c in range(ns):
            if X[i, c] > 0:
                P[i, c >> 6] |= (U1 << U(c & 63))
            if X[i, c] < 0:
                bad = 1
        for w in range(nwords):
            if P[i, w] != UZERO:
                P[i, nwords + (w >> 6)] |= (U1 << U(w & 63))
        for c in range(ns):
            x = X[i, c]
            if x > 0:
                b, bb = scratchg(i, c, X, P, nwords, pK, os_b, os_r, ow_m, ow_r, pKlim)
                B[i, c] = b
                a, ba = leafg(x, c, Uc, Hc, b, Tsp)
                W[i, c] = a
                if bb != 0 or ba != 0:
                    bad = 1
            else:
                B[i, c] = UZERO
                W[i, c] = UZERO
        W[i, ns] = Zc
        if Zc >= LIMIT or Zbad[0] != 0:
            bad = 1
        for gi in range(ngen):
            a, ba = propg(i, gq[gi], X, K, rp, ri)
            W[i, ns + 1 + gi] = a
            if ba != 0:
                bad = 1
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
                    if acc >= LIMIT:
                        bad = 1
                W[i, off[l] + g] = acc
        if bad != 0:
            W[i, off[nlev]] = LIMIT                    # S5: the first loop test flags OVERFLOW

    def walk3g(i, X, P, B, W, s, tau, CNT, do_count, ns, nwords, nz, ngen, Zc, bshift, nlev, invs,
               Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
               tp, tK, ps_b, ps_r, pw_m, pw_r, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv, off, sizes,
               Tsp, tKlim, pKlim, Zbad):
        t = T(0.0)
        ev = 0
        mx = UZERO
        top = off[nlev]
        tot = W[i, top]
        nsw = (nwords + 63) >> 6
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
            t = t + T(nlog(z1 >> S40) / (F(tot) * invs))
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
            # ---- pick the reaction inside the chosen group (walk3's lines, unchanged)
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
                        done = 0
                        sw = 0
                        while sw < nsw and done == 0:
                            sb = os_b[leaf, sw]
                            hs = sb & P[i, nwords + sw]
                            while hs != UZERO and done == 0:
                                lbs = hs & (~hs + U1)
                                bel = lbs - U1
                                w = (sw << 6) + int(popc(bel))
                                e0 = os_r[leaf, sw] + int(popc(sb & bel))
                                hs ^= lbs
                                mk = ow_m[e0]
                                m = mk & P[i, w]
                                while m != UZERO:
                                    lb = m & (~m + U1)
                                    below = lb - U1
                                    pt = (w << 6) + int(popc(below))
                                    k = ow_r[e0] + int(popc(mk & below))
                                    xp = U(X[i, pt])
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
            bad = 0
            gain = UZERO
            # ---- fire; keep the presence bitmap current (entries in the S1 order)
            for p in range(sp[j], sp[j + 1]):
                c = si[p]
                before = X[i, c]
                after = I64(before) + I64(sv[p])         # int64 explicitly (numba's promotion; the CUDA simulator
                if CNTS and after > CMAX:                # would add in int32 and wrap)
                    bad = 1                              # (C): the int32 store would truncate it; store 2^31 - 1
                    after = CMAX                         # instead (a defined value on every device; the walker stops)
                X[i, c] = after
                if (before == 0) != (after == 0):
                    w = c >> 6
                    pold = P[i, w]
                    pnew = pold ^ (U1 << U(c & 63))
                    P[i, w] = pnew
                    if (pold == UZERO) != (pnew == UZERO):
                        P[i, nwords + (w >> 6)] ^= (U1 << U(w & 63))
            p1 = -1
            a1 = UZERO
            p2 = -1
            a2 = UZERO
            p3 = -1
            a3 = UZERO
            droot = UZERO
            # ---- partner pass (S1: the decreases come first in sp / si / sv)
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
                    w = (sw << 6) + int(popc(bel))
                    e0 = ps_r[c, sw] + int(popc(sb & bel))
                    hs ^= lbs
                    mk = pw_m[e0]
                    m = mk & P[i, w]
                    while m != UZERO:
                        lb = m & (~m + U1)
                        below = lb - U1
                        o = (w << 6) + int(popc(below))
                        k = pw_r[e0] + int(popc(mk & below))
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
                            if mag >= tKlim[k]:
                                bad = 1                   # K |dv| >= 2^62 (static bound)
                            B[i, o] += dB
                            if B[i, o] >= LIMIT:
                                bad = 1
                        else:
                            B[i, o] -= dB
                        if chg == 0:
                            xo = U(X[i, o])
                            dG = xo * dB
                            if dv > 0:
                                if not split_ok(dB, xo):
                                    bad = 1               # x_o K |dv| >= 2^62
                                a = W[i, o] + dG
                                if a >= LIMIT:
                                    bad = 1
                                gain += dG                # S4
                                if gain >= LIMIT:
                                    bad = 1
                            else:
                                a = W[i, o] - dG
                            p1, a1, p2, a2, p3, a3, droot = setleaf(i, W, off, nlev, bshift, o, a, p1, a1, p2, a2, p3, a3, droot)
            # ---- each changed species' own group (exact-or-flagged leaves; S4 on the positive deltas)
            for p in range(sp[j], sp[j + 1]):
                c = si[p]
                new = X[i, c]
                if new > 0:
                    if new - sv[p] == 0:
                        b, bb = scratchg(i, c, X, P, nwords, pK, os_b, os_r, ow_m, ow_r, pKlim)
                        B[i, c] = b
                        if bb != 0:
                            bad = 1
                    a, ba = leafg(new, c, Uc, Hc, B[i, c], Tsp)
                    if ba != 0:
                        bad = 1
                else:
                    a = UZERO
                old = W[i, c]
                if a > old:
                    gain += a - old
                    if gain >= LIMIT:
                        bad = 1
                p1, a1, p2, a2, p3, a3, droot = setleaf(i, W, off, nlev, bshift, c, a, p1, a1, p2, a2, p3, a3, droot)
                for e in range(sg_ptr[c], sg_ptr[c + 1]):
                    gi = sg_idx[e]
                    a, ba = propg(i, gq[gi], X, K, rp, ri)
                    if ba != 0:
                        bad = 1
                    old = W[i, ns + 1 + gi]
                    if a > old:
                        gain += a - old
                        if gain >= LIMIT:
                            bad = 1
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
            if bad != 0:                                  # the event happened; its true total is >= 2^62
                ev = OVERFLOW
                break
        W[i, top] = tot
        return s, ev, mx

    return jit(init3g), jit(walk3g)


_COMPILED_G = {}


def cpu_kernels3g(counts=True, fast=True):
    """The guarded CPU drivers, built as the plain walker's are (species_kernel.cpu_kernels3): native popcount and
    high multiply, unsigned indices, NRT off. fast=False: the portable helpers, signed indices and NRT on (the same
    walkers, slower; tests/test_species_wrapguard.py compares the two)."""
    key = ("cpu", bool(counts), bool(fast))
    if key not in _COMPILED_G:
        jit = sk._cpu_jit if fast else functools.partial(nb.njit, error_model="numpy")
        build = sk.unsigned_builder(globals(), "build3g")[0] if fast else build3g
        popc, mulhi = sk.cpu_intrinsics() if fast else (None, None)
        init3g, walk3g = build(jit(), popc=popc, counts=counts, mulhi=mulhi)

        @jit(parallel=True)
        def run_init(X, P, B, W, ns, nwords, nz, ngen, Zc, bshift, nlev,
                     Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
                     tp, tK, ps_b, ps_r, pw_m, pw_r, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv, off, sizes,
                     Tsp, tKlim, pKlim, Zbad):
            for i in nb.prange(X.shape[0]):
                init3g(i, X, P, B, W, ns, nwords, nz, ngen, Zc, bshift, nlev,
                       Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
                       tp, tK, ps_b, ps_r, pw_m, pw_r, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv, off, sizes,
                       Tsp, tKlim, pKlim, Zbad)

        @jit(parallel=True)
        def run_walk(X, P, B, W, S, EV, MX, tau, CNT, do_count, ns, nwords, nz, ngen, Zc, bshift, nlev, invs,
                     Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
                     tp, tK, ps_b, ps_r, pw_m, pw_r, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv, off, sizes,
                     Tsp, tKlim, pKlim, Zbad):
            for i in nb.prange(X.shape[0]):
                if EV[i] < 0:
                    continue                              # a flagged walker stays stopped
                s, ev, mx = walk3g(i, X, P, B, W, S[i], tau, CNT, do_count, ns, nwords, nz, ngen, Zc, bshift, nlev, invs,
                                   Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
                                   tp, tK, ps_b, ps_r, pw_m, pw_r, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv, off, sizes,
                                   Tsp, tKlim, pKlim, Zbad)
                S[i] = s
                if ev < 0:
                    EV[i] = ev
                else:
                    EV[i] += ev
                if mx > MX[i]:
                    MX[i] = mx
        _COMPILED_G[key] = (run_init, run_walk)
    return _COMPILED_G[key]
