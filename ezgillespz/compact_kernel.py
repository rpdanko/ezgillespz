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

Reactions with a functional rate law (BioNetGen functions of observables) are kept apart in the same way.
The rate of such a reaction is a factor (its rate expression's value, scaled and rounded to fixed point)
times the product of its reactant counts. Reactions sharing a rate expression form a group; a walker stores

    GEN[reaction]    the product of the reaction's reactant counts
    FKS[2*group]     the group's factor;   FKS[2*group+1]  the sum of GEN over the group
    OBS[observable]  the observables the rate expressions read, updated with the counts

so a change of an observable costs one evaluation per rate expression, however many reactions use it, and
a change of a reactant costs one product. A rate expression of one or two observables is read from a table over
their values (built on the host in double precision); other expressions, and values beyond a table,
are evaluated in double precision by an evaluator generated from the model and compiled into the kernel, so
each model with functions has its own kernel. (A reaction with three or more reactants
and a constant rate is a group of its own with the constant as factor.) Choosing among the groups, and
inside a group, is a linear scan. An event that leaves every observable the rate expressions read where it
was (net: a molecule moved between two species that weigh the same in each, as along a staged chain inside one
observable) does not re-evaluate them - they would return the factors already held; such reactions are marked
once per engine (rnet, Common5._rnet).

A walker that needs more slots than the capacity C is flagged (OVERCAP) and the run must be repeated
with a larger C.

Options (engine arguments; docs/RESULTS.md §12 has the measurements):
  unsigned  every array index cast to unsigned, so that Numba leaves out its handling of negative indices.
            Identical results. On by default (CPU +7-39 %, GPU +0-26 %).
  layout    GPU only: which per-walker arrays are stored item-major, (item, walker) instead of (walker, item), so
            that neighbouring threads read neighbouring addresses when they read the same position (LAYOUTS).
            Identical results. Default "auto": under CUDA "core" up to AUTO_CORE_SLOTS slots per walker and "scan"
            above, from the measurements on one GPU (RTX 5060): "core" 1.09-2.08x at 64-208 slots, 0.90-0.94x at
            352-368; "scan" 1.06x at 352 (0.92-1.15x overall). Under Metal "rows" (not measured there).
  sort      at each hand-over, each walker's slots are put in order of copy number (largest first, ties by
            species number), so that an event's linear scan of the block sums tends to stop early. Changes which
            random number picks which slot, so trajectories differ from the unsorted kernel; the distribution
            does not (each slot is still chosen with probability rate / total, exactly). Default off. Measured on
            the GPU with "scan" and unsigned indices: 1.09-1.18x with 100-290 species present. With few present it
            can cost speed (FceRI x1: "core" 1.77x, with sorting added 1.58x), probably because it breaks the
            alignment of slots between neighbouring walkers that the item-major layouts rely on.
The transposed layouts and unsigned indices are made by rewriting build5's source when an engine asks for them
(_build5_variant); the source as written is the plain form.
"""
import ast, math, os, time, warnings
import numpy as np
from . import _inputs
import numba as nb
from .species_kernel import (Layout3, _popc, _mulhi, _mix, _nlog, make_nlog_clz, seeds_for, U, F, T, GAMMA, S40, UZERO, U1, LIMIT,
                            HALF, INV24, OVERFLOW, BADSEL, COUNTOVER, CMAX, _Unsigned, parallel_chunks, cpu_intrinsics,
                            CLOCK, NLOG_C, NLOG_N)
from ._cuda import cuda

I64 = np.int64
OVERCAP = -(1 << 42)                # a walker ran out of slots
BLK = 4                             # log2 of slots per block
FLIM = 4.0e18                       # a functional rate at or above this (just under 2^62) is out of range
AUTO_CORE_SLOTS = 256               # layout "auto" under CUDA: "core" up to this many slots per walker, "scan" above
DIRECT = 8                           # short owner lists: direct SLOT probes beat bitmap rank/select
_THIN_FN = bool(globals().get("_THIN_FN", False))       # True in thinning.module() patched copies with functional-rate thinning
_THIN_NULLS = bool(globals().get("_THIN_NULLS", False)) # True in thinning.module() patched copies that track null-event counts
# CUDA walker waves (GpuEngine5(wave=...)): the arms wave="auto" times, its throwaway segments' share of tau, rounds,
# hysteresis and seed (checked on 17 models x 16k/64k/256k walkers)
WAVE_ARMS = (24576, 32768, 49152)
WAVE_PILOT_FRAC = 0.05
WAVE_PILOT_ROUNDS = 2
WAVE_PILOT_MARGIN = 1.03
WAVE_PILOT_SEED = 0x5EED17


def seed_vector(n, seed, seeds=None):
    """The n per-walker seeds of a segment: seeds_for(n, seed), or `seeds` itself when given (n unsigned 64-bit
    integers, e.g. a slice of a larger run's seeds_for vector: walker i then draws exactly the numbers it would draw
    as walker a + i of that run)."""
    if seeds is None:
        return seeds_for(n, seed)
    s = np.asarray(seeds)
    if s.ndim != 1 or len(s) != n:
        raise ValueError("seeds has shape %s for %d walkers" % (s.shape, n))
    if s.dtype.kind not in "iu" or (s.dtype.kind == "i" and len(s) and int(s.min()) < 0):
        raise ValueError("seeds must be non-negative integers (a seeds_for vector)")
    return np.ascontiguousarray(s, dtype=np.uint64)


def flag_of(events):
    """Which failure, if any, a run's event counters carry (each walker is flagged at most once)."""
    ev = np.asarray(events)
    if not (ev < 0).any():
        return None
    m = int(ev.min())
    if m < COUNTOVER // 2 + COUNTOVER // 4:
        return "count"
    if m < OVERCAP // 2 + OVERCAP // 4:
        return "capacity"
    if m < BADSEL // 2 + BADSEL // 4:
        return "badsel"
    return "overflow"


class CapacityError(Exception):
    pass


def _count_wraps(BX, N, EV):
    """The kernel counts in uint64 slots, so a count past 2^31 - 1 is exact within the segment and would wrap only in
    the int32 tables returned: flag such walkers (EV = COUNTOVER, flag "count"; audit 1 Dec 2026 A2). Exact."""
    if len(EV) == 0:
        return EV
    cnt = BX[:, 1::2]
    used = np.arange(cnt.shape[1])[None, :] < np.asarray(N)[:, None]
    bad = ((cnt > np.uint64(CMAX)) & used).any(axis=1)
    EV[bad & (EV >= 0)] = COUNTOVER
    return EV


# ----------------------------------------------------------------------------- kernel pieces
def fval_source(model, det=False):
    """Source of fval(k, OBS, i): the value of rate expression k for walker i from its observables.
    One function per model, a decision tree over k; each leaf computes only what that expression needs."""
    L = ["def fval(k, OBS, i):"]
    if not getattr(model, "has_functions", False):
        return "\n".join(L + ["    return 0.0"])

    def tree(lo, hi, ind):
        pad = " " * ind
        if hi - lo == 1:
            L.extend(pad + l for l in model.rate_code([lo], lambda o: "float(OBS[i, %d])" % o, det))
            L.append(pad + "return g%d" % lo)
            return
        mid = (lo + hi) // 2
        L.append(pad + "if k < %d:" % mid)
        tree(lo, mid, ind + 4)
        L.append(pad + "else:")
        tree(mid, hi, ind + 4)
    tree(0, model.nfn, 4)
    return "\n".join(L)


def make_fval(src, djit=None, dkey=None):
    """fval from its source; djit: compile nf.dmath for the target into its globals (a det source, fval_source(det=True)),
    cached under dkey."""
    env = {"math": math, "NAN": math.nan, "INF": math.inf}
    if djit is not None:
        from .nf import dmath
        env.update(dmath.compiled(djit, dkey))
    exec(src, env)
    fn = env["fval"]
    fn.__ezg_src__ = src                 # so the Metal transpiler can read the source back
    return fn


def build5(jit, popc=None, fval=None, mulhi=None, clz=None):
    if popc is None:
        popc = jit(_popc)
    if mulhi is None:
        mulhi = jit(_mulhi)
    mix = jit(_mix)
    nlog = jit(make_nlog_clz(clz) if clz is not None else _nlog)
    HASFN = fval is not None                             # a compile-time constant: without functions their code is left out
    fval = jit(fval if fval is not None else make_fval(fval_source(None)))

    def scratch(i, c, BX, SLOT, P, nwords, op, pK, op_partner, os_b, os_r, ow_m, ow_r):
        """B for species c from its present partners."""
        acc = UZERO
        if op[c + 1] - op[c] <= DIRECT:
            for k in range(op[c], op[c + 1]):
                pt = op_partner[k]
                sl1 = I64(SLOT[i, pt])
                if sl1 != 0:
                    acc += pK[k] * BX[i, 2 * (sl1 - 1) + 1]
            return acc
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

    def mprod(i, q, BX, SLOT, rp, ri):
        """Product of the reactant counts of reaction q (falling factorial for repeated reactants), counts looked up by slot."""
        a = U1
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
    mprod = jit(mprod)

    def factor(i, k, OBS, fscale, grp_fn, grp_K, FT, ft_off, ft_len, ft_obs, ft_len2, ft_obs2):
        """Fixed-point factor of group k: its rate constant, or its rate expression's value, scaled and rounded.
        An expression of one observable is read from its table; beyond the table, and for other expressions, it is
        evaluated here. LIMIT if the value is out of range (the walker is then flagged)."""
        f = grp_fn[k]
        if f < 0 or not HASFN:
            return grp_K[k]
        o = ft_obs[f]
        if o >= 0:
            q = OBS[i, o]
            if 0 <= q < ft_len[f]:                       # a negative observable (negative weights) is evaluated
                o2 = ft_obs2[f]
                if o2 < 0:
                    return FT[ft_off[f] + q]
                q2 = OBS[i, o2]
                if 0 <= q2 < ft_len2[f]:
                    return FT[ft_off[f] + q * ft_len2[f] + q2]
        v = fval(f, OBS, i) * fscale
        if not (v > 0.0):                                # zero, negative or undefined
            return UZERO
        if v >= FLIM:
            return LIMIT
        return U(v + 0.5)
    factor = jit(factor)

    def init5(i, G, BX, SID, S1, SLOT, P, GEN, OBS, FKS, n, ns, nwords, nz, ngen, Zc, C,
              Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
              zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv,
              op_partner, gc_one, ru_ptr, ru_owner, ru_delta, rc_ptr, rc_owner, rc_delta, rc_odv,
              nobs, ngrp, fscale, so_ptr, so_idx, so_w, ggrp, gp_ptr, gp_idx, grp_fn, grp_K, sf_ptr, sf_idx, FT, ft_off, ft_len, ft_obs, ft_len2, ft_obs2, rnet):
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
            b = scratch(i, c, BX, SLOT, P, nwords, op, pK, op_partner, os_b, os_r, ow_m, ow_r)
            BX[i, 2 * s] = b
            g = x * (Uc[c] + Hc[c] * (x - U1) + b)
            G[i, s] = g
            S1[i, s >> BLK] += g
            tot += g
        for o in range(nobs):                              # observables read by rate functions
            OBS[i, o] = 0
        if HASFN and nobs > 0:
            for s in range(n):
                c = SID[i, s]
                x = I64(BX[i, 2 * s + 1])
                for e in range(so_ptr[c], so_ptr[c + 1]):
                    OBS[i, so_idx[e]] += so_w[e] * x
        bad = 0                                            # separately stored reactions: count products, group factors and sums
        for k in range(ngrp):
            fk = factor(i, k, OBS, fscale, grp_fn, grp_K, FT, ft_off, ft_len, ft_obs, ft_len2, ft_obs2)
            if fk >= LIMIT:
                bad = 1
            FKS[i, 2 * k] = fk
            FKS[i, 2 * k + 1] = UZERO
        for gi in range(ngen):
            a = mprod(i, gq[gi], BX, SLOT, rp, ri)
            GEN[i, gi] = a
            FKS[i, 2 * ggrp[gi] + 1] += a
        for k in range(ngrp):
            fk = FKS[i, 2 * k]
            gs = FKS[i, 2 * k + 1]
            if T(fk) * T(gs) >= FLIM:
                bad = 1
            tot += fk * gs
        if bad == 1:
            tot = LIMIT                                    # out of the fixed-point range: flagged at the walker's first step
        return tot

    def walk5(i, G, BX, SID, S1, SLOT, P, GEN, OBS, FKS, s, tot, n, tau, CNT, do_count, ns, nwords, nz, ngen, Zc, C, invs,
              Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
              zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv,
              op_partner, gc_one, ru_ptr, ru_owner, ru_delta, rc_ptr, rc_owner, rc_delta, rc_odv,
              nobs, ngrp, fscale, so_ptr, so_idx, so_w, ggrp, gp_ptr, gp_idx, grp_fn, grp_K, sf_ptr, sf_idx, FT, ft_off, ft_len, ft_obs, ft_len2, ft_obs2, rnet):
        t = T(0.0)
        ev = 0
        mx = UZERO
        nsw = (nwords + 63) >> 6
        nb = C >> BLK
        gsum = UZERO                                       # total rate of the separately stored reactions
        for k in range(ngrp):
            gsum += FKS[i, 2 * k] * FKS[i, 2 * k + 1]
        ovf = 0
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
            t = t + T(nlog(z1 >> S40) / (F(tot) * invs))
            if t > tau:
                break
            s = s + GAMMA
            r = mulhi(mix(s), tot)
            s = s + GAMMA                         # preserve the historical 3-word/event stream; mix lazily
            # ---- pick the group, then the reaction inside it
            j = -1
            if r < Zc:
                if nz == 1:
                    j = zq[0]
                else:
                    z3 = mix(s)
                    r2 = mulhi(z3, Zc)
                    for e in range(nz):
                        if r2 < zK[e]:
                            j = zq[e]
                            break
                        r2 -= zK[e]
            else:
                r -= Zc
                ingen = 0
                if r < gsum:                               # a separately stored reaction: its group, then the reaction
                    ingen = 1
                    for k in range(ngrp):
                        fk = FKS[i, 2 * k]
                        v = fk * FKS[i, 2 * k + 1]
                        if r < v:
                            for e in range(gp_ptr[k], gp_ptr[k + 1]):
                                gi = gp_idx[e]
                                wq = fk * GEN[i, gi]
                                if r < wq:
                                    j = gq[gi]
                                    break
                                r -= wq
                            break
                        r -= v
                else:
                    r -= gsum
                if j < 0 and ingen == 0:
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
                        one = gc_one[leaf]
                        if one >= 0:
                            j = one
                        else:
                            z3 = mix(s)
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
                                    if op[leaf + 1] - op[leaf] <= DIRECT:
                                        for k in range(op[leaf], op[leaf + 1]):
                                            pt = op_partner[k]
                                            psl = I64(SLOT[i, pt])
                                            if psl != 0:
                                                xp = BX[i, 2 * (psl - 1) + 1]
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
                                    else:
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
                if HASFN and nobs > 0:
                    for e in range(so_ptr[c], so_ptr[c + 1]):
                        OBS[i, so_idx[e]] += so_w[e] * sv[p]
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
            # ---- phase 2a: unchanged owners.  This is by far the common case
            # on the large networks, so keep it branch-free and do not fetch an
            # owner stoichiometry value that is almost always zero.
            for de in range(ru_ptr[j], ru_ptr[j + 1]):
                o = ru_owner[de]
                so1 = I64(SLOT[i, o])
                if so1 == 0:
                    continue
                so = so1 - 1
                xo = BX[i, 2 * so + 1]
                dB = ru_delta[de]
                BX[i, 2 * so] += dB
                dG = xo * dB
                G[i, so] += dG
                S1[i, so >> BLK] += dG
                tot += dG
            # ---- phase 2b: owners whose own count also changed.  Their G is
            # recomputed in phase 3; only B needs maintenance here.  A newly
            # appearing owner is built from scratch there instead.
            for de in range(rc_ptr[j], rc_ptr[j + 1]):
                o = rc_owner[de]
                so1 = I64(SLOT[i, o])
                if so1 == 0:
                    continue
                so = so1 - 1
                xo = BX[i, 2 * so + 1]
                if I64(xo) - rc_odv[de] == 0:
                    continue
                BX[i, 2 * so] += rc_delta[de]
            # ---- phase 3: each changed species' own group
            for p in range(sp[j], sp[j + 1]):
                c = si[p]
                sl = I64(SLOT[i, c]) - 1
                x = BX[i, 2 * sl + 1]
                if x != UZERO:
                    if I64(x) - sv[p] == 0:
                        BX[i, 2 * sl] = scratch(i, c, BX, SLOT, P, nwords, op, pK, op_partner, os_b, os_r, ow_m, ow_r)
                    a = x * (Uc[c] + Hc[c] * (x - U1) + BX[i, 2 * sl])
                else:
                    a = UZERO
                old = G[i, sl]
                if a != old:
                    d = a - old
                    G[i, sl] = a
                    S1[i, sl >> BLK] += d
                    tot += d
                for e in range(sg_ptr[c], sg_ptr[c + 1]):       # separately stored reactions with c as a reactant
                    gi = sg_idx[e]
                    a = mprod(i, gq[gi], BX, SLOT, rp, ri)
                    old = GEN[i, gi]
                    if a != old:
                        k = ggrp[gi]
                        d = a - old
                        GEN[i, gi] = a
                        gs = FKS[i, 2 * k + 1] + d
                        FKS[i, 2 * k + 1] = gs
                        fk = FKS[i, 2 * k]
                        d = fk * d
                        tot += d
                        gsum += d
                        if T(fk) * T(gs) >= FLIM:
                            ovf = 1
                if HASFN and nobs > 0 and rnet[j] != 0:         # groups whose rate expression reads c through an observable;
                                                                # skipped when the event left every such observable as it was
                                                                # (rnet[j] == 0): factor() reads only OBS, so it would return
                                                                # the factors FKS already holds
                    for e in range(sf_ptr[c], sf_ptr[c + 1]):
                        k = sf_idx[e]
                        fk = factor(i, k, OBS, fscale, grp_fn, grp_K, FT, ft_off, ft_len, ft_obs, ft_len2, ft_obs2)
                        old = FKS[i, 2 * k]
                        if fk != old:
                            gs = FKS[i, 2 * k + 1]
                            FKS[i, 2 * k] = fk
                            d = (fk - old) * gs
                            tot += d
                            gsum += d
                            if fk >= LIMIT or T(fk) * T(gs) >= FLIM:
                                ovf = 1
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
            if ovf == 1:                                        # a group's rate left the fixed-point range
                ev = OVERFLOW
                tot = UZERO
                break
        return s, ev, mx, tot, n

    return jit(init5), jit(walk5)


# ----------------------------------------------------------------------------- variants: layouts, unsigned indices
STATE = ("G", "BX", "SID", "S1", "SLOT", "P", "GEN", "OBS", "FKS") + (("FKP",) if _THIN_FN else ())  # the per-walker arrays, in kernel order
LAYOUTS = {"rows": (),                                       # everything (walker, item): the source as written
           "sums": ("S1",),                                  # the block sums every event scans
           "scan": ("S1", "P"),                              # ... and the presence bitmap with its summary words
           "slots": ("S1", "G", "BX", "SID"),                # the sums and the slot table
           "core": ("G", "BX", "SID", "S1", "SLOT", "P"),    # everything except the arrays of functional rate laws
           "all": STATE}


class _Transpose(ast.NodeTransformer):
    """A[i, x] -> A[x, i] for the named arrays; any other indexing of them is reported."""
    def __init__(self, names):
        self.names, self.bad = set(names), []

    def visit_Subscript(self, node):
        self.generic_visit(node)
        if isinstance(node.value, ast.Name) and node.value.id in self.names:
            sl = node.slice
            if isinstance(sl, ast.Tuple) and len(sl.elts) == 2 and isinstance(sl.elts[0], ast.Name) and sl.elts[0].id == "i":
                sl.elts = [sl.elts[1], sl.elts[0]]
            else:
                self.bad.append(ast.unparse(node))
        return node


_VARIANTS = {}
_VARIANT_SOURCE = {}


def _build5_variant(layout=(), unsigned=False):
    """build5 with the named arrays transposed and/or unsigned indices, compiled from this module's source
    (a module made by exec'ing modified source sets _SOURCE to it, so its own build5 is the one rewritten)."""
    layout = tuple(sorted(set(layout)))
    if not layout and not unsigned:
        return build5
    key = (layout, bool(unsigned))
    if key not in _VARIANTS:
        unknown = set(layout) - set(STATE)
        if unknown:
            raise ValueError("not a per-walker array of the compact kernel: %s" % ", ".join(sorted(unknown)))
        src = globals().get("_SOURCE") or open(__file__, encoding="utf-8").read()
        fn = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "build5"][0]
        t = _Transpose(layout)
        t.visit(fn)
        if t.bad:
            raise RuntimeError("cannot transpose: %s" % "; ".join(t.bad[:5]))
        if unsigned:
            _Unsigned().visit(fn)
        ns = dict(globals())
        fixed = ast.fix_missing_locations(ast.Module([fn], []))
        exec(compile(fixed, "<build5 %s%s>" % ("+".join(layout) or "rows", " unsigned" if unsigned else ""), "exec"), ns)
        _VARIANTS[key] = ns["build5"]
        _VARIANT_SOURCE[key] = ast.unparse(fixed)
    return _VARIANTS[key]


def variant_source(layout=(), unsigned=False):
    """The source of the rewritten build5, for a backend that transpiles it (Metal)."""
    _build5_variant(layout, unsigned)
    return _VARIANT_SOURCE[(tuple(sorted(set(layout))), bool(unsigned))]


def layout_arrays(layout):
    """The arrays a layout stores item-major: a name from LAYOUTS, or the array names themselves."""
    if isinstance(layout, str):
        if layout not in LAYOUTS:
            raise ValueError("unknown layout %r; one of %s" % (layout, ", ".join(LAYOUTS)))
        return LAYOUTS[layout]
    return tuple(layout)


@nb.njit(parallel=True)
def sort_slots(SID, CNT, N):
    """Each walker's used slots in order of copy number, largest first; ties by species number."""
    n, C = SID.shape
    S2 = SID.copy()
    C2 = CNT.copy()
    for i in nb.prange(n):
        k = N[i]
        if k < 2:
            continue
        top = 0
        for a in range(k):
            if CNT[i, a] > top:
                top = CNT[i, a]
        key = np.empty(k, np.int64)
        for a in range(k):
            key[a] = np.int64(top - CNT[i, a]) * 1073741824 + SID[i, a]     # unique: species numbers are below 2^30
        o = np.argsort(key)
        for a in range(k):
            S2[i, a] = SID[i, o[a]]
            C2[i, a] = CNT[i, o[a]]
    return S2, C2


_COMPILED = {}


def gpu_transpose():
    """B[j, i] = A[i, j] on the GPU (to move slot tables between the host's layout and an item-major one)."""
    if "transpose" not in _COMPILED:
        @cuda.jit
        def k_transpose(A, B):
            i, j = cuda.grid(2)
            if i < A.shape[0] and j < A.shape[1]:
                B[j, i] = A[i, j]
        _COMPILED["transpose"] = k_transpose
    return _COMPILED["transpose"]


def cpu_kernels5(fsrc="", layout=(), unsigned=False):
    """The compiled kernels. Models without functions share one pair; a model with functions gets its own
    (its function evaluator is compiled in), keyed by the evaluator's source. Variants are keyed by layout and indices."""
    layout = tuple(sorted(set(layout)))
    key = ("cpu", fsrc, layout, bool(unsigned), _THIN_FN, _THIN_NULLS)
    if key not in _COMPILED:
        popc, mulhi = cpu_intrinsics()
        init5, walk5 = _build5_variant(layout, unsigned)(nb.njit(error_model="numpy"), popc, make_fval(fsrc, nb.njit(error_model="numpy"), "cpu") if fsrc else None, mulhi=mulhi)

        if _THIN_FN:
            @nb.njit(parallel=True, error_model="numpy")
            def run_init(G, BX, SID, S1, SLOT, P, GEN, OBS, FKS, FKP, TOT, N, ns, nwords, nz, ngen, Zc, C,
                         Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
                         zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv,
                         op_partner, gc_one, ru_ptr, ru_owner, ru_delta, rc_ptr, rc_owner, rc_delta, rc_odv,
                         nobs, ngrp, fscale, so_ptr, so_idx, so_w, ggrp, gp_ptr, gp_idx, grp_fn, grp_K, sf_ptr, sf_idx,
                         FT, FT_P, ft_off, ft_len, ft_obs, ft_len2, ft_obs2, rnet):
                for i in nb.prange(N.shape[0]):
                    TOT[i] = init5(i, G, BX, SID, S1, SLOT, P, GEN, OBS, FKS, FKP, N[i], ns, nwords, nz, ngen, Zc, C,
                                   Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
                                   zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv,
                                   op_partner, gc_one, ru_ptr, ru_owner, ru_delta, rc_ptr, rc_owner, rc_delta, rc_odv,
                                   nobs, ngrp, fscale, so_ptr, so_idx, so_w, ggrp, gp_ptr, gp_idx, grp_fn, grp_K, sf_ptr, sf_idx,
                                   FT, FT_P, ft_off, ft_len, ft_obs, ft_len2, ft_obs2, rnet)

            @nb.njit(parallel=True, error_model="numpy")
            def run_walk(G, BX, SID, S1, SLOT, P, GEN, OBS, FKS, FKP, TOT, N, S, EV, NUL, MX, tau, CNT, do_count, ns, nwords, nz, ngen, Zc, C, invs,
                         Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
                         zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv,
                         op_partner, gc_one, ru_ptr, ru_owner, ru_delta, rc_ptr, rc_owner, rc_delta, rc_odv,
                         nobs, ngrp, fscale, so_ptr, so_idx, so_w, ggrp, gp_ptr, gp_idx, grp_fn, grp_K, sf_ptr, sf_idx,
                         FT, FT_P, ft_off, ft_len, ft_obs, ft_len2, ft_obs2, rnet):
                for i in nb.prange(N.shape[0]):
                    s, ev, mx, tot, n, nul = walk5(i, G, BX, SID, S1, SLOT, P, GEN, OBS, FKS, FKP, S[i], TOT[i], N[i], tau, CNT, do_count,
                                                   ns, nwords, nz, ngen, Zc, C, invs,
                                                   Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
                                                   zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv,
                                                   op_partner, gc_one, ru_ptr, ru_owner, ru_delta, rc_ptr, rc_owner, rc_delta, rc_odv,
                                                   nobs, ngrp, fscale, so_ptr, so_idx, so_w, ggrp, gp_ptr, gp_idx, grp_fn, grp_K, sf_ptr, sf_idx,
                                                   FT, FT_P, ft_off, ft_len, ft_obs, ft_len2, ft_obs2, rnet)
                    S[i] = s
                    EV[i] += ev
                    NUL[i] += nul
                    TOT[i] = tot
                    N[i] = n
                    if mx > MX[i]:
                        MX[i] = mx
        elif _THIN_NULLS:
            @nb.njit(parallel=True, error_model="numpy")
            def run_init(G, BX, SID, S1, SLOT, P, GEN, OBS, FKS, TOT, N, ns, nwords, nz, ngen, Zc, C,
                         Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
                         zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv,
                         op_partner, gc_one, ru_ptr, ru_owner, ru_delta, rc_ptr, rc_owner, rc_delta, rc_odv,
                         nobs, ngrp, fscale, so_ptr, so_idx, so_w, ggrp, gp_ptr, gp_idx, grp_fn, grp_K, sf_ptr, sf_idx,
                         FT, ft_off, ft_len, ft_obs, ft_len2, ft_obs2, rnet):
                for i in nb.prange(N.shape[0]):
                    TOT[i] = init5(i, G, BX, SID, S1, SLOT, P, GEN, OBS, FKS, N[i], ns, nwords, nz, ngen, Zc, C,
                                   Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
                                   zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv,
                                   op_partner, gc_one, ru_ptr, ru_owner, ru_delta, rc_ptr, rc_owner, rc_delta, rc_odv,
                                   nobs, ngrp, fscale, so_ptr, so_idx, so_w, ggrp, gp_ptr, gp_idx, grp_fn, grp_K, sf_ptr, sf_idx,
                                   FT, ft_off, ft_len, ft_obs, ft_len2, ft_obs2, rnet)

            @nb.njit(parallel=True, error_model="numpy")
            def run_walk(G, BX, SID, S1, SLOT, P, GEN, OBS, FKS, TOT, N, S, EV, NUL, MX, tau, CNT, do_count, ns, nwords, nz, ngen, Zc, C, invs,
                         Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
                         zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv,
                         op_partner, gc_one, ru_ptr, ru_owner, ru_delta, rc_ptr, rc_owner, rc_delta, rc_odv,
                         nobs, ngrp, fscale, so_ptr, so_idx, so_w, ggrp, gp_ptr, gp_idx, grp_fn, grp_K, sf_ptr, sf_idx,
                         FT, ft_off, ft_len, ft_obs, ft_len2, ft_obs2, rnet):
                for i in nb.prange(N.shape[0]):
                    s, ev, mx, tot, n, nul = walk5(i, G, BX, SID, S1, SLOT, P, GEN, OBS, FKS, S[i], TOT[i], N[i], tau, CNT, do_count,
                                                   ns, nwords, nz, ngen, Zc, C, invs,
                                                   Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
                                                   zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv,
                                                   op_partner, gc_one, ru_ptr, ru_owner, ru_delta, rc_ptr, rc_owner, rc_delta, rc_odv,
                                                   nobs, ngrp, fscale, so_ptr, so_idx, so_w, ggrp, gp_ptr, gp_idx, grp_fn, grp_K, sf_ptr, sf_idx,
                                                   FT, ft_off, ft_len, ft_obs, ft_len2, ft_obs2, rnet)
                    S[i] = s
                    EV[i] += ev
                    NUL[i] += nul
                    TOT[i] = tot
                    N[i] = n
                    if mx > MX[i]:
                        MX[i] = mx
        else:
            @nb.njit(parallel=True, error_model="numpy")
            def run_init(G, BX, SID, S1, SLOT, P, GEN, OBS, FKS, TOT, N, ns, nwords, nz, ngen, Zc, C,
                         Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
                         zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv,
                         op_partner, gc_one, ru_ptr, ru_owner, ru_delta, rc_ptr, rc_owner, rc_delta, rc_odv,
                         nobs, ngrp, fscale, so_ptr, so_idx, so_w, ggrp, gp_ptr, gp_idx, grp_fn, grp_K, sf_ptr, sf_idx, FT, ft_off, ft_len, ft_obs, ft_len2, ft_obs2, rnet):
                for i in nb.prange(N.shape[0]):
                    TOT[i] = init5(i, G, BX, SID, S1, SLOT, P, GEN, OBS, FKS, N[i], ns, nwords, nz, ngen, Zc, C,
                                   Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
                                   zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv,
                                   op_partner, gc_one, ru_ptr, ru_owner, ru_delta, rc_ptr, rc_owner, rc_delta, rc_odv,
                                   nobs, ngrp, fscale, so_ptr, so_idx, so_w, ggrp, gp_ptr, gp_idx, grp_fn, grp_K, sf_ptr, sf_idx, FT, ft_off, ft_len, ft_obs, ft_len2, ft_obs2, rnet)

            @nb.njit(parallel=True, error_model="numpy")
            def run_walk(G, BX, SID, S1, SLOT, P, GEN, OBS, FKS, TOT, N, S, EV, MX, tau, CNT, do_count, ns, nwords, nz, ngen, Zc, C, invs,
                         Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
                         zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv,
                         op_partner, gc_one, ru_ptr, ru_owner, ru_delta, rc_ptr, rc_owner, rc_delta, rc_odv,
                         nobs, ngrp, fscale, so_ptr, so_idx, so_w, ggrp, gp_ptr, gp_idx, grp_fn, grp_K, sf_ptr, sf_idx, FT, ft_off, ft_len, ft_obs, ft_len2, ft_obs2, rnet):
                for i in nb.prange(N.shape[0]):
                    s, ev, mx, tot, n = walk5(i, G, BX, SID, S1, SLOT, P, GEN, OBS, FKS, S[i], TOT[i], N[i], tau, CNT, do_count,
                                              ns, nwords, nz, ngen, Zc, C, invs,
                                              Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
                                              zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv,
                                              op_partner, gc_one, ru_ptr, ru_owner, ru_delta, rc_ptr, rc_owner, rc_delta, rc_odv,
                                              nobs, ngrp, fscale, so_ptr, so_idx, so_w, ggrp, gp_ptr, gp_idx, grp_fn, grp_K, sf_ptr, sf_idx, FT, ft_off, ft_len, ft_obs, ft_len2, ft_obs2, rnet)
                    S[i] = s
                    EV[i] += ev
                    TOT[i] = tot
                    N[i] = n
                    if mx > MX[i]:
                        MX[i] = mx
        _COMPILED[key] = (run_init, run_walk)
    return _COMPILED[key]


# ----------------------------------------------------------------------------- host side
def slot_dtype_for(C):
    """SLOT[species] holds slot + 1 (0 = absent), so it must hold C: uint8 up to 255 slots, uint16 up to 65,535,
    uint32 above (a whole-cell network with > 65,535 species present per walker; a uint16 SLOT used to wrap
    there silently)."""
    C = int(C)
    if C <= 255:
        return np.uint8
    if C <= 65535:
        return np.uint16
    if C <= 2**32 - 1:
        return np.uint32
    raise ValueError(f"compact kernel: capacity C = {C:,} slots per walker exceeds the 2^32 - 1 slot-index ceiling")


def capacity_for(present_max, ns, margin=1.5, blk=BLK):
    """Slots per walker: the largest number of present species seen, with a margin, in whole blocks."""
    bsize = 1 << blk
    c = int(math.ceil(present_max * margin)) + bsize
    c = min(c, ns)
    return max(bsize, ((c + bsize - 1) // bsize) * bsize)


def _metal_partner_deltas(model, L):
    """Pre-aggregate phase-2 partner updates by fired reaction, plus owner-index and direct-probe tables (Metal direct
    MSL; 15 tables). The CUDA / CPU engines use _reaction_partner_deltas (9 tables)."""
    ns, nr = model.ns, model.nr
    owners = _bit_rows(L.PRTB, ns)
    if not np.array_equal(np.array([len(r) for r in owners]), np.diff(np.asarray(L.tp, np.int64))):
        raise RuntimeError("partner table/layout mismatch")
    partners = _bit_rows(L.OWNB, ns)
    if not np.array_equal(np.array([len(r) for r in partners]), np.diff(np.asarray(L.op, np.int64))):
        raise RuntimeError("owner table/layout mismatch")

    idx_dtype = np.uint16 if ns <= np.iinfo(np.uint16).max else np.int32
    op_partner = np.concatenate(partners) if len(partners) else np.zeros(0, np.int64)

    op, prs = np.asarray(L.op, np.int64), np.asarray(L.prs, np.int64)
    nsu, nsh = np.diff(np.asarray(L.su_ptr, np.int64)), np.diff(np.asarray(L.sh_ptr, np.int64))
    per_k = np.diff(prs)
    cum = np.concatenate(([0], np.cumsum(per_k)))
    npair = cum[op[1:]] - cum[op[:-1]]
    gc_one = np.full(ns, -1, np.int32)
    for c in np.nonzero(nsu + nsh + npair == 1)[0]:
        c = int(c)
        if nsu[c]:
            gc_one[c] = int(L.su_q[L.su_ptr[c]])
        elif nsh[c]:
            gc_one[c] = int(L.sh_q[L.sh_ptr[c]])
        else:
            k = int(op[c] + np.nonzero(per_k[op[c]:op[c + 1]])[0][0])
            gc_one[c] = int(L.rq[prs[k]])

    sp = np.asarray(model.sp, np.int64)
    qq = np.repeat(np.arange(nr, dtype=np.int64), np.diff(sp))
    cc = np.asarray(model.si[:sp[-1]], np.int64)
    dd = np.asarray(model.sv[:sp[-1]], np.int64)
    key = qq * ns + cc
    _, first_rev = np.unique(key[::-1], return_index=True)
    keep = np.sort(len(key) - 1 - first_rev)
    qq, cc, dd, key = qq[keep], cc[keep], dd[keep], key[keep]

    tp = np.asarray(L.tp, np.int64)
    cnt = tp[cc + 1] - tp[cc]
    pos = _ragged(tp[cc], cnt)
    owner_flat = np.concatenate(owners) if len(owners) else np.zeros(0, np.int64)
    tp_ob = np.asarray(L.bs, np.int32)[owner_flat] if len(owner_flat) else np.zeros(0, np.int32)
    tq = np.repeat(qq, cnt)
    to = owner_flat[pos]
    tv = np.asarray(L.tK, np.uint64)[pos] * np.repeat(dd, cnt).astype(np.uint64)
    order = np.lexsort((to, tq))
    tq, to, tv = tq[order], to[order], tv[order]
    if len(tq):
        starts = np.concatenate(([0], np.nonzero((np.diff(tq) != 0) | (np.diff(to) != 0))[0] + 1))
        gq, go = tq[starts], to[starts]
        gd = np.add.reduceat(tv, starts)
    else:
        gq = go = np.zeros(0, np.int64); gd = np.zeros(0, np.uint64)
    nz = gd != 0
    gq, go, gd = gq[nz], go[nz], gd[nz]
    probe = gq * ns + go
    if len(key):
        at = np.minimum(np.searchsorted(key, probe), len(key) - 1)
        od = np.where(key[at] == probe, dd[at], 0)
    else:
        od = np.zeros(len(gq), np.int64)
    ch = od != 0
    uptr = np.concatenate(([0], np.cumsum(np.bincount(gq[~ch], minlength=nr)))).astype(np.int32)
    cptr = np.concatenate(([0], np.cumsum(np.bincount(gq[ch], minlength=nr)))).astype(np.int32)
    uowner, udelta = go[~ch], gd[~ch]
    cowner, cdelta, codv = go[ch], gd[ch], od[ch]
    bs = np.asarray(L.bs, np.int32)
    nown = int((bs >= 0).sum())
    uob = bs[uowner] if len(uowner) else np.zeros(0, np.int32)
    cob = bs[cowner] if len(cowner) else np.zeros(0, np.int32)
    ru_mask = np.zeros(max(nr, 1), np.uint64)
    if nown <= 64 and len(uob):
        np.bitwise_or.at(ru_mask, gq[~ch], np.uint64(1) << uob.astype(np.uint64))
    ob_dtype = np.uint16 if int(bs.max(initial=0)) < 65535 else np.int32
    nonempty = lambda a, dt: np.asarray(a, dt) if len(a) else np.zeros(1, dt)
    return (np.ascontiguousarray(L.suC, np.uint64),
            bs,
            nonempty(op_partner, idx_dtype),
            gc_one,
            nonempty(tp_ob, ob_dtype),
            uptr, nonempty(uowner, idx_dtype), nonempty(uob, ob_dtype), nonempty(udelta, np.uint64), ru_mask,
            cptr, nonempty(cowner, idx_dtype), nonempty(cob, ob_dtype), nonempty(cdelta, np.uint64), nonempty(codv, np.int32))


@nb.njit
def _pack_into_ser(X, SID, CNT, N):
    n, ns = X.shape
    C = SID.shape[1]
    mx = 0
    for i in range(n):
        k = 0
        for s in range(ns):
            v = X[i, s]
            if v > 0:
                if k < C:
                    SID[i, k] = s
                    CNT[i, k] = v
                k += 1
        N[i] = k
        if k > mx:
            mx = k
    return mx


@nb.njit(parallel=True)
def _pack_into_par(X, SID, CNT, N):
    n, ns = X.shape
    C = SID.shape[1]
    over = np.zeros(n, np.int32)
    for i in nb.prange(n):
        k = 0
        for s in range(ns):
            v = X[i, s]
            if v > 0:
                if k < C:
                    SID[i, k] = s
                    CNT[i, k] = v
                k += 1
        N[i] = k
        if k > C:
            over[i] = k
    return int(over.max()) if n > 0 else 0


def _pack_into_nb(X, SID, CNT, N):
    if X.size >= 1_000_000:
        return _pack_into_par(X, SID, CNT, N)
    return _pack_into_ser(X, SID, CNT, N)


@nb.njit
def _unpack_ser(SID, CNT, N, ns):
    n = N.shape[0]
    X = np.zeros((n, ns), np.int32)
    for i in range(n):
        k = N[i]
        for s in range(k):
            X[i, SID[i, s]] = CNT[i, s]
    return X


@nb.njit(parallel=True)
def _unpack_par(SID, CNT, N, ns):
    n = N.shape[0]
    X = np.zeros((n, ns), np.int32)
    for i in nb.prange(n):
        k = N[i]
        for s in range(k):
            X[i, SID[i, s]] = CNT[i, s]
    return X


def _unpack_nb(SID, CNT, N, ns):
    if N.shape[0] * ns >= 1_000_000:
        return _unpack_par(SID, CNT, N, ns)
    return _unpack_ser(SID, CNT, N, ns)


def _bit_rows(B, nbits):
    """The set bit positions of every row of a (rows, words) uint64 bitmap, each ascending (bit b of word w is
    position 64 w + b, as the kernels read them)."""
    b = np.ascontiguousarray(B, dtype="<u8")
    bits = np.unpackbits(b.view(np.uint8).reshape(b.shape[0], -1), axis=1, bitorder="little")[:, :nbits]
    r, c = np.nonzero(bits)
    return np.split(c.astype(np.int64), np.searchsorted(r, np.arange(1, b.shape[0])))


def _ragged(starts, counts):
    """Concatenated ranges starts[k] .. starts[k] + counts[k] - 1."""
    counts = np.asarray(counts, np.int64)
    tot = int(counts.sum())
    if tot == 0:
        return np.zeros(0, np.int64)
    off = np.repeat(np.cumsum(counts) - counts, counts)
    return np.repeat(np.asarray(starts, np.int64), counts) + (np.arange(tot, dtype=np.int64) - off)


def _reaction_partner_deltas(model, L):
    """Pre-aggregate phase-2 partner updates by fired reaction.

    For reaction q and each affected owner o, B[o] changes by
    sum_c K_pair[o,c] * dv_q[c].  The value is stored modulo 2^64,
    matching the kernel's uint64 arithmetic exactly.

    Built with numpy (bit positions from the partner bitmaps, then one sort and segmented sum); the result is that of
    the first, per-bit Python version, entry for entry (tests/test_engines_cpu.py keeps it as the reference).
    """
    ns, nr = model.ns, model.nr
    owners = _bit_rows(L.PRTB, ns)
    if not np.array_equal(np.array([len(r) for r in owners]), np.diff(np.asarray(L.tp, np.int64))):
        raise RuntimeError("partner table/layout mismatch")
    partners = _bit_rows(L.OWNB, ns)
    if not np.array_equal(np.array([len(r) for r in partners]), np.diff(np.asarray(L.op, np.int64))):
        raise RuntimeError("owner table/layout mismatch")

    idx_dtype = np.uint16 if ns <= np.iinfo(np.uint16).max else np.int32
    op_partner = np.concatenate(partners) if len(partners) else np.zeros(0, np.int64)

    # groups with exactly one reaction: unimolecular, homodimer and every partner's reactions of species c
    op, prs = np.asarray(L.op, np.int64), np.asarray(L.prs, np.int64)
    nsu, nsh = np.diff(np.asarray(L.su_ptr, np.int64)), np.diff(np.asarray(L.sh_ptr, np.int64))
    per_k = np.diff(prs)
    cum = np.concatenate(([0], np.cumsum(per_k)))
    npair = cum[op[1:]] - cum[op[:-1]]
    gc_one = np.full(ns, -1, np.int32)
    for c in np.nonzero(nsu + nsh + npair == 1)[0]:
        c = int(c)
        if nsu[c]:
            gc_one[c] = int(L.su_q[L.su_ptr[c]])
        elif nsh[c]:
            gc_one[c] = int(L.sh_q[L.sh_ptr[c]])
        else:
            k = int(op[c] + np.nonzero(per_k[op[c]:op[c + 1]])[0][0])
            gc_one[c] = int(L.rq[prs[k]])

    # net change of each species per reaction; a species listed twice keeps its last entry (as a dict would)
    sp = np.asarray(model.sp, np.int64)
    qq = np.repeat(np.arange(nr, dtype=np.int64), np.diff(sp))
    cc = np.asarray(model.si[:sp[-1]], np.int64)
    dd = np.asarray(model.sv[:sp[-1]], np.int64)
    key = qq * ns + cc
    _, first_rev = np.unique(key[::-1], return_index=True)
    keep = np.sort(len(key) - 1 - first_rev)
    qq, cc, dd, key = qq[keep], cc[keep], dd[keep], key[keep]

    # every (reaction, changed species c, owner of c) term: K_pair[o, c] * dv_q[c], modulo 2^64
    tp = np.asarray(L.tp, np.int64)
    cnt = tp[cc + 1] - tp[cc]
    pos = _ragged(tp[cc], cnt)
    owner_flat = np.concatenate(owners) if len(owners) else np.zeros(0, np.int64)
    tq = np.repeat(qq, cnt)
    to = owner_flat[pos]
    tv = np.asarray(L.tK, np.uint64)[pos] * np.repeat(dd, cnt).astype(np.uint64)    # wraps modulo 2^64
    order = np.lexsort((to, tq))
    tq, to, tv = tq[order], to[order], tv[order]
    if len(tq):
        starts = np.concatenate(([0], np.nonzero((np.diff(tq) != 0) | (np.diff(to) != 0))[0] + 1))
        gq, go = tq[starts], to[starts]
        gd = np.add.reduceat(tv, starts)                                             # wraps modulo 2^64
    else:
        gq = go = np.zeros(0, np.int64); gd = np.zeros(0, np.uint64)
    nz = gd != 0
    gq, go, gd = gq[nz], go[nz], gd[nz]
    # the owner's own change in that reaction (0 if it does not change)
    probe = gq * ns + go
    if len(key):
        at = np.minimum(np.searchsorted(key, probe), len(key) - 1)
        od = np.where(key[at] == probe, dd[at], 0)
    else:
        od = np.zeros(len(gq), np.int64)
    ch = od != 0
    uptr = np.concatenate(([0], np.cumsum(np.bincount(gq[~ch], minlength=nr)))).astype(np.int32)
    cptr = np.concatenate(([0], np.cumsum(np.bincount(gq[ch], minlength=nr)))).astype(np.int32)
    uowner, udelta = go[~ch], gd[~ch]
    cowner, cdelta, codv = go[ch], gd[ch], od[ch]
    nonempty = lambda a, dt: np.asarray(a, dt) if len(a) else np.zeros(1, dt)
    return (nonempty(op_partner, idx_dtype), gc_one,
            uptr, nonempty(uowner, idx_dtype), nonempty(udelta, np.uint64),
            cptr, nonempty(cowner, idx_dtype), nonempty(cdelta, np.uint64), nonempty(codv, np.int32))


class Common5:
    def _setup(self, model, C, layout="rows", unsigned=False, sort=False):
        self.layout, self.tr = layout, set(layout_arrays(layout))
        self.unsigned, self.sort = bool(unsigned), bool(sort)
        self.m = model
        self.L = Layout3(model, 6)
        blk = 1 << BLK
        self.C = max(blk, ((int(C) + blk - 1) // blk) * blk)
        self.slot_dtype = slot_dtype_for(self.C)
        self.invs = F(2.0 ** -model.scale_bits)
        L = self.L
        direct = _reaction_partner_deltas(model, L)
        # Compact's new direct phase-2 tables supersede Layout3's reverse
        # partner bitmap/rank tables (tp..pw_r).  Do not upload six dead
        # arrays to the device or carry their pointers through every launch.
        base = L.static()[:-2]                 # tree offsets are unused here
        base = base[:17] + base[23:]
        self._static = (tuple(np.ascontiguousarray(a) for a in base) +
                        tuple(np.ascontiguousarray(a) for a in direct))
        m = model
        tables = (m.FT, m.ft_off, m.ft_len, m.ft_obs, m.ft_len2, m.ft_obs2) if getattr(m, "has_functions", False) else (
            np.zeros(1, np.uint64), np.zeros(1, np.int64), np.zeros(1, np.int32), np.full(1, -1, np.int32),
            np.zeros(1, np.int32), np.full(1, -1, np.int32))
        if _THIN_FN:
            ft_p = getattr(m, "FT_P", None)
            if ft_p is None:
                ft_p = np.zeros_like(tables[0], dtype=np.uint64)
            tables = (tables[0], ft_p) + tables[1:]
        self._extra = tuple(np.ascontiguousarray(a) for a in (L.so_ptr, L.so_idx, L.so_w, L.ggrp, L.gp_ptr, L.gp_idx,
                                                              L.grp_fn, L.grp_K, L.sf_ptr, L.sf_idx) + tables)   # observables, groups, function tables
        self.fsrc = fval_source(model, det=True) if getattr(model, "has_functions", False) else ""
        self._extra = self._extra + (self._rnet(),)       # per reaction: does it move a rate-read observable, net
        self._scal = (L.ns, L.nwords, L.nz, L.ngen, L.Zc, self.C)
        self.nobs, self.ngrp = L.nobs, L.ngrp
        self.fscale = float(getattr(model, "fscale", 1.0))

    NETOBS = True      # False: rnet all ones, every event re-evaluates the factors it may touch (for identity checks)

    def _rnet(self):
        """rnet[j] = 1 if reaction j changes, net over all its species, some observable a rate expression reads; 0 if
        every such observable ends the event where it started (a molecule moved between two species that weigh the
        same in each observable, e.g. the stages of a chain inside one observable). walk5's phase 3 re-evaluates the
        rate expressions only when rnet[j] != 0: factor() reads only the observables (and constants), so for
        rnet[j] == 0 it would return the factors FKS already holds - the trajectory is the same by construction.
        All ones for a model without functions (the loop is compiled out there) or with NETOBS False."""
        L = self.L
        nr = int(self.m.nr)
        out = np.ones(max(nr, 1), np.int32)
        if not (self.fsrc and L.nobs > 0 and self.NETOBS) or nr == 0:
            return out
        st = dict(zip(_STATIC_NAMES, self._static))
        sp, si, sv = (np.asarray(st[k]).astype(np.int64) for k in ("sp", "si", "sv"))
        so_ptr, so_idx, so_w = (np.asarray(a).astype(np.int64) for a in (L.so_ptr, L.so_idx, L.so_w))
        q = np.arange(sp[0], sp[nr])                             # every (reaction, species, change) entry
        rq = np.repeat(np.arange(nr), np.diff(sp[:nr + 1]))      # its reaction
        c = si[q]
        no = so_ptr[c + 1] - so_ptr[c]                          # observables each entry's species counts in
        if no.sum() == 0:
            out[:] = 0
            return out
        tot = int(no.sum())
        start = np.repeat(so_ptr[c], no)
        off = np.arange(tot) - np.repeat(np.cumsum(no) - no, no)
        e = start + off                                          # the observable entries, entry by entry
        key = np.repeat(rq, no) * np.int64(max(L.nobs, 1)) + so_idx[e]
        val = so_w[e] * np.repeat(sv[q], no)                     # the change phase 1 makes to OBS
        order = np.argsort(key, kind="stable")
        key, val = key[order], val[order]
        first = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
        net = np.add.reduceat(val, first)                        # net change of each (reaction, observable)
        moved = key[first][net != 0] // np.int64(max(L.nobs, 1))
        out[:] = 0
        out[np.unique(moved)] = 1
        return out

    def bytes_per_walker(self):
        L = self.L
        return (self.C * (8 + 16 + 4) + (self.C >> BLK) * 8 + L.ns * np.dtype(self.slot_dtype).itemsize
                + (L.nwords + L.nsw) * 8 + max(L.ngen, 1) * 8 + max(L.nobs, 1) * 8 + max(L.ngrp, 1) * 16 + 8 + 4 + 8 + 8 + 8
                + (max(L.ngrp, 1) * 8 if _THIN_FN else 0) + (8 if _THIN_NULLS else 0))

    def pack(self, X, rows=None):
        """Dense counts (distinct rows) -> slot tables (species ids, counts, number of slots), one walker per entry of `rows`."""
        C = self.C
        X = np.ascontiguousarray(X)
        m = len(X)
        sid_dt = getattr(self, "sid_dtype", np.int32)
        if (m * X.shape[1] >= 16384 and X.dtype in (np.int32, np.int64)
                and os.environ.get("EZG_COMPACT_NUMBA_PACK", "1") != "0"):
            SID = np.zeros((m, C), sid_dt)
            CNT = np.zeros((m, C), np.int32)
            N = np.empty(m, np.int32)
            over = _pack_into_nb(X, SID, CNT, N)
            if over > C:
                raise CapacityError("a starting state has %d species present; capacity is %d" % (over, C))
        else:
            rr, cc = np.nonzero(X > 0)
            cnt = np.bincount(rr, minlength=m)
            if cnt.max(initial=0) > C:
                raise CapacityError("a starting state has %d species present; capacity is %d" % (cnt.max(), C))
            start = np.concatenate(([0], np.cumsum(cnt)[:-1]))
            pos = np.arange(len(rr)) - start[rr]
            SID = np.zeros((m, C), sid_dt); CNT = np.zeros((m, C), np.int32)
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
        if (n * self.L.ns >= 16384 and SID.dtype in (np.int32, np.uint16) and CNT.dtype == np.int32
                and N.dtype == np.int32 and os.environ.get("EZG_COMPACT_NUMBA_PACK", "1") != "0"):
            return _unpack_nb(np.ascontiguousarray(SID), np.ascontiguousarray(CNT), np.ascontiguousarray(N), int(self.L.ns))
        X = np.zeros((n, self.L.ns), np.int32)
        mask = np.arange(SID.shape[1])[None, :] < N[:, None]
        rr, ss = np.nonzero(mask)
        X[rr, SID[rr, ss]] = CNT[rr, ss]
        return X


class CpuEngine5(Common5):
    def __init__(self, model, C, unsigned=True, sort=False):
        """unsigned: unsigned array indices (identical results, faster on the CPU); sort: slots in order of copy
        number at each hand-over (see the module's docstring). The CPU keeps the walker-major layout."""
        self._setup(model, C, "rows", unsigned, sort)
        self._init, self._walk = cpu_kernels5(self.fsrc, (), self.unsigned)

    def alloc(self, SID, BX, SLOT, N):
        L, C = self.L, self.C; n = len(N)
        G = np.zeros((n, C), np.uint64); S1 = np.zeros((n, C >> BLK), np.uint64)
        P = np.zeros((n, L.nwords + L.nsw), np.uint64); GEN = np.zeros((n, max(L.ngen, 1)), np.uint64)
        OBS = np.zeros((n, max(L.nobs, 1)), np.int64); FKS = np.zeros((n, 2 * max(L.ngrp, 1)), np.uint64)
        TOT = np.zeros(n, np.uint64)
        if _THIN_FN:
            FKP = np.zeros((n, max(L.ngrp, 1)), np.uint64)
            self._init(G, BX, SID, S1, SLOT, P, GEN, OBS, FKS, FKP, TOT, N, *self._scal, *self._static, self.nobs, self.ngrp, self.fscale, *self._extra)
            return G, S1, P, GEN, TOT, OBS, FKS, FKP
        self._init(G, BX, SID, S1, SLOT, P, GEN, OBS, FKS, TOT, N, *self._scal, *self._static, self.nobs, self.ngrp, self.fscale, *self._extra)
        return G, S1, P, GEN, TOT, OBS, FKS

    def walk(self, st, S, EV, MX, tau, CNT, count, NUL=None):
        L = self.L
        if _THIN_FN:
            G, BX, SID, S1, SLOT, P, GEN, TOT, N, OBS, FKS, FKP = st
            if NUL is None:
                NUL = np.zeros(len(N), np.int64)
            with parallel_chunks(len(N)):
                self._walk(G, BX, SID, S1, SLOT, P, GEN, OBS, FKS, FKP, TOT, N, S, EV, NUL, MX, tau, CNT, int(count),
                           L.ns, L.nwords, L.nz, L.ngen, L.Zc, self.C, self.invs, *self._static, self.nobs, self.ngrp, self.fscale,
                           *self._extra)
            return
        G, BX, SID, S1, SLOT, P, GEN, TOT, N, OBS, FKS = st
        if _THIN_NULLS:
            if NUL is None:
                NUL = np.zeros(len(N), np.int64)
            with parallel_chunks(len(N)):
                self._walk(G, BX, SID, S1, SLOT, P, GEN, OBS, FKS, TOT, N, S, EV, NUL, MX, tau, CNT, int(count),
                           L.ns, L.nwords, L.nz, L.ngen, L.Zc, self.C, self.invs, *self._static, self.nobs, self.ngrp, self.fscale,
                           *self._extra)
            return
        with parallel_chunks(len(N)):
            self._walk(G, BX, SID, S1, SLOT, P, GEN, OBS, FKS, TOT, N, S, EV, MX, tau, CNT, int(count),
                       L.ns, L.nwords, L.nz, L.ngen, L.Zc, self.C, self.invs, *self._static, self.nobs, self.ngrp, self.fscale,
                       *self._extra)

    def state(self, X, rows=None):
        SID, CNT, N = self.pack(X, rows)
        return self.state_slots(SID, CNT, N)

    def state_slots(self, SID, CNT, N):
        SID = np.ascontiguousarray(SID, dtype=np.int32).copy(); N = np.ascontiguousarray(N, dtype=np.int32).copy()
        if self.sort:
            SID, CNT = sort_slots(SID, np.ascontiguousarray(CNT, dtype=np.int32), N)
        BX = self._bx(CNT)
        SLOT = np.empty((len(N), self.L.ns), self.slot_dtype)
        if _THIN_FN:
            G, S1, P, GEN, TOT, OBS, FKS, FKP = self.alloc(SID, BX, SLOT, N)
            return [G, BX, SID, S1, SLOT, P, GEN, TOT, N, OBS, FKS, FKP]
        G, S1, P, GEN, TOT, OBS, FKS = self.alloc(SID, BX, SLOT, N)
        return [G, BX, SID, S1, SLOT, P, GEN, TOT, N, OBS, FKS]

    def consistent(self, st):
        """Everything the kernel maintains against a rebuild from the slot counts alone."""
        if _THIN_FN:
            G, BX, SID, S1, SLOT, P, GEN, TOT, N, OBS, FKS, FKP = st
        else:
            G, BX, SID, S1, SLOT, P, GEN, TOT, N, OBS, FKS = st
        C = self.C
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
        if _THIN_FN:
            G2, S12, P2, GEN2, TOT2, OBS2, FKS2, FKP2 = self.alloc(SID2, BX2, SLOT.copy(), N.copy())
            return bool((G == G2).all() and (S1 == S12).all() and (P == P2).all() and (GEN == GEN2).all()
                        and (OBS == OBS2).all() and (FKS == FKS2).all() and (FKP == FKP2).all()
                        and (BX[:, 0::2][mask] == BX2[:, 0::2][mask]).all() and (TOT == TOT2).all())
        G2, S12, P2, GEN2, TOT2, OBS2, FKS2 = self.alloc(SID2, BX2, SLOT.copy(), N.copy())
        return bool((G == G2).all() and (S1 == S12).all() and (P == P2).all() and (GEN == GEN2).all() and (OBS == OBS2).all() and (FKS == FKS2).all()
                    and (BX[:, 0::2][mask] == BX2[:, 0::2][mask]).all() and (TOT == TOT2).all())

    def segment(self, X, seed, tau, chunks=1, count=False, rows=None, dense_out=True, seeds=None):
        """Run every row of X (n, ns) for time tau; returns the dict ezgillespz.make_engine describes (check out["flag"]).
        seed picks the random numbers of every walker: the same seed, X and tau give the same walkers. In a loop of
        segments use a new seed for each call (seed + step): reusing one replays the same numbers every step and
        gives the wrong law, with no error (audit 1 Dec A4). seeds: the per-walker seed vector itself (seed_vector)."""
        _inputs.segment_args(X, self.m.ns, tau, chunks)
        SID, CNT, N = self.pack(X, rows)
        o = self.segment_slots(SID, CNT, N, seed, tau, chunks, count, check=True, seeds=seeds)
        o["X"] = self.unpack(o["SID"], o["CNT"], o["N"]) if (dense_out and o["flag"] is None) else None
        return o

    def segment_slots(self, SID, CNT, N, seed, tau, chunks=1, count=False, check=False, seeds=None):
        """One segment from slot tables (species ids, counts, slots used). Returns the same tables afterwards.
        check=True also verifies the kernel's stored state against a rebuild (for tests)."""
        _inputs.segment_args(None, self.m.ns, tau, chunks)
        m = self.m
        t0 = time.perf_counter()
        st = self.state_slots(SID, CNT, N)
        t_init = time.perf_counter() - t0
        n = len(st[8])
        S = seed_vector(n, seed, seeds); EV = np.zeros(n, np.int64); MX = np.zeros(n, np.uint64)
        NUL = np.zeros(n, np.int64) if _THIN_NULLS else None
        CN = np.zeros((n, m.nr) if count else (1, 1), np.int32)
        t0 = time.perf_counter()
        for _ in range(chunks):
            self.walk(st, S, EV, MX, tau / chunks, CN, count, NUL=NUL)
        dt = time.perf_counter() - t0
        _count_wraps(st[1], st[8], EV)
        flag = flag_of(EV)
        out = {"SID": st[2], "CNT": st[1][:, 1::2].astype(np.int32), "N": st[8], "events": EV, "max_total": MX,
               "counts": CN, "seconds": dt, "init_seconds": t_init, "flag": flag,
               "present_max": int(st[8].max()) if n else 0, "consistent": (self.consistent(st) if flag is None else False) if check else None}
        if _THIN_NULLS:
            out["nulls"] = NUL
        return out


class GpuEngine5(Common5):
    """Compact kernel on a GPU (CUDA or Metal; see ezgillespz._backend).

    On CUDA (and non-direct fallback), device functions come from build5 -- source-rewritten for the layout, unsigned
    indices and slot sorting exactly as the CPU engine does -- compiled by Numba CUDA.
    On Apple Metal, direct MSL codegen (_metal_compact) adds owner-indexed B / obmap, fused k_init, and SLC tiling.
    """

    def __init__(self, model, C, tpb=128, layout="auto", unsigned=None, sort=False, backend=None,
                 reuse_workspace=False, blk=BLK, b_mode="auto", fuse=True, gpu_sort=False, wave=0):
        """layout: item-major GPU layout ("auto" chooses the measured fast exact layout; on Metal the direct MSL
        engine's own choice); unsigned: unsigned array indices; sort: optional slot reordering at hand-over;
        reuse_workspace: keep the device scratch set between segments (see below); blk, b_mode, fuse, gpu_sort:
        Metal direct MSL options (gpu_sort: opt-in GPU walker sort on Metal, bit-exact). See the module's docstring.
        wave (CUDA): 0 launches every walker at once (as before); an integer w > 0 runs a segment of n > w walkers as
        consecutive waves of w walkers, each a full segment (all chunks) on its slice of the slot tables and of the
        seed vector, so every walker is the same walker bit for bit - only the speed changes (a wave's state can stay
        in L2); "auto" times short throwaway segments of one launch and each of WAVE_ARMS below n on the caller's own
        walkers, once per walker count, and keeps a wave only if it beats one launch by WAVE_PILOT_MARGIN (the pick:
        out["wave"], self.wave_picks). The direct Metal engine tiles on its own and ignores wave."""
        if isinstance(wave, str):
            if wave != "auto":
                raise ValueError(f"wave must be 0, a whole number of walkers or 'auto', got {wave!r}")
        elif isinstance(wave, bool) or int(wave) != wave or int(wave) < 0:
            raise ValueError(f"wave must be 0, a whole number of walkers or 'auto', got {wave!r}")
        self.wave = wave if isinstance(wave, str) else int(wave)
        self.wave_picks = {}
        from ._backend import GpuKernelSpec, KernelSpec, get_backend
        self.backend = backend or get_backend("auto")
        if self.backend is None:
            from ._backend import no_gpu_error
            raise no_gpu_error()
        is_metal = getattr(self.backend, "name", "") == "metal"
        if not isinstance(b_mode, str) or b_mode not in ("auto", "slot", "own_always", "own_mask", "own_present"):
            raise ValueError(
                f"b_mode must be one of 'auto', 'slot', 'own_always', 'own_mask', 'own_present', got {b_mode!r}"
            )
        if isinstance(blk, bool) or int(blk) != blk or int(blk) < 1:
            raise ValueError(f"blk must be a whole number >= 1, got {blk!r}")
        self.gpu_sort = bool(gpu_sort)
        if self.gpu_sort and not is_metal:
            warnings.warn(
                "gpu_sort only takes effect on Metal direct compact engines; ignoring on this backend",
                UserWarning,
                stacklevel=2,
            )
        self.fuse = bool(fuse)
        is_cuda = getattr(self.backend, "name", "") == "cuda"
        if unsigned is None:                # CUDA: by network size (species_kernel.auto_unsigned); MSL: no negative-index handling
            from .species_kernel import auto_unsigned
            unsigned = auto_unsigned(model, "cuda" if is_cuda else "")
        init_layout = layout
        if isinstance(layout, str) and layout == "auto":
            # docs/RESULTS.md §12 (CUDA, RTX 5060): core dominates with small/medium slot tables, while scan wins once
            # many species are present. Both are trajectory-identical. Not measured under Metal: rows there (the
            # direct MSL engine picks its own layout below from layout == "auto").
            bsz = 1 << BLK
            slots = max(bsz, ((int(C) + bsz - 1) // bsz) * bsz)
            init_layout = ("core" if slots <= AUTO_CORE_SLOTS else "scan") if is_cuda else "rows"
        self._setup(model, C, init_layout, unsigned, sort)
        self.tpb = tpb
        L, Ccap = self.L, self.C
        self.blk = int(blk) if is_metal else BLK
        self.sid_dtype = (np.uint16 if (is_metal and L.ns < 65535 and os.environ.get("EZG_METAL_SID16", "1") != "0")
                          else np.int32)
        self._direct_metal = False

        use_direct_metal = (
            is_metal and ("_SOURCE" not in globals())
            and os.environ.get("EZG_METAL_COMPACT_DIRECT", "1").strip() != "0"
        )
        if use_direct_metal:
            self._direct_metal = True
            if self.blk != BLK:
                bsize = 1 << self.blk
                self.C = max(bsize, ((int(C) + bsize - 1) // bsize) * bsize)
                Ccap = self.C
                self.slot_dtype = slot_dtype_for(self.C)
            if "BX" in self.tr:
                self.tr = (self.tr - {"BX"}) | {"B", "X"}
            n_owners = int((np.diff(L.op) > 0).sum())
            self.nown = max(1, n_owners)
            base = L.static()[:-2]
            base = base[:19] + base[23:]
            direct = _metal_partner_deltas(model, L)
            self._metal_static = tuple(np.ascontiguousarray(a) for a in base) + tuple(np.ascontiguousarray(a) for a in direct)
            uptr = direct[5]
            max_ru = int(np.diff(uptr).max()) if len(uptr) > 1 else 0
            eff_b_mode = b_mode
            if eff_b_mode == "auto":
                if n_owners == 0:
                    eff_b_mode = "slot"
                elif max_ru <= 4:
                    eff_b_mode = "own_always"
                elif n_owners <= 64:
                    eff_b_mode = "own_mask"
                else:
                    eff_b_mode = "own_present"
            self.b_mode = eff_b_mode
            if layout == "auto":
                env_lay = os.environ.get("EZG_METAL_COMPACT_LAYOUT", "auto").strip().lower()
                if env_lay == "rows":
                    self.layout, self.tr = "rows", set()
                elif env_lay == "scan":
                    self.layout, self.tr = "scan", set(LAYOUTS["scan"])
                elif env_lay == "p":
                    self.layout, self.tr = ("P",), {"P"} if L.n_pairs > 0 else set()
                elif env_lay == "p_slot":
                    auto_tr = ("P", "SLOT") if L.n_pairs > 0 else ("SLOT",)
                    self.layout, self.tr = auto_tr, set(auto_tr)
                elif env_lay == "s1_p_slot":
                    auto_tr = ("S1", "P", "SLOT") if L.n_pairs > 0 else ("S1", "SLOT")
                    self.layout, self.tr = auto_tr, set(auto_tr)
                else:
                    if self.C <= (1 << self.blk):
                        self.layout, self.tr = "rows", set()
                    elif self.C >= 2048:
                        auto_tr = ("S1", "G", "P", "SLOT") if self.nown <= 8 else ("S1", "G", "B", "P", "SLOT")
                        self.layout, self.tr = auto_tr, set(auto_tr)
                    elif L.ns >= 2048:
                        if L.n_pairs > 0 and self.nown > 8:
                            auto_tr = ("S1", "B", "P", "SLOT")
                        elif L.n_pairs > 0:
                            auto_tr = ("S1", "P", "SLOT")
                        else:
                            auto_tr = ("S1", "SLOT")
                        self.layout, self.tr = auto_tr, set(auto_tr)
                    elif self.C >= 512:
                        self.layout, self.tr = "scan", set(LAYOUTS["scan"])
                    elif L.n_pairs > 0:
                        self.layout, self.tr = ("P",), {"P"}
                    else:
                        self.layout, self.tr = "rows", set()
            env_p2 = os.environ.get("EZG_METAL_COMPACT_P2", "").strip().lower()
            if env_p2:
                p2_mode = env_p2
            elif self.b_mode == "own_present" and L.n_pairs > 0 and self.nown <= 256:
                p2_mode = "own_obmap"
            else:
                p2_mode = self.b_mode
            self.b_own = p2_mode in ("own_always", "own_mask", "own_mask_mw", "own_present", "own_bitmap", "own_obmap")
            self.b_always = (p2_mode == "own_always")
            self.opmask = (p2_mode == "own_mask") and (self.nown <= 64)
            b_width = self.nown if self.b_own else Ccap
            self._w_G = ((Ccap + 3) // 4) * 4 if "G" not in self.tr else Ccap
            self._w_B = (((b_width + 15) // 16) * 16 if (b_width > 8 and "B" not in self.tr) else b_width)
            nb_blk = Ccap >> self.blk
            self._w_S1 = (((nb_blk + 3) // 4) * 4 if ("S1" not in self.tr and nb_blk > 1) else nb_blk)
            slot_al = 16 // np.dtype(self.slot_dtype).itemsize
            self._w_SLOT = (((L.ns + slot_al - 1) // slot_al) * slot_al if "SLOT" not in self.tr else L.ns)
            self._w_P = L.nwords + L.nsw
            # Temporarily expose Metal static tables to build_metal_compact_pair
            saved_static = self._static
            self._static = self._metal_static
            try:
                from ._metal_compact import build_metal_compact_pair
                self._kernels = build_metal_compact_pair(
                    self.backend, self, _METAL_STATIC_NAMES, _EXTRA_NAMES, CLOCK, NLOG_C, NLOG_N, p2_mode
                )
            finally:
                self._static = saved_static
            self.reuse_workspace = bool(reuse_workspace)
            self._workspace = None
            return

        jit = self.backend.device_function
        # build5 applies `jit` itself: pass the plain functions (its own stub evaluator covers a model
        # without functional rates, exactly as on the CPU and CUDA paths)
        if self.backend.name == "metal":                # float32 kernels; the Metal translator keeps math.*
            self.fsrc = fval_source(model, det=False) if self.fsrc else ""
            fval = make_fval(self.fsrc) if self.fsrc else None
        else:
            fval = make_fval(self.fsrc, jit, self.backend.name) if self.fsrc else None
        # the same source rewrite the CPU and CUDA paths use for the layout and unsigned indices
        variant = (tuple(sorted(self.tr)), self.unsigned)
        build = _build5_variant(*variant)
        if self.tr or self.unsigned:
            # A rewritten kernel exists only in the exec'd namespace, so a backend that transpiles the source
            # (Metal) needs it handed over.  Attach it to each device function as build5 creates it.
            import ast as _ast
            tree = _ast.parse(variant_source(*variant))

            def jit_source(f, _tree=tree, _jit=jit):
                if not getattr(f, "__ezg_src__", None):
                    node = next((n for n in _ast.walk(_tree) if isinstance(n, _ast.FunctionDef)
                                 and n.name == f.__name__), None)
                    if node is not None:
                        f.__ezg_src__ = _ast.unparse(node) + "\n"
                return _jit(f)
        else:
            jit_source = jit
        native_popc, native_mulhi = getattr(self.backend, "integer_intrinsics", lambda: (None, None))()
        native_clz = getattr(self.backend, "clz_intrinsic", lambda: None)()
        init5, walk5 = build(jit_source, native_popc or jit(_popc), fval, native_mulhi, native_clz)
        self._counts = _slot_counts() if is_cuda else None

        names = _STATIC_NAMES
        extra = list(zip(_EXTRA_NAMES, self._extra))
        if self.fsrc:                       # the function table holds fixed-point integers
            extra = [(nm, a.astype(np.uint64) if nm in ("FT", "FT_P") else a) for nm, a in extra]
        tables = list(zip(names, self._static)) + extra
        all_scalars = {"ns": np.int64, "nwords": np.int64, "nz": np.int64, "ngen": np.int64,
                       "Zc": np.uint64, "C": np.int64, "invs": np.float32, "tau": np.float64,
                       "do_count": np.int64, "nobs": np.int64, "ngrp": np.int64, "fscale": np.float64}
        gbl = dict(globals())
        # whether the model has functional rate laws: a compile-time constant the transpiler prunes on
        constants = {"HASFN": bool(self.fsrc)}

        def taken(fn):
            code = getattr(fn, "py_func", getattr(fn, "fn", fn)).__code__   # real CUDA: .py_func; simulator and Metal: .fn
            return {nm: all_scalars[nm] for nm in code.co_varnames[:code.co_argcount] if nm in all_scalars}

        def arrays(items):
            # a transposed array's row stride is the walker count, which is only known per run
            k = {"G": Ccap, "BX": 2 * Ccap, "SID": Ccap, "S1": Ccap >> BLK, "SLOT": L.ns,
                 "P": L.nwords + L.nsw, "GEN": max(L.ngen, 1), "OBS": max(L.nobs, 1),
                 "FKS": 2 * max(L.ngrp, 1), "FKP": max(L.ngrp, 1),
                 "TOT": 1, "N": 1, "S": 1, "EV": 1, "NUL": 1, "MX": 1, "CNT": max(self.m.nr, 1)}
            d = {"G": np.uint64, "BX": np.uint64, "SID": np.int32, "S1": np.uint64, "SLOT": self.slot_dtype,
                 "P": np.uint64, "GEN": np.uint64, "OBS": np.int64, "FKS": np.uint64, "FKP": np.uint64,
                 "TOT": np.uint64, "N": np.int32, "S": np.uint64, "EV": np.int64, "NUL": np.int64,
                 "MX": np.uint64, "CNT": np.int32}
            return {nm: (d[nm], "nwalkers" if nm in self.tr else k[nm]) for nm in items}

        init_names = ("G", "BX", "SID", "S1", "SLOT", "P", "GEN", "OBS", "FKS", "TOT", "N") + (("FKP",) if _THIN_FN else ())
        walk_names = init_names + ("S", "EV", "MX", "CNT") + (("NUL",) if _THIN_NULLS else ())
        wb_walk = [("set", "S", 0), ("add", "EV", 1), ("max", "MX", 2), ("set", "TOT", 3), ("set", "N", 4)]
        if _THIN_NULLS:
            wb_walk.append(("add", "NUL", 5))
        i_spec = KernelSpec("k_init", init5, scalars=taken(init5), tables=tables,
                            arrays=arrays(init_names), subs={"i": None, "n": "N"},
                            ret="scalar", writeback=[("set", "TOT", 0)], constants=constants,
                            module_globals=gbl, nofma=bool(self.fsrc))
        w_spec = KernelSpec("k_walk", walk5, scalars=taken(walk5), tables=tables, arrays=arrays(walk_names),
                            subs={"i": None, "s": "S", "tot": "TOT", "n": "N"},
                            writeback=wb_walk,
                            constants=constants, module_globals=gbl, nofma=bool(self.fsrc))
        # the code depends on the rate-law source, layout and index type; the tables (the model) are per engine
        self._kernels = self.backend.build(GpuKernelSpec(
            ("compact5", self.fsrc, tuple(sorted(self.tr)), self.unsigned),
            self.backend.finish_spec(i_spec), self.backend.finish_spec(w_spec)))
        # A weighted-ensemble run calls segment_slots() repeatedly with the same walker count, and device
        # allocation is surprisingly visible in that loop.  Opt in with reuse_workspace=True to keep one
        # exact-shape workspace per engine and refill only the host-provided inputs: the retained buffers are
        # a full segment's peak, so a caller that keeps several engines alive (a benchmark sweeping variants,
        # say) can be pushed past the card's memory, where per-segment allocation is never the problem.
        # Exact shape matters for transposed layouts: their row stride is the current walker count.
        self.reuse_workspace = bool(reuse_workspace)
        self._workspace = None

    def release(self):
        """Drop the retained workspace, if any (see reuse_workspace in __init__)."""
        self._workspace = None
        self._metal_scratch = None

    def bytes_per_walker(self):
        if not getattr(self, "_direct_metal", False):
            return super().bytes_per_walker()
        L = self.L
        b_bytes = (self.nown * 8 if self.b_own else self.C * 8) if L.n_pairs > 0 else 0
        sid_bytes = np.dtype(self.sid_dtype).itemsize
        return (self.C * (8 + 4 + sid_bytes) + b_bytes + (self.C >> self.blk) * 8 + L.ns * np.dtype(self.slot_dtype).itemsize
                + ((L.nwords + L.nsw) * 8 if L.n_pairs > 0 else 0) + (L.ngen * 8 if L.ngen > 0 else 0)
                + (L.nobs * 8 if (self.fsrc and L.nobs > 0) else 0) + (L.ngrp * 16 if L.ngrp > 0 else 0) + 8 + 4 + 8 + 8 + 8)

    @staticmethod
    def _copy_into(dst, src):
        src = np.ascontiguousarray(src)
        if hasattr(dst, "copy_to_device"):
            dst.copy_to_device(src)
        else:
            dst.copy_from(src)

    def _choose_tile_n(self, n: int, mean_present: float | None = None) -> int:
        if (not self._direct_metal or "SID" in self.tr or "X" in self.tr
                or not self.fuse or not hasattr(self._kernels, "launch_tiled_segment")):
            return int(n)
        raw = os.environ.get("EZG_COMPACT_TILE", "auto").strip().lower()
        if raw in ("off", "0", "none", "false"):
            return int(n)
        if raw != "auto":
            try:
                tn = max(128, (int(raw) // 128) * 128)
                return min(int(n), tn)
            except ValueError:
                return int(n)
        if n <= 8192:
            return int(n)
        bpw = self.bytes_per_walker()
        total_bytes = n * bpw
        if total_bytes > 1200 * 1024 * 1024:
            return 16384 if (16384 * bpw <= 1200 * 1024 * 1024 and n > 16384) else 8192
        if total_bytes <= 80 * 1024 * 1024:
            return int(n)
        if self.L.ns > 2048 and mean_present is not None and mean_present < 16.0:
            return int(n)
        return 8192

    def _workspace_for(self, n, count, mean_present: float | None = None):
        reuse = self.reuse_workspace and not count
        if not self._direct_metal:
            key = (int(n), bool(count))
            if reuse and self._workspace is not None and self._workspace["key"] == key:
                return self._workspace
            be, m, L, C, tr = self.backend, self.m, self.L, self.C, self.tr

            def shape(name, k):
                return (k, n) if name in tr else (n, k)

            arrays = {
                "SID": be.device_array(shape("SID", C), np.int32),
                "BX": be.device_array(shape("BX", 2 * C), np.uint64),
                "N": be.device_array(n, np.int32),
                "SLOT": be.device_array(shape("SLOT", L.ns), self.slot_dtype),
                "G": be.device_array(shape("G", C), np.uint64),
                "S1": be.device_array(shape("S1", C >> BLK), np.uint64),
                "P": be.device_array(shape("P", L.nwords + L.nsw), np.uint64),
                "GEN": be.device_array(shape("GEN", max(L.ngen, 1)), np.uint64),
                "TOT": be.device_array(n, np.uint64),
                "OBS": be.device_array(shape("OBS", max(L.nobs, 1)), np.int64),
                "FKS": be.device_array(shape("FKS", 2 * max(L.ngrp, 1)), np.uint64),
                "S": be.device_array(n, np.uint64),
                "EV": be.device_array(n, np.int64),
                "MX": be.device_array(n, np.uint64),
                "CNT": be.device_array((n, m.nr) if count else (1, 1), np.int32),
            }
            if _THIN_FN:
                arrays["FKP"] = be.device_array(shape("FKP", max(L.ngrp, 1)), np.uint64)
            if _THIN_NULLS:
                arrays["NUL"] = be.device_array(n, np.int64)
            if self._counts is not None:        # the int32 slot counts that cross the bus (in, then out)
                arrays["CNTI"] = be.device_array((n, C), np.int32)
            ws = {
                "key": key,
                "arrays": arrays,
                "zero_EV": np.zeros(n, np.int64),
                "zero_MX": np.zeros(n, np.uint64),
                "zero_CNT": np.zeros((n, m.nr) if count else (1, 1), np.int32),
            }
            if _THIN_NULLS:
                ws["zero_NUL"] = np.zeros(n, np.int64)
            if reuse:
                self._workspace = ws
            return ws

        tile_n = self._choose_tile_n(n, mean_present=mean_present)
        key = (int(n), int(tile_n), bool(count))
        if reuse and self._workspace is not None and self._workspace["key"] == key:
            return self._workspace
        be, m, L, C, tr = self.backend, self.m, self.L, self.C, self.tr
        scratch = getattr(be, "scratch_array", be.device_array)

        def shape(name, k, rows=n):
            return (k, rows) if name in tr else (rows, k)

        arrays = {
            "SID": be.device_array(shape("SID", C, n), self.sid_dtype),
            "B": scratch(shape("B", self._w_B, tile_n) if L.n_pairs > 0 else (1, 1), np.uint64),
            "X": be.device_array(shape("X", C, n), np.int32),
            "N": be.device_array(n, np.int32),
            "SLOT": scratch(shape("SLOT", self._w_SLOT, tile_n), self.slot_dtype),
            "G": scratch(shape("G", self._w_G, tile_n), np.uint64),
            "S1": scratch(shape("S1", self._w_S1, tile_n), np.uint64),
            "P": scratch(shape("P", self._w_P, tile_n) if L.n_pairs > 0 else (1, 1), np.uint64),
            "GEN": scratch(shape("GEN", max(L.ngen, 1), tile_n) if L.ngen > 0 else (1, 1), np.uint64),
            "TOT": scratch(tile_n, np.uint64),
            "OBS": scratch(shape("OBS", max(L.nobs, 1), tile_n) if (self.fsrc and L.nobs > 0) else (1, 1), np.int64),
            "FKS": scratch(shape("FKS", 2 * max(L.ngrp, 1), tile_n) if L.ngrp > 0 else (1, 1), np.uint64),
            "S": be.device_array(n, np.uint64),
            "EV": be.device_array(n, np.int64),
            "MX": be.device_array(n, np.uint64),
            "CNT": be.device_array((n, m.nr) if count else (1, 1), np.int32),
        }
        has_zero = hasattr(arrays["EV"], "zero")
        ws = {
            "key": key,
            "tile_n": tile_n,
            "arrays": arrays,
            "zero_EV": None if has_zero else np.zeros(n, np.int64),
            "zero_MX": None if has_zero else np.zeros(n, np.uint64),
            "zero_CNT": np.zeros((1, 1), np.int32) if (has_zero and not count) else (None if has_zero else np.zeros((n, m.nr) if count else (1, 1), np.int32)),
        }
        if reuse:
            self._workspace = ws
        return ws

    def _scalars(self, n, tau, count):
        L, C = self.L, self.C
        out = {"ns": L.ns, "nwords": L.nwords, "nz": L.nz, "ngen": L.ngen, "Zc": int(L.Zc), "C": C,
               "invs": np.float32(self.invs), "tau": float(tau), "do_count": int(count),
               "nobs": self.nobs, "ngrp": self.ngrp, "fscale": float(self.fscale), "nwalkers": n}
        # fscale is declared float64 (all_scalars) and is a float64 on the CPU: passed as np.float32, NumPy 2 makes
        # fval(...) * fscale a float32 where the kernel runs as Python (CUDA simulator), so v loses its low bits and
        # thinned functional groups (FKP == PNONE iff v is a whole number) skip draws the CPU makes (GPU != CPU).
        if self._direct_metal:
            out["nown"] = self.nown
        return out

    def _run_metal_workspace(self, ws, n, seed, tau, chunks, count, t_sort, seeds=None):
        be, tr = self.backend, self.tr
        reuse = self.reuse_workspace and not count

        def get(name, d):
            a = d.take_host() if (not reuse and hasattr(d, "take_host")) else d.copy_to_host()
            return a.T if name in tr else a

        def zero_into(dst, fallback):
            if hasattr(dst, "zero"):
                dst.zero()
            else:
                self._copy_into(dst, fallback)

        d = ws["arrays"]
        dSID, dB, dX, dN = d["SID"], d["B"], d["X"], d["N"]
        dSLOT, dG, dS1 = d["SLOT"], d["G"], d["S1"]
        dP, dGEN, dTOT, dOBS, dFKS = d["P"], d["GEN"], d["TOT"], d["OBS"], d["FKS"]
        dS, dEV, dMX, dC = d["S"], d["EV"], d["MX"], d["CNT"]

        self._copy_into(dS, seed_vector(n, seed, seeds))
        zero_into(dEV, ws["zero_EV"])
        zero_into(dMX, ws["zero_MX"])
        if count:
            zero_into(dC, ws["zero_CNT"])
        tile_n = int(ws.get("tile_n", n))
        if tile_n < n and self.fuse and hasattr(self._kernels, "launch_tiled_segment"):
            tiles = []
            for base in range(0, n, tile_n):
                tn = min(tile_n, n - base)
                b_t = (tn + self.tpb - 1) // self.tpb
                s_SID, s_X, s_N = dSID[base:base + tn], dX[base:base + tn], dN[base:base + tn]
                s_S, s_EV, s_MX = dS[base:base + tn], dEV[base:base + tn], dMX[base:base + tn]
                s_C = dC[base:base + tn] if count else dC
                i_arrs = dict(G=dG, B=dB, X=s_X, SID=s_SID, S1=dS1, SLOT=dSLOT,
                              P=dP, GEN=dGEN, OBS=dOBS, FKS=dFKS, TOT=dTOT, N=s_N)
                w_arrs = dict(G=dG, B=dB, X=s_X, SID=s_SID, S1=dS1, SLOT=dSLOT, P=dP, GEN=dGEN, OBS=dOBS, FKS=dFKS,
                              TOT=dTOT, N=s_N, S=s_S, EV=s_EV, MX=s_MX, CNT=s_C)
                tiles.append((b_t, i_arrs, w_arrs, self._scalars(tn, tau / chunks, count)))
            t0 = time.perf_counter()
            self._kernels.launch_tiled_segment(tiles, self.tpb, chunks=chunks,
                                               gpu_sort=getattr(self, "gpu_sort", False))
            be.synchronize()
            dt = time.perf_counter() - t0
            t_init = 0.0
        elif self.fuse and hasattr(self._kernels, "launch_init_and_walk"):
            blocks = (n + self.tpb - 1) // self.tpb
            init_arrs = dict(G=dG, B=dB, X=dX, SID=dSID, S1=dS1, SLOT=dSLOT,
                             P=dP, GEN=dGEN, OBS=dOBS, FKS=dFKS, TOT=dTOT, N=dN)
            walk_arrs = dict(G=dG, B=dB, X=dX, SID=dSID, S1=dS1, SLOT=dSLOT, P=dP, GEN=dGEN, OBS=dOBS, FKS=dFKS,
                             TOT=dTOT, N=dN, S=dS, EV=dEV, MX=dMX, CNT=dC)
            scals = self._scalars(n, tau / chunks, count)
            t0 = time.perf_counter()
            self._kernels.launch_init_and_walk(blocks, self.tpb, init_arrs, walk_arrs, scals,
                                               chunks=chunks, gpu_sort=getattr(self, "gpu_sort", False))
            be.synchronize()
            dt = time.perf_counter() - t0
            t_init = 0.0
        else:
            blocks = (n + self.tpb - 1) // self.tpb
            init_arrs = dict(G=dG, B=dB, X=dX, SID=dSID, S1=dS1, SLOT=dSLOT,
                             P=dP, GEN=dGEN, OBS=dOBS, FKS=dFKS, TOT=dTOT, N=dN)
            walk_arrs = dict(G=dG, B=dB, X=dX, SID=dSID, S1=dS1, SLOT=dSLOT, P=dP, GEN=dGEN, OBS=dOBS, FKS=dFKS,
                             TOT=dTOT, N=dN, S=dS, EV=dEV, MX=dMX, CNT=dC)
            scals = self._scalars(n, tau / chunks, count)
            be.synchronize()
            t0 = time.perf_counter()
            self._kernels.launch_init(blocks, self.tpb, init_arrs, scals)
            be.synchronize()
            t_init = time.perf_counter() - t0
            t0 = time.perf_counter()
            for _ in range(chunks):
                self._kernels.launch_walk(blocks, self.tpb, walk_arrs, scals)
            be.synchronize()
            dt = time.perf_counter() - t0
        EV = get("EV", dEV); N1 = get("N", dN)
        return {"SID": get("SID", dSID), "CNT": get("X", dX), "N": N1,
                "events": EV, "max_total": get("MX", dMX),
                "counts": get("CNT", dC) if count else ws["zero_CNT"], "seconds": dt,
                "init_seconds": t_init, "sort_seconds": t_sort, "flag": flag_of(EV),
                "present_max": int(N1.max()) if n else 0}

    def segment(self, X, seed, tau, chunks=1, count=False, rows=None, dense_out=True, seeds=None):
        """Run every row of X (n, ns) for time tau; returns the dict ezgillespz.make_engine describes (check out["flag"]).
        seed picks the random numbers of every walker: the same seed, X and tau give the same walkers. In a loop of
        segments use a new seed for each call (seed + step): reusing one replays the same numbers every step and
        gives the wrong law, with no error (audit 1 Dec A4). seeds: the per-walker seed vector itself (seed_vector)."""
        _inputs.segment_args(X, self.m.ns, tau, chunks)
        if (self._direct_metal and rows is None and not self.sort and "SID" not in self.tr and "X" not in self.tr):
            X = np.ascontiguousarray(X)
            n = len(X)
            if (n * X.shape[1] >= 16384 and X.dtype in (np.int32, np.int64)
                    and os.environ.get("EZG_COMPACT_NUMBA_PACK", "1") != "0"):
                step = max(1, n // 64)
                mean_p = float((X[::step] > 0).sum(1).mean()) if n else 0.0
                ws = self._workspace_for(n, count, mean_present=mean_p)
                d = ws["arrays"]
                over = _pack_into_nb(X, d["SID"]._mapped_view(), d["X"]._mapped_view(), d["N"]._mapped_view())
                if over > self.C:
                    raise CapacityError("a starting state has %d species present; capacity is %d" % (over, self.C))
            else:
                rr, cc = np.nonzero(X > 0)
                cnt = np.bincount(rr, minlength=n)
                if cnt.max(initial=0) > self.C:
                    raise CapacityError("a starting state has %d species present; capacity is %d" % (cnt.max(), self.C))
                start = np.concatenate(([0], np.cumsum(cnt)[:-1]))
                pos = np.arange(len(rr)) - start[rr]
                mean_p = float(cnt.mean()) if n else 0.0
                ws = self._workspace_for(n, count, mean_present=mean_p)
                d = ws["arrays"]
                if len(rr):
                    d["SID"]._mapped_view()[rr, pos] = cc
                    d["X"]._mapped_view()[rr, pos] = X[rr, cc]
                d["N"]._mapped_view()[:] = cnt
            o = self._run_metal_workspace(ws, n, seed, tau, chunks, count, 0.0, seeds=seeds)
            o["X"] = self.unpack(o["SID"], o["CNT"], o["N"]) if (dense_out and o["flag"] is None) else None
            return o
        SID, CNT, N = self.pack(X, rows)
        o = self.segment_slots(SID, CNT, N, seed, tau, chunks, count, seeds=seeds)
        o["X"] = self.unpack(o["SID"], o["CNT"], o["N"]) if (dense_out and o["flag"] is None) else None
        return o

    def segment_slots(self, SID, CNT, N, seed, tau, chunks=1, count=False, seeds=None):
        """One segment from slot tables (species ids, counts, slots used). Returns the same tables afterwards.
        seeds: the per-walker seed vector itself (seed_vector). On CUDA with wave set (see __init__) the walkers run
        in waves; every walker is the same as in one launch."""
        _inputs.segment_args(None, self.m.ns, tau, chunks)
        n = len(N)
        if self._direct_metal:
            return self._segment_slots_once(SID, CNT, N, seed, tau, chunks, count, seeds)
        S = seed_vector(n, seed, seeds)
        w = self._wave_for(SID, CNT, N, tau)
        if w <= 0 or w >= n:
            o = self._segment_slots_once(SID, CNT, N, None, tau, chunks, count, S)
            o["wave"] = 0
            return o
        return self._segment_waves(SID, CNT, N, S, tau, chunks, count, w)

    def _wave_for(self, SID, CNT, N, tau):
        """The wave this segment of len(N) walkers runs in (0: one launch); wave="auto" picks it once per walker count."""
        n = len(N)
        if self.wave != "auto":
            return int(self.wave)
        if n in self.wave_picks:
            return self.wave_picks[n]
        arms = [int(a) for a in WAVE_ARMS if 0 < int(a) < n]
        if not arms:
            self.wave_picks[n] = 0
            return 0
        SID = np.asarray(SID); CNT = np.asarray(CNT); N = np.asarray(N)
        k = min(n, 256)                         # warm-up off the clock (compile, first allocation)
        self._segment_slots_once(SID[:k], CNT[:k], N[:k], None, tau * WAVE_PILOT_FRAC, 1, False,
                                 seeds_for(k, WAVE_PILOT_SEED))
        cand = [0] + arms
        best = dict.fromkeys(cand, 0.0)
        for r in range(WAVE_PILOT_ROUNDS):      # rounds interleaved; outputs discarded, the caller's tables untouched
            S = seeds_for(n, WAVE_PILOT_SEED + 1 + r)
            for a in cand:
                if a == 0:
                    o = self._segment_slots_once(SID, CNT, N, None, tau * WAVE_PILOT_FRAC, 1, False, S)
                else:
                    o = self._segment_waves(SID, CNT, N, S, tau * WAVE_PILOT_FRAC, 1, False, a)
                if o["seconds"] > 0:
                    best[a] = max(best[a], float(np.maximum(o["events"], 0).sum()) / o["seconds"])
        top = max(arms, key=lambda a: best[a])
        pick = top if best[top] >= WAVE_PILOT_MARGIN * best[0] else 0
        self.wave_picks[n] = pick
        return pick

    def _segment_waves(self, SID, CNT, N, S, tau, chunks, count, w):
        """n walkers as consecutive waves of w: each wave a full segment on its slice of the tables and of S."""
        SID = np.asarray(SID); CNT = np.asarray(CNT); N = np.asarray(N)
        n = len(N)
        keep = self.reuse_workspace
        self.reuse_workspace = True             # one allocation per wave size within the segment
        try:
            outs = [self._segment_slots_once(SID[a:a + w], CNT[a:a + w], N[a:a + w], None, tau, chunks, count,
                                             S[a:a + w]) for a in range(0, n, w)]
        finally:
            self.reuse_workspace = keep
            if not keep:
                self._workspace = None
        cat = lambda k: np.concatenate([o[k] for o in outs])
        EV = cat("events"); N1 = cat("N")
        out = {"SID": cat("SID"), "CNT": cat("CNT"), "N": N1, "events": EV, "max_total": cat("max_total"),
               "counts": cat("counts") if count else outs[0]["counts"],
               "seconds": sum(o["seconds"] for o in outs), "init_seconds": sum(o["init_seconds"] for o in outs),
               "sort_seconds": sum(o["sort_seconds"] for o in outs), "flag": flag_of(EV),
               "present_max": int(N1.max()) if n else 0, "wave": int(w), "waves": len(outs)}
        if _THIN_NULLS:
            out["nulls"] = cat("nulls")
        return out

    def _segment_slots_once(self, SID, CNT, N, seed, tau, chunks, count, seeds):
        be, m, L, C = self.backend, self.m, self.L, self.C
        n = len(N)
        if self._direct_metal:
            SID = np.ascontiguousarray(SID, dtype=self.sid_dtype); N = np.ascontiguousarray(N, dtype=np.int32)
            t0 = time.perf_counter()
            if self.sort:
                SID, CNT = sort_slots(SID, np.ascontiguousarray(CNT, dtype=np.int32), N)
                SID = np.ascontiguousarray(SID, dtype=self.sid_dtype)
            t_sort = time.perf_counter() - t0
            tr = self.tr
            mean_p = float(N.mean()) if n else 0.0
            ws = self._workspace_for(n, count, mean_present=mean_p)
            d = ws["arrays"]
            CNT_i32 = np.ascontiguousarray(CNT, dtype=np.int32)
            self._copy_into(d["SID"], SID.T if "SID" in tr else SID)
            self._copy_into(d["X"], CNT_i32.T if "X" in tr else CNT_i32)
            self._copy_into(d["N"], N)
            return self._run_metal_workspace(ws, n, seed, tau, chunks, count, t_sort, seeds=seeds)

        SID = np.ascontiguousarray(SID, dtype=np.int32); N = np.ascontiguousarray(N, dtype=np.int32)
        CNT = np.asarray(CNT)
        if CNT.dtype != np.int32 and CNT.size and int(CNT.max()) > np.iinfo(np.int32).max:
            raise ValueError("a copy number is %d; the GPU slot tables hold at most 2^31 - 1" % int(CNT.max()))
        t0 = time.perf_counter()
        if self.sort:
            SID, CNT = sort_slots(SID, np.ascontiguousarray(CNT, dtype=np.int32), N)
        t_sort = time.perf_counter() - t0
        tr = self.tr

        def get(name, d):
            a = d.copy_to_host()
            return a.T if name in tr else a

        ws = self._workspace_for(n, count)
        d = ws["arrays"]
        dSID, dBX, dN = d["SID"], d["BX"], d["N"]
        dSLOT, dG, dS1 = d["SLOT"], d["G"], d["S1"]
        dP, dGEN, dTOT, dOBS, dFKS = d["P"], d["GEN"], d["TOT"], d["OBS"], d["FKS"]
        dS, dEV, dMX, dC = d["S"], d["EV"], d["MX"], d["CNT"]

        # Refill only values supplied by the host.  init5 completely initializes all derived state before
        # walk5 reads it, so G/SLOT/P/... are safe to reuse without clearing.  This was already required for
        # correctness because device_array() has never promised zero-initialized memory.
        if SID.shape[1] != C or np.shape(CNT)[1] != C:
            raise ValueError("slot tables have %d columns; this engine has %d slots (use fit)" % (SID.shape[1], C))
        bx_tr = "BX" in tr
        if self._counts is not None:
            # Only the counts cross the bus: 4 bytes per slot instead of BX's 16, and the host neither builds
            # nor strides through BX.  init5 writes every B entry, so leaving them to the kernel is safe.
            dCNT = d["CNTI"]
            self._copy_into(dCNT, np.ascontiguousarray(CNT, dtype=np.int32))
            self._counts.scatter(dCNT, dBX, bx_tr)
        else:
            bx = self._bx(CNT)
            self._copy_into(dBX, bx.T if bx_tr else bx)
        self._copy_into(dSID, SID.T if "SID" in tr else SID)
        self._copy_into(dN, N)
        self._copy_into(dS, seed_vector(n, seed, seeds))
        self._copy_into(dEV, ws["zero_EV"])
        self._copy_into(dMX, ws["zero_MX"])
        self._copy_into(dC, ws["zero_CNT"])
        if _THIN_NULLS:
            dNUL = d["NUL"]
            self._copy_into(dNUL, ws["zero_NUL"])
        blocks = (n + self.tpb - 1) // self.tpb

        init_arrs = dict(G=dG, BX=dBX, SID=dSID, S1=dS1, SLOT=dSLOT,
                         P=dP, GEN=dGEN, OBS=dOBS, FKS=dFKS, TOT=dTOT, N=dN)
        if _THIN_FN:
            init_arrs["FKP"] = d["FKP"]
        walk_arrs = dict(init_arrs, S=dS, EV=dEV, MX=dMX, CNT=dC)
        if _THIN_NULLS:
            walk_arrs["NUL"] = dNUL

        be.synchronize()
        t0 = time.perf_counter()
        self._kernels.launch_init(blocks, self.tpb, init_arrs,
                                  self._scalars(n, tau / chunks, count))
        be.synchronize()
        t_init = time.perf_counter() - t0
        t0 = time.perf_counter()
        for _ in range(chunks):
            self._kernels.launch_walk(blocks, self.tpb, walk_arrs, self._scalars(n, tau / chunks, count))
        be.synchronize()
        dt = time.perf_counter() - t0
        if self._counts is not None:
            dCNT = d["CNTI"]
            self._counts.gather(dBX, dCNT, bx_tr, dN, dEV)      # flags count wraps on the device (audit 1 Dec A2)
            EV = dEV.copy_to_host(); N1 = dN.copy_to_host()
            CNT1 = dCNT.copy_to_host()
        else:
            EV = dEV.copy_to_host(); N1 = dN.copy_to_host(); BXh = get("BX", dBX)
            _count_wraps(BXh, N1, EV)
            CNT1 = BXh[:, 1::2].astype(np.int32)
        out = {"SID": get("SID", dSID), "CNT": CNT1, "N": N1,
               "events": EV, "max_total": dMX.copy_to_host(), "counts": dC.copy_to_host(), "seconds": dt,
               "init_seconds": t_init, "sort_seconds": t_sort, "flag": flag_of(EV),
               "present_max": int(N1.max()) if n else 0}
        if _THIN_NULLS:
            out["nulls"] = dNUL.copy_to_host()
        return out

    def _inplace_scratch(self, n):
        """Persistent Metal scratch buffers (Private for GPU-only scratch) of capacity >= n."""
        sc = getattr(self, "_metal_scratch", None)
        if sc is not None and sc["cap"] >= n:
            return sc
        cap = max(int(n), 256)
        if sc is not None:
            cap = max(cap, int(sc["cap"] * 1.25))
        be, L, tr = self.backend, self.L, self.tr
        scratch = getattr(be, "scratch_array", be.device_array)

        def shape(name, k):
            return (k, cap) if name in tr else (cap, k)

        dS = be.device_array(cap, np.uint64)
        dEV = be.device_array(cap, np.int64)
        dMX = be.device_array(cap, np.uint64)
        sc = {
            "cap": cap,
            "B": scratch(shape("B", self._w_B) if L.n_pairs > 0 else (1, 1), np.uint64),
            "SLOT": scratch(shape("SLOT", self._w_SLOT), self.slot_dtype),
            "G": scratch(shape("G", self._w_G), np.uint64),
            "S1": scratch(shape("S1", self._w_S1), np.uint64),
            "P": scratch(shape("P", self._w_P) if L.n_pairs > 0 else (1, 1), np.uint64),
            "GEN": scratch(shape("GEN", max(L.ngen, 1)) if L.ngen > 0 else (1, 1), np.uint64),
            "TOT": scratch(cap, np.uint64),
            "OBS": scratch(shape("OBS", max(L.nobs, 1)) if (self.fsrc and L.nobs > 0) else (1, 1), np.int64),
            "FKS": scratch(shape("FKS", 2 * max(L.ngrp, 1)) if L.ngrp > 0 else (1, 1), np.uint64),
            "S": dS, "EV": dEV, "MX": dMX,
            "CNT": be.device_array((1, 1), np.int32),
            "S_v": dS._mapped_view(), "EV_v": dEV._mapped_view(), "MX_v": dMX._mapped_view(),
        }
        self._metal_scratch = sc
        return sc

    def run_metal_slots_inplace(self, dSID, dX, dN, n, seed, tau, chunks=1):
        """Zero-copy unified-memory Metal segment on row-major slot buffers (dSID, dX, dN)."""
        _inputs.segment_args(None, self.m.ns, tau, chunks)
        if isinstance(n, bool) or int(n) != n or int(n) < 0:
            raise ValueError("run_metal_slots_inplace: n must be a whole number >= 0, got %r" % (n,))
        assert self._direct_metal and "SID" not in self.tr and "X" not in self.tr and not self.sort, (
            "run_metal_slots_inplace requires Metal direct engine with row-major SID/X and sort=False"
        )
        n = int(n)
        chunks = int(chunks)
        if hasattr(dN, "shape") and dN.shape[0] < n:
            raise ValueError("run_metal_slots_inplace: dN length %d < n=%d" % (dN.shape[0], n))
        for nm, arr in (("dSID", dSID), ("dX", dX)):
            if hasattr(arr, "shape") and len(arr.shape) == 2 and (arr.shape[0] < n or arr.shape[1] != self.C):
                raise ValueError("run_metal_slots_inplace: %s must have shape (>= %d, %d), got %s"
                                 % (nm, n, self.C, arr.shape))
        sc = self._inplace_scratch(n)
        if n == 0:
            return {"events": sc["EV_v"][:0], "max_total": sc["MX_v"][:0], "seconds": 0.0, "init_seconds": 0.0,
                    "flag": None, "present_max": 0}
        sc["S_v"][:n] = np.random.default_rng(seed).integers(1, 2 ** 63 - 1, size=n, dtype=np.int64).view(np.uint64)
        sc["EV_v"][:n] = 0
        sc["MX_v"][:n] = 0
        blocks = (n + self.tpb - 1) // self.tpb
        scal = self._scalars(n, tau / chunks, False)
        init_arrs = dict(G=sc["G"], B=sc["B"], X=dX, SID=dSID, S1=sc["S1"], SLOT=sc["SLOT"],
                         P=sc["P"], GEN=sc["GEN"], OBS=sc["OBS"], FKS=sc["FKS"], TOT=sc["TOT"], N=dN)
        walk_arrs = dict(G=sc["G"], B=sc["B"], X=dX, SID=dSID, S1=sc["S1"], SLOT=sc["SLOT"],
                         P=sc["P"], GEN=sc["GEN"], OBS=sc["OBS"], FKS=sc["FKS"],
                         TOT=sc["TOT"], N=dN, S=sc["S"], EV=sc["EV"], MX=sc["MX"], CNT=sc["CNT"])
        if self.fuse and hasattr(self._kernels, "launch_init_and_walk"):
            t0 = time.perf_counter()
            self._kernels.launch_init_and_walk(blocks, self.tpb, init_arrs, walk_arrs, scal, chunks=chunks)
            dt = time.perf_counter() - t0
            t_init = 0.0
        else:
            t0 = time.perf_counter()
            self._kernels.launch_init(blocks, self.tpb, init_arrs, scal)
            t_init = time.perf_counter() - t0
            t0 = time.perf_counter()
            for _ in range(chunks):
                self._kernels.launch_walk(blocks, self.tpb, walk_arrs, scal)
            dt = time.perf_counter() - t0
        ev = sc["EV_v"][:n]
        n_v = dN._mapped_view()[:n]
        return {"events": ev, "max_total": sc["MX_v"][:n], "seconds": dt, "init_seconds": t_init,
                "flag": flag_of(ev), "present_max": int(n_v.max()) if n else 0}


_STATIC_NAMES = ["Uc", "Hc", "su_ptr", "su_q", "su_K", "sh_ptr", "sh_q", "sh_K", "op", "pK", "prs", "rq",
                 "rK", "os_b", "os_r", "ow_m", "ow_r", "zq", "zK",
                 "gq", "sg_ptr", "sg_idx", "K", "rp", "ri", "sp", "si", "sv",
                 "op_partner", "gc_one", "ru_ptr", "ru_owner", "ru_delta", "rc_ptr", "rc_owner", "rc_delta", "rc_odv"]
_METAL_STATIC_NAMES = ["Uc", "Hc", "su_ptr", "su_q", "su_K", "sh_ptr", "sh_q", "sh_K", "op", "pK", "prs", "rq",
                       "rK", "os_b", "os_r", "ow_m", "ow_r", "tp", "tK", "zq", "zK",
                       "gq", "sg_ptr", "sg_idx", "K", "rp", "ri", "sp", "si", "sv",
                       "suC", "bs", "op_partner", "gc_one", "tp_ob",
                       "ru_ptr", "ru_owner", "ru_ob", "ru_delta", "ru_mask",
                       "rc_ptr", "rc_owner", "rc_ob", "rc_delta", "rc_odv"]
_EXTRA_NAMES = (["so_ptr", "so_idx", "so_w", "ggrp", "gp_ptr", "gp_idx", "grp_fn", "grp_K", "sf_ptr",
                 "sf_idx", "FT"] + (["FT_P"] if _THIN_FN else [])
                + ["ft_off", "ft_len", "ft_obs", "ft_len2", "ft_obs2", "rnet"])


# ----------------------------------------------------------------------------- CUDA: slot counts <-> BX on the device
class _SlotCounts:
    """Device-side copies between int32 slot counts (walker, slot) and BX, whose count for slot s is entry 2s + 1
    (BX[i, 2s + 1], or BX[2s + 1, i] when BX is stored item-major). GpuEngine5 then moves 4 bytes per slot over the bus
    each way instead of BX's 16, and the host neither builds nor strides through BX. The values are those the host
    copies held: counts widened to 64 bits on the way in (every B entry is written by init5), truncated to 32 bits on
    the way out, as numpy's astype does.

    One-dimensional grid-stride launches over walker x slot: no grid-dimension limit on the walker count (a 2-D grid
    with walkers on y stopped at 65,535 x 8 walkers), and consecutive threads take consecutive addresses of BX in
    either layout (slot-fastest for rows, walker-fastest for item-major)."""

    BLOCK = 256
    MAX_BLOCKS = 1 << 16

    def __init__(self):
        @cuda.jit
        def scatter(CNT, BX, tr):
            n = CNT.shape[0]
            C = CNT.shape[1]
            for e in range(cuda.grid(1), n * C, cuda.gridsize(1)):
                if tr != 0:
                    i = e % n
                    s = e // n
                    BX[2 * s + 1, i] = np.uint64(CNT[i, s])
                else:
                    i = e // C
                    s = e % C
                    BX[i, 2 * s + 1] = np.uint64(CNT[i, s])

        cmax = np.uint64(CMAX)
        countover = np.int64(COUNTOVER)

        @cuda.jit
        def gather(BX, CNT, tr, N, EV):
            n = CNT.shape[0]
            C = CNT.shape[1]
            for e in range(cuda.grid(1), n * C, cuda.gridsize(1)):
                if tr != 0:
                    i = e % n
                    s = e // n
                    v = BX[2 * s + 1, i]
                else:
                    i = e // C
                    s = e % C
                    v = BX[i, 2 * s + 1]
                CNT[i, s] = np.int32(v)
                if s < N[i] and v > cmax and EV[i] >= 0:      # as _count_wraps: every racing writer stores COUNTOVER
                    EV[i] = countover
        self._scatter, self._gather = scatter, gather

    @classmethod
    def _grid(cls, n, C):
        """(blocks, threads per block): one-dimensional, at most MAX_BLOCKS blocks; each thread strides on."""
        total = int(n) * int(C)
        return max(1, min(cls.MAX_BLOCKS, (total + cls.BLOCK - 1) // cls.BLOCK)), cls.BLOCK

    def scatter(self, dCNT, dBX, transposed):
        n, C = dCNT.shape
        if n and C:
            g, b = self._grid(n, C)
            self._scatter[g, b](dCNT, dBX, int(bool(transposed)))

    def gather(self, dBX, dCNT, transposed, dN, dEV):
        """Counts back to int32, and EV[i] = COUNTOVER (flag "count") for a walker whose used slot passed 2^31 - 1:
        the check _count_wraps makes on the host, made here since BX no longer crosses the bus (audit 1 Dec A2)."""
        n, C = dCNT.shape
        if n and C:
            g, b = self._grid(n, C)
            self._gather[g, b](dBX, dCNT, int(bool(transposed)), dN, dEV)


_SLOT_COUNTS = []


def _slot_counts():
    if not _SLOT_COUNTS:
        _SLOT_COUNTS.append(_SlotCounts())
    return _SLOT_COUNTS[0]
