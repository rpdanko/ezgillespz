"""
Lanes per walker: the rule-level kernel (incremental rule rates, scan, net update, lean state, resumable misses) with a
group of G GPU lanes (G = 4, 8, 16 or 32, in one warp) working on one walker's events together, instead of one thread
per walker.

Every lane holds the walker's scalar state (clock, random-number state, slots used, ...) and executes the same control
flow, so the group never diverges. The linear parts of an event are split over the lanes:
  - the rule rates at the start of a launch, and the block sums;
  - the total rate: a butterfly sum of the block sums, with the same overflow test as the one-thread kernel;
  - choosing the rule: block, then rule within the block, by a prefix sum over lanes and a ballot;
  - choosing each species: lanes read consecutive slots (coalesced), prefix sum, ballot.
The dictionary lookup is read by all lanes (the same addresses: one memory request). Everything that writes the
walker's state (slots, hash index, pattern sums, rule rates) is done by the group's first lane, followed by a
warp synchronisation; the slot count and the flags are then broadcast.

Every choice is made from the same random numbers by the same cumulative test as the one-thread kernel, so the results
are identical walker for walker (checked against the CPU kernel). Walker arrays must be one row per walker (layout
"aos"): that is what makes the lanes' reads of consecutive slots coalesce.

coop_kernels_resume(G, hc) -> (k_init, k_walk); k_walk takes the same arguments as rule_kernel's resumable k_walk and
is launched with G threads per walker.
"""
import math
import numpy as np
from .._cuda import cuda                           # the stand-in when numba-cuda cannot load
from . import rule_kernel as rk
from ..species_kernel import _mulhi, _mix, U, F, T, GAMMA, S40, UZERO, U1, LIMIT, HALF, INV24, OVERFLOW, BADSEL

I64 = np.int64
_COMPILED = {}

_SRC = '''
def gscan(mk, v, g):
    """Inclusive prefix sum of v over the group's lanes (uint64)."""
    off = 1
    while off < G:
        y = U(cuda.shfl_up_sync(mk, I64(v), off))
        if g >= off:
            v = v + y
        off *= 2
    return v


def gbits(mk, pred, base):
    """The group's ballot: bit k set if lane k of the group has pred."""
    b = I64(cuda.ballot_sync(mk, pred)) & I64(0xFFFFFFFF)
    return (b >> base) & GMASK


def lowest(bits):
    lb = bits & (-bits)
    return I64(cuda.popc(lb - 1))


def k_walk(SID, XC, SLOT, M, D, CUM, BM, N, S, EV, MX, TAU, KM, MF, CH, CNT, do_count, C, R, W, invs, hmask,
           r_p1, r_p2, r_K, r_half, r_L, mm, sig_ptr, sig_pat, sig_m, dg_ptr, dg_rule, dg_w,
           H_key, H_e0, H_tot, e_cum, e_rx, sp, si, sv, dm_ptr, dm_pat, dm_val, dd_ptr, dd_rule, dd_val, p_rule):
    tid = I64(cuda.grid(1))
    i = tid // G
    g = tid - i * G
    base = I64(cuda.laneid) - g
    mk64 = GMASK << base
    if mk64 >= I64(0x80000000):
        mk64 = mk64 - I64(0x100000000)
    mk = np.int32(mk64)
    if i >= N.shape[0]:
        return
    if EV[i] < 0 or TAU[i] <= 0.0:
        return
    ti = TAU[i] if TAU[i] < CH else CH
    tau = ti
    s = S[i]
    n = I64(N[i])
    t = T(0.0)
    ev = 0
    mx = UZERO
    kmiss = UZERO
    tmiss = T(-1.0)
    eb = do_count >> 1                       # events per launch (0: no limit); bit 0: count firings
    NB = (R + BLK - 1) // BLK
    # ---- every rule's rate, lanes taking rules g, g + G, ...; then the block sums
    ovf = 0
    rq = g
    while rq < R:
        a = U(M[U(i), U(r_p1[U(rq)])])
        pq = I64(r_p2[U(rq)])
        if pq >= 0:
            m2 = U(M[U(i), U(pq)])
            ovf |= COUNTOVF * int(mulhi(a, m2) != UZERO)     # the count m1 m2 reached 2^64 (sweep 29 Nov R2)
            a = a * m2 - U(D[U(i), U(rq)])
            if (r_half[U(rq)] & 1) != 0:
                a = a >> U1
        if a > (r_L[U(rq)] >> U(2)):
            ovf |= 1
            a = UZERO
        CUM[U(i), U(rq)] = krate(a, r_K[U(rq)], I64(r_half[U(rq)]) >> 1)
        rq += G
    cuda.syncwarp(mk)
    b = g
    while b < NB:
        acc = UZERO
        q = b * BLK
        qe = q + BLK
        if qe > R:
            qe = R
        while q < qe:
            acc = acc + CUM[U(i), U(q)]
            q += 1
        CUM[U(i), U(R + b)] = acc
        b += G
    if gbits(mk, ovf != 0, base) != 0:
        ovf = 1 | (COUNTOVF * int(gbits(mk, ovf >= COUNTOVF, base) != 0))
    cuda.syncwarp(mk)
    while True:
        s0 = s
        t0 = t
        # ---- total rate: butterfly sum of the block sums; a wrap anywhere is an overflow
        acc = UZERO
        wr = I64(0)
        b = g
        while b < NB:
            c = acc + CUM[U(i), U(R + b)]
            if c < acc:
                wr = I64(1)
            acc = c
            b += G
        off = 1
        while off < G:
            o = U(cuda.shfl_sync(mk, I64(acc), base + (g ^ off)))
            ow = cuda.shfl_sync(mk, wr, base + (g ^ off))
            c = acc + o
            if c < acc:
                wr = I64(1)
            wr = wr | ow
            acc = c
            off *= 2
        tot = acc
        if wr != 0:
            ovf |= 1
        if ovf >= COUNTOVF:
            ev = COUNTFLAG
            break
        if ovf != 0 or tot >= LIMIT:
            ev = OVERFLOW
            break
        if tot == UZERO:
            break
        if tot > mx:
            mx = tot
        s = s + GAMMA
        z1 = mix(s)
        t = t + T(nlog(z1 >> S40) / (F(tot) * invs))
        if t > tau:
            break
        # ---- the rule: block first (blocks 0 .. NB-2 tested, else the last), then the rule in it
        s = s + GAMMA
        rr = mulhi(mix(s), tot)
        bsel = NB - 1
        k0 = I64(0)
        while k0 < NB - 1:
            k = k0 + g
            v = UZERO
            if k < NB - 1:
                v = CUM[U(i), U(R + k)]
            incl = gscan(mk, v, g)
            hit = gbits(mk, (k < NB - 1) and (rr < incl), base)
            if hit != 0:
                f = lowest(hit)
                rr = rr - U(cuda.shfl_sync(mk, I64(incl - v), base + f))
                bsel = k0 + f
                break
            rr = rr - U(cuda.shfl_sync(mk, I64(incl), base + G - 1))
            k0 += G
        r0 = bsel * BLK
        rl = r0 + BLK - 1
        if rl > R - 1:
            rl = R - 1
        r = rl
        k0 = r0
        while k0 < rl:
            k = k0 + g
            v = UZERO
            if k < rl:
                v = CUM[U(i), U(k)]
            incl = gscan(mk, v, g)
            hit = gbits(mk, (k < rl) and (rr < incl), base)
            if hit != 0:
                f = lowest(hit)
                rr = rr - U(cuda.shfl_sync(mk, I64(incl - v), base + f))
                r = k0 + f
                break
            rr = rr - U(cuda.shfl_sync(mk, I64(incl), base + G - 1))
            k0 += G
        p1 = I64(r_p1[U(r)])
        p2 = I64(r_p2[U(r)])
        # ---- the species, one per pattern: lanes read consecutive slots
        a_sl = I64(-1)
        b_sl = I64(-1)
        bad = 0
        while True:
PICK_A
            if a_sl < 0:
                bad = 1
                break
            if p2 < 0:
                break
PICK_B
            if b_sl < 0:
                bad = 1
                break
            if a_sl != b_sl:
                break
            s = s + GAMMA
            if mulhi(mix(s), U(XC[U(i), U(a_sl)])) != UZERO:
                break
        if bad == 1:
            ev = BADSEL
            break
        # ---- the products, from the dictionary (read by every lane)
        sa = I64(SID[U(i), U(a_sl)])
        sb = I64(NONE)
        if p2 >= 0:
            sb = I64(SID[U(i), U(b_sl)])
            if sb < sa:
                sa, sb = sb, sa
        key = (U(r) << U(KEYRULE)) | (U(sa) << U(KEYSP)) | U(sb)
        h = I64(mix(key) & U(hmask))
        while H_key[U(h)] != key and H_key[U(h)] != EMPTY:
            h = (h + 1) & hmask
        if H_key[U(h)] != key:
            kmiss = key
            tmiss = t0
            s = s0
            break
        e = I64(H_e0[U(h)])
        ctot = U(H_tot[U(h)])
        if ctot > U1:
            s = s + GAMMA
            w = mulhi(mix(s), ctot)
            while w >= U(e_cum[U(e)]):
                e += 1
        j = I64(e_rx[U(e)])
        # ---- the walker's state changes: the group's first lane, then everyone sees them. The lanes first wait for
        # each other: the others may still be reading the slots (rejection test, dictionary key) the first lane rewrites.
        full = I64(0)
        cuda.syncwarp(mk)
        if g == 0:
            for _q in range(1):
UPDATE
TAIL
    if g == 0:
        S[i] = s
        N[i] = n
        if mx > MX[i]:
            MX[i] = mx
        MF[i] = 0
        if ev < 0:
            EV[i] = ev
        else:
            EV[i] += ev
            if tmiss >= 0.0:
                if kmiss != BUDGET:
                    KM[i] = kmiss
                    MF[i] = 1
                TAU[i] = TAU[i] - tmiss
            else:
                TAU[i] = TAU[i] - ti
'''


_SCAN_PICK = """            s = s + GAMMA
            w = mulhi(mix(s), U(M[U(i), U(PAT)]))
            SL = I64(-1)
            k0 = I64(0)
            while k0 < n:
                k = k0 + g
                v = UZERO
                if k < n:
                    v = U(XC[U(i), U(k)]) * U(mm[U(SID[U(i), U(k)]), U(PAT)])
                incl = gscan(mk, v, g)
                hit = gbits(mk, (k < n) and (w < incl), base)
                if hit != 0:
                    SL = k0 + lowest(hit)
                    break
                w = w - U(cuda.shfl_sync(mk, I64(incl), base + G - 1))
                k0 += G
"""

def _scan_pick_unrolled(u):
    """The scan, u groups of G slots per step: every lane first reads its u slots (loads issued together, so their
    latencies overlap; a slot past the end reads the last slot and weighs nothing), then the groups are tested in order
    as in the plain scan. The same slot is picked from the same random number."""
    L = ["            s = s + GAMMA", "            w = mulhi(mix(s), U(M[U(i), U(PAT)]))", "            SL = I64(-1)", "            k0 = I64(0)",
         "            while k0 < n:"]
    for q in range(u):
        L += ["                k_%d = k0 + %sg" % (q, "" if q == 0 else "%d * G + " % q),
              "                q_%d = k_%d if k_%d < n else n - 1" % (q, q, q)]
    for q in range(u):
        L += ["                c_%d = I64(SID[U(i), U(q_%d)])" % (q, q), "                x_%d = U(XC[U(i), U(q_%d)])" % (q, q)]
    for q in range(u):
        L += ["                v_%d = x_%d * U(mm[U(c_%d), U(PAT)])" % (q, q, q), "                if k_%d >= n:" % q, "                    v_%d = UZERO" % q]
    for q in range(u):
        L += ["                incl = gscan(mk, v_%d, g)" % q, "                hit = gbits(mk, (k_%d < n) and (w < incl), base)" % q,
              "                if hit != 0:", "                    SL = k0 + %slowest(hit)" % ("" if q == 0 else "%d * G + " % q), "                    break",
              "                w = w - U(cuda.shfl_sync(mk, I64(incl), base + G - 1))"]
    L += ["                k0 += %d * G" % u]
    return "\n".join(L) + "\n"


def _scan_pick_lane(u):
    """The scan with each lane holding u consecutive slots per step (lane g: slots k0 + g*u .. k0 + g*u + u - 1): every
    lane loads and sums its slots, one prefix sum over the lanes' totals finds the lane where the running weight passes
    the draw, and that lane's own slots give the slot. Slots are still tested in slot order, so the pick is the plain
    scan's; one shuffle chain per G*u slots instead of one per G."""
    L = ["            s = s + GAMMA", "            w = mulhi(mix(s), U(M[U(i), U(PAT)]))", "            SL = I64(-1)", "            k0 = I64(0)",
         "            while k0 < n:", "                kb = k0 + g * %d" % u]
    for q in range(u):
        L += ["                k_%d = kb + %d" % (q, q), "                q_%d = k_%d if k_%d < n else n - 1" % (q, q, q)]
    for q in range(u):
        L += ["                c_%d = I64(SID[U(i), U(q_%d)])" % (q, q), "                x_%d = U(XC[U(i), U(q_%d)])" % (q, q)]
    for q in range(u):
        L += ["                v_%d = x_%d * U(mm[U(c_%d), U(PAT)])" % (q, q, q), "                if k_%d >= n:" % q, "                    v_%d = UZERO" % q]
    L += ["                tl = " + " + ".join("v_%d" % q for q in range(u)),
          "                incl = gscan(mk, tl, g)",
          "                hit = gbits(mk, (kb < n) and (w < incl), base)",
          "                if hit != 0:",
          "                    f = lowest(hit)",
          "                    w = w - U(cuda.shfl_sync(mk, I64(incl - tl), base + f))",
          "                    qs = I64(%d)" % (u - 1),
          "                    cq = UZERO"]
    for q in range(u - 1):
        L += ["                    cq = cq + v_%d" % q, "                    if qs == %d and w < cq:" % (u - 1), "                        qs = I64(%d)" % q]
    L += ["                    SL = k0 + f * %d + I64(cuda.shfl_sync(mk, qs, base + f))" % u, "                    break",
          "                w = w - U(cuda.shfl_sync(mk, I64(incl), base + G - 1))", "                k0 += %d * G" % u]
    return "\n".join(L) + "\n"


# The bitmap search: the walker's bitmap of slots holding the pattern, word by word (every lane reads the same word);
# lane g takes the (g+1)-th lowest set bit still unread, the lanes add their slots' weights by a prefix sum and vote,
# exactly as the scan does over consecutive slots, then the G lowest bits are dropped. Slots without the pattern weigh
# nothing in the scan, so skipping them picks the same slot from the same random number.
_BITMAP_PICK = """            s = s + GAMMA
            w = mulhi(mix(s), U(M[U(i), U(PAT)]))
            SL = I64(-1)
            wd = I64(0)
            while wd < W and SL < 0:
                bits = BM[U(i), U(PAT * W + wd)]
                while bits != UZERO:
                    b2 = bits
                    q = 0
                    while q < g and b2 != UZERO:
                        b2 = b2 & (b2 - U1)
                        q += 1
                    k = I64(-1)
                    v = UZERO
                    if b2 != UZERO:
                        k = (wd << 6) + I64(popc((b2 & (~b2 + U1)) - U1))
                        v = U(XC[U(i), U(k)]) * U(mm[U(SID[U(i), U(k)]), U(PAT)])
                    incl = gscan(mk, v, g)
                    hit = gbits(mk, (k >= 0) and (w < incl), base)
                    if hit != 0:
                        SL = I64(cuda.shfl_sync(mk, k, base + lowest(hit)))
                        break
                    w = w - U(cuda.shfl_sync(mk, I64(incl), base + G - 1))
                    q = 0
                    while q < G and bits != UZERO:
                        bits = bits & (bits - U1)
                        q += 1
                wd += 1
"""


# The update shared over the lanes (update "split"): the group's first lane changes the slots (their order must be the
# CPU's), then every lane takes some of the reaction's pattern-count and pair-count entries (each names a different
# pattern or rule, so no two lanes write the same sum), then some of the rules to recompute. One rule can come up twice
# (both its patterns changed, or a pattern and its pair count), so the new rate is swapped in atomically and only the
# swap that changes it moves the block sum, by an atomic add. Sums are uint64 and wrap, so the order of the adds does not
# matter: the rates and block sums are exactly those of the one-lane update.
_SPLIT_TAIL = """        cuda.syncwarp(mk)
        n = cuda.shfl_sync(mk, n, base)
        full = cuda.shfl_sync(mk, full, base)
        if full == 1:
            ev = OVERCAP
            break
        m0 = I64(dm_ptr[U(j)])
        nm = I64(dm_ptr[U(j + 1)]) - m0
        d0 = I64(dd_ptr[U(j)])
        nt = nm + I64(dd_ptr[U(j + 1)]) - d0
        x = g
        while x < nt:
            if x < nm:
                M[U(i), U(dm_pat[U(m0 + x)])] += I64(dm_val[U(m0 + x)])
            else:
                D[U(i), U(dd_rule[U(d0 + x - nm)])] += I64(dd_val[U(d0 + x - nm)])
            x += G
        if g == 0 and (do_count & 1) != 0:
            CNT[U(i), U(j)] += 1
ICORE_CS        cuda.syncwarp(mk)
        x = g
        while x < nt:
            if x < nm:
                rq = I64(p_rule[U(dm_pat[U(m0 + x)])])
            else:
                rq = I64(dd_rule[U(d0 + x - nm)])
RATE
            an = krate(a, r_K[U(rq)], I64(r_half[U(rq)]) >> 1)
            if an != CUM[U(i), U(rq)]:
                ao = U(cuda.atomic.exch(CUM, (i, rq), an))
                if an != ao:
                    cuda.atomic.add(CUM, (i, R + rq // BLK), an - ao)
            x += G
        cuda.syncwarp(mk)
        if gbits(mk, ovf != 0, base) != 0:
            ovf = 1 | (COUNTOVF * int(gbits(mk, ovf >= COUNTOVF, base) != 0))
        ev += 1
        if eb > 0 and ev >= eb:              # the launch's event budget: stop after an event (the next waiting time is drawn afresh)
            kmiss = BUDGET
            tmiss = t
            break
"""

_LANE0_TAIL = """        cuda.syncwarp(mk)
        n = cuda.shfl_sync(mk, n, base)
        full = cuda.shfl_sync(mk, full, base)
        ovf = cuda.shfl_sync(mk, I64(ovf), base)
        if full == 1:
            ev = OVERCAP
            break
        ev += 1
        if eb > 0 and ev >= eb:              # the launch's event budget: stop after an event (the next waiting time is drawn afresh)
            kmiss = BUDGET
            tmiss = t
            break
"""

def _core_pick(u, tail):
    """Dense core (core=True): the shared list of the core species matching the pattern first (lanes take u entries
    each: copy number BM[i, c] x the species' match count, one prefix sum per step, as the "lane" scan), then the
    walker's own slots (the tail) with what is left of the draw. Sets CORE_I (core species or -1), SL (tail slot or -1).
    The same order as the CPU's core pick, so the same species."""
    L = ["            s = s + GAMMA", "            w = mulhi(mix(s), U(M[U(i), U(PAT)]))", "            CORE_I = I64(-1)",
         "            e0 = I64(pc_ptr[U(PAT)])", "            e1 = I64(pc_ptr[U(PAT + 1)])", "            k0 = e0", "            while k0 < e1:",
         "                kb = k0 + g * %d" % u]
    for q in range(u):
        L += ["                k_%d = kb + %d" % (q, q), "                q_%d = k_%d if k_%d < e1 else e1 - 1" % (q, q, q)]
    for q in range(u):
        L += ["                c_%d = I64(pc_c[U(q_%d)])" % (q, q), "                m_%d = U(pc_m[U(q_%d)])" % (q, q)]
    for q in range(u):
        L += ["                v_%d = U(BM[U(i), U(c_%d)]) * m_%d" % (q, q, q), "                if k_%d >= e1:" % q, "                    v_%d = UZERO" % q]
    L += ["                tl = " + " + ".join("v_%d" % q for q in range(u)),
          "                incl = gscan(mk, tl, g)",
          "                hit = gbits(mk, (kb < e1) and (w < incl), base)",
          "                if hit != 0:",
          "                    f = lowest(hit)",
          "                    w = w - U(cuda.shfl_sync(mk, I64(incl - tl), base + f))",
          "                    cs = c_%d" % (u - 1), "                    cq = UZERO", "                    found = 0"]
    for q in range(u - 1):
        L += ["                    cq = cq + v_%d" % q, "                    if found == 0 and w < cq:", "                        cs = c_%d" % q, "                        found = 1"]
    L += ["                    CORE_I = I64(cuda.shfl_sync(mk, cs, base + f))", "                    break",
          "                w = w - U(cuda.shfl_sync(mk, I64(incl), base + G - 1))", "                k0 += %d * G" % u,
          "            SL = I64(-1)", "            if CORE_I < 0:"]
    t = tail.rstrip("\n").split("\n")
    assert "s = s + GAMMA" in t[0] and "w = mulhi" in t[1]
    L += ["    " + l for l in t[2:]]                                   # the tail scan, with the draw left over
    return "\n".join(L) + "\n"


def _range_scan(u, lo, hi, load, res, out, sub):
    """Lines of a lane scan over entries lo .. hi - 1 (lane g holds u consecutive entries per step, one prefix sum per
    step, as the "lane" scan): load(q, idx) gives the lines setting v_q for entry idx (they may also set other names
    ending in _q); res(q) is the name of what to return for entry q. Sets `out` to the entry's result (-1 if the draw w
    passes them all) and reduces w by the weight before it; sub: also subtract the weight of the lane's own entries
    before the chosen one (needed when w is used again). Uses the names k0, kb, k_q, q_q, v_q, tl, incl, hit, f."""
    L = ["%s = I64(-1)" % out, "k0 = %s" % lo, "while k0 < %s:" % hi, "    kb = k0 + g * %d" % u]
    for q in range(u):
        L += ["    k_%d = kb + %d" % (q, q), "    q_%d = k_%d if k_%d < %s else %s - 1" % (q, q, q, hi, hi)]
    for q in range(u):
        L += ["    " + l for l in load(q, "q_%d" % q)]
    for q in range(u):
        L += ["    if k_%d >= %s:" % (q, hi), "        v_%d = UZERO" % q]
    L += ["    tl = " + " + ".join("v_%d" % q for q in range(u)),
          "    incl = gscan(mk, tl, g)",
          "    hit = gbits(mk, (kb < %s) and (w < incl), base)" % hi,
          "    if hit != 0:",
          "        f = lowest(hit)",
          "        w = w - U(cuda.shfl_sync(mk, I64(incl - tl), base + f))",
          "        cs = %s" % res(u - 1), "        cq = UZERO", "        cb = UZERO", "        found = 0"]
    for q in range(u - 1):
        L += ["        cb = cq if found == 0 else cb", "        cq = cq + v_%d" % q,
              "        if found == 0 and w < cq:", "            cs = %s" % res(q), "            found = 1"]
    L += ["        cb = cq if found == 0 else cb"] if u > 1 else []
    L += ["        %s = I64(cuda.shfl_sync(mk, I64(cs), base + f))" % out]
    if sub:
        L += ["        w = w - U(cuda.shfl_sync(mk, I64(cb), base + f))"]
    L += ["        break",
          "    w = w - U(cuda.shfl_sync(mk, I64(incl), base + G - 1))", "    k0 += %d * G" % u]
    return L


def _icore_pick(u, tail):
    """Indexed core (core=2): the walker's chunk sums over the pattern's core list first (lanes scan them as the
    "lane" scan), then the entries of the chunk the draw falls in, then (if the draw passed the whole core) the walker's
    own slots. The same running totals as _core_pick, so the same species."""
    L = ["s = s + GAMMA", "w = mulhi(mix(s), U(M[U(i), U(PAT)]))", "CORE_I = I64(-1)",
         "kp = I64(pk_ptr[U(PAT)])", "k1e = I64(pk_ptr[U(PAT + 1)])"]
    L += _range_scan(u, "kp", "k1e", lambda q, ix: ["v_%d = U(CS[U(i), U(%s)])" % (q, ix)], lambda q: "k_%d" % q, "KH", True)
    L += ["if KH >= 0:",
          "    e0c = I64(pc_ptr[U(PAT)]) + (KH - kp) * PCK", "    e1c = I64(pc_ptr[U(PAT + 1)])", "    if e1c > e0c + PCK:", "        e1c = e0c + PCK"]
    L += ["    " + l for l in _range_scan(u, "e0c", "e1c", lambda q, ix: ["c_%d = I64(pc_c[U(%s)])" % (q, ix),
                                                                         "v_%d = U(BM[U(i), U(c_%d)]) * U(pc_m[U(%s)])" % (q, q, ix)],
                                         lambda q: "c_%d" % q, "CORE_I", False)]
    L += ["SL = I64(-1)", "if CORE_I < 0 and KH < 0:"]
    t = tail.rstrip("\n").split("\n")
    assert "s = s + GAMMA" in t[0] and "w = mulhi" in t[1]
    out = "\n".join("            " + l for l in L) + "\n"
    out += "\n".join("    " + l for l in t[2:]) + "\n"                       # the tail scan, with the draw left over
    return out


_CORE_AFTER_A = """            if a_ci >= 0:
                a_sp = a_ci
                a_x = U(BM[U(i), U(a_ci)])
            elif a_sl >= 0:
                a_sp = I64(SID[U(i), U(a_sl)])
                a_x = U(XC[U(i), U(a_sl)])
            else:
                bad = 1
                break
"""


UPDATES = ("split", "lane0")


_ICORE_CS = """        pz = I64(sp[U(j)])
        pze = I64(sp[U(j + 1)])
        while pz < pze:
            cz = I64(si[U(pz)])
            if cz < W:
                dz = I64(sv[U(pz)])
                x = I64(cs_ptr[U(cz)]) + g
                xe = I64(cs_ptr[U(cz + 1)])
                while x < xe:
                    cuda.atomic.add(CS, (i, I64(cs_k[U(x)])), U(dz * I64(cs_m[U(x)])))
                    x += G
            pz += 1
"""


_FN_SPLIT_OLD = """        x = g
        while x < nt:
            if x < nm:
                rq = I64(p_rule[U(dm_pat[U(m0 + x)])])
            else:
                rq = I64(dd_rule[U(d0 + x - nm)])
RATE
            an = krate(a, r_K[U(rq)], I64(r_half[U(rq)]) >> 1)
            if an != CUM[U(i), U(rq)]:
                ao = U(cuda.atomic.exch(CUM, (i, rq), an))
                if an != ao:
                    cuda.atomic.add(CUM, (i, R + rq // BLK), an - ao)
            x += G
"""

# With functional rate laws (fn_kernel): a pattern-count entry of an observable column also names the rules whose
# functions read it (o_ptr, o_rule); the lane that takes the entry recomputes them too, by the same swap.
_FN_SPLIT_NEW = """        x = g
        while x < nt:
            pc = I64(-1)
            if x < nm:
                pc = I64(dm_pat[U(m0 + x)])
                rq = I64(p_rule[U(pc)])
            else:
                rq = I64(dd_rule[U(d0 + x - nm)])
            oz = I64(0)
            oze = I64(0)
            if pc >= 0:
                oz = I64(o_ptr[U(pc)])
                oze = I64(o_ptr[U(pc + 1)])
            while True:
                if rq >= 0:
RATE
                    if an != CUM[U(i), U(rq)]:
                        ao = U(cuda.atomic.exch(CUM, (i, rq), an))
                        if an != ao:
                            cuda.atomic.add(CUM, (i, R + rq // BLK), an - ao)
                if oz >= oze:
                    break
                rq = I64(o_rule[U(oz)])
                oz += 1
            x += G
"""

_INIT_OLD = "        CUM[U(i), U(rq)] = krate(a, r_K[U(rq)], I64(r_half[U(rq)]) >> 1)\n"


def source(G, hc, species="scan", update="split", unroll=1, scan="groups", core=False, fn=False):
    """The kernel's source for G lanes per walker and a species map of hc entries; species "scan" or "bitmap"; update
    "split" (the sums and rates shared over the lanes) or "lane0" (all of the update by the group's first lane).
    fn: the model has functional rate laws (fn_kernel; their tables follow the others in k_walk's arguments)."""
    if species not in ("scan", "bitmap"):
        raise ValueError("lanes per walker: species search scan or bitmap")
    if update not in UPDATES:
        raise ValueError("update: split or lane0")
    if unroll not in (1, 2, 4, 8):
        raise ValueError("scan unroll: 1, 2, 4 or 8")
    if scan not in ("groups", "lane"):
        raise ValueError('scan: "groups" (lane g reads slots g, G + g, ...) or "lane" (lane g reads u consecutive slots)')
    if unroll == 1:
        pick = _SCAN_PICK
    else:
        pick = _scan_pick_unrolled(unroll) if scan == "groups" else _scan_pick_lane(unroll)
    pick = pick if species == "scan" else _BITMAP_PICK
    if core and species != "scan":
        raise ValueError("core: species scan only")
    icore = core == 2                        # indexed core: the chunk sums are updated by all lanes (below), not the first lane
    if icore and (update != "split" or species != "scan"):
        raise ValueError("indexed core: update split, species scan")
    up = rk._update_lines(species, "net", "lean", 1 if core else False)
    txt = "\n".join(up)
    assert "    ev = OVERCAP\n    break" in txt
    txt = txt.replace("    ev = OVERCAP\n    break", "    break")       # leave the one-pass loop; the flag is broadcast
    if update == "lane0":
        up = txt.split("\n") + rk._incr_update_lines(fn)
        tail = _LANE0_TAIL
    elif not fn:                             # the first lane: the slots only (up to the full test)
        cut = txt.index("if full == 1:\n    break")
        up = (txt[:cut] + "if full == 1:\n    break").split("\n")
        tail = _SPLIT_TAIL.replace("RATE\n", "\n".join(rk._ind(rk._incr_rate("rq"), 12)) + "\n")
    else:
        cut = txt.index("if full == 1:\n    break")
        up = (txt[:cut] + "if full == 1:\n    break").split("\n")
        assert _SPLIT_TAIL.count(_FN_SPLIT_OLD) == 1
        tail = _SPLIT_TAIL.replace(_FN_SPLIT_OLD, _FN_SPLIT_NEW).replace("RATE\n", "\n".join(rk._ind(rk._incr_rate("rq") + rk._rate_lines("rq", True), 20)) + "\n")
    tail = tail.replace("ICORE_CS", _ICORE_CS if icore else "")
    src = _SRC.replace("UPDATE\nTAIL", "\n".join(rk._ind(up, 16)) + "\n" + tail.rstrip("\n"))
    if fn:                                   # the rates at the start of a launch, through the functions where a rule has one
        assert src.count(_INIT_OLD) == 1
        src = src.replace(_INIT_OLD, "\n".join(rk._ind(rk._rate_lines("rq", True), 8)) + "\n        CUM[U(i), U(rq)] = an\n")
    if core:
        cp = _icore_pick(unroll, pick) if icore else _core_pick(unroll, pick)
        a_after, b_after = _CORE_AFTER_A, _CORE_AFTER_A.replace("a_", "b_")
        for old, new in (("            if a_sl < 0:\n                bad = 1\n                break\n", a_after),
                         ("            if b_sl < 0:\n                bad = 1\n                break\n", b_after),
                         ("            if a_sl != b_sl:\n", "            if a_sp != b_sp:\n"),
                         ("            if mulhi(mix(s), U(XC[U(i), U(a_sl)])) != UZERO:\n", "            if mulhi(mix(s), a_x) != UZERO:\n"),
                         ("        sa = I64(SID[U(i), U(a_sl)])\n", "        sa = a_sp\n"),
                         ("            sb = I64(SID[U(i), U(b_sl)])\n", "            sb = b_sp\n"),
                         ("        b_sl = I64(-1)\n        bad = 0\n", "        b_sl = I64(-1)\n        a_ci = I64(-1)\n        b_ci = I64(-1)\n        a_sp = I64(-1)\n        b_sp = I64(-1)\n        a_x = UZERO\n        b_x = UZERO\n        bad = 0\n"),
                         ("dd_val, p_rule):", "dd_val, p_rule, %s):" % (rk.ICORE_TABLES if icore else rk.CORE_TABLES))):
            assert src.count(old) == 1, (old, src.count(old))
            src = src.replace(old, new)
        src = src.replace("PICK_A\n", cp.replace("PAT", "p1").replace("CORE_I", "a_ci").replace("SL", "a_sl")).replace(
            "PICK_B\n", cp.replace("PAT", "p2").replace("CORE_I", "b_ci").replace("SL", "b_sl"))
    src = src.replace("PICK_A\n", pick.replace("PAT", "p1").replace("SL", "a_sl")).replace("PICK_B\n", pick.replace("PAT", "p2").replace("SL", "b_sl"))
    src = src.replace("KEYRULE", str(rk.KEY_RULE)).replace("KEYSP", str(rk.KEY_SP))
    src = src.replace("GMASK", "I64(%d)" % ((1 << G) - 1))
    if fn:                                   # the functional rate laws' tables: last in k_walk's arguments
        from . import fn_kernel
        a = src.index("def k_walk(")
        b = src.index("):\n", a)
        src = src[:b] + ", " + fn_kernel.FN_TABLES + src[b:]
    return rk._finish(src, hc, "aos")


def coop_kernels_resume(lm, G, hc, species="scan", update="split", maxreg=0, unroll=1, scan="groups", core=False):
    """(k_init, k_walk) for G lanes per walker (G in 2, 4, 8, 16, 32), the species search ("scan" or "bitmap") and the
    update ("split" or "lane0"); unroll: slots per lane per step of the scan (1, 2, 4 or 8; the bitmap ignores it); scan: how a step's slots
    are shared out ("groups": lane g reads g, G + g, ..., one prefix sum per G slots; "lane": lane g reads u consecutive
    slots, one prefix sum per step); maxreg > 0 caps the registers per thread (more warps per SM; the results do not
    change). k_init is the one-thread-per-walker init (it fills the bitmaps when asked to). Compiled once per variant
    and kept on disk (kcache.py); the species map's size is read at run time."""
    from . import kcache
    if G not in (2, 4, 8, 16, 32):
        raise ValueError("lanes per walker: 2, 4, 8, 16 or 32")
    fn = getattr(lm, "fn", None)
    gpu = rk._MOD_GPU
    if maxreg:
        assert "_K = cuda.jit(cache=CACHE" in gpu
        gpu = gpu.replace("_K = cuda.jit(cache=CACHE", "_K = cuda.jit(cache=CACHE, max_registers=%d" % int(maxreg))
    fnsrc = ""
    if fn is not None:
        from . import fn_kernel
        fn_kernel.install_nofma()
        fnsrc = fn_kernel.module_source(fn, "_D")
    text = "\n".join([rk._MOD_HEADER, gpu] + ([fnsrc] if fnsrc else []) + ["G = %d" % G, source(G, hc, species, update, unroll if species == "scan" else 1, scan, core, fn is not None), "",
                       "gscan = _D(gscan)", "gbits = _D(gbits)", "lowest = _D(lowest)", "k_walk = _K(k_walk)", ""])
    key = ("coop", text)
    if key not in _COMPILED:
        k_init = rk.gpu_kernels_resume(lm, "incr", "scan", "net", "lean", hc, "aos")[0]
        tag = "coop%d%s%s%s" % (G, "" if species == "scan" else "_bitmap", "" if update == "split" else "_lane0", "_r%d" % maxreg if maxreg else "") + ("_u%d%s" % (unroll, "" if scan == "groups" else "l") if species == "scan" and unroll > 1 else "") + ("_icore" if core == 2 else "_core" if core else "") + ("_fn" if fn is not None else "")
        mod = kcache.module(text, tag)
        _COMPILED[key] = (k_init, mod.k_walk)
    return _COMPILED[key]


# ----------------------------------------------------------------------------- the CUDA simulator has no warp functions
def install_simulator_warp_functions():
    """Gives the CUDA simulator shfl_sync, shfl_up_sync, ballot_sync and syncwarp for groups of lanes (one barrier per
    group of the mask), so that the cooperative kernel can be checked against the CPU without a GPU."""
    import threading, os
    from numba.cuda.simulator import kernelapi as ka
    lock = threading.Lock()
    groups = {}

    def group(mask):
        th = threading.current_thread()
        m = int(mask) & 0xFFFFFFFF
        lo = (m & -m).bit_length() - 1
        size = bin(m).count("1")
        k = (tuple(th.blockIdx), th.thread_id // 32, lo, size)
        with lock:
            if k not in groups:
                groups[k] = (threading.Barrier(size), [None] * size, lo)
        return groups[k], th.thread_id % 32

    import sys as _sys

    def site():
        f = _sys._getframe(2)
        while f is not None and f.f_code.co_filename != "<string>" and "rkc_coop" not in f.f_code.co_filename:
            f = f.f_back
        return f.f_lineno if f is not None else -1

    LOG = []

    def dump():
        if os.environ.get("COOP_LOG") and not getattr(dump, "printed", False):
            dump.printed = True
            import collections
            last = collections.defaultdict(list)
            for t_, si_, m_ in LOG:
                last[t_].append(si_)
            for t_ in sorted(last):
                print("thread", t_, "calls", len(last[t_]), "last sites", last[t_][-14:], flush=True)

    def wait(bar):
        try:
            bar.wait(40)
        except threading.BrokenBarrierError:
            dump()
            raise

    def exchange(mask, value):
        (bar, slots, lo), lane = group(mask)
        if os.environ.get("COOP_LOG"):
            LOG.append((threading.current_thread().thread_id, site(), int(mask) & 0xFFFFFFFF))
        slots[lane - lo] = (value, site())
        wait(bar)
        out = list(slots)
        wait(bar)
        if len(set(o[1] for o in out)) != 1:
            raise RuntimeError("lanes of a group diverged: %s" % [o[1] for o in out])
        return [o[0] for o in out], lane, lo

    def shfl_sync(self, mask, value, src):
        vals, lane, lo = exchange(mask, value)
        k = int(src) - lo
        return vals[k] if 0 <= k < len(vals) else value

    def shfl_up_sync(self, mask, value, delta):
        vals, lane, lo = exchange(mask, value)
        k = lane - int(delta) - lo
        return vals[k] if 0 <= k < len(vals) else value

    def ballot_sync(self, mask, pred):
        vals, lane, lo = exchange(mask, bool(pred))
        return sum(1 << (lo + k) for k, p in enumerate(vals) if p)

    def syncwarp(self, mask=-1):
        exchange(mask, 0)

    for name, fn in (("shfl_sync", shfl_sync), ("shfl_up_sync", shfl_up_sync), ("ballot_sync", ballot_sync), ("syncwarp", syncwarp)):
        setattr(ka.FakeCUDAModule, name, fn)
