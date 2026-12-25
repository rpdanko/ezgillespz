"""
Weighted-ensemble loop on top of the exact stochastic kernels.

One iteration:
  1. propagate every walker for one segment (length tau) with the chosen kernel;
  2. compute the progress coordinate (a linear combination of species counts per dimension);
  3. recycle: walkers that ended in the target are counted (their weight is the flux of this
     iteration) and put back at the initial state with their weight;
  4. assign bins;
  5. resample inside each bin to the target count, following WESTPA's rules: split walkers heavier
     than twice the ideal weight, merge the lightest walkers whose weights sum to at most the ideal
     weight, then split the heaviest / merge the two lightest until the count matches. A merged
     walker keeps the state of one of its parents, chosen with probability proportional to weight
     (from Numba's shared generator by default, or with resample_streams=True from a private
     splitmix64 stream per seed, iteration and bin: parallel over bins and thread-count invariant);
  6. gather the new ensemble.

Engines: the generated-code kernel (small networks), the compact kernel and the species-centred
kernel, on the GPU or on all CPU threads. Models with functional rate laws use the first two. If the model is also
given as rules (rule_model: a rule_kernel.RuleModel built on the same network), the rule-level kernel is a
further engine, with or without its bitmap, with each rule's rate recomputed every event or kept per walker and updated
("rule", "rule+bitmap", "rule+incr", "rule+bitmap+incr"). With engine="auto" each candidate is timed on a
short probe and the fastest is kept. Walkers are ordered by their parent's event count before each segment, so
that the 32 walkers sharing a GPU lockstep group fire at similar rates.

Between segments the ensemble lives on the host: as dense counts for the generated-code and the
species- and reaction-centred kernels, and as slot tables (present species and their counts) for the
compact and rule-level kernels, so that large networks are never expanded to one number per species per walker.
The time each part of an iteration takes is recorded in `timing`.

Bins: rectilinear (RectBins), or WESTPA's adaptive Voronoi binning as WEBNG sets it up (AdaptiveVoronoiBins), which
reproduces WESTPA's centres and bin assignments exactly (docs/RESULTS.md §17).
"""
import math, time
import numpy as np
import numba as nb
from . import species_kernel as sk
from . import _inputs
from . import compact_kernel as ck
from . import rule_kernel as rk

SLOT_KINDS = ("compact", "rule", "rule+bitmap", "rule+incr", "rule+bitmap+incr")   # engines that take and return slot tables


def rule_capacity(present, ns):
    """Slots for the rule-level kernel: twice the species any walker holds, plus 16, in steps of 16."""
    return int(min(ns, ((2 * present + 16 + 15) // 16) * 16))

F = np.float32


# ----------------------------------------------------------------------------- resampling (WESTPA rules)
# Random numbers. By default resample(bins, w, target) draws from Numba's process-wide np.random state (seeded with
# _seed), matching earlier versions walker for walker. Passing an explicit seed (or resample_streams=True on
# WeightedEnsemble) switches to per-bin splitmix64 streams (the generator the kernels use), started from a hash of
# (seed, iteration, bin label): the result then does not depend on bin order or thread count (parallel and serial agree
# bit for bit), on other ensembles in the process, or on other random draws, and restarts at iteration k make the same
# choices.
_GAMMA = np.uint64(0x9E3779B97F4A7C15)
_M1, _M2 = np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)
_K_SEED, _K_ITER = np.uint64(0xD1B54A32D192ED03), np.uint64(0x8CB92BA72F3D8DD7)
_S30, _S27, _S31, _S11 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11)
_U53 = 1.0 / 9007199254740992.0                     # 2^-53


@nb.njit
def _seed(s):
    """Seeds Numba's generator (used by resample when seed is None / resample_streams=False)."""
    np.random.seed(s)


@nb.njit(inline="always")
def _mix(z):
    z = (z ^ (z >> _S30)) * _M1
    z = (z ^ (z >> _S27)) * _M2
    return z ^ (z >> _S31)


@nb.njit
def _bin_stream(seed, iteration, label):
    """First state of one bin's stream in one iteration (all three hashed, so no two (seed, iteration) pairs share
    streams). Every operand is uint64: a uint64 mixed with an int64 would make Numba compare them as float64."""
    h = _mix(seed * _GAMMA + _K_SEED)
    h = _mix(h ^ (iteration * _GAMMA + _K_ITER))
    return _mix(h ^ (np.uint64(label) * _GAMMA + _GAMMA))


@nb.njit(inline="always")
def _uniform(state):
    """A uniform double in [0, 1) from the stream (one 64-bit word, advanced in place)."""
    state[0] = state[0] + _GAMMA
    return np.float64(_mix(state[0]) >> _S11) * _U53


@nb.njit
def _sort_wi_inplace(W, I, m):
    """In-place ascending sort of (W[:m], I[:m]) by W. Uses insertion sort for small m (zero allocs)."""
    if m <= 48:
        for i in range(1, m):
            wk = W[i]
            ik = I[i]
            j = i - 1
            while j >= 0 and W[j] > wk:
                W[j + 1] = W[j]
                I[j + 1] = I[j]
                j -= 1
            W[j + 1] = wk
            I[j + 1] = ik
    else:
        o = np.argsort(W[:m])
        Ws = W[:m][o]
        Is = I[:m][o]
        for i in range(m):
            W[i] = Ws[i]
            I[i] = Is[i]


@nb.njit
def _sort_wi_scratch(W, I, tmpW, tmpI, m):
    """Zero-allocation stable ascending sort of (W[:m], I[:m]) using pre-allocated scratch (tmpW, tmpI)."""
    if m <= 32:
        for i in range(1, m):
            wk = W[i]
            ik = I[i]
            j = i - 1
            while j >= 0 and W[j] > wk:
                W[j + 1] = W[j]
                I[j + 1] = I[j]
                j -= 1
            W[j + 1] = wk
            I[j + 1] = ik
        return
    run = 16
    for start in range(0, m, run):
        end = start + run
        if end > m:
            end = m
        for i in range(start + 1, end):
            wk = W[i]
            ik = I[i]
            j = i - 1
            while j >= start and W[j] > wk:
                W[j + 1] = W[j]
                I[j + 1] = I[j]
                j -= 1
            W[j + 1] = wk
            I[j + 1] = ik
    srcW, srcI = W, I
    dstW, dstI = tmpW, tmpI
    width = run
    swapped = False
    while width < m:
        step = width << 1
        for lo in range(0, m, step):
            mid = lo + width
            if mid >= m:
                for k in range(lo, m):
                    dstW[k] = srcW[k]
                    dstI[k] = srcI[k]
                continue
            hi = lo + step
            if hi > m:
                hi = m
            i = lo
            j = mid
            k = lo
            while i < mid and j < hi:
                if srcW[i] <= srcW[j]:
                    dstW[k] = srcW[i]; dstI[k] = srcI[i]; i += 1
                else:
                    dstW[k] = srcW[j]; dstI[k] = srcI[j]; j += 1
                k += 1
            while i < mid:
                dstW[k] = srcW[i]; dstI[k] = srcI[i]; i += 1; k += 1
            while j < hi:
                dstW[k] = srcW[j]; dstI[k] = srcI[j]; j += 1; k += 1
        srcW, dstW = dstW, srcW
        srcI, dstI = dstI, srcI
        swapped = not swapped
        width = step
    if swapped:
        for i in range(m):
            W[i] = srcW[i]
            I[i] = srcI[i]


@nb.njit
def _resample_bin_buf(w_bin, ids, target, oW, oI, pos, W, I, tmpW, tmpI, wsum):
    n = len(ids)
    ideal = wsum / target
    two_ideal = 2.0 * ideal
    m = 0
    for i in range(n):                                       # split by weight
        wi = w_bin[i]
        idi = ids[i]
        if wi > two_ideal:
            k = int(np.ceil(wi / ideal))
            wk = wi / k
            for _ in range(k):
                W[m] = wk; I[m] = idi; m += 1
        else:
            W[m] = wi; I[m] = idi; m += 1
    _sort_wi_scratch(W, I, tmpW, tmpI, m)
    lo = 0
    hi = m
    while True:                                              # merge by weight (W[lo:hi] stays sorted)
        c = 0.0; cnt = 0
        for i in range(lo, hi):
            if c + W[i] <= ideal:
                c += W[i]; cnt += 1
            else:
                break
        if cnt < 2:
            break
        r = np.random.random() * c; acc = 0.0; s = cnt - 1
        for i in range(cnt):
            acc += W[lo + i]
            if acc >= r:
                s = i; break
        kept_id = I[lo + s]
        j = lo + cnt
        lo = j - 1
        dst = lo
        while j < hi and W[j] < c:
            W[dst] = W[j]; I[dst] = I[j]
            dst += 1; j += 1
        W[dst] = c; I[dst] = kept_id
    cur_m = hi - lo
    if cur_m < target:                                       # adjust count: split the heaviest
        if lo > 0:
            for i in range(cur_m):
                W[i] = W[lo + i]; I[i] = I[lo + i]
            lo = 0; hi = cur_m
        while hi < target:
            j = 0; best = W[0]
            for i in range(1, hi):
                if W[i] > best:
                    best = W[i]; j = i
            half = W[j] * 0.5
            W[j] = half; W[hi] = half; I[hi] = I[j]; hi += 1
    else:
        while hi - lo > target:                              # ... or merge the two lightest (W[lo:hi] is sorted)
            tot = W[lo] + W[lo + 1]
            kept_id = I[lo] if np.random.random() * tot < W[lo] else I[lo + 1]
            dst = lo + 1
            j = lo + 2
            while j < hi and W[j] < tot:
                W[dst] = W[j]; I[dst] = I[j]
                dst += 1; j += 1
            W[dst] = tot; I[dst] = kept_id
            lo += 1
    out_m = hi - lo
    for i in range(out_m):
        oW[pos + i] = W[lo + i]; oI[pos + i] = I[lo + i]
    return out_m


@nb.njit
def _resample_bin(w_bin, ids, target, oW, oI, pos):
    """Per-bin resampler taking already-sliced bin weights w_bin (kept for growth_we compatibility)."""
    n = len(ids)
    wsum = 0.0
    for i in range(n):
        wsum += w_bin[i]
    ideal = wsum / target
    two_ideal = 2.0 * ideal
    need = 0
    for i in range(n):
        wi = w_bin[i]
        if wi > two_ideal:
            need += int(np.ceil(wi / ideal))
        else:
            need += 1
    cap = max(need, target) + 16
    W = np.empty(cap, np.float64)
    I = np.empty(cap, np.int64)
    m = 0
    for i in range(n):
        wi = w_bin[i]
        idi = ids[i]
        if wi > two_ideal:
            k = int(np.ceil(wi / ideal))
            wk = wi / k
            for _ in range(k):
                W[m] = wk; I[m] = idi; m += 1
        else:
            W[m] = wi; I[m] = idi; m += 1
    _sort_wi_inplace(W, I, m)
    while True:
        c = 0.0; cnt = 0
        for i in range(m):
            if c + W[i] <= ideal:
                c += W[i]; cnt += 1
            else:
                break
        if cnt < 2:
            break
        r = np.random.random() * c; acc = 0.0; s = cnt - 1
        for i in range(cnt):
            acc += W[i]
            if acc >= r:
                s = i; break
        kept_id = I[s]
        dst = 0
        j = cnt
        while j < m and W[j] < c:
            W[dst] = W[j]; I[dst] = I[j]
            dst += 1; j += 1
        W[dst] = c; I[dst] = kept_id
        dst += 1
        while j < m:
            W[dst] = W[j]; I[dst] = I[j]
            dst += 1; j += 1
        m = m - cnt + 1
    while m < target:
        j = 0; best = W[0]
        for i in range(1, m):
            if W[i] > best:
                best = W[i]; j = i
        half = W[j] * 0.5
        W[j] = half; W[m] = half; I[m] = I[j]; m += 1
    while m > target:
        tot = W[0] + W[1]
        kept_id = I[0] if np.random.random() * tot < W[0] else I[1]
        dst = 0
        j = 2
        while j < m and W[j] < tot:
            W[dst] = W[j]; I[dst] = I[j]
            dst += 1; j += 1
        W[dst] = tot; I[dst] = kept_id
        dst += 1
        while j < m:
            W[dst] = W[j]; I[dst] = I[j]
            dst += 1; j += 1
        m -= 1
    for i in range(m):
        oW[pos + i] = W[i]; oI[pos + i] = I[i]
    return m


@nb.njit
def _bin_needed_cap(w_bin, target):
    n = len(w_bin)
    wsum = 0.0
    for i in range(n):
        wsum += w_bin[i]
    ideal = wsum / target
    two_ideal = 2.0 * ideal
    m = 0
    for i in range(n):
        wi = w_bin[i]
        if wi > two_ideal:
            m += int(np.ceil(wi / ideal))
        else:
            m += 1
    return max(m, target) + 16, wsum


@nb.njit
def _resample_legacy(bins, w, target):
    """New weights and parent indices (legacy Numba np.random path). Every occupied bin ends with `target` walkers."""
    n = len(bins)
    if n == 0:
        return np.empty(0, np.float64), np.empty(0, np.int64)
    bmin = bins[0]; bmax = bins[0]
    for i in range(1, n):
        bi = bins[i]
        if bi < bmin:
            bmin = bi
        elif bi > bmax:
            bmax = bi
    span = bmax - bmin + 1
    if bmin >= 0 and span <= 65536:
        counts = np.zeros(span, np.int64)
        for i in range(n):
            counts[bins[i] - bmin] += 1
        nocc = 0
        for b in range(span):
            if counts[b] > 0:
                nocc += 1
        starts = np.empty(nocc + 1, np.int64)
        offsets = np.empty(span, np.int64)
        cur = 0; occ = 0
        for b in range(span):
            c = counts[b]
            if c > 0:
                starts[occ] = cur
                offsets[b] = cur
                cur += c
                occ += 1
        starts[nocc] = cur
        order = np.empty(n, np.int64)
        w_ord = np.empty(n, np.float64)
        for i in range(n):
            b = bins[i] - bmin
            p = offsets[b]
            order[p] = i
            w_ord[p] = w[i]
            offsets[b] = p + 1
        oW = np.empty(nocc * target, np.float64)
        oI = np.empty(nocc * target, np.int64)
        cap = 4 * max(target, 16) + 16
        W = np.empty(cap, np.float64)
        I = np.empty(cap, np.int64)
        tmpW = np.empty(cap, np.float64)
        tmpI = np.empty(cap, np.int64)
        pos = 0
        for occ in range(nocc):
            s0 = starts[occ]; s1 = starts[occ + 1]
            ids = order[s0:s1]
            wb = w_ord[s0:s1]
            need, wsum = _bin_needed_cap(wb, target)
            if need > cap:
                cap = need
                W = np.empty(cap, np.float64)
                I = np.empty(cap, np.int64)
                tmpW = np.empty(cap, np.float64)
                tmpI = np.empty(cap, np.int64)
            pos += _resample_bin_buf(wb, ids, target, oW, oI, pos, W, I, tmpW, tmpI, wsum)
        return oW[:pos], oI[:pos]

    order = np.argsort(bins); bs = bins[order]; w_ord = w[order]
    nocc = 0
    for i in range(n):
        if i == 0 or bs[i] != bs[i - 1]:
            nocc += 1
    oW = np.empty(nocc * target, np.float64)
    oI = np.empty(nocc * target, np.int64)
    cap = 4 * max(target, 16) + 16
    W = np.empty(cap, np.float64)
    I = np.empty(cap, np.int64)
    tmpW = np.empty(cap, np.float64)
    tmpI = np.empty(cap, np.int64)
    pos = 0; i = 0
    while i < n:
        j = i
        while j < n and bs[j] == bs[i]:
            j += 1
        ids = order[i:j]
        wb = w_ord[i:j]
        need, wsum = _bin_needed_cap(wb, target)
        if need > cap:
            cap = need
            W = np.empty(cap, np.float64)
            I = np.empty(cap, np.int64)
            tmpW = np.empty(cap, np.float64)
            tmpI = np.empty(cap, np.int64)
        pos += _resample_bin_buf(wb, ids, target, oW, oI, pos, W, I, tmpW, tmpI, wsum)
        i = j
    return oW[:pos], oI[:pos]


@nb.njit
def _resample_bin_stream(w, ids, target, oW, oI, pos, state):
    """WESTPA's rules in one bin. The random numbers (which parent a merged walker copies) come from the bin's
    own stream `state`; they never affect a weight."""
    n = len(w)
    ideal = w.sum() / target
    cap = 4 * max(n, target) + 16
    W = np.empty(cap); I = np.empty(cap, np.int64); m = 0
    for i in range(n):                                       # split by weight
        if w[i] > 2.0 * ideal:
            k = int(np.ceil(w[i] / ideal))
            for j in range(k):
                W[m] = w[i] / k; I[m] = ids[i]; m += 1
        else:
            W[m] = w[i]; I[m] = ids[i]; m += 1
    while True:                                              # merge by weight
        o = np.argsort(W[:m]); Ws = W[:m][o]; Is = I[:m][o]
        c = 0.0; cnt = 0
        for i in range(m):
            if c + Ws[i] <= ideal:
                c += Ws[i]; cnt += 1
            else:
                break
        if cnt < 2:
            W[:m] = Ws; I[:m] = Is
            break
        r = _uniform(state) * c; acc = 0.0; s = cnt - 1
        for i in range(cnt):
            acc += Ws[i]
            if acc >= r:
                s = i; break
        W[0] = c; I[0] = Is[s]
        for i in range(cnt, m):
            W[i - cnt + 1] = Ws[i]; I[i - cnt + 1] = Is[i]
        m = m - cnt + 1
    while m < target:                                        # adjust count: split the heaviest
        j = np.argmax(W[:m]); W[j] *= 0.5; W[m] = W[j]; I[m] = I[j]; m += 1
    while m > target:                                        # ... or merge the two lightest
        o = np.argsort(W[:m]); a = o[0]; b = o[1]; tot = W[a] + W[b]
        keep = a if _uniform(state) * tot < W[a] else b
        W[a] = tot; I[a] = I[keep]; W[b] = W[m - 1]; I[b] = I[m - 1]; m -= 1
    for i in range(m):
        oW[pos + i] = W[i]; oI[pos + i] = I[i]
    return m


@nb.njit
def _bin_starts(bins):
    order = np.argsort(bins); bs = bins[order]; n = len(bins)
    nocc = 0
    for i in range(n):
        if i == 0 or bs[i] != bs[i - 1]:
            nocc += 1
    starts = np.empty(nocc + 1, np.int64); k = 0
    for i in range(n):
        if i == 0 or bs[i] != bs[i - 1]:
            starts[k] = i; k += 1
    starts[nocc] = n
    return order, starts


@nb.njit
def _resample_one(bins, order, starts, b, w, target, seed, iteration, oW, oI):
    """Occupied bin b (in label order): its walkers, its stream, and its target walkers written at b * target."""
    ids = order[starts[b]:starts[b + 1]]
    state = np.empty(1, np.uint64)
    state[0] = _bin_stream(seed, iteration, bins[ids[0]])
    _resample_bin_stream(w[ids], ids, target, oW, oI, b * target, state)


@nb.njit(parallel=True)
def _resample_parallel(bins, order, starts, w, target, seed, iteration, oW, oI):
    for b in nb.prange(len(starts) - 1):
        _resample_one(bins, order, starts, b, w, target, seed, iteration, oW, oI)


@nb.njit
def _resample_serial(bins, order, starts, w, target, seed, iteration, oW, oI):
    for b in range(len(starts) - 1):
        _resample_one(bins, order, starts, b, w, target, seed, iteration, oW, oI)


PARALLEL_RESAMPLE_MIN_BINS = 8     # fewer occupied bins than this, or one thread: one bin after another


def resample(bins, w, target, seed=None, iteration=None, parallel=None):
    """New weights and parent indices. Every occupied bin ends with exactly `target` walkers, in bin-label order.

    seed=None (default): draws serially from Numba's np.random state (seeded with _seed), keeping trajectories
    identical to earlier versions.
    seed=<int>: uses a private splitmix64 stream per (seed, iteration, bin), resampled in parallel on all CPU threads
    (identical bit for bit with any number of threads and with parallel=False / resample_serial). iteration defaults to
    0 when seed is given; parallel=None decides from the thread count and occupied bins, True/False force one way.
    Passing iteration or parallel without an explicit seed raises ValueError so callers cannot silently get a fixed
    stream."""
    bins = np.ascontiguousarray(bins, dtype=np.int64); w = np.ascontiguousarray(w, dtype=np.float64)
    target = int(target)
    if seed is None:
        if iteration is not None or parallel is not None:
            raise ValueError("resample: seed is required for per-bin streams (iteration/parallel)")
        return _resample_legacy(bins, w, target)
    it = 0 if iteration is None else int(iteration)
    order, starts = _bin_starts(bins)
    nocc = len(starts) - 1
    oW = np.empty(nocc * target); oI = np.empty(nocc * target, np.int64)
    if parallel is None:
        parallel = nb.get_num_threads() > 1 and nocc >= PARALLEL_RESAMPLE_MIN_BINS
    run = _resample_parallel if parallel else _resample_serial
    run(bins, order, starts, w, target, np.uint64(int(seed) % 2**64), np.uint64(it % 2**64), oW, oI)
    return oW, oI


def resample_serial(bins, w, target, seed, iteration=0):
    """Per-bin stream resampling, one bin after another (the reference for resample(..., seed=...): identical results)."""
    if seed is None:
        raise ValueError("resample_serial: seed is required")
    return resample(bins, w, target, seed=seed, iteration=iteration, parallel=False)


@nb.njit
def _sort_by_key_counting(w2, parents, key, desc):
    """Exact stable O(n + span) counting sort (span <= 65536) or O(n) 256-bucket LSD radix sort
    for non-negative keys (100% bit-exact identical to np.argsort(-key if desc else key, kind='stable'))."""
    n = len(key)
    if n <= 1:
        if n == 1 and key[0] < 0:
            return False, w2, parents, key
        return True, w2, parents, key
    kmin = key[0]; kmax = key[0]
    for i in range(1, n):
        ki = key[i]
        if ki < kmin:
            kmin = ki
        elif ki > kmax:
            kmax = ki
    if kmin < 0:
        return False, w2, parents, key
    diff = kmax - kmin
    if diff == 0:
        return True, w2, parents, key
    if diff < 65536:
        span = diff + 1
        counts = np.zeros(span, np.int64)
        if desc:
            for i in range(n):
                counts[kmax - key[i]] += 1
        else:
            for i in range(n):
                counts[key[i] - kmin] += 1
        cur = 0
        for b in range(span):
            c = counts[b]
            counts[b] = cur
            cur += c
        oW = np.empty(n, np.float64)
        oP = np.empty(n, np.int64)
        oK = np.empty(n, np.int64)
        if desc:
            for i in range(n):
                b = kmax - key[i]
                p = counts[b]
                oW[p] = w2[i]; oP[p] = parents[i]; oK[p] = key[i]
                counts[b] = p + 1
        else:
            for i in range(n):
                b = key[i] - kmin
                p = counts[b]
                oW[p] = w2[i]; oP[p] = parents[i]; oK[p] = key[i]
                counts[b] = p + 1
        return True, oW, oP, oK

    # O(n) stable 256-bucket LSD radix sort on unsigned (key - kmin) or (kmax - key)
    max_u = np.uint64(kmax - kmin)
    sW = w2
    sP = parents
    sK = key
    dW = np.empty(n, np.float64)
    dP = np.empty(n, np.int64)
    dK = np.empty(n, np.int64)
    # Allocate a 2nd ping-pong buffer only if more than 1 pass (always true since span > 65536)
    bW = np.empty(n, np.float64)
    bP = np.empty(n, np.int64)
    bK = np.empty(n, np.int64)
    cnt = np.empty(256, np.int64)
    sh = np.uint64(0)
    first = True
    while (max_u >> sh) != np.uint64(0):
        for b in range(256):
            cnt[b] = 0
        if desc:
            for i in range(n):
                cnt[int((np.uint64(kmax - sK[i]) >> sh) & np.uint64(255))] += 1
        else:
            for i in range(n):
                cnt[int((np.uint64(sK[i] - kmin) >> sh) & np.uint64(255))] += 1
        cur = 0
        for b in range(256):
            c = cnt[b]
            cnt[b] = cur
            cur += c
        if desc:
            for i in range(n):
                b = int((np.uint64(kmax - sK[i]) >> sh) & np.uint64(255))
                p = cnt[b]
                dW[p] = sW[i]; dP[p] = sP[i]; dK[p] = sK[i]
                cnt[b] = p + 1
        else:
            for i in range(n):
                b = int((np.uint64(sK[i] - kmin) >> sh) & np.uint64(255))
                p = cnt[b]
                dW[p] = sW[i]; dP[p] = sP[i]; dK[p] = sK[i]
                cnt[b] = p + 1
        if first:
            sW, sP, sK = dW, dP, dK
            dW, dP, dK = bW, bP, bK
            first = False
        else:
            sW, dW = dW, sW
            sP, dP = dP, sP
            sK, dK = dK, sK
        sh += np.uint64(8)
        if sh >= np.uint64(64):
            break
    return True, sW, sP, sK


@nb.njit
def _ev_mx_stats(ev, mx, badsel):
    """Single-pass zero-allocation scan returning (ev_sum, mx_max, has_neg, has_badsel)."""
    n = len(ev)
    ev_sum = np.int64(0)
    mx_max = np.uint64(0)
    has_neg = False
    has_badsel = False
    for i in range(n):
        e = ev[i]
        if e < 0:
            has_neg = True
            if e == badsel:
                has_badsel = True
        ev_sum += e
        m = mx[i]
        if m > mx_max:
            mx_max = m
    return ev_sum, mx_max, has_neg, has_badsel


# ----------------------------------------------------------------------------- bins
_VORONOI_PAR_THRESH = 524288


@nb.njit
def _nearest_seq(pc, C, out_bin, out_dist):
    n, D = pc.shape
    K = C.shape[0]
    if D == 2:
        for i in range(n):
            x0 = np.float64(np.float32(pc[i, 0]))
            x1 = np.float64(np.float32(pc[i, 1]))
            best = np.float32(np.inf); best_s = np.inf; bi = 0
            for k in range(K):
                t0 = x0 - C[k, 0]
                t1 = x1 - C[k, 1]
                s = t0 * t0 + t1 * t1
                if s < best_s:
                    dist = np.float32(np.sqrt(s))
                    if dist < best:
                        best = dist; best_s = s; bi = k
            out_bin[i] = bi; out_dist[i] = best
        return
    for i in range(n):
        best = np.float32(np.inf); best_s = np.inf; bi = 0
        for k in range(K):
            s = 0.0
            for d in range(D):
                t = np.float64(np.float32(pc[i, d])) - C[k, d]
                s += t * t
            if s < best_s:
                dist = np.float32(np.sqrt(s))
                if dist < best:
                    best = dist; best_s = s; bi = k
        out_bin[i] = bi; out_dist[i] = best


@nb.njit(parallel=True)
def _nearest_par(pc, C, out_bin, out_dist):
    n, D = pc.shape
    K = C.shape[0]
    if D == 2:
        for i in nb.prange(n):
            x0 = np.float64(np.float32(pc[i, 0]))
            x1 = np.float64(np.float32(pc[i, 1]))
            best = np.float32(np.inf); best_s = np.inf; bi = 0
            for k in range(K):
                t0 = x0 - C[k, 0]
                t1 = x1 - C[k, 1]
                s = t0 * t0 + t1 * t1
                if s < best_s:
                    dist = np.float32(np.sqrt(s))
                    if dist < best:
                        best = dist; best_s = s; bi = k
            out_bin[i] = bi; out_dist[i] = best
        return
    for i in nb.prange(n):
        best = np.float32(np.inf); best_s = np.inf; bi = 0
        for k in range(K):
            s = 0.0
            for d in range(D):
                t = np.float64(np.float32(pc[i, d])) - C[k, d]
                s += t * t
            if s < best_s:
                dist = np.float32(np.sqrt(s))
                if dist < best:
                    best = dist; best_s = s; bi = k
        out_bin[i] = bi; out_dist[i] = best


def _nearest(pc, C, out_bin, out_dist):
    """Nearest centre of each walker, Euclidean, as WESTPA's VoronoiBinMapper with WEBNG's distance function: the
    distance is computed in double precision and compared in single precision; ties go to the lowest centre."""
    if pc.shape[0] * C.shape[0] * pc.shape[1] < _VORONOI_PAR_THRESH:
        _nearest_seq(pc, C, out_bin, out_dist)
    else:
        _nearest_par(pc, C, out_bin, out_dist)


class AdaptiveVoronoiBins:
    """WESTPA's adaptive Voronoi binning (westpa.westext.adaptvoronoi, after Zhang et al. 2010, J Chem Phys 132), the
    binning WEBNG uses, with WEBNG's Euclidean distance on the progress coordinate.

    A walker's bin is its nearest centre. After each iteration whose number is a multiple of center_freq, while there
    are fewer than max_centers centres, the walker farthest from every centre (largest nearest-centre distance; the
    first such walker in the ensemble's order) becomes a new centre. As in WESTPA the new centre is used from the next
    iteration on, and the progress coordinate is rounded to single precision (WESTPA stores it so).
    One difference: if every walker sits on a centre (largest distance zero) WESTPA adds a duplicate centre and stops
    with an error; here no centre is added that iteration and the event is counted in .skipped."""

    def __init__(self, centers, max_centers=300, center_freq=1):
        self.centers = np.atleast_2d(np.asarray(centers, dtype=np.float32)).astype(np.float64)
        self.max_centers, self.center_freq = int(max_centers), int(center_freq)
        self.skipped = 0
        self.added = []                                  # (iteration, centre) in the order added

    @property
    def nbins(self):
        return len(self.centers)

    def _near(self, pc):
        last = getattr(self, "_last", None)
        if (last is not None and last[1] is self.centers and last[0].shape == np.shape(pc)
                and np.array_equal(last[0], pc)):
            b, d, pc64 = last[2]
            return b.copy(), d.copy(), pc64.copy()
        src = np.array(pc, copy=True)
        pc64 = np.ascontiguousarray(pc, dtype=np.float64)
        b = np.empty(len(pc64), np.int64); d = np.empty(len(pc64), np.float32)
        _nearest(pc64, self.centers, b, d)
        self._last = (src, self.centers, (b, d, pc64))
        return b.copy(), d.copy(), pc64.copy()

    def assign(self, pc):
        return self._near(pc)[0]

    def assign_with_dist(self, pc):
        return self._near(pc)

    def update(self, pc, n_iter, _cached=None):
        """Called once per iteration with the walkers' progress coordinates at the end of iteration n_iter (1-based)."""
        if n_iter % self.center_freq != 0 or len(self.centers) >= self.max_centers or len(pc) == 0:
            return
        if _cached is not None:
            d, pc = _cached
        else:
            _, d, pc = self._near(pc)
        j = int(np.argmax(d))
        if d[j] <= 0.0:
            self.skipped += 1
            return
        c_new = np.asarray(pc[j], dtype=np.float32).astype(np.float64)
        self.centers = np.vstack([self.centers, c_new[None, :]])
        self.added.append((int(n_iter), c_new.copy()))


@nb.njit
def _digitize_1d_asc(pc, e0):
    n = pc.shape[0]
    m = len(e0)
    out = np.empty(n, np.int64)
    for i in range(n):
        x = pc[i, 0]
        if np.isnan(x):
            out[i] = m
            continue
        lo = 0; hi = m
        while lo < hi:
            mid = (lo + hi) >> 1
            if e0[mid] <= x:
                lo = mid + 1
            else:
                hi = mid
        out[i] = lo
    return out


@nb.njit
def _digitize_2d_asc(pc, e0, e1, s1):
    n = pc.shape[0]
    m0 = len(e0); m1 = len(e1)
    out = np.empty(n, np.int64)
    for i in range(n):
        x0 = pc[i, 0]
        if np.isnan(x0):
            b0 = m0
        else:
            lo = 0; hi = m0
            while lo < hi:
                mid = (lo + hi) >> 1
                if e0[mid] <= x0:
                    lo = mid + 1
                else:
                    hi = mid
            b0 = lo
        x1 = pc[i, 1]
        if np.isnan(x1):
            b1 = m1
        else:
            lo = 0; hi = m1
            while lo < hi:
                mid = (lo + hi) >> 1
                if e1[mid] <= x1:
                    lo = mid + 1
                else:
                    hi = mid
            b1 = lo
        out[i] = b0 * s1 + b1
    return out


class RectBins:
    """Rectilinear bins: one array of interior edges per progress-coordinate dimension."""

    def __init__(self, edges):
        self.edges = [np.ascontiguousarray(e, dtype=np.float64) for e in edges]
        self.shape = [len(e) + 1 for e in self.edges]
        self.nbins = int(np.prod(self.shape))
        self._asc = all(len(e) <= 1 or bool((np.diff(e) >= 0.0).all()) for e in self.edges)

    def assign(self, pc):
        if self._asc and len(self.edges) == 1:
            return _digitize_1d_asc(np.ascontiguousarray(pc, dtype=np.float64), self.edges[0])
        if self._asc and len(self.edges) == 2:
            return _digitize_2d_asc(np.ascontiguousarray(pc, dtype=np.float64), self.edges[0], self.edges[1], self.shape[1])
        b = np.zeros(len(pc), np.int64)
        for d, e in enumerate(self.edges):
            b = b * self.shape[d] + np.digitize(pc[:, d], e)
        return b


# ----------------------------------------------------------------------------- ensembles
@nb.njit(parallel=True)
def _pcoord_slots(SID, CNT, N, W):
    """Progress coordinate from slot tables: per dimension, the weights of the species present times their counts."""
    out = np.zeros((len(N), W.shape[0]))
    for i in nb.prange(len(N)):
        for s in range(N[i]):
            c = SID[i, s]; x = float(CNT[i, s])
            for d in range(W.shape[0]):
                out[i, d] += W[d, c] * x
    return out


class DenseEnsemble:
    """Counts of every species for every walker."""

    def __init__(self, X):
        self.X = np.ascontiguousarray(X, dtype=np.int32)

    def __len__(self):
        return len(self.X)

    def take(self, idx):
        return DenseEnsemble(self.X[idx])

    def pcoord(self, W):
        return self.X @ W.T

    def reset(self, mask, x_start):
        self.X[mask] = x_start

    def dense(self, first=None):
        return self.X if first is None else self.X[:first]

    def present_max(self):
        return int((self.X > 0).sum(1).max())


class SlotEnsemble:
    """Present species only: species ids and counts in slots, and the number of slots each walker uses."""

    def __init__(self, SID, CNT, N, ns):
        self.SID, self.CNT, self.N, self.ns = SID, CNT, N, ns

    def __len__(self):
        return len(self.N)

    def take(self, idx):
        return SlotEnsemble(np.ascontiguousarray(self.SID[idx]), np.ascontiguousarray(self.CNT[idx]), np.ascontiguousarray(self.N[idx]), self.ns)

    def pcoord(self, W):
        return _pcoord_slots(self.SID, self.CNT, self.N, np.ascontiguousarray(W))

    def reset(self, mask, x_start):
        idx = np.nonzero(x_start > 0)[0]; k = len(idx)
        self.SID[mask, :k] = idx; self.CNT[mask, :k] = x_start[idx]; self.N[mask] = k

    def dense(self, first=None):
        sl = slice(None) if first is None else slice(0, first)
        SID, CNT, N = self.SID[sl], self.CNT[sl], self.N[sl]
        X = np.zeros((len(N), self.ns), np.int32)
        rr, ss = np.nonzero(np.arange(SID.shape[1])[None, :] < N[:, None])
        X[rr, SID[rr, ss]] = CNT[rr, ss]
        return X

    def present_max(self):
        return int(self.N.max())


# ----------------------------------------------------------------------------- Metal unified-memory ensembles
_PAR_THRESH = 1500000  # Apple Silicon single-core NEON beats Numba thread-pool wakeup (~0.11ms) up to ~1.5M elements


@nb.njit
def _gather_dense_2d_seq(src, dst, parents):
    m = len(parents)
    ns = src.shape[1]
    for i in range(m):
        p = parents[i]
        for s in range(ns):
            dst[i, s] = src[p, s]


@nb.njit(parallel=True)
def _gather_dense_2d_par(src, dst, parents):
    """Parallel gather directly between two Metal shared-memory buffers."""
    m = len(parents)
    ns = src.shape[1]
    for i in nb.prange(m):
        p = parents[i]
        for s in range(ns):
            dst[i, s] = src[p, s]


def _gather_dense_2d(src, dst, parents):
    if len(parents) * src.shape[1] < _PAR_THRESH:
        _gather_dense_2d_seq(src, dst, parents)
    else:
        _gather_dense_2d_par(src, dst, parents)


@nb.njit
def _pcoord_dense_sparse_seq(X, row_ptr, cols, vals, n, D):
    out = np.empty((n, D), np.float64)
    for i in range(n):
        for d in range(D):
            acc = 0.0
            for k in range(row_ptr[d], row_ptr[d + 1]):
                acc += float(X[i, cols[k]]) * vals[k]
            out[i, d] = acc
    return out


@nb.njit(parallel=True)
def _pcoord_dense_sparse_par(X, row_ptr, cols, vals, n, D):
    """Exact progress coordinate directly from int32 shared memory when W has exact integer entries."""
    out = np.empty((n, D), np.float64)
    for i in nb.prange(n):
        for d in range(D):
            acc = 0.0
            for k in range(row_ptr[d], row_ptr[d + 1]):
                acc += float(X[i, cols[k]]) * vals[k]
            out[i, d] = acc
    return out


def _pcoord_dense_sparse(X, row_ptr, cols, vals, n, D):
    if n * len(cols) < _PAR_THRESH:
        return _pcoord_dense_sparse_seq(X, row_ptr, cols, vals, n, D)
    return _pcoord_dense_sparse_par(X, row_ptr, cols, vals, n, D)


@nb.njit
def _reset_dense_inplace_seq(X, mask, x_start, n):
    ns = X.shape[1]
    for i in range(n):
        if mask[i]:
            for s in range(ns):
                X[i, s] = x_start[s]


@nb.njit(parallel=True)
def _reset_dense_inplace_par(X, mask, x_start, n):
    ns = X.shape[1]
    for i in nb.prange(n):
        if mask[i]:
            for s in range(ns):
                X[i, s] = x_start[s]


def _reset_dense_inplace(X, mask, x_start, n):
    if n * X.shape[1] < _PAR_THRESH:
        _reset_dense_inplace_seq(X, mask, x_start, n)
    else:
        _reset_dense_inplace_par(X, mask, x_start, n)


@nb.njit
def _present_max_dense_seq(X, n):
    ns = X.shape[1]
    mx = 0
    for i in range(n):
        c = 0
        for s in range(ns):
            if X[i, s] > 0:
                c += 1
        if c > mx:
            mx = c
    return mx


@nb.njit(parallel=True)
def _present_max_dense_par(X, n):
    ns = X.shape[1]
    row_max = np.empty(n, np.int32)
    for i in nb.prange(n):
        c = 0
        for s in range(ns):
            if X[i, s] > 0:
                c += 1
        row_max[i] = c
    mx = 0
    for i in range(n):
        if row_max[i] > mx:
            mx = row_max[i]
    return mx


def _present_max_dense(X, n):
    if n * X.shape[1] < _PAR_THRESH:
        return _present_max_dense_seq(X, n)
    return _present_max_dense_par(X, n)


@nb.njit
def _pcoord_slots_seq(SID, CNT, N, W, n):
    D = W.shape[0]
    out = np.zeros((n, D), np.float64)
    for i in range(n):
        ni = N[i]
        for s in range(ni):
            c = SID[i, s]
            x = float(CNT[i, s])
            for d in range(D):
                out[i, d] += W[d, c] * x
    return out


@nb.njit(parallel=True)
def _pcoord_slots_par(SID, CNT, N, W, n):
    """Progress coordinate directly from Metal shared-memory (SID, CNT, N) buffers."""
    D = W.shape[0]
    out = np.zeros((n, D), np.float64)
    for i in nb.prange(n):
        ni = N[i]
        for s in range(ni):
            c = SID[i, s]
            x = float(CNT[i, s])
            for d in range(D):
                out[i, d] += W[d, c] * x
    return out


def _pcoord_metal_slots(SID, CNT, N, W, n):
    if n * SID.shape[1] < _PAR_THRESH:
        return _pcoord_slots_seq(SID, CNT, N, W, n)
    return _pcoord_slots_par(SID, CNT, N, W, n)


@nb.njit
def _gather_slots_seq(src_SID, src_CNT, src_N, dst_SID, dst_CNT, dst_N, parents):
    m = len(parents)
    for i in range(m):
        p = parents[i]
        ni = src_N[p]
        dst_N[i] = ni
        for s in range(ni):
            dst_SID[i, s] = src_SID[p, s]
            dst_CNT[i, s] = src_CNT[p, s]


@nb.njit(parallel=True)
def _gather_slots_par(src_SID, src_CNT, src_N, dst_SID, dst_CNT, dst_N, parents):
    """Parallel active-slot gather directly between two Metal shared-memory slot buffer sets."""
    m = len(parents)
    for i in nb.prange(m):
        p = parents[i]
        ni = src_N[p]
        dst_N[i] = ni
        for s in range(ni):
            dst_SID[i, s] = src_SID[p, s]
            dst_CNT[i, s] = src_CNT[p, s]


def _gather_slots(src_SID, src_CNT, src_N, dst_SID, dst_CNT, dst_N, parents):
    if len(parents) * src_SID.shape[1] < _PAR_THRESH:
        _gather_slots_seq(src_SID, src_CNT, src_N, dst_SID, dst_CNT, dst_N, parents)
    else:
        _gather_slots_par(src_SID, src_CNT, src_N, dst_SID, dst_CNT, dst_N, parents)


@nb.njit(parallel=True)
def _pack_dense_to_slots(X, SID, CNT, N, n):
    ns = X.shape[1]
    for i in nb.prange(n):
        k = 0
        for s in range(ns):
            v = X[i, s]
            if v > 0:
                SID[i, k] = s
                CNT[i, k] = v
                k += 1
        N[i] = k


@nb.njit
def _reset_slots_inplace_seq(SID, CNT, N, mask, idx, vals, n):
    k = len(idx)
    for i in range(n):
        if mask[i]:
            for s in range(k):
                SID[i, s] = idx[s]
                CNT[i, s] = vals[s]
            N[i] = k


@nb.njit(parallel=True)
def _reset_slots_inplace_par(SID, CNT, N, mask, idx, vals, n):
    k = len(idx)
    for i in nb.prange(n):
        if mask[i]:
            for s in range(k):
                SID[i, s] = idx[s]
                CNT[i, s] = vals[s]
            N[i] = k


def _reset_slots_inplace(SID, CNT, N, mask, idx, vals, n):
    if n * len(idx) < _PAR_THRESH:
        _reset_slots_inplace_seq(SID, CNT, N, mask, idx, vals, n)
    else:
        _reset_slots_inplace_par(SID, CNT, N, mask, idx, vals, n)


@nb.njit(parallel=True)
def _copy_slots_grow(src_SID, src_CNT, src_N, dst_SID, dst_CNT, dst_N, n):
    for i in nb.prange(n):
        ni = src_N[i]
        dst_N[i] = ni
        for s in range(ni):
            dst_SID[i, s] = src_SID[i, s]
            dst_CNT[i, s] = src_CNT[i, s]


def _prepare_sparse_W(W):
    """Return (row_ptr, cols, vals) if W has exact integer weights whose int32 dot products stay exact in float64."""
    W = np.ascontiguousarray(W, dtype=np.float64)
    if W.size == 0:
        return None
    if not (W == np.trunc(W)).all():
        return None
    # Max possible magnitude of a dot product with int32 counts (< 2^31): keep well below 2^53.
    if float(np.abs(W).sum(axis=1).max()) * (2.0 ** 31) >= 2.0 ** 52:
        return None
    D, _ns = W.shape
    ptrs = [0]
    cols_list = []
    vals_list = []
    for d in range(D):
        nz = np.nonzero(W[d] != 0.0)[0]
        cols_list.append(nz.astype(np.int64))
        vals_list.append(W[d, nz].astype(np.float64))
        ptrs.append(ptrs[-1] + len(nz))
    cols = np.concatenate(cols_list) if cols_list else np.empty(0, np.int64)
    vals = np.concatenate(vals_list) if vals_list else np.empty(0, np.float64)
    return np.asarray(ptrs, np.int64), cols, vals


class MetalDenseEnsemble:
    """Dense ensemble resident in ping-pong Metal shared-memory MTLBuffers (zero memmove between iterations)."""

    def __init__(self, X_host, sparse_W=None):
        from . import _metal
        self._metal = _metal
        X_host = np.ascontiguousarray(X_host, dtype=np.int32)
        self.n, self.ns = X_host.shape
        self._cap = max(self.n, 256)
        self._buf = [None, None]
        self._view = [None, None]
        self._alloc_slot(0, self._cap)
        self._view[0][:self.n] = X_host
        self.cur = 0
        self._sparse_W = sparse_W
        self._prev_parents = None
        self._init_backup = X_host.copy()

    def _alloc_slot(self, slot, cap):
        b = self._metal.device_array((int(cap), self.ns), np.int32)
        self._buf[slot] = b
        self._view[slot] = b._mapped_view()

    @property
    def dX(self):
        return self._buf[self.cur]

    @property
    def X(self):
        return self._view[self.cur][:self.n]

    def __len__(self):
        return self.n

    def restore(self):
        """Restore the pre-segment state into the current buffer after an in-place overflow retry."""
        if self._prev_parents is not None and self._view[1 - self.cur] is not None:
            _gather_dense_2d(self._view[1 - self.cur], self._view[self.cur], self._prev_parents)
        elif self._init_backup is not None:
            self._view[self.cur][:self.n] = self._init_backup

    def take(self, idx):
        idx = np.ascontiguousarray(idx, dtype=np.int64)
        m = len(idx)
        nxt = 1 - self.cur
        if self._buf[nxt] is None or self._buf[nxt].shape[0] < m:
            self._cap = max(m, 256, int(self._cap * 1.25))
            self._alloc_slot(nxt, self._cap)
        _gather_dense_2d(self._view[self.cur], self._view[nxt], idx)
        self._prev_parents = idx
        self._init_backup = None
        self.cur = nxt
        self.n = m
        return self

    def pcoord(self, W):
        if self._sparse_W is not None:
            ptr, cols, vals = self._sparse_W
            return _pcoord_dense_sparse(self._view[self.cur], ptr, cols, vals, self.n, W.shape[0])
        return self._view[self.cur][:self.n] @ W.T

    def reset(self, mask, x_start):
        _reset_dense_inplace(self._view[self.cur], np.ascontiguousarray(mask, dtype=np.bool_),
                             np.ascontiguousarray(x_start, dtype=np.int32), self.n)

    def dense(self, first=None):
        v = self._view[self.cur][:self.n]
        return v if first is None else v[:first]

    def present_max(self):
        return int(_present_max_dense(self._view[self.cur], self.n)) if self.n else 0

    def release(self):
        self._buf = [None, None]
        self._view = [None, None]
        self._prev_parents = None
        self._init_backup = None


class MetalSlotEnsemble:
    """Compact slot-table ensemble resident in ping-pong Metal shared-memory MTLBuffers (SID, CNT, N)."""

    def __init__(self, n, C, ns, sid_dtype=np.int32):
        from . import _metal
        self._metal = _metal
        self.n = int(n)
        self.C = int(C)
        self.ns = int(ns)
        self.sid_dtype = np.dtype(sid_dtype)
        self._cap = max(self.n, 256)
        self._SID = [None, None]
        self._CNT = [None, None]
        self._N = [None, None]
        self._SID_v = [None, None]
        self._CNT_v = [None, None]
        self._N_v = [None, None]
        self._alloc_slot(0, self._cap, self.C)
        self.cur = 0
        self._prev_parents = None
        self._init_backup = None

    def _alloc_slot(self, slot, cap, C):
        m = self._metal
        s = m.device_array((int(cap), int(C)), self.sid_dtype)
        x = m.device_array((int(cap), int(C)), np.int32)
        nv = m.device_array(int(cap), np.int32)
        self._SID[slot], self._CNT[slot], self._N[slot] = s, x, nv
        self._SID_v[slot], self._CNT_v[slot], self._N_v[slot] = s._mapped_view(), x._mapped_view(), nv._mapped_view()

    @classmethod
    def from_dense(cls, X, C, ns, sid_dtype=np.int32):
        X = np.ascontiguousarray(X, dtype=np.int32)
        obj = cls(len(X), C, ns, sid_dtype=sid_dtype)
        _pack_dense_to_slots(X, obj._SID_v[0], obj._CNT_v[0], obj._N_v[0], obj.n)
        obj._init_backup = (obj._SID_v[0][:obj.n].copy(), obj._CNT_v[0][:obj.n].copy(), obj._N_v[0][:obj.n].copy())
        return obj

    @classmethod
    def from_slot_ensemble(cls, ens, C, sid_dtype=np.int32):
        obj = cls(len(ens), C, ens.ns, sid_dtype=sid_dtype)
        c_in = min(ens.SID.shape[1], C)
        obj._SID_v[0][:obj.n, :c_in] = ens.SID[:, :c_in]
        obj._CNT_v[0][:obj.n, :c_in] = ens.CNT[:, :c_in]
        obj._N_v[0][:obj.n] = ens.N
        obj._init_backup = (obj._SID_v[0][:obj.n].copy(), obj._CNT_v[0][:obj.n].copy(), obj._N_v[0][:obj.n].copy())
        return obj

    @property
    def dSID(self):
        return self._SID[self.cur]

    @property
    def dX(self):
        return self._CNT[self.cur]

    @property
    def dN(self):
        return self._N[self.cur]

    @property
    def SID(self):
        return self._SID_v[self.cur][:self.n]

    @property
    def CNT(self):
        return self._CNT_v[self.cur][:self.n]

    @property
    def N(self):
        return self._N_v[self.cur][:self.n]

    def __len__(self):
        return self.n

    def restore(self):
        """Restore the pre-segment state into the current buffers after an overflow/capacity retry."""
        if self._prev_parents is not None and self._SID_v[1 - self.cur] is not None:
            _gather_slots(self._SID_v[1 - self.cur], self._CNT_v[1 - self.cur], self._N_v[1 - self.cur],
                          self._SID_v[self.cur], self._CNT_v[self.cur], self._N_v[self.cur], self._prev_parents)
        elif self._init_backup is not None:
            s0, cnt0, n0 = self._init_backup
            c_in = s0.shape[1]
            self._SID_v[self.cur][:self.n, :c_in] = s0
            self._CNT_v[self.cur][:self.n, :c_in] = cnt0
            self._N_v[self.cur][:self.n] = n0

    def grow_capacity(self, new_C):
        """Expand slot capacity to new_C while preserving active slots."""
        new_C = int(new_C)
        if new_C == self.C:
            return
        old_bufs = (self._SID, self._CNT, self._N)
        old_s, old_x, old_n = self._SID_v[self.cur], self._CNT_v[self.cur], self._N_v[self.cur]
        cap = max(self.n, self._cap)
        self.C = new_C
        self._cap = cap
        self._SID = [None, None]
        self._CNT = [None, None]
        self._N = [None, None]
        self._SID_v = [None, None]
        self._CNT_v = [None, None]
        self._N_v = [None, None]
        self._alloc_slot(0, cap, new_C)
        _copy_slots_grow(old_s, old_x, old_n, self._SID_v[0], self._CNT_v[0], self._N_v[0], self.n)
        del old_bufs
        self.cur = 0
        self._prev_parents = None
        self._init_backup = (self._SID_v[0][:self.n].copy(), self._CNT_v[0][:self.n].copy(), self._N_v[0][:self.n].copy())

    def take(self, idx):
        idx = np.ascontiguousarray(idx, dtype=np.int64)
        m = len(idx)
        nxt = 1 - self.cur
        if self._SID[nxt] is None or self._SID[nxt].shape[0] < m or self._SID[nxt].shape[1] != self.C:
            self._cap = max(m, 256, int(self._cap * 1.25))
            self._alloc_slot(nxt, self._cap, self.C)
        _gather_slots(self._SID_v[self.cur], self._CNT_v[self.cur], self._N_v[self.cur],
                      self._SID_v[nxt], self._CNT_v[nxt], self._N_v[nxt], idx)
        self._prev_parents = idx
        self._init_backup = None
        self.cur = nxt
        self.n = m
        return self

    def pcoord(self, W):
        return _pcoord_metal_slots(self._SID_v[self.cur], self._CNT_v[self.cur], self._N_v[self.cur],
                                   np.ascontiguousarray(W, dtype=np.float64), self.n)

    def reset(self, mask, x_start):
        cache = getattr(self, "_reset_cache", None)
        if cache is None or cache[0] is not x_start:
            idx = np.nonzero(x_start > 0)[0].astype(self.sid_dtype)
            vals = x_start[idx].astype(np.int32)
            self._reset_cache = (x_start, idx, vals)
        else:
            _, idx, vals = cache
        _reset_slots_inplace(self._SID_v[self.cur], self._CNT_v[self.cur], self._N_v[self.cur],
                             np.ascontiguousarray(mask, dtype=np.bool_), idx, vals, self.n)

    def dense(self, first=None):
        m = self.n if first is None else min(self.n, int(first))
        SID = self._SID_v[self.cur][:m]
        CNT = self._CNT_v[self.cur][:m]
        N = self._N_v[self.cur][:m]
        X = np.zeros((m, self.ns), np.int32)
        rr, ss = np.nonzero(np.arange(SID.shape[1])[None, :] < N[:, None])
        X[rr, SID[rr, ss]] = CNT[rr, ss]
        return X

    def present_max(self):
        return int(self._N_v[self.cur][:self.n].max()) if self.n else 0

    def release(self):
        self._SID = [None, None]
        self._CNT = [None, None]
        self._N = [None, None]
        self._SID_v = [None, None]
        self._CNT_v = [None, None]
        self._N_v = [None, None]
        self._prev_parents = None
        self._init_backup = None


# ----------------------------------------------------------------------------- engines
class Engine:
    """One kernel on one device, with the retries a long run needs (more slots, coarser fixed-point scale)."""

    def __init__(self, model, kind, device, present_max, limit=1.0, rule_model=None, options=None, max_launch_events=None):
        self.model, self.kind, self.device, self.limit, self.rule_model = model, kind, device, limit, rule_model
        # None (default): a GPU segment is split from the previous segment's measured rate (wall clock; KNOWN_ISSUES #40).
        # A number: chunks = ceil(1.5 x expected events / max_launch_events) on BOTH devices, no clock - the launch
        # split, and so the trajectories, are the same on every machine and in every process, and GPU = CPU.
        self.max_launch_events = None if max_launch_events is None else float(max_launch_events)
        if self.max_launch_events is not None and not self.max_launch_events > 0:
            raise ValueError("max_launch_events must be a positive number of events (or None)")
        self.options = dict(options or {})                  # keyword arguments for the kernel's engine class
        if kind.startswith("rule") and rule_model is None:
            raise ValueError("the rule-level engine needs the model as rules (rule_model)")
        self.cap = self.capacity(present_max)
        self.rate = None                                    # events per second in the last segment
        self.max_total = None
        self.build()

    def chunks(self, expected_events):
        """Launches for one segment: from the expected events only when max_launch_events is set (machine-independent),
        else on the GPU from the last measured rate (launches <= limit seconds; depends on the machine and on JIT time)."""
        if not expected_events:
            return 1
        if self.max_launch_events is not None:
            return max(1, int(math.ceil(1.5 * expected_events / self.max_launch_events)))
        if self.device == "gpu" and self.rate:
            return max(1, int(math.ceil(1.5 * expected_events / self.rate / self.limit)))
        return 1

    def capacity(self, present):
        ns = self.model.ns
        if self.kind.startswith("rule"):
            return rule_capacity(present, ns)
        cap = ck.capacity_for(present, ns, 2.0)
        # Avoid repeated early shader/layout rebuilds (32 -> 48 -> 64) as a sparse x0 ensemble grows
        if self.device == "gpu" and ns >= 64:
            cap = max(cap, 64)
        return cap

    def _grow_cap(self, need):
        """Geometric capacity growth to amortize engine/shader rebuilds across a growing ensemble."""
        ns = self.model.ns
        max_cap = ns if self.kind.startswith("rule") else ((ns + 15) // 16) * 16
        return min(max(int(need), int(self.cap) * 2), max_cap)

    def build(self):
        from . import make_engine
        from ._backend import get_backend
        old = getattr(self, "eng", None)
        if old is not None and hasattr(old, "release"):    # free the previous engine's device buffers first
            old.release()
        m = self.model
        if self.kind.startswith("rule"):                     # fastest measured form; the layout on the GPU follows the capacity
            species = "bitmap" if "bitmap" in self.kind else "scan"
            rules = "incr" if self.kind.endswith("+incr") else "generated"     # rule rates kept per walker, or recomputed per event
            if self.device == "gpu":
                self.eng = rk.GpuEngineR(self.rule_model, self.cap, species=species, rules=rules,
                                         backend=get_backend("auto"), reuse_workspace=True, prefer_aosoa=True)
            else:
                self.eng = rk.CpuEngineR(self.rule_model, self.cap, species=species, rules=rules)
        else:
            capacity = self.cap if self.kind == "compact" else None
            options = dict(self.options)
            if self.kind in ("compact", "generated") and self.device == "gpu":
                # one engine at a time, segments of the same walker count: the workspace stays
                options.setdefault("reuse_workspace", True)
            self.eng = make_engine(m, self.kind, self.device, capacity=capacity, **options)
        self.scale_bits = m.scale_bits

    def _supports_metal_inplace(self):
        """True if this engine can run zero-copy unified-memory Metal segments in place."""
        if self.device != "gpu":
            return False
        be = getattr(self.eng, "backend", None)
        if be is None or getattr(be, "name", None) != "metal":
            return False
        if self.kind in ("generated", "species-centred"):
            return hasattr(self.eng, "run_metal_inplace") and not getattr(self.eng, "guard", False)
        if self.kind == "compact":
            tr = getattr(self.eng, "tr", ())
            return (hasattr(self.eng, "run_metal_slots_inplace")
                    and "SID" not in tr and "X" not in tr
                    and not getattr(self.eng, "sort", False))
        if self.kind.startswith("rule"):
            use_aosoa = bool(getattr(getattr(self.eng, "_kernels", None), "use_aosoa", False))
            tr = getattr(self.eng, "_tr", ())
            return (hasattr(self.eng, "run_metal_slots_inplace")
                    and getattr(self.eng, "state", None) == "lean"
                    and (use_aosoa or ("SID" not in tr and "XC" not in tr)))
        return False

    def release(self):
        if hasattr(self.eng, "release"):
            self.eng.release()

    def run(self, ens, seed, tau, expected_events=None, inplace=False, sparse_W=None):
        """Propagate an ensemble for one segment. Returns (new ensemble, events per walker, kernel seconds),
        or (None, None, None) if the total rate left the fixed-point range."""
        ns = self.model.ns
        while True:
            use_metal_zc = bool(inplace and self._supports_metal_inplace())
            chunks = self.chunks(expected_events)
            if use_metal_zc and self.kind in SLOT_KINDS:
                need = self.capacity(ens.present_max())
                if need > self.cap:
                    self.cap = self._grow_cap(need); self.build()
                    if not self._supports_metal_inplace():
                        continue
                sid_dt = getattr(self.eng, "sid_dtype", np.int32) if self.kind == "compact" else np.int32
                if not isinstance(ens, MetalSlotEnsemble) or ens.sid_dtype != np.dtype(sid_dt):
                    if isinstance(ens, (SlotEnsemble, MetalSlotEnsemble)):
                        ens = MetalSlotEnsemble.from_slot_ensemble(ens, self.cap, sid_dtype=sid_dt)
                    else:
                        ens = MetalSlotEnsemble.from_dense(ens.dense(), self.cap, ns, sid_dtype=sid_dt)
                elif ens.C != self.cap:
                    ens.grow_capacity(self.cap)
                o = self.eng.run_metal_slots_inplace(ens.dSID, ens.dX, ens.dN, len(ens), seed, tau, chunks)
                flag = o["flag"]
                if flag is not None:
                    ens.restore()
                out = ens if flag is None else None
            elif use_metal_zc and self.kind in ("generated", "species-centred"):
                if not isinstance(ens, MetalDenseEnsemble):
                    ens = MetalDenseEnsemble(ens.dense(), sparse_W=sparse_W)
                o = self.eng.run_metal_inplace(ens.dX, len(ens), seed, tau, chunks)
                ev = o["events"]
                ev_sum, mx_max, has_neg, has_badsel = _ev_mx_stats(ev, o["max_total"], sk.BADSEL)
                flag = None
                if has_neg:
                    flag = "badsel" if has_badsel else "overflow"
                    ens.restore()
                else:
                    self._last_ev_sum = int(ev_sum)
                    self.rate = max(float(ev_sum), 1.0) / max(o["seconds"], 1e-9)
                    self.max_total = float(mx_max) / 2.0 ** self.scale_bits
                    return ens, ev, o["seconds"]
                out = None
            elif self.kind in SLOT_KINDS:
                need = self.capacity(ens.present_max())                    # keep twice the slots any walker uses now,
                if need > self.cap:                                        # so that running out mid-segment (a wasted segment) is rare
                    self.cap = self._grow_cap(need); self.build()
                if isinstance(ens, (SlotEnsemble, MetalSlotEnsemble)):
                    SID, CNT = self.eng.fit(ens.SID, ens.CNT); N = ens.N
                else:
                    SID, CNT, N = self.eng.pack(ens.X)
                o = self.eng.segment_slots(SID, CNT, N, seed, tau, chunks)
                flag = o["flag"]
                out = SlotEnsemble(o["SID"], o["CNT"], o["N"], ns) if flag is None else None
            else:
                o = self.eng.segment(ens.dense(), seed, tau, chunks)
                ev = o["events"]
                ev_sum, mx_max, has_neg, has_badsel = _ev_mx_stats(ev, o["max_total"], sk.BADSEL)
                flag = None
                if has_neg:
                    flag = "badsel" if has_badsel else "overflow"
                else:
                    self._last_ev_sum = int(ev_sum)
                    self.rate = max(float(ev_sum), 1.0) / max(o["seconds"], 1e-9)
                    self.max_total = float(mx_max) / 2.0 ** self.scale_bits
                    return DenseEnsemble(o["X"]), ev, o["seconds"]
                out = None
            if flag is None:
                ev = o["events"]
                ev_sum, mx_max, _, _ = _ev_mx_stats(ev, o["max_total"], sk.BADSEL)
                self._last_ev_sum = int(ev_sum)
                self.rate = max(float(ev_sum), 1.0) / max(o["seconds"], 1e-9)
                self.max_total = float(mx_max) / 2.0 ** self.scale_bits
                return out, ev, o["seconds"]
            if flag == "capacity":
                self.cap = min(self.cap * 2, ns if self.kind.startswith("rule") else ((ns + 15) // 16) * 16)
                self.build()
            elif flag == "overflow":
                return None, None, None                     # the caller lowers the scale and rebuilds every engine
            elif flag == "miss":
                raise RuntimeError("the rule-level kernel met a rule and species that are not in its dictionary")
            else:
                raise RuntimeError("kernel error: a selection ran off its list")


def candidates(model, device, rule_model=None):
    """Engines worth timing for this model. The generated kernel only where it compiles quickly and can win;
    the reaction-centred kernel only for small networks (it stores a rate per reaction per walker); the rule-level
    kernel where the model is also given as rules."""
    if model.has_functions:                                  # only these two evaluate functional rate laws
        return (["generated"] if model.nr <= (400 if device == "gpu" else 130) else []) + ["compact"]
    rule = ["rule", "rule+bitmap", "rule+incr", "rule+bitmap+incr"] if rule_model is not None else []
    if device == "gpu":
        return (["generated"] if model.nr <= 400 else []) + ["compact", "species-centred"] + rule
    return (["generated"] if model.nr <= 130 else []) + ["compact"] + (["reaction-centred"] if model.nr <= 1000 else []) + rule


def bytes_per_walker(model, kind, cap, rule_model=None):
    if kind.startswith("rule"):
        hc = 1 << max(4, int(math.ceil(math.log2(2 * cap))))
        return (cap * 8 + hc * 2 + rule_model.P * 8 + rule_model.R * 8 + (rule_model.P * ((cap + 63) >> 6) * 8 if "bitmap" in kind else 0)
                + (rk.cum_columns("incr", rule_model.R) * 8 if kind.endswith("+incr") else 0) + 28)
    if kind == "generated":
        return model.ns * 4 + 24
    if kind == "compact":
        return cap * 28 + (cap >> 4) * 8 + model.ns * (1 if cap <= 255 else 2) + (model.nwords + 1) * 8 + 64 + 8 * (model.nobs + model.nfn)
    if kind == "species-centred":
        return model.ns * 20 + model.nwords * 8 + 512
    return model.tree(6)[3] * 8 + model.ns * 4 + model.nwords * 8


# ----------------------------------------------------------------------------- the loop
class WeightedEnsemble:
    def __init__(self, model, pcoord, bins, target_count, tau, target=None, engine="auto", device="auto",
                 seed=1, sort=True, headroom_bits=6, start=None, verbose=False, rule_model=None, allow=None, engine_options=None,
                 max_launch_events=None, zero_copy="auto", resample_streams=False, resampler=None):
        """
        model         network.NetModel (ezgillespz.load_net)
        pcoord        (dimensions, species) weights, or a list of group names from the .net file
        bins          object with .assign(pcoord array) -> bin index per walker (RectBins, AdaptiveVoronoiBins); if it
                      also has .update(pcoord array, iteration), that is called once per iteration with the walkers'
                      end points, before the next segment (adaptive binning)
        target_count  walkers per occupied bin
        tau           segment length
        target        function(pcoord array) -> boolean mask of walkers to recycle, or None
        engine        "auto", "generated", "compact", "species-centred", "reaction-centred", "rule", "rule+bitmap",
                      "rule+incr" or "rule+bitmap+incr"
        rule_model    rule_kernel.RuleModel whose .net is `model` (needed for the rule-level engines; with "auto" they are then candidates)
        allow         with engine="auto": only these engines are candidates (default: all that suit the model)
        engine_options  {engine: keyword arguments}, e.g. {"compact": {"layout": "core", "sort": True}} (compact_kernel)
        sort          order of the walkers before each segment, by their parent's event count: True or "asc" (fewest
                      first; the default), "desc" (most first, so the busiest start in the GPU's first round of
                      threads), False (as resampling left them). docs/RESULTS.md §13: "desc" was as fast or faster
                      than "asc" on every ensemble measured, up to 1.40x; sorting at all cost 4-10 % where walkers
                      differ in cost per event rather than in number of events. The order decides which walker gets
                      which random numbers, so it changes trajectories (not their distribution).
        device        "auto", "gpu" or "cpu"
        start         dense counts of the starting state (default: the model's initial state)
        max_launch_events  None (default): a GPU segment is cut into launches of at most ~1 s from the previous
                      segment's measured kernel rate, so the launch split - and with it which trajectories are drawn,
                      not their law - depends on the machine's speed and on the first segment's JIT compile
                      (KNOWN_ISSUES #40). A number N: every segment, on the GPU and on the CPU, is cut into
                      ceil(1.5 x expected events / N) launches, the expected events being the parents' event counts
                      of the previous segment - no clock, so a run is bit-reproducible across processes and machines
                      and the CPU reproduces the GPU walker for walker. Pick N so one launch of N events stays well
                      under the Windows watchdog's ~2 s on the slowest GPU used (e.g. 2e8 at >= 400 M events/s).
                      With engine="auto" the probe still chooses the engine by timing: name the engine as well.
        resample_streams  False (default): resampling draws serially from Numba's np.random state (seeded from seed),
                      keeping trajectories identical to earlier versions. True: each bin draws from its own splitmix64
                      stream (seed, iteration, bin) and bins are resampled in parallel across CPU threads (same law,
                      different merge choices; independent of thread count and other ensembles).
        """
        self.model, self.bins, self.target_count, self.tau, self.target = model, bins, int(target_count), float(tau), target
        self.resampler = resampler
        if self.bins is None and self.resampler is None:
            raise ValueError("either bins or resampler must be provided")
        self.rule_model = rule_model
        self.engine_options = dict(engine_options or {})
        self.max_launch_events = max_launch_events
        if rule_model is not None and rule_model.net is not model:
            raise ValueError("rule_model must be built on the same network object as model")
        if callable(pcoord):
            self._pcoord_fn = pcoord
            self.W = None
            self._W_sparse = None
        else:
            self._pcoord_fn = None
            if isinstance(pcoord, (list, tuple)) and isinstance(pcoord[0], str):
                pcoord = np.array([model.groups[g] for g in pcoord])
            self.W = np.atleast_2d(np.asarray(pcoord, dtype=np.float64))
            self._W_sparse = _prepare_sparse_W(self.W)
        self.x_start = np.asarray(model.x0 if start is None else start, dtype=np.int32)
        if device == "auto":
            from . import gpu_available
            device = "gpu" if gpu_available() else "cpu"
        if sort not in (True, False, "asc", "desc"):
            raise ValueError("sort must be True, False, 'asc' or 'desc'")
        if zero_copy == "auto":
            from ._backend import gpu_backend_name
            self.zero_copy = (device == "gpu" and gpu_backend_name() == "metal")
        else:
            self.zero_copy = bool(zero_copy)
        self.device, self.sort, self.headroom, self.verbose = device, sort, headroom_bits, verbose
        self.rng_seed = int(seed)
        self.resample_streams = bool(resample_streams)
        init_n = getattr(resampler, "n_walkers", None) if resampler is not None else None
        init_n = int(init_n) if init_n is not None else self.target_count
        self.ens = DenseEnsemble(np.tile(self.x_start, (init_n, 1)))
        if self._pcoord_fn is not None:
            pc0 = np.atleast_2d(np.asarray(self._pcoord_fn(DenseEnsemble(self.x_start[None, :])), dtype=np.float64))
            self.pc_start = pc0[0]
        else:
            self.pc_start = self.x_start.astype(np.float64) @ self.W.T
        self.w = np.full(init_n, 1.0 / init_n)
        self.key = np.zeros(init_n, np.int64)
        self.iteration = 0
        self.flux, self.n_walkers, self.events = [], [], []
        self.timing = {"propagate": 0.0, "kernel": 0.0, "pcoord_bins": 0.0, "resample": 0.0, "gather": 0.0, "bin_update": 0.0}
        self._set_scale()
        self.engine_request = engine
        self.engines = {}
        self.allow = allow
        cand = self._candidates()
        self.engine = self._get(engine if engine != "auto" else ("generated" if "generated" in cand else "compact" if "compact" in cand else cand[0]))
        self.probed = engine != "auto"
        if not self.resample_streams:
            _seed(self.rng_seed)

    # ---- fixed-point scale: from the largest total rate in the current ensemble, with headroom
    def _set_scale(self, extra=0):
        X = self.ens.dense(min(len(self.ens), 4096))
        self.model.note_states(X)                            # sizes the function tables
        a = self.model.propensities(X).sum(1).max()
        if not np.isfinite(a):
            raise ValueError("a rate function is infinite at a state in the ensemble")
        bits = 62 - self.headroom - extra - int(math.ceil(math.log2(max(a, 1e-300))))
        while True:
            try:
                self.model.set_scale(bits)
                if self.rule_model is not None:              # the same scale for the rule constants
                    self.rule_model.set_scale(bits)
                break
            except ValueError:
                bits += 1
                if bits > 62 - int(math.ceil(math.log2(max(a, 1e-300)))):
                    raise

    def _candidates(self):
        cand = candidates(self.model, self.device, self.rule_model)
        if self.allow is not None:
            cand = [k for k in cand if k in self.allow]
            if not cand:
                raise ValueError("none of the allowed engines suits this model")
        return cand

    def _get(self, kind):
        if kind not in self.engines:
            self.engines[kind] = Engine(self.model, kind, self.device, self.ens.present_max(), rule_model=self.rule_model,
                                        options=self.engine_options.get(kind), max_launch_events=self.max_launch_events)
        return self.engines[kind]

    def _rescale(self):
        """The total rate left the fixed-point range: coarser scale, engines rebuilt."""
        self.headroom += 4
        if self.headroom > 44:
            raise RuntimeError("the total rate keeps leaving the fixed-point range; a rate function may be unbounded")
        self._set_scale()
        kinds = list(self.engines)
        self.engines = {}
        for k in kinds:
            self._get(k)
        self.engine = self.engines[self.engine.kind]

    def memory_budget(self):
        """Bytes one engine may use for the ensemble: half the free GPU memory, or 2 GB on the host."""
        if self.device == "gpu":
            from ._backend import get_backend
            try:
                backend = get_backend("auto")
                return backend.memory_budget() if backend else 2 * 2 ** 30
            except Exception:
                return 2 * 2 ** 30
        return 2 * 2 ** 30

    def probe(self):
        """Time each candidate engine on a short segment of the current ensemble; keep the fastest."""
        best, best_rate, report = None, 0.0, {}
        budget = self.memory_budget()
        for kind in self._candidates():
            cap = rule_capacity(self.ens.present_max(), self.model.ns) if kind.startswith("rule") else ck.capacity_for(self.ens.present_max(), self.model.ns, 2.0)
            if bytes_per_walker(self.model, kind, cap, self.rule_model) * len(self.ens) > budget:
                continue                                    # would not fit: not a candidate at this ensemble size
            e = self._get(kind)
            e.run(self.ens, 1, self.tau / 50)                # compile and warm up on the full ensemble (same slot capacity as the timed run)
            e1, ev, sec = e.run(self.ens, 12345, self.tau / 5)
            if e1 is None:
                continue
            report[kind] = ev.sum() / max(sec, 1e-9)
            if report[kind] > best_rate:
                best, best_rate = e, report[kind]
        self.engine = best or self.engine
        self.engines = {self.engine.kind: self.engine}       # the others would only cost rebuilds when the scale changes
        self.probed = True
        self.probe_report = report
        if self.verbose:
            print("    engine probe (million events/s): %s -> %s" % (", ".join("%s %.1f" % (k, v / 1e6) for k, v in report.items()), self.engine.kind))

    def release(self):
        """Drop retained GPU workspaces and unified-memory ping-pong ensemble buffers."""
        for e in self.engines.values():
            e.release()
        if hasattr(self.ens, "release"):
            self.ens.release()

    def step(self):
        t0 = time.perf_counter()
        expected = float(self.key.sum()) if self.iteration > 0 else None
        while True:
            ens1, ev, sec = self.engine.run(self.ens, _inputs.step_seed(self.rng_seed, self.iteration), self.tau, expected,
                                            inplace=self.zero_copy, sparse_W=self._W_sparse)
            if ens1 is not None:
                break
            self._rescale()
        near_limit = self.engine.max_total * 4.0 > 2.0 ** (62 - self.model.scale_bits)      # within two bits of the range
        t1 = time.perf_counter()
        if self._pcoord_fn is not None:
            pc = np.asarray(self._pcoord_fn(ens1), dtype=np.float64)
            if pc.ndim == 1 and pc.shape[0] == len(ens1):
                pc = pc[:, None]
            elif pc.ndim != 2 or pc.shape[0] != len(ens1):
                # a (D, N) result must not be reshaped: its rows would mix several walkers' values
                raise ValueError("pcoord callable must return shape (N,) or (N, D) with N = %d walkers; got %s"
                                 % (len(ens1), pc.shape))
        else:
            pc = ens1.pcoord(self.W)
        flux = 0.0
        pc_end = pc                                                             # where the walkers ended (adaptive bins learn from it)
        if self.target is not None:
            hit = self.target(pc)
            if hit.any():
                flux = float(self.w[hit].sum())
                pc_end = pc.copy()
                ens1.reset(hit, self.x_start)
                pc[hit] = self.pc_start
        cached_voronoi = None
        if self.bins is not None:
            if hasattr(self.bins, "assign_with_dist"):
                b, d_v, pc_v = self.bins.assign_with_dist(pc)
                if pc_end is pc:
                    cached_voronoi = (d_v, pc_v)
            else:
                b = self.bins.assign(pc)
        else:
            b = None
        t2 = time.perf_counter()
        self.last = {"pcoord": pc, "weights": self.w, "bins": b}                # the ensemble at the end of the segment, before resampling
        if self.resampler is not None:
            from .we_resamplers import validate_resampling
            w2, parents = self.resampler(
                pc, self.w, ens=ens1, seed=self.rng_seed, iteration=self.iteration, target_count=self.target_count
            )
            w2, parents = validate_resampling(self.w, w2, parents)
        elif self.resample_streams:
            w2, parents = resample(b, self.w, self.target_count, seed=self.rng_seed, iteration=self.iteration)
        else:
            w2, parents = resample(b, self.w, self.target_count)
        key = ev[parents]
        if self.sort:                                                           # next segment: walkers with similar event counts side by side
            desc = (self.sort == "desc")
            if self.device != "cpu" and len(key) > 0:
                ok_cs, w2_s, par_s, key_s = _sort_by_key_counting(w2, parents, key, desc)
                if ok_cs:
                    w2, parents, key = w2_s, par_s, key_s
                else:
                    order = np.argsort(-key if desc else key, kind="stable")
                    w2, parents, key = w2[order], parents[order], key[order]
            else:
                order = np.argsort(-key if desc else key, kind="stable")
                if self.device == "cpu":                                        # CPU threads take contiguous blocks of walkers: deal the
                    T = max(1, nb.get_num_threads())                            # sorted walkers out to the threads in turn, so the blocks
                    order = np.concatenate([order[t::T] for t in range(T)])     # carry equal work
                w2, parents, key = w2[order], parents[order], key[order]
        if hasattr(self.bins, "update"):                                        # adaptive bins: new centres for the next iteration
            t5 = time.perf_counter()
            if cached_voronoi is not None:
                self.bins.update(pc_end, self.iteration + 1, _cached=cached_voronoi)
            else:
                self.bins.update(pc_end, self.iteration + 1)
            self.timing["bin_update"] = self.timing.get("bin_update", 0.0) + time.perf_counter() - t5
        t3 = time.perf_counter()
        self.ens, self.w, self.key = ens1.take(parents), w2, key
        t4 = time.perf_counter()
        self.timing["propagate"] += t1 - t0; self.timing["kernel"] += sec; self.timing["pcoord_bins"] += t2 - t1
        self.timing["resample"] += t3 - t2; self.timing["gather"] += t4 - t3
        self.flux.append(flux); self.n_walkers.append(len(ev))
        self.events.append(getattr(self.engine, "_last_ev_sum", None) if getattr(self.engine, "_last_ev_sum", None) is not None else int(ev.sum()))
        self.iteration += 1
        if near_limit:
            self._rescale()
        if not self.probed and self.iteration == 3:
            self.probe()

    def run(self, n_iter, observe=None):
        """Run n_iter iterations. observe(we) is called after each one (we.last holds the pre-resampling ensemble)."""
        out = []
        for _ in range(n_iter):
            self.step()
            if observe is not None:
                out.append(observe(self))
        return out
