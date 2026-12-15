"""Checks of the arguments every engine's segment() takes (sweep 28 Nov 2026, N2 / N3).

The walkers stop on ``t > tau``, which is never true for NaN, and they read X[i, :ns] without looking at X's shape or
values; these checks run once per call on the host, before anything is launched.
"""
import numpy as np

_I32 = 2 ** 31
TAU_MAX = 2.0 ** 127


def segment_args(X, ns, tau, chunks=1):
    """Raise ValueError unless X is (n, ns) of whole numbers 0 <= x < 2^31, 0 <= tau < inf (not NaN) and chunks >= 1.
    Returns X as given (each engine makes its own int32 copy). X None: tau and chunks only (slot-table entry points)."""
    if not (0 <= tau < np.inf):                          # also NaN; inf never ends a walker that does not absorb
        raise ValueError("segment: tau must be finite and >= 0, got %r" % (tau,))   # (sweep 1 Dec F4)
    if tau >= TAU_MAX:                                   # float32 waiting times saturate there (sweep 1 Dec K1)
        raise ValueError("segment: tau %r is beyond the clock's range (< 2^127 time units): rescale time" % (tau,))
    if isinstance(chunks, bool) or int(chunks) != chunks or chunks < 1:
        raise ValueError("segment: chunks must be a whole number >= 1, got %r" % (chunks,))
    if X is None:
        return X
    A = np.asarray(X)
    if A.ndim != 2 or A.shape[1] != ns:
        raise ValueError("segment: X must have shape (n walkers, %d species), got %s" % (ns, A.shape))
    if A.size == 0:
        return X
    if A.dtype.kind == "b" or A.dtype.kind not in "iuf":
        raise ValueError("segment: X must hold molecule counts (integers), got dtype %s" % A.dtype)
    if A.dtype.kind == "f" and not (np.isfinite(A).all() and (A == np.floor(A)).all()):
        raise ValueError("segment: X holds counts that are not whole numbers")
    lo, hi = A.min(), A.max()
    if lo < 0:
        raise ValueError("segment: X holds a negative count (%r)" % (lo,))
    if hi >= _I32:
        raise ValueError("segment: X holds a count >= 2^31 (%r); the kernels keep counts in int32" % (hi,))
    return X


def check_seed(seed):
    """Raise ValueError unless seed is a whole number >= 0 (Python or NumPy integer; a SeedSequence or bit generator
    passes through). -1 and 1.5 reached NumPy and came back as its own error, naming no argument (audit 1 Dec)."""
    if isinstance(seed, (bool, np.bool_, float, np.floating, str, bytes)) or \
            (isinstance(seed, (int, np.integer)) and seed < 0):
        raise ValueError("segment: seed must be a whole number >= 0, got %r" % (seed,))
    return seed


STEP_SEED_BASE = 1000003
_STEP_SEED_FAR = 1 << 128


def step_seed(seed, k):
    """The seed of step k of a run started with `seed`: seed * 1000003 + k, as before, for k < 1000003 (so recorded
    runs replay). From k = 1000003 that formula would repeat step 0 of run seed + 1 (audit 1 Dec): there the step's
    seed is 2^128 plus the Cantor pair of (seed, k), above every value of the first form, and distinct for each
    (seed, k). Every engine reads the seed through NumPy's default_rng, which takes integers of any size."""
    seed, k = int(check_seed(seed)), int(k)
    if k < 0:
        raise ValueError("step_seed: step %d < 0" % k)
    if k < STEP_SEED_BASE:
        return seed * STEP_SEED_BASE + k
    if seed * STEP_SEED_BASE + STEP_SEED_BASE >= _STEP_SEED_FAR:
        raise ValueError("step_seed: seed %d is too large for runs past 1000003 steps (below 2^108)" % seed)
    return _STEP_SEED_FAR + (seed + k) * (seed + k + 1) // 2 + k


def rule_counts_args(X, ns, wide):
    """The rule engines' pack(): X as segment_args checks it, but copy numbers up to 2^62 in state "wide" (64-bit
    counts) and below 2^31 in "lean" (sweep 29 Nov R3: negative counts were dropped and fractions cast)."""
    A = np.asarray(X)
    if A.ndim != 2 or A.shape[1] != ns:
        raise ValueError("segment: X must have shape (n walkers, %d species), got %s" % (ns, A.shape))
    if A.size == 0:
        return X
    if A.dtype.kind == "b" or A.dtype.kind not in "iuf":
        raise ValueError("segment: X must hold molecule counts (integers), got dtype %s" % A.dtype)
    if A.dtype.kind == "f" and not (np.isfinite(A).all() and (A == np.floor(A)).all()):
        raise ValueError("segment: X holds counts that are not whole numbers")
    lo, hi = A.min(), A.max()
    if lo < 0:
        raise ValueError("segment: X holds a negative count (%r)" % (lo,))
    if wide and hi >= 2 ** 62:
        raise ValueError("segment: X holds a count >= 2^62 (%r)" % (hi,))
    if not wide and hi >= _I32:
        raise ValueError("a copy number above 2^31: use state 'wide'")
    return X
