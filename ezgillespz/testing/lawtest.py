r"""lawtest.py - theory (S38): one vetted set of two-sample law tests + a verdict writer for engine checks.

QUESTION. Every engine check (identity checks, prototype checks, toy models) compares an engine sample with
a reference sample and ends in a VERDICT line. In Nov 2026, 45 such scripts each defined their own chi2 / two_sample /
verdict, copied script to script, with different merge rules and different handling of the degenerate case. Four of the
seven variants audited in notes/S38_lawtest.md return p = 1.0 (or skip the test) when merging leaves fewer than two
cells - a silent PASS on small or unbalanced samples. This module is the one copy to import instead.

WHAT IT GIVES (all tests two-sample, H0: both samples i.i.d. from one law; a, b independent):
  counts(a, b)   integer-valued samples (counts, event numbers, ticks). Pearson chi-square homogeneity on adjacent value
                 cells merged left to right until the smaller sample's expected count is >= 5 (the partition depends on
                 the POOLED sample only, so the test is valid conditional on it). No Yates correction.
                 If the merge leaves < 2 cells while the pooled sample has >= 2 distinct values, the p-value comes from
                 the exact conditional (permutation) law of the raw table instead: B seeded multivariate-hypergeometric
                 draws of the KS distance max |F_a - F_b|, p = (1 + #{T* >= T}) / (B + 1) (1.2: with exactly two pooled
                 values, the exact hypergeometric p - no floor). There is NO path that
                 returns "not tested" as a pass.
  cats(a, b)     hashable categories (outcome labels, tuples). Same, categories with small pooled expectation merged
                 into one "other" cell; permutation fallback as above.
  cont(a, b)     real-valued samples (times). Two-sample KS (scipy, exact for small n) when there are no ties; with
                 ties, the values are discrete and the test is counts() on their ranks.
  gof_counts(x, law) / gof_cats(x, law) / gof_cont(x, cdf)   (1.2) ONE-sample tests against a known law. Cells
                 merged by the law alone (expected >= 5); < 2 cells -> exact binomial (2 cells) or a Monte Carlo p from
                 the law; a draw the law gives probability 0 -> p 0 ('impossible'). Same no-silent-path rule.
  mean_z(a, b)   Welch z of the means, reported as a two-sided normal p (for a pre-registered mean bar).
  mde(sd, n_a, n_b, bar, power)   the smallest mean shift the check can see: size N with it BEFORE claiming a check
                 excludes a fault (calibration Q4: no test sees +1 on 2 % of draws at n 20000).
  Report         say() / section() / check() (a non-statistical assert: identity, consistency) / the tests above as
                 methods that record a row / control(...) (a planted fault that MUST be rejected: p < control_bar, else
                 the check has no power and the VERDICT is FAIL) / verdict() -> prints the rows, the family rule and a
                 line `VERDICT: PASS|FAIL ...` for a script to parse.
  Family rule    pre-register one: rule="each" (every test p >= bar; the project's habit, default bar 1e-3; the
                 printout gives the Bonferroni bound m x bar on a false FAIL) or rule="holm" (Holm at family level
                 alpha). Controls are not in the family.

    import lawtest as LT
    R = LT.Report("check_c2b", out="results_check_c2b.txt", rule="each", bar=1e-3)
    R.section("I", "identity"); R.check("arrays equal", ok, why)
    R.section("L", "law vs reference.lineage()")
    R.cats("L0 outcome", out_ref, out_eng); R.cont("L1 t_div", td_ref, td_eng); R.counts("L2b PB", pb_ref, pb_eng)
    R.control("L2b PB +1 planted", pb_ref, pb_eng + 1)
    R.verdict()                       # prints every row, the section verdicts and `VERDICT: PASS ...`
  Plain functions return a Test(p, stat, df, method, cells, n_a, n_b, note): LT.counts(a, b).p

A PASS is evidence at the sample sizes and observables tested, never a proof; power against a given fault is the
caller's to show (control()). Calibration: lawtest_calib.py (pre-registered) -> results_lawtest_calib.txt.
Kernel copy: none (numpy / scipy only). Theory, 13 Nov 2026.
"""
import hashlib
import math
import os
import sys
from dataclasses import dataclass

import numpy as np
from scipy import stats

VERSION = "lawtest 1.2.2 (1 Dec 2026)"   # 1.1: mde(); 1.2: gof_*(), exact 2-value fallback, perm floor flagged (S38 s5); 1.2.1 (package): a NaN p-value fails the verdict; 1.2.2 (package, sweep 1 Dec F7 F8 F10): NaN / inf draws and float64 magnitudes >= 2^53 refused (SampleRefused; a Report row FAILs), mixed uint64 / int64 counts compared as integers, check() needs a truth value, a gof_counts draw below the listed values is impossible
B_MAX = 200000         # a control on the permutation path escalates B up to this, to reach its bar if it can
MIN_EXP = 5.0          # smallest expected count in the smaller sample for a chi-square cell
B_PERM = 9999          # permutation draws for the exact fallback
SEED = 20261113        # fixed: a re-run prints the same p


def _md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()[:12]


MD5 = _md5(os.path.abspath(__file__))


@dataclass
class Test:
    p: float
    stat: float
    df: int
    method: str          # "chi2" | "perm" | "ks" | "z" | "same" (both samples one identical value)
    cells: int
    n_a: int
    n_b: int
    note: str = ""
    floor: float = 0.0   # smallest p this method can return (perm / MC: 1/(B+1)); 0 when the p is exact or asymptotic


def _pearson(tab):
    """Pearson chi-square of a 2 x K table with no empty column; expected from the margins."""
    tab = np.asarray(tab, float)
    col = tab.sum(0)
    row = tab.sum(1)
    E = np.outer(row, col) / tab.sum()
    return float(((tab - E) ** 2 / E).sum())


def _perm_p(ca, cb, rng, ordered, B=B_PERM):
    """Exact conditional test of homogeneity on the raw 2 x K table (ca, cb counts per value; no empty column).
    Under H0, given the pooled counts, b's counts are multivariate hypergeometric; any statistic of
    the table gives a valid p. Ordered values: the KS distance max |F_a - F_b| (sees shifts; ties are fine). Unordered
    categories: Pearson. (Smoke 13 Nov: Pearson on a sparse ordered table gave p 1 for [1..6] vs [3..8].)"""
    pooled = (ca + cb).astype(np.int64)
    na, nb = int(ca.sum()), int(cb.sum())
    tot = na + nb
    draws = rng.multivariate_hypergeometric(pooled, nb, size=B)
    da = pooled[None, :] - draws
    if ordered:
        T = float(np.abs(np.cumsum(ca) / na - np.cumsum(cb) / nb).max())
        Ts = np.abs(np.cumsum(da, 1) / na - np.cumsum(draws, 1) / nb).max(1)
    else:
        T = _pearson(np.vstack([ca, cb]))
        E_a = pooled[None, :] * na / tot
        E_b = pooled[None, :] * nb / tot
        Ts = ((da - E_a) ** 2 / E_a).sum(1) + ((draws - E_b) ** 2 / E_b).sum(1)
    ge = int((Ts >= T * (1 - 1e-12)).sum())
    return (1 + ge) / (B + 1), T


def _fisher2(ca, cb):
    """Exact conditional p for a 2 x 2 table (two pooled values): b's count in value 0 is hypergeometric given the
    margins; two-sided p = sum of the probabilities <= the observed one (Fisher)."""
    na, nb = int(ca.sum()), int(cb.sum())
    M, K0 = na + nb, int(ca[0] + cb[0])
    hg = stats.hypergeom(M, K0, nb)
    lo, hi = max(0, nb - (M - K0)), min(nb, K0)
    ks = np.arange(lo, hi + 1)
    lp = hg.logpmf(ks); lobs = hg.logpmf(int(cb[0]))
    sel = lp <= lobs + 1e-9 * max(1.0, abs(lobs))
    m = lp[sel].max()
    return float(min(1.0, math.exp(m) * np.exp(lp[sel] - m).sum())), float(cb[0])


def _table_test(ca, cb, merge_ordered, rng, B=B_PERM):
    """ca, cb: counts per distinct pooled value (same order, no column empty on both sides)."""
    na, nb = int(ca.sum()), int(cb.sum())
    if na == 0 or nb == 0:
        raise ValueError("lawtest: an empty sample (n_a %d, n_b %d) cannot be tested" % (na, nb))
    K = len(ca)
    if K == 1:
        return Test(1.0, 0.0, 0, "same", 1, na, nb, "both samples are one identical value")
    frac = min(na, nb) / (na + nb)
    tot = ca + cb
    if merge_ordered:                               # adjacent cells, left to right, tail into the last cell
        A, Bc, xa, xb = [], [], 0, 0
        for u, v in zip(ca, cb):
            xa += u; xb += v
            if (xa + xb) * frac >= MIN_EXP:
                A.append(xa); Bc.append(xb); xa = xb = 0
        if xa + xb:
            if A:
                A[-1] += xa; Bc[-1] += xb
            else:
                A.append(xa); Bc.append(xb)
    else:                                           # unordered: small categories pooled into one "other" cell
        big = tot * frac >= MIN_EXP
        A = list(ca[big]); Bc = list(cb[big])
        if (~big).any():
            A.append(ca[~big].sum()); Bc.append(cb[~big].sum())
        # an "other" cell that is itself too small goes into the smallest big cell
        if len(A) >= 2 and (A[-1] + Bc[-1]) * frac < MIN_EXP and (~big).any() and big.any():
            j = int(np.argmin(np.array(A[:-1]) + np.array(Bc[:-1])))
            A[j] += A[-1]; Bc[j] += Bc[-1]; A.pop(); Bc.pop()
    if len(A) >= 2:
        tab = np.array([A, Bc], float)
        T = _pearson(tab)
        df = len(A) - 1
        return Test(float(stats.chi2.sf(T, df)), T, df, "chi2", len(A), na, nb)
    if K == 2:                                      # 1.2: exact, no floor (the common bulk + one deviant value case)
        p, T = _fisher2(ca, cb)
        return Test(p, T, 1, "exact", 2, na, nb, "merge left < 2 cells; exact hypergeometric (Fisher) on the 2-value table")
    p, T = _perm_p(ca.astype(np.int64), cb.astype(np.int64), rng, merge_ordered, B)
    return Test(float(p), T, K - 1, "perm", K, na, nb,
                "merge left < 2 cells; exact conditional test (%s) on the raw %d-value table, B %d"
                % ("KS distance" if merge_ordered else "Pearson", K, B), floor=1.0 / (B + 1))


def _rng(rng):
    return rng if rng is not None else np.random.default_rng(SEED)


def counts(a, b, rng=None, B=B_PERM):
    """Two-sample test on integer-valued samples."""
    a = np.asarray(a).ravel(); b = np.asarray(b).ravel()
    if a.size and not np.all(a == np.round(a)) or b.size and not np.all(b == np.round(b)):
        raise ValueError("lawtest.counts: non-integer values (use cont())")
    if a.dtype.kind in "iu" and b.dtype.kind in "iu" and a.dtype != b.dtype:
        # uint64 with int64 concatenates to float64, which merges distinct values above 2^53 (sweep 1 Dec F7):
        # compare as Python integers
        a = np.array([int(x) for x in a], dtype=object); b = np.array([int(x) for x in b], dtype=object)
    elif a.dtype.kind == "f" or b.dtype.kind == "f":
        _exact_reals("counts", a, b)
    v = np.concatenate([a, b])
    vals, inv = np.unique(v, return_inverse=True)
    ca = np.bincount(inv[:a.size], minlength=len(vals)); cb = np.bincount(inv[a.size:], minlength=len(vals))
    return _table_test(ca, cb, True, _rng(rng), B)


def cats(a, b, rng=None, B=B_PERM):
    """Two-sample test on hashable categories (no order)."""
    a = list(a); b = list(b)
    keys = sorted(set(a) | set(b), key=repr)
    ix = {k: i for i, k in enumerate(keys)}
    ca = np.bincount([ix[x] for x in a], minlength=len(keys)); cb = np.bincount([ix[x] for x in b], minlength=len(keys))
    return _table_test(ca, cb, False, _rng(rng), B)


class SampleRefused(ValueError):
    """A sample a law test cannot use (NaN / inf draws, magnitudes >= 2^53 in float64). The module functions raise it;
    a Report records the row as failed (p NaN), so the check's VERDICT is FAIL, not a crash or a PASS."""


def _refused(e):
    return Test(math.nan, math.nan, 0, "refused", 0, 0, 0, str(e))


def _finite(what, *xs):
    """A NaN or infinite draw is not a value of the law: np.unique pooled NaNs, so >= 2 NaN draws gave a finite p and
    a PASS (sweep 1 Dec F8; a NaN p was fixed in #56)."""
    for x in xs:
        if x.size and not np.isfinite(x).all():
            raise SampleRefused("lawtest.%s: %d draw(s) are NaN or infinite; a law test needs finite values"
                             % (what, int((~np.isfinite(x)).sum())))


def _exact_reals(what, *xs):
    """Whole numbers at or above 2^53 in magnitude are not all representable in float64: distinct draws merge
    (sweep 1 Dec F7: a shift of 64 at 2^60 gave p 1)."""
    for x in xs:
        if x.size and x.dtype.kind in "iu" and int(np.abs(x.astype(object)).max()) >= 2 ** 53:
            raise SampleRefused("lawtest.%s: a value of magnitude >= 2^53 cannot be compared in float64; "
                             "use counts() on integer arrays" % what)
        if x.size and x.dtype.kind == "f" and np.isfinite(x).all() and np.abs(x).max() >= 2.0 ** 53:
            raise SampleRefused("lawtest.%s: a value of magnitude >= 2^53 in float64: distinct counts may already "
                             "be merged; pass integer arrays" % what)


def cont(a, b, rng=None, B=B_PERM):
    """Two-sample test on real values: KS without ties, counts() on ranks with ties. NaN / inf draws are refused."""
    a0 = np.asarray(a).ravel(); b0 = np.asarray(b).ravel()
    _exact_reals("cont", a0, b0)
    a = a0.astype(float); b = b0.astype(float)
    if a.size == 0 or b.size == 0:
        raise ValueError("lawtest: an empty sample (n_a %d, n_b %d) cannot be tested" % (a.size, b.size))
    _finite("cont", a, b)
    v = np.concatenate([a, b])
    vals, inv = np.unique(v, return_inverse=True)
    if len(vals) == v.size:
        r = stats.ks_2samp(a, b, method="auto")
        return Test(float(r.pvalue), float(r.statistic), 0, "ks", 0, a.size, b.size)
    t = counts(inv[:a.size], inv[a.size:], rng, B)
    t.note = ("ties (%d distinct of %d): counts() on ranks; " % (len(vals), v.size)) + t.note
    return t


def mean_z(a, b):
    """Welch z of the means; p two-sided normal. A z bar |z| < c is the 'each' rule with bar 2 sf(c). NaN / inf
    draws and values of magnitude >= 2^53 are refused (sweep 1 Dec F7, F8)."""
    a0 = np.asarray(a).ravel(); b0 = np.asarray(b).ravel()
    _exact_reals("mean_z", a0, b0)
    a = a0.astype(float); b = b0.astype(float)
    _finite("mean_z", a, b)
    se = math.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size) if a.size > 1 and b.size > 1 else 0.0
    d = a.mean() - b.mean()
    if se == 0.0:
        z = 0.0 if d == 0 else math.copysign(math.inf, d)
    else:
        z = d / se
    return Test(float(2 * stats.norm.sf(abs(z))), float(z), 0, "z", 0, a.size, b.size)


# ---------------------------------------------------------------- one-sample goodness of fit (1.2; S38 s5, developer audit 231400)
def _gof_table(obs, probs, n, ordered, rng, B):
    """obs counts and law probabilities per raw cell (law order). Cells merged by the LAW alone (expected n p >= 5), so
    the partition is fixed before the sample (Pearson's classical GOF). < 2 cells: exact binomial (2 raw cells) or a
    Monte Carlo p from B multinomial samples of the law (statistic KS distance if ordered, else Pearson) - never a
    default p 1."""
    K = len(probs)
    if K == 1:
        return Test(1.0, 0.0, 0, "same", 1, n, 0, "the law is one value and every draw is it")
    if ordered:
        A, P, xa, xp = [], [], 0, 0.0
        for o, q in zip(obs, probs):
            xa += o; xp += q
            if xp * n >= MIN_EXP:
                A.append(xa); P.append(xp); xa = 0; xp = 0.0
        if xp > 0 or xa:
            if A:
                A[-1] += xa; P[-1] += xp
            else:
                A.append(xa); P.append(xp)
    else:
        big = probs * n >= MIN_EXP
        A = list(obs[big]); P = list(probs[big])
        if (~big).any():
            A.append(obs[~big].sum()); P.append(probs[~big].sum())
        if len(A) >= 2 and P[-1] * n < MIN_EXP and (~big).any() and big.any():
            j = int(np.argmin(P[:-1])); A[j] += A[-1]; P[j] += P[-1]; A.pop(); P.pop()
    if len(A) >= 2:
        A = np.asarray(A, float); E = np.asarray(P, float) * n
        T = float(((A - E) ** 2 / E).sum())
        return Test(float(stats.chi2.sf(T, len(A) - 1)), T, len(A) - 1, "chi2", len(A), n, 0)
    if K == 2:
        r = stats.binomtest(int(obs[0]), n, float(probs[0]))
        return Test(float(r.pvalue), float(obs[0]), 1, "exact", 2, n, 0, "merge left < 2 cells; exact binomial on the 2-value law")
    draws = rng.multinomial(n, probs, size=B)
    if ordered:
        cl = np.cumsum(probs)
        T = float(np.abs(np.cumsum(obs) / n - cl).max())
        Ts = np.abs(np.cumsum(draws, 1) / n - cl[None, :]).max(1)
    else:
        E = probs * n
        T = float(((obs - E) ** 2 / E).sum())
        Ts = ((draws - E[None, :]) ** 2 / E[None, :]).sum(1)
    ge = int((Ts >= T * (1 - 1e-12)).sum())
    return Test((1 + ge) / (B + 1), T, K - 1, "mc", K, n, 0,
                "merge left < 2 cells; Monte Carlo from the law (%s) on the raw %d-cell table, B %d"
                % ("KS distance" if ordered else "Pearson", K, B), floor=1.0 / (B + 1))


def _law_arrays(law):
    if isinstance(law, dict):
        keys = list(law.keys()); probs = np.array([float(law[k]) for k in keys])
    else:
        keys, probs = list(law[0]), np.asarray(law[1], float)
    if (probs < 0).any() or probs.sum() > 1 + 1e-9:
        raise ValueError("lawtest.gof: probabilities must be >= 0 and sum to <= 1 (sum %.12g)" % probs.sum())
    return keys, probs


def _gof_impossible(bad, n, what):
    return Test(0.0, math.inf, 0, "impossible", 0, n, 0, "%d draw(s) on %s the law gives probability 0 (e.g. %r)"
                % (len(bad), what, bad[0]))


def gof_counts(x, law, rng=None, B=B_PERM):
    """One-sample test of integer draws x against a known law: dict {value: prob} or (values, probs). Values are
    ordered; probabilities may sum to < 1, the rest is one 'elsewhere' cell at the top (e.g. a truncated Poisson's
    tail). A draw outside the listed values when the probabilities sum to 1, or on a value of probability 0, is
    impossible under H0: p 0, method 'impossible' (never silent)."""
    x = np.asarray(x).ravel(); n = x.size
    if n == 0:
        raise ValueError("lawtest.gof_counts: an empty sample cannot be tested")
    keys, probs = _law_arrays(law)
    order = np.argsort(np.asarray(keys, float)); vals = np.asarray(keys, float)[order]; probs = probs[order]
    rest = 1.0 - probs.sum()
    pos = np.searchsorted(vals, x); pc = np.minimum(pos, vals.size - 1)
    hit = (pos < vals.size) & (vals[pc] == x)
    zero = hit & (probs[pc] == 0)
    below = x < vals[0]          # 'elsewhere' is the top tail only: a draw below the listed values is impossible (F10)
    bad = x[(~hit & (rest <= 1e-12)) | zero | below]
    if bad.size:
        return _gof_impossible(list(bad), n, "values")
    obs = np.bincount(pos[hit], minlength=vals.size).astype(float)
    keep = probs > 0; obs, probs = obs[keep], probs[keep]
    if rest > 1e-12:
        obs = np.append(obs, float((~hit).sum())); probs = np.append(probs, rest)
    return _gof_table(obs, probs / probs.sum(), n, True, _rng(rng), B)


def gof_cats(x, law, rng=None, B=B_PERM):
    """One-sample test of categories x against a known law (dict {category: prob}); probabilities summing to < 1 give
    an 'elsewhere' category; a category of probability 0 (or unlisted, when the law sums to 1) is impossible: p 0."""
    x = list(x); n = len(x)
    if n == 0:
        raise ValueError("lawtest.gof_cats: an empty sample cannot be tested")
    keys, probs = _law_arrays(law)
    ix = {k: i for i, k in enumerate(keys)}
    rest = 1.0 - probs.sum()
    bad = [v for v in x if (v not in ix and rest <= 1e-12) or (v in ix and probs[ix[v]] == 0)]
    if bad:
        return _gof_impossible(bad, n, "categories")
    obs = np.bincount([ix[v] for v in x if v in ix], minlength=len(keys)).astype(float)
    keep = probs > 0; obs, probs = obs[keep], probs[keep]
    if rest > 1e-12:
        obs = np.append(obs, float(sum(1 for v in x if v not in ix))); probs = np.append(probs, rest)
    return _gof_table(obs, probs / probs.sum(), n, False, _rng(rng), B)


def gof_cont(x, cdf):
    """One-sample KS of real draws against a continuous law's cdf (callable, or a scipy frozen distribution). Ties have
    probability 0 under a continuous law: they are reported in the note (a discrete or rounded observable belongs in
    gof_counts)."""
    x = np.asarray(x, float).ravel()
    if x.size == 0:
        raise ValueError("lawtest.gof_cont: an empty sample cannot be tested")
    _finite("gof_cont", x)
    f = cdf.cdf if hasattr(cdf, "cdf") else cdf
    r = stats.kstest(x, f, method="auto")
    ties = x.size - np.unique(x).size
    return Test(float(r.pvalue), float(r.statistic), 0, "ks1", 0, x.size, 0,
                ("%d tied draws: the observable is not continuous - use gof_counts" % ties) if ties else "")


def mde(sd, n_a, n_b, bar=1e-3, power=0.9):
    """Smallest mean shift a two-sided z test at level `bar` detects with probability `power` (normal approximation):
    (z_{1-bar/2} + z_power) sd sqrt(1/n_a + 1/n_b). Use it to size N before a check claims to see a fault: a +1 on a
    fraction q of draws shifts the mean by q. (Calibration Q4: +1 on 2 % at n 20000 / 20000, sd 4.47 -> mde 0.20 (needs ~2.1M per side for 0.02),
    power 0.003 for every chi-square variant.) The chi-square tests are no stronger than this against a pure shift."""
    return float((stats.norm.isf(bar / 2) + stats.norm.isf(1 - power)) * sd * math.sqrt(1.0 / n_a + 1.0 / n_b))


def holm(ps, alpha):
    """Holm step-down at family level alpha: list of reject flags in input order."""
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    rej = np.zeros(len(ps), bool)
    m = len(ps)
    for k, i in enumerate(order):
        if ps[i] <= alpha / (m - k):
            rej[i] = True
        else:
            break
    return rej


class Report:
    """A check's printout: sections, asserts, law tests, controls, one VERDICT line."""

    def __init__(self, name, out=None, rule="each", bar=1e-3, alpha=1e-3, control_bar=1e-3, echo=True, rng=None):
        if rule not in ("each", "holm"):
            raise ValueError("rule must be 'each' or 'holm'")
        self.name, self.rule, self.bar, self.alpha, self.control_bar = name, rule, bar, alpha, control_bar
        self.echo = echo
        self.rng = _rng(rng)
        self.lines = []
        self.out = out
        self.sec = ("-", "")
        self.rows = []            # (section, label, Test, kind) kind: "law" | "control"
        self.asserts = []         # (section, label, ok, why)
        self.say("%s - %s %s (md5 %s), rule %s, %s; controls must reach p < %g; permutation B %d, seed %d"
                 % (name, VERSION, os.path.basename(__file__), MD5, rule,
                    ("bar %g per test" % bar) if rule == "each" else ("family alpha %g" % alpha),
                    control_bar, B_PERM, SEED))

    def say(self, s=""):
        self.lines.append(s)
        if self.echo:
            print(s, flush=True)

    def section(self, key, title=""):
        self.sec = (str(key), title)
        self.say("[%s] %s" % (key, title))

    def check(self, label, ok, why=""):
        if not isinstance(ok, (bool, np.bool_)):           # bool(nan) is True: a NaN printed "ok" (sweep 1 Dec F8)
            ok, why = False, ("not a truth value: %r" % (ok,)) + (("; " + why) if why else "")
        ok = bool(ok)
        self.asserts.append((self.sec[0], label, ok, why))
        self.say("    %-40s %s%s" % (label, "ok" if ok else "FAIL", ("  (" + why + ")") if why else ""))
        return ok

    def _row(self, label, t, kind):
        if callable(t):
            try:
                t = t()
            except SampleRefused as e:                     # sweep 1 Dec F8: a failed row, not a crash
                t = _refused(e)
        self.rows.append((self.sec[0], label, t, kind))
        self.say("    %-40s p %-10.4g %-5s cells %-4d n %d / %d  stat %.4g%s%s"
                 % (label, t.p, t.method, t.cells, t.n_a, t.n_b, t.stat,
                    "  [control]" if kind == "control" else "", ("  - " + t.note) if t.note else ""))
        return t

    def counts(self, label, a, b):
        return self._row(label, lambda: counts(a, b, self.rng), "law")

    def cats(self, label, a, b):
        return self._row(label, lambda: cats(a, b, self.rng), "law")

    def cont(self, label, a, b):
        return self._row(label, lambda: cont(a, b, self.rng), "law")

    def mean_z(self, label, a, b):
        return self._row(label, lambda: mean_z(a, b), "law")

    def gof_counts(self, label, x, law):
        return self._row(label, lambda: gof_counts(x, law, self.rng), "law")

    def gof_cats(self, label, x, law):
        return self._row(label, lambda: gof_cats(x, law, self.rng), "law")

    def gof_cont(self, label, x, cdf):
        return self._row(label, lambda: gof_cont(x, cdf), "law")

    def control(self, label, a, b, kind="counts"):
        """A planted fault: b is NOT the law of a (kind gof_*: a is the sample, b the law). Must be rejected
        (p < control_bar). On a permutation / Monte Carlo path B is raised to reach the bar (up to B_MAX); if the floor
        1/(B+1) still cannot go below control_bar the row says so: unreachable on that path, a FAIL."""
        Bc = int(min(B_MAX, max(B_PERM, math.ceil(20.0 / self.control_bar))))
        try:
            if kind == "z":
                t = mean_z(a, b)
            elif kind == "gof_cont":
                t = gof_cont(a, b)
            else:
                t = {"counts": counts, "cats": cats, "cont": cont, "gof_counts": gof_counts, "gof_cats": gof_cats}[kind](
                    a, b, self.rng, Bc)
        except SampleRefused as e:                         # a control that cannot run is not caught: FAIL
            t = _refused(e)
        if t.floor and t.floor >= self.control_bar:
            t.note += "; floor 1/(B+1) = %.3g >= control bar %g: unreachable on this path" % (t.floor, self.control_bar)
        return self._row(label, t, "control")

    def verdict(self, extra=""):
        law = [r for r in self.rows if r[3] == "law"]
        ctl = [r for r in self.rows if r[3] == "control"]
        nan = [r for r in law if not np.isfinite(r[2].p)]   # a test that could not be computed is not a pass
        ps = [r[2].p if np.isfinite(r[2].p) else 0.0 for r in law]
        m = len(ps)
        if self.rule == "each":
            fails = [r for r in law if r in nan or r[2].p < self.bar]
            fam = "rule each: %d tests, each p >= %g; Bonferroni bound on a false FAIL m x bar = %.3g" % (m, self.bar, m * self.bar)
        else:
            rej = holm(ps, self.alpha) if m else []
            fails = [r for r, x in zip(law, rej) if x or r in nan]
            fam = "rule holm: %d tests at family alpha %g" % (m, self.alpha)
        weak = [r for r in ctl if not r[2].p < self.control_bar]
        bad = [a for a in self.asserts if not a[2]]
        self.say("")
        self.say("SUMMARY %s" % self.name)
        self.say("  " + fam + ("; min p %.4g (%s)" % (min(ps), law[int(np.argmin(ps))][1]) if m else "; no law tests"))
        for r in nan:
            self.say("  test '%s' gave p = %r (not computed): counted as a FAIL" % (r[1], r[2].p))
        secs = []
        for s in dict.fromkeys([r[0] for r in self.rows] + [a[0] for a in self.asserts]):
            sf = [r for r in fails if r[0] == s] + [r for r in weak if r[0] == s]
            sb = [a for a in bad if a[0] == s]
            ok = not sf and not sb
            secs.append((s, ok))
            self.say("  section %-4s %s%s" % (s, "PASS" if ok else "FAIL",
                     "" if ok else "  (" + ", ".join([r[1] for r in sf] + [a[1] for a in sb]) + ")"))
        for r in weak:
            self.say("  control '%s' NOT rejected (p %.4g >= %g): the check cannot see this fault" % (r[1], r[2].p, self.control_bar))
        ok = not fails and not weak and not bad
        nperm = sum(1 for r in law if r[2].method in ("perm", "mc"))
        line = ("VERDICT: %s %s - %d law tests (%d exact-permutation), %d controls, %d asserts; %s%s"
                % ("PASS" if ok else "FAIL", self.name, m, nperm, len(ctl), len(self.asserts),
                   "sections " + " ".join("%s %s" % (s, "PASS" if o else "FAIL") for s, o in secs), (" " + extra) if extra else ""))
        self.say(line)
        if self.out:
            with open(self.out, "w", encoding="utf-8") as f:
                f.write("\n".join(self.lines) + "\n")
        return ok


if __name__ == "__main__":
    print(VERSION, "md5", MD5)
    print(__doc__)
    sys.exit(0)
