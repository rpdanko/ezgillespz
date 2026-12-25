"""
Cloning (population dynamics) of a time-integrated current on the package's generated-code kernel: the SCGF
theta(s) = lim (1/T) ln E[exp(s Sigma_T)] of the medium entropy production Sigma, with the clones on the GPU.

The estimator is the standard one (Giardina-Kurchan-Peliti / Lecomte-Tailleur population dynamics; for chemical
reaction networks see e.g. Lazarescu, Cossetto, Falasco & Esposito 2019, J Chem Phys 151 064117).
This module is an engine capability, not a new method: the same estimator on the package's walker, GPU = CPU:

* **Propagation** is the package's generated-code walker (`ezgillespz.codegen_kernel.walker_source`, stored style):
  64-bit fixed-point propensities, integer choice, integer -ln clock, splitmix64, float64 tau. The only change is a
  per-walker int64 accumulator `sg` written into the leaves of the update tree (lines marked `# ep`); with those lines
  removed the source is the package's, character for character (`ep_source_matches_package`), so the walker draws the
  same random numbers and makes the same moves as `CpuEngineG` / `GpuEngineG` from the same seeds.
* **The current** is the integer path entropy production: per event of reaction j at x,
  sigma += ln a_j(x) - ln a_rev(j)(x + nu_j) in Q32 (2^-32 nats), from a table LN[n] = round(2^32 ln n) and one
  literal per reaction, round(2^32 (ln K_j - ln K_rev(j))) of the fixed-point rate constants the kernel simulates with.
  Integer sums, so the order of summation and the device do not matter.
* **Resampling** every dtau, on the device, in integers only:
  log weight l_i = trunc(s * sigma_i) in Q32 (one float64 multiply, then truncation); weight
  w_i = round(2^B exp((l_i - l_max) / 2^32)) by an integer exp (table of 2^(-j/64) + series, Q62), B = 62 - ceil(log2 N_c),
  so every prefix sum fits in 64 bits and is exact in any order; systematic resampling inside each replicate (one
  splitmix64 word per (seed, interval, replicate)); child c takes the first parent whose prefix sum exceeds
  floor((c + u) S / N_c), with a 128-bit product. ln Z += l_max / 2^32 + ln(S / 2^B / N_c), summed on the host from
  the integers (log-sum-exp form). The CPU and the GPU therefore choose the same parents bit for bit, and the whole
  cloning run is GPU = CPU walker for walker.
* A slot keeps its own random stream across resamplings (the state is gathered from the parent, the splitmix64
  state S[i] is not), so two copies of one parent continue on different streams.

**Reversible networks only.** The medium EP needs the reverse of every reaction: a reaction whose reverse is absent
has infinite entropy production along any path that fires it. `pair_reverses` raises for such a network (BNGL corpus
models with irreversible steps cannot be used). Functional rate laws are refused too (their log would need a float).

Counts are not capped (a reflecting box is not a mass-action construct) and must stay below 65,536 (the LN table):
larger counts and fixed-point overflow are flagged (out["overflow"]). Runs on CPU, CUDA, and Metal.

    from ezgillespz.cloning import CloneEP, choose_bits
    choose_bits(model, xmax)                           # fixed-point scale with headroom up to counts xmax
    cl = CloneEP(model, device="gpu")                  # model: ezgillespz.NetModel, reversible, mass action
    out = cl.run(X0, s=-0.5, Nc=10_000, R=20, T=10.0, dtau=0.005, seed=1)
    theta_hat_T = out["lnZ"] / 10.0                    # one per replicate; out["lnZ_half"] for the boundary-corrected one
    out["summary"]                                     # mean, se, Var, bias_hat = -(T/2) Var, Q_N (R >= 2; below)

**A reaction current instead of (or beside) the EP: `CloneCurrent`.** J = sum_j w_j N_j(T), N_j the firings of
channel j and w_j a user-given integer per channel (e.g. the net current of 0 <-> X: birth +1, death -1, the rest 0).
The same accumulator holds w_j 2^32 per event (Q32 units, one '# ep' line per leaf with w_j != 0), so the resampling, ln Z
and the summary are CloneEP's unchanged and GPU = CPU holds as above. No reverse pairing is needed (irreversible
networks are fine); ep=True adds the medium EP (tilt by s * (Sigma + J)); ep=True with no weights is CloneEP's walker
source character for character.

    cl = CloneCurrent(model, weights=[1, -1, 0, 0], device="gpu")
    out = cl.run(X0, s=0.05, Nc=10_000, R=400, T=10.0, dtau=0.005, seed=1)

**Controlled cloning: `CloneControl`** (module `ezgillespz.cloning_control`, also importable from here). CloneCurrent
with the walker's rates tilted by a caller-given control h(x) (a Doob-type transform with an approximate eigenvector,
`Control`) and the exact Radon-Nikodym reweighting, so the target E[exp(s J_T)] is unchanged for any positive control
and only the spread changes; with h = 1 and the tilt off it is CloneCurrent walker for walker.

**The run's own bias estimate.** Cloning's
estimate theta_hat_T = ln Z_hat_T / T is biased low at finite N_c, and the bias is minus half the variance of ln Z_hat:
E[theta_hat_T] - theta_T = -(T/2) Var(theta_hat_T) (the delta identity; observed, |z_id| <= 1.84, on all 11 rows of a
two-voxel Schlogl ladder against the exact eigenvalue). So R >= 2 independent replicates (one clone population each,
seeded apart: own splitmix64 streams and own resampling words) estimate their own bias without an exact anchor, and
`run` returns out["summary"] (`spread_summary`):

    theta_hat     mean of ln Z_hat / T over the R replicates           se       sd / sqrt(R) (ddof 1)
    var           Var(theta_hat) across replicates, ddof 1             se_var   var sqrt(2 / (R - 1)) (normal theory)
    bias_hat      -(T/2) var: the estimated bias                        Q        T^2 N_c var (N_c Var ln Z_hat)
    bias_limited  |bias_hat| > se: the run is limited by its bias, not its noise (a RuntimeWarning says so; raise N_c)

`run(..., corrected=True)` also returns out["theta_corrected"] = theta_hat + (T/2) var, labelled "delta-corrected".
**Off by default**: the identity is observed (one model, systematic resampling), not derived - the argument needs a
particle CLT that is not known for systematic resampling - and se_var assumes no excess kurtosis, which a heavy-tailed
replicate law breaks. A plateau of Q over an N_c ladder (R >= 400 per point, or three points) is what licenses
extrapolating in N_c; below a model's s_dagger there may be none at affordable N_c. With R = 1 there is no spread: the summary's spread fields are
NaN and a RuntimeWarning says so.
"""

VERSION = ("ezgillespz.cloning 2 (23 Oct 2026) = cloning 1 + clone_current 1: cloning of the integer medium EP "
           "or of a reaction current (integer weights per channel) on the generated walker, integer device resampling, "
           "the run's bias estimate from the replicate spread")

import math
import time
import warnings
from decimal import Decimal, getcontext

import numpy as np
import numba as nb

from . import codegen_kernel as cg
from .species_kernel import (seeds_for, U, F, T, GAMMA, M1, M2, S30, S27, S31, S32, S40, M32, UZERO,
                             LIMIT, HALF, INV24, OVERFLOW, _nlog, _mulhi)

I64 = np.int64
NLN = 1 << 16                     # LN table length: counts up to 65535 (larger counts are flagged OVERFLOW)
Q32 = float(1 << 32)
LN = np.array([0] + [int(round(math.log(n) * Q32)) for n in range(1, NLN)], dtype=np.int64)
CH = 1024                         # resampling chunk (threads per block)


# ----------------------------------------------------------------------------- the network: reverses, EP literals
def pair_reverses(model, pairs=None):
    """rev[j] = the reaction whose reactants are j's products and whose products are j's reactants.
    Raises for an irreversible reaction (infinite EP), a functional rate law, a zero rate constant, or an ambiguous
    pairing (two channels with the same reactants and products: pass `pairs` = {j: r, ...} then)."""
    if model.has_functions:
        raise ValueError("clone_ep: functional rate laws are not handled (the EP needs the log of every rate)")
    key = [(tuple(model.reactants[j]), tuple(model.products[j])) for j in range(model.nr)]
    rev = np.full(model.nr, -1, np.int64)
    for j in range(model.nr):
        if pairs and j in pairs:
            rev[j] = pairs[j]
            continue
        cand = [r for r in range(model.nr) if key[r] == (key[j][1], key[j][0])]
        if not cand:
            raise ValueError("clone_ep: reaction %d (%s -> %s) has no reverse: the medium entropy production is infinite; "
                             "only reversible networks can be used" % (j + 1, list(key[j][0]), list(key[j][1])))
        if len(cand) > 1:
            raise ValueError("clone_ep: reaction %d has %d candidate reverses %s; pass pairs={...}" % (j + 1, len(cand), cand))
        rev[j] = cand[0]
    for j in range(model.nr):
        if rev[rev[j]] != j:
            raise ValueError("clone_ep: pairing is not an involution at reaction %d" % (j + 1))
        if model.rates[j] <= 0:
            raise ValueError("clone_ep: reaction %d has rate 0 (its reverse could fire with infinite EP)" % (j + 1))
    return rev


def ep_literals(model, rev):
    """C[j] = round(2^32 (ln K_j - ln K_rev(j))) of the fixed-point constants at the model's current scale."""
    return np.array([int(round((math.log(int(model.K[j])) - math.log(int(model.K[rev[j]]))) * Q32))
                     for j in range(model.nr)], dtype=np.int64)


def _ff_terms(species):
    """LN indices of a falling factorial over a sorted reactant list: (species, m) for x_s - m."""
    out, prev, m = [], -1, 0
    for s in species:
        m = m + 1 if s == prev else 0
        prev = s
        out.append((s, m))
    return out


def _ln_expr(terms):
    return " + ".join("LN[x%d]" % s if m == 0 else "LN[x%d - %d]" % (s, m) for s, m in terms)


def ep_increment_host(model, rev, C, j, x):
    """The walker's integer increment for one event of reaction j at state x (host reference, for the checks)."""
    x = np.asarray(x, np.int64)
    y = x.copy()
    for p in range(model.sp[j], model.sp[j + 1]):
        y[model.si[p]] += model.sv[p]
    v = int(C[j])
    v += sum(int(LN[x[s] - m]) for s, m in _ff_terms(model.reactants[j]))
    v -= sum(int(LN[y[s] - m]) for s, m in _ff_terms(model.reactants[rev[j]]))
    return v


# ----------------------------------------------------------------------------- the walker with the EP accumulator
def _update_tree_ep(model, rev, C, lo, hi, ind, out):
    """codegen_kernel._update_tree, with the EP lines (marked '# ep') in each leaf."""
    pad = " " * ind
    if hi - lo == 1:
        j = lo
        ups = ["x%d += %d" % (model.si[p], model.sv[p]) for p in range(model.sp[j], model.sp[j + 1])]
        fw, rv = _ff_terms(model.reactants[j]), _ff_terms(model.reactants[rev[j]])
        out.append(pad + "sg += I64(%d)%s  # ep" % (int(C[j]), (" + " + _ln_expr(fw)) if fw else ""))
        out += [pad + u for u in (ups or ["pass"])]
        grow = sorted({s for s, _m in rv})
        if grow:
            out.append(pad + "if %s:  # ep" % " or ".join("x%d >= NLN" % s for s in grow))
            out.append(pad + "    ev = OVERFLOW  # ep")
            out.append(pad + "    break  # ep")
            out.append(pad + "sg -= %s  # ep" % _ln_expr(rv))
        return
    mid = (lo + hi) // 2
    out.append(pad + "if j < %d:" % mid)
    _update_tree_ep(model, rev, C, lo, mid, ind + 4, out)
    out.append(pad + "else:")
    _update_tree_ep(model, rev, C, mid, hi, ind + 4, out)


def walker_source_ep(model, rev, C):
    """The package's walker_source (stored style) with a per-walker int64 EP accumulator."""
    base = cg.walker_source(model, "stored").split("\n")
    head = "def walker(X, i, s, tau, FT):"
    assert base[0] == head, "codegen_kernel.walker_source changed its signature"
    i_tree = max(k for k, l in enumerate(base) if l.startswith("        j += int(r >= c")) + 1 if model.nr > 1 else \
        base.index("        j = 0") + 1
    i_end = base.index("        ev += 1")
    tree = []
    _update_tree_ep(model, rev, C, 0, model.nr, 8, tree)
    src = ["def walker(X, i, s, tau, FT, LN):  # ep"]
    for l in base[1:i_tree]:
        src.append(l)
        if l == "    ev = 0":
            src.append("    sg = I64(0)  # ep")
    src += tree + base[i_end:-1] + ["    return s, ev, mx, sg  # ep"]
    assert base[-1] == "    return s, ev, mx"
    return "\n".join(src)


def strip_ep(src):
    """The source without the EP lines, with the package's signature and return restored."""
    out = []
    for l in src.split("\n"):
        if l.endswith("# ep"):
            if l.startswith("def walker("):
                out.append("def walker(X, i, s, tau, FT):")
            elif l.strip().startswith("return"):
                out.append("    return s, ev, mx")
            continue
        out.append(l)
    return "\n".join(out)


def ep_source_matches_package(model, rev, C):
    return strip_ep(walker_source_ep(model, rev, C)) == cg.walker_source(model, "stored")


def make_walker_ep(model, rev, C, nlog=None):
    env = {"math": math, "F": F, "T": T, "U": U, "I64": I64, "GAMMA": GAMMA, "M1": M1, "M2": M2, "S30": S30, "S27": S27,
           "S31": S31, "S32": S32, "S40": S40, "M32": M32, "UZERO": UZERO, "LIMIT": LIMIT, "HALF": HALF, "INV24": INV24,
           "OVERFLOW": OVERFLOW, "INVS": F(2.0 ** -model.scale_bits), "NLN": NLN,
           "FSCALE": float(model.fscale), "FLIM": 4.0e18, "NAN": math.nan, "INF": math.inf,
           "nlog": nlog if nlog is not None else nb.njit(_nlog)}
    for q in range(model.nr):
        env["K%d" % q] = U(int(model.K[q]))
    src = walker_source_ep(model, rev, C)
    exec(src, env)
    fn = env["walker"]
    fn.__ezg_src__ = src
    fn.__ezg_env__ = {k: v for k, v in env.items() if k != "walker"}
    return fn


# ----------------------------------------------------------------------------- integer arithmetic for the weights
def _tables():
    getcontext().prec = 50
    two62 = Decimal(2) ** 62
    ln2 = Decimal(2).ln()
    E = [int((Decimal(2) ** (-Decimal(j) / 64) * two62).to_integral_value()) for j in range(64)]
    hinv = int((Decimal(2) ** 64 / (2 * ln2)).to_integral_value())
    ln2_64 = int((ln2 * Decimal(2) ** 64).to_integral_value())
    return np.array(E, np.uint64), U(hinv), U(ln2_64)


ETAB, HINV, LN2_64 = _tables()
ONE62 = U(1 << 62)
MASK57, MASK51 = U((1 << 57) - 1), U((1 << 51) - 1)
U0, U1 = U(0), U(1)


def weight_bits(Nc):
    return 62 - int(math.ceil(math.log2(max(Nc, 2))))


def dmax_for(B):
    """Q32 log-weight gap beyond which the weight rounds to 0 at 2^B (e^-d 2^B < 1/4)."""
    return I64(int(math.ceil((B + 2) * math.log(2) * Q32)))


def build_int(jit):
    """iexp(d, B, dmax) = round(2^B e^(-d / 2^32)) for 0 <= d (Q32), as uint64; div128; the parent search."""
    mulhi = jit(_mulhi)
    E, HI, L2 = ETAB, HINV, LN2_64

    def mulq62(a, b):
        return (mulhi(a, b) << U(2)) | ((a * b) >> U(62))
    mulq62 = jit(mulq62)

    def round_shift(m, sh):
        if sh > I64(63):
            return U0
        if sh <= I64(0):
            return m << U(-sh)
        return (m >> U(sh)) + ((m >> U(sh - I64(1))) & U1)
    round_shift = jit(round_shift)

    def iexp(d, B, dmax):
        if d >= dmax:
            return U0
        q = mulhi(U(d) << U(26), HI)                 # d / ln 2 in Q57
        n = q >> U(57)
        f = q & MASK57
        j = f >> U(51)
        g = f & MASK51
        t = mulhi(g << U(5), L2)                     # the remainder in nats, Q62 (< ln 2 / 64)
        a = ONE62 - t // U(7)
        a = ONE62 - mulq62(t, a) // U(6)
        a = ONE62 - mulq62(t, a) // U(5)
        a = ONE62 - mulq62(t, a) // U(4)
        a = ONE62 - mulq62(t, a) // U(3)
        a = ONE62 - mulq62(t, a) // U(2)
        p = ONE62 - mulq62(t, a)                     # e^-t
        m = mulq62(E[j], p)                          # 2^(-j/64) e^-t, Q62, in (2^61, 2^62]
        return round_shift(m, I64(62) - B + I64(n))
    iexp = jit(iexp)

    def div128(hi, lo, N):
        """floor((hi 2^64 + lo) / N) for hi < N < 2^32."""
        a = (hi << S32) | (lo >> S32)
        q1 = a // N
        r1 = a - q1 * N
        b = (r1 << S32) | (lo & M32)
        q0 = b // N
        return (q1 << S32) | q0
    div128 = jit(div128)

    def target(j, S, z, N):
        """floor((j + z / 2^64) S / N): the systematic-resampling point of child j."""
        uj = U(j)
        lo = uj * S
        hi = mulhi(uj, S)
        lo2 = lo + mulhi(z, S)
        if lo2 < lo:
            hi = hi + U1
        return div128(hi, lo2, U(N))
    target = jit(target)
    return iexp, target


def set_words(seed, k, R):
    """One splitmix64 word per replicate for interval k (host; the same for both devices)."""
    with np.errstate(over="ignore"):
        z = U(seed) * GAMMA + U(k) * M1 + (np.arange(R, dtype=np.uint64) + U1) * M2
        z = (z ^ (z >> S30)) * M1
        z = (z ^ (z >> S27)) * M2
        return z ^ (z >> S31)


def choose_bits(model, xmax, headroom_bits=4):
    """Fixed-point scale from the total rate at the count bound xmax (per species); overflow is still flagged."""
    a = float(model.propensities(np.full(model.ns, xmax, np.float64))[0].sum())
    bits = 62 - headroom_bits - int(math.ceil(math.log2(max(a, 1e-300))))
    model.set_scale(bits)
    return bits


# ----------------------------------------------------------------------------- CPU
_iexp_cpu, _target_cpu = build_int(nb.njit)


@nb.njit(parallel=True)
def _cpu_resample(SG, s, Nc, R, B, dmax, Z, X, Xn, LM, ST):
    for r in nb.prange(R):
        o = r * Nc
        lmax = I64(-(1 << 62))
        L = np.empty(Nc, np.int64)
        for i in range(Nc):
            L[i] = I64(s * np.float64(SG[o + i]))
            if L[i] > lmax:
                lmax = L[i]
        G = np.empty(Nc, np.uint64)
        acc = U0
        for i in range(Nc):
            acc += _iexp_cpu(lmax - L[i], B, dmax)
            G[i] = acc
        LM[r] = lmax
        ST[r] = acc
        a = 0
        for j in range(Nc):
            t = _target_cpu(j, acc, Z[r], Nc)
            while G[a] <= t:
                a += 1
            for v in range(X.shape[1]):
                Xn[o + j, v] = X[o + a, v]


# ----------------------------------------------------------------------------- GPU kernels
def _gpu_kernels(cuda):
    iexp, target = build_int(cuda.jit(device=True))
    from numba import uint64 as nb_u64, int64 as nb_i64
    from ._cuda import kernel_nofma
    NEG = I64(-(1 << 62))

    def k_logw(SG, s, Nc, nch, L, CMAX):
        b = cuda.blockIdx.x
        r = b // nch
        ch = b - r * nch
        tid = cuda.threadIdx.x
        sh = cuda.shared.array(CH, nb_i64)
        i = ch * CH + tid
        v = NEG
        if i < Nc:
            v = nb_i64(s * np.float64(SG[r * Nc + i]))
            L[r * Nc + i] = v
        sh[tid] = v
        cuda.syncthreads()
        st = CH // 2
        while st > 0:
            if tid < st and sh[tid + st] > sh[tid]:
                sh[tid] = sh[tid + st]
            cuda.syncthreads()
            st //= 2
        if tid == 0:
            CMAX[b] = sh[0]
    k_logw = kernel_nofma(cuda.jit(k_logw))

    @cuda.jit
    def k_setmax(CMAX, nch, LM, LMK, k):
        r = cuda.grid(1)
        if r < LM.shape[0]:
            m = CMAX[r * nch]
            for c in range(1, nch):
                if CMAX[r * nch + c] > m:
                    m = CMAX[r * nch + c]
            LM[r] = m
            LMK[k, r] = m

    @cuda.jit
    def k_wscan(L, LM, Nc, nch, B, dmax, G, CTOT):
        b = cuda.blockIdx.x
        r = b // nch
        ch = b - r * nch
        tid = cuda.threadIdx.x
        sh = cuda.shared.array(CH, nb_u64)
        i = ch * CH + tid
        w = U0
        if i < Nc:
            w = iexp(LM[r] - L[r * Nc + i], B, dmax)
        sh[tid] = w
        cuda.syncthreads()
        d = 1
        while d < CH:                                  # inclusive scan; integer, so any order gives the same sums
            v = U0
            if tid >= d:
                v = sh[tid - d]
            cuda.syncthreads()
            sh[tid] += v
            cuda.syncthreads()
            d *= 2
        if i < Nc:
            G[r * Nc + i] = sh[tid]
        if tid == CH - 1:
            CTOT[b] = sh[CH - 1]

    @cuda.jit
    def k_offsets(CTOT, nch, COFF, STOT, STK, k):
        r = cuda.grid(1)
        if r < STOT.shape[0]:
            acc = U0
            for c in range(nch):
                COFF[r * nch + c] = acc
                acc += CTOT[r * nch + c]
            STOT[r] = acc
            STK[k, r] = acc

    @cuda.jit
    def k_parent(G, COFF, STOT, Nc, nch, ZK, k, PAR):
        c = cuda.grid(1)
        if c < PAR.shape[0]:
            r = c // Nc
            j = c - r * Nc
            t = target(j, STOT[r], ZK[k, r], Nc)
            a = 0
            bb = Nc - 1
            o = r * Nc
            while a < bb:                              # first a with prefix(a) > t
                mid = (a + bb) >> 1
                if G[o + mid] + COFF[r * nch + mid // CH] > t:
                    bb = mid
                else:
                    a = mid + 1
            PAR[c] = o + a

    @cuda.jit
    def k_gather(X, Xn, PAR):
        i = cuda.grid(1)
        if i < Xn.shape[0]:
            p = PAR[i]
            for v in range(X.shape[1]):
                Xn[i, v] = X[p, v]

    return k_logw, k_setmax, k_wscan, k_offsets, k_parent, k_gather


# ----------------------------------------------------------------------------- the bias estimate from the spread
def delta_identity_z(bias, se_bias, var, R, T):
    """z of the delta identity bias = -(T/2) Var(theta_hat) : (b + (T/2) V) /
    sqrt(se_b^2 + (T/2)^2 se(V)^2), se(V) = V sqrt(2 / (R - 1)). bias, se_bias: theta_hat - theta_T and its se from
    R replicates; var: Var(theta_hat) across them (= (se_bias sqrt R)^2 when se_bias is the replicates' sd / sqrt R)."""
    se_var = var * math.sqrt(2.0 / (R - 1))
    return (bias + 0.5 * T * var) / math.sqrt(se_bias ** 2 + (0.5 * T * se_var) ** 2)


def spread_summary(theta, T, Nc, theta_ref=None):
    """Mean, se, replicate variance and the bias estimate -(T/2) Var of R replicate estimates theta = ln Z_hat / T
    (module docstring). With theta_ref (an exact theta_T) also bias, z = bias / se and z_id (delta_identity_z)."""
    th = np.asarray(theta, dtype=np.float64).ravel()
    R, nan = len(th), float("nan")
    out = {"R": R, "T": float(T), "Nc": int(Nc), "theta_hat": float(th.mean()) if R else nan}
    if R >= 2:
        V = float(th.var(ddof=1)); se_var = V * math.sqrt(2.0 / (R - 1))
        out.update(se=math.sqrt(V / R), var=V, se_var=se_var, bias_hat=-0.5 * T * V, se_bias_hat=0.5 * T * se_var,
                   Q=T * T * Nc * V, se_Q=T * T * Nc * se_var)
        out["bias_limited"] = bool(abs(out["bias_hat"]) > out["se"])
    else:
        out.update(se=nan, var=nan, se_var=nan, bias_hat=nan, se_bias_hat=nan, Q=nan, se_Q=nan, bias_limited=None)
    if theta_ref is not None:
        b = out["theta_hat"] - float(theta_ref)
        out.update(theta_ref=float(theta_ref), bias=b, z=b / out["se"] if R >= 2 else nan,
                   z_id=delta_identity_z(b, out["se"], out["var"], R, T) if R >= 2 else nan)
    return out


CORRECTED_LABEL = ("delta-corrected: theta_hat + (T/2) Var(theta_hat) across replicates (the delta identity; observed "
                   "on one model only, no CLT for systematic resampling)")


# ----------------------------------------------------------------------------- run helpers (sweep 28 Nov 2026)
def intervals(T, dtau, who="clone"):
    """The number of resampling intervals: T / dtau, which must be a whole number (the estimates divide by T, so a
    run of round(T / dtau) * dtau != T would be off by that ratio)."""
    T, dtau = float(T), float(dtau)
    if not (T > 0 and dtau > 0 and math.isfinite(T) and math.isfinite(dtau)):
        raise ValueError("%s: T and dtau must be positive and finite (T %r, dtau %r)" % (who, T, dtau))
    nint = int(round(T / dtau))
    if nint < 1 or abs(nint * dtau - T) > 1e-9 * T:
        raise ValueError("%s: T = %r is not a whole number of intervals of dtau = %r (T / dtau = %.12g)"
                         % (who, T, dtau, T / dtau))
    return nint


def current_may_wrap(W, EV, ep=False):
    """Whether the int64 Q32 accumulator can have wrapped in an interval: |sum w_j N_j| 2^32 is at most
    max|w| x events, and the events of one interval are at most a row's events over the run (a bound, not a
    detection: it can flag a run that did not wrap, never miss one that did). Room is kept for the EP part."""
    if W is None or len(W) == 0:
        return False
    wmax = int(np.abs(np.asarray(W, np.int64)).max()) >> QB_ACC
    if wmax == 0:
        return False
    return int(np.asarray(EV, np.int64).max()) * wmax >= (1 << (30 if ep else 31))


QB_ACC = 32


def finish_run(out, who, s, Nc, R, T, corrected):
    """The summary, the R < 2 / bias-limited warnings and the optional correction, as CloneEP.run gives them."""
    sm = out["summary"] = spread_summary(out["lnZ"] / T, T, Nc)
    if R < 2:
        warnings.warn("%s: R = 1 replicate has no spread, so no bias estimate (use R >= 2)" % who, RuntimeWarning,
                      stacklevel=3)
    elif sm["bias_limited"]:
        warnings.warn("%s: bias-limited run at s %g, N_c %d: estimated bias -(T/2) Var = %.3g exceeds the se "
                      "%.3g (raise N_c)" % (who, s, Nc, sm["bias_hat"], sm["se"]), RuntimeWarning, stacklevel=3)
    if out.get("overflow"):
        warnings.warn("%s: overflow flagged (a fixed-point total, or the current accumulator may have wrapped: "
                      "lower the weights or dtau); the estimates are not valid" % who, RuntimeWarning, stacklevel=3)
    if corrected:
        out["theta_corrected"] = sm["theta_hat"] - sm["bias_hat"]
        out["correction"] = CORRECTED_LABEL
    return out


# ----------------------------------------------------------------------------- the cloner
class CloneEP:
    """Cloning of the medium EP on the generated-code walker. device: "cpu", "gpu" (CUDA or Metal), "cuda", or "metal"."""

    def __init__(self, model, device="cpu", pairs=None, tpb=128):
        if getattr(model, "K", None) is None:
            raise ValueError("clone_ep: set the model's fixed-point scale first (choose_bits or model.set_scale)")
        self.m, self.device, self.tpb = model, device, tpb
        self.rev = pair_reverses(model, pairs)
        self.C = ep_literals(model, self.rev)
        assert ep_source_matches_package(model, self.rev, self.C), "EP walker drifted from codegen_kernel.walker_source"
        self.FT = np.ascontiguousarray(model.FT)
        self._metal_kern = None
        t0 = time.perf_counter()
        if device == "cpu":
            w = nb.njit(error_model="numpy")(make_walker_ep(model, self.rev, self.C))

            @nb.njit(parallel=True, error_model="numpy")
            def run(X, S, EV, MX, SG, tau, FT, LNT):
                for i in nb.prange(X.shape[0]):
                    s, ev, mx, sg = w(X, i, S[i], tau, FT, LNT)
                    S[i] = s
                    EV[i] += ev
                    if mx > MX[i]:
                        MX[i] = mx
                    SG[i] = sg
            self._run = run
        else:
            from ._backend import GpuKernelSpec, KernelSpec, get_backend
            be = self.be = get_backend("auto" if device == "gpu" else device)
            if be is None:
                from ._backend import no_gpu_error
                raise no_gpu_error("clone_ep")
            from ._backend import refuse_hip
            refuse_hip(be, "clone_ep")
            if be.name == "metal":
                from . import _metal_cloning as _mc
                self._metal_kern = _mc.build_ep_or_cur_kernel(model, True, self.rev, self.C, NLN)
                _mc.get_resample_kernels()
            else:
                self.cuda = be.cuda
                w = make_walker_ep(model, self.rev, self.C, be.device_function(_nlog))
                constants = {k: v for k, v in w.__ezg_env__.items() if k != "walker"}
                spec = KernelSpec(
                    "kern_ep", be.device_function(w), scalars={"tau": np.float64},
                    tables=[("FT", self.FT), ("LN", LN)],
                    arrays={"X": (np.int32, model.ns), "S": (np.uint64, None), "EV": (np.int64, None),
                            "MX": (np.uint64, None), "SG": (np.int64, None)},
                    subs={"i": None, "s": "S"},
                    writeback=[("set", "S", 0), ("add", "EV", 1), ("max", "MX", 2), ("set", "SG", 3)],
                    constants=constants, module_globals=dict(vars(cg)), nofma=True)
                key = ("clone_ep", VERSION, model.scale_bits, w.__ezg_src__, model.K.tobytes())
                self._kernels = be.build(GpuKernelSpec(key, None, be.finish_spec(spec)))
                self._rk = _gpu_kernels(self.cuda)
        self.compile_seconds = time.perf_counter() - t0

    # -- one propagation step (no resampling): for the identity checks
    def propagate(self, X, seed, tau):
        X = np.ascontiguousarray(X, dtype=np.int32).copy(); n = len(X)
        S = seeds_for(n, seed); EV = np.zeros(n, np.int64); MX = np.zeros(n, np.uint64); SG = np.zeros(n, np.int64)
        if self.device == "cpu":
            self._run(X, S, EV, MX, SG, tau, self.FT, LN)
            return {"X": X, "S": S, "events": EV, "max_total": MX, "sigma": SG}
        if self._metal_kern is not None:
            from . import _metal_cloning as _mc
            return _mc.metal_propagate_ep(self._metal_kern, LN, X, S, float(tau), self.tpb)
        c = self.cuda
        d = dict(X=c.to_device(X), S=c.to_device(S), EV=c.to_device(EV), MX=c.to_device(MX), SG=c.to_device(SG))
        self._kernels.launch_walk((n + self.tpb - 1) // self.tpb, self.tpb, d, {"tau": tau, "nwalkers": n})
        c.synchronize()
        return {"X": d["X"].copy_to_host(), "S": d["S"].copy_to_host(), "events": d["EV"].copy_to_host(),
                "max_total": d["MX"].copy_to_host(), "sigma": d["SG"].copy_to_host()}

    # -- the cloning run
    def run(self, X0, s, Nc, R, T, dtau, seed, corrected=False):
        """R independent replicates of Nc clones from the rows of X0 (R * Nc rows). Returns lnZ (R,), lnZ_half
        (at the middle interval), events per clone, the final X, the per-interval l_max and S (integers), overflow,
        and summary (spread_summary of lnZ / T: the run's own bias estimate; use R >= 2). corrected=True adds
        theta_corrected = theta_hat + (T/2) Var and its label (off by default: module docstring)."""
        W = R * Nc
        X0 = np.ascontiguousarray(X0, dtype=np.int32)
        assert X0.shape == (W, self.m.ns), "X0 must have R * Nc rows"
        if X0.max() >= NLN:
            raise ValueError("clone_ep: a count is >= %d (LN table)" % NLN)
        nint = intervals(T, dtau, type(self).__name__); half = nint // 2
        B = I64(weight_bits(Nc)); dmax = dmax_for(int(B))
        ZK = np.stack([set_words(seed, k, R) for k in range(nint)])
        LMK = np.zeros((nint, R), np.int64); STK = np.zeros((nint, R), np.uint64)
        S = seeds_for(W, seed); EV = np.zeros(W, np.int64); MX = np.zeros(W, np.uint64); SG = np.zeros(W, np.int64)
        t0 = time.perf_counter()
        if self.device == "cpu":
            X = X0.copy(); Xn = np.empty_like(X)
            LM = np.zeros(R, np.int64); ST = np.zeros(R, np.uint64)
            for k in range(nint):
                self._run(X, S, EV, MX, SG, dtau, self.FT, LN)
                _cpu_resample(SG, s, Nc, R, B, dmax, ZK[k], X, Xn, LM, ST)
                LMK[k] = LM; STK[k] = ST
                X, Xn = Xn, X
        elif self._metal_kern is not None:
            from . import _metal_cloning as _mc
            X, EV, MX, LMK, STK = _mc.metal_run_ep(
                self._metal_kern, LN, X0, S, float(s), Nc, R, nint, float(dtau), int(B), int(dmax), ZK, self.tpb
            )
        else:
            c = self.cuda
            k_logw, k_setmax, k_wscan, k_offsets, k_parent, k_gather = self._rk
            nch = (Nc + CH - 1) // CH
            d = dict(X=c.to_device(X0), S=c.to_device(S), EV=c.to_device(EV), MX=c.to_device(MX), SG=c.to_device(SG))
            dXn = c.device_array_like(d["X"])
            L = c.device_array(W, np.int64); G = c.device_array(W, np.uint64)
            CMAX = c.device_array(R * nch, np.int64); CTOT = c.device_array(R * nch, np.uint64)
            COFF = c.device_array(R * nch, np.uint64)
            LM = c.device_array(R, np.int64); STOT = c.device_array(R, np.uint64)
            dLMK = c.to_device(LMK); dSTK = c.to_device(STK); dZK = c.to_device(ZK)
            PAR = c.device_array(W, np.int64)
            bw = (W + self.tpb - 1) // self.tpb; br = (R + 31) // 32
            sc = {"tau": dtau, "nwalkers": W}
            for k in range(nint):
                self._kernels.launch_walk(bw, self.tpb, d, sc)
                k_logw[R * nch, CH](d["SG"], s, Nc, nch, L, CMAX)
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
        out = {"lnZ": inc.sum(0), "lnZ_half": inc[:half].sum(0), "events_per_clone": float(EV.sum()) / W,
               "X": X, "LMK": LMK, "STK": STK,
               "overflow": bool((EV < 0).any()) or current_may_wrap(getattr(self, "W", None), EV, getattr(self, "ep", False)),
               "max_total": int(MX.max()), "seconds": secs}
        return finish_run(out, type(self).__name__, s, Nc, R, T, corrected)


# ----------------------------------------------------------------------------- a reaction current (CloneCurrent)
QB = 32
WMAX = 1 << 20


def weight_literals(model, weights):
    """W_j = w_j 2^32 (int64) from one integer weight per channel (None: all 0)."""
    if weights is None:
        return np.zeros(model.nr, np.int64)
    w = list(weights)
    if len(w) != model.nr:
        raise ValueError("clone_current: %d weights for %d channels" % (len(w), model.nr))
    out = []
    for j, v in enumerate(w):
        if int(v) != v:
            raise ValueError("clone_current: weight of channel %d is not an integer (%r)" % (j + 1, v))
        if abs(int(v)) > WMAX:
            raise ValueError("clone_current: |weight| of channel %d exceeds 2^20" % (j + 1))
        out.append(int(v) << QB)
    return np.array(out, np.int64)


def _update_tree_cur(model, W, lo, hi, ind, out):
    """codegen_kernel._update_tree with one '# ep' line (sg += W_j) in each leaf whose weight is not 0."""
    pad = " " * ind
    if hi - lo == 1:
        j = lo
        ups = ["x%d += %d" % (model.si[p], model.sv[p]) for p in range(model.sp[j], model.sp[j + 1])]
        if int(W[j]) != 0:
            out.append(pad + "sg += I64(%d)  # ep" % int(W[j]))
        out += [pad + u for u in (ups or ["pass"])]
        return
    mid = (lo + hi) // 2
    out.append(pad + "if j < %d:" % mid)
    _update_tree_cur(model, W, lo, mid, ind + 4, out)
    out.append(pad + "else:")
    _update_tree_cur(model, W, mid, hi, ind + 4, out)


def walker_source_current(model, W, ep=False, rev=None, C=None):
    """The package's walker_source (stored style) with a per-walker int64 accumulator of the current (and the EP:
    then CloneEP's source with the literals C_j + W_j)."""
    if ep:
        return walker_source_ep(model, rev, np.asarray(C, np.int64) + np.asarray(W, np.int64))
    base = cg.walker_source(model, "stored").split("\n")
    assert base[0] == "def walker(X, i, s, tau, FT):", "codegen_kernel.walker_source changed its signature"
    i_tree = max(k for k, l in enumerate(base) if l.startswith("        j += int(r >= c")) + 1 if model.nr > 1 else \
        base.index("        j = 0") + 1
    i_end = base.index("        ev += 1")
    tree = []
    _update_tree_cur(model, W, 0, model.nr, 8, tree)
    src = ["def walker(X, i, s, tau, FT, LN):  # ep"]
    for l in base[1:i_tree]:
        src.append(l)
        if l == "    ev = 0":
            src.append("    sg = I64(0)  # ep")
    assert base[-1] == "    return s, ev, mx"
    src += tree + base[i_end:-1] + ["    return s, ev, mx, sg  # ep"]
    return "\n".join(src)


def current_source_matches_package(src, model):
    return strip_ep(src) == cg.walker_source(model, "stored")


def _make_walker_src(model, src, nlog=None):
    env = {"math": math, "F": F, "T": T, "U": U, "I64": I64, "GAMMA": GAMMA, "M1": M1, "M2": M2, "S30": S30, "S27": S27,
           "S31": S31, "S32": S32, "S40": S40, "M32": M32, "UZERO": UZERO, "LIMIT": LIMIT, "HALF": HALF, "INV24": INV24,
           "OVERFLOW": OVERFLOW, "INVS": F(2.0 ** -model.scale_bits), "NLN": NLN,
           "FSCALE": float(model.fscale), "FLIM": 4.0e18, "NAN": math.nan, "INF": math.inf,
           "nlog": nlog if nlog is not None else nb.njit(_nlog)}
    for q in range(model.nr):
        env["K%d" % q] = U(int(model.K[q]))
    exec(src, env)
    fn = env["walker"]
    fn.__ezg_src__ = src
    fn.__ezg_env__ = {k: v for k, v in env.items() if k != "walker"}
    return fn


class CloneCurrent(CloneEP):
    """Cloning of s * (J [+ Sigma]) on the generated-code walker (module docstring). weights: one integer per channel
    (J = sum w_j N_j); ep: add the medium EP (needs a reversible network, as CloneEP). run / propagate / summary are
    CloneEP's; propagate's out["sigma"] is the accumulator in Q32 (>> 32 gives the current)."""

    def __init__(self, model, weights=None, ep=False, device="cpu", pairs=None, tpb=128):
        if getattr(model, "K", None) is None:
            raise ValueError("clone_current: set the model's fixed-point scale first (choose_bits or model.set_scale)")
        if model.has_functions:
            raise ValueError("clone_current: functional rate laws are not handled (checked on mass action only)")
        if weights is None and not ep:
            raise ValueError("clone_current: give weights, ep=True, or both")
        self.m, self.device, self.tpb, self.ep = model, device, tpb, bool(ep)
        self.W = weight_literals(model, weights)
        if ep:
            self.rev = pair_reverses(model, pairs)
            self.C = ep_literals(model, self.rev)
        else:
            self.rev = None
            self.C = np.zeros(model.nr, np.int64)
        self.src = walker_source_current(model, self.W, ep, self.rev, self.C)
        assert current_source_matches_package(self.src, model), "current walker drifted from codegen_kernel.walker_source"
        self.FT = np.ascontiguousarray(model.FT)
        self._metal_kern = None
        t0 = time.perf_counter()
        if device == "cpu":
            w = nb.njit(error_model="numpy")(_make_walker_src(model, self.src))

            @nb.njit(parallel=True, error_model="numpy")
            def run(X, S, EV, MX, SG, tau, FT, LNT):
                for i in nb.prange(X.shape[0]):
                    s, ev, mx, sg = w(X, i, S[i], tau, FT, LNT)
                    S[i] = s
                    EV[i] += ev
                    if mx > MX[i]:
                        MX[i] = mx
                    SG[i] = sg
            self._run = run
        else:
            from ._backend import GpuKernelSpec, KernelSpec, get_backend
            be = self.be = get_backend("auto" if device == "gpu" else device)
            if be is None:
                from ._backend import no_gpu_error
                raise no_gpu_error("clone_current")
            from ._backend import refuse_hip
            refuse_hip(be, "clone_current")
            if be.name == "metal":
                from . import _metal_cloning as _mc
                self._metal_kern = _mc.build_ep_or_cur_kernel(
                    model, self.ep, self.rev, (self.C + self.W) if self.ep else self.W, NLN
                )
                _mc.get_resample_kernels()
            else:
                self.cuda = be.cuda
                w = _make_walker_src(model, self.src, be.device_function(_nlog))
                constants = {k: v for k, v in w.__ezg_env__.items() if k != "walker"}
                spec = KernelSpec(
                    "kern_cur", be.device_function(w), scalars={"tau": np.float64},
                    tables=[("FT", self.FT), ("LN", LN)],
                    arrays={"X": (np.int32, model.ns), "S": (np.uint64, None), "EV": (np.int64, None),
                            "MX": (np.uint64, None), "SG": (np.int64, None)},
                    subs={"i": None, "s": "S"},
                    writeback=[("set", "S", 0), ("add", "EV", 1), ("max", "MX", 2), ("set", "SG", 3)],
                    constants=constants, module_globals=dict(vars(cg)), nofma=True)
                key = ("clone_current", VERSION, model.scale_bits, self.src, model.K.tobytes())
                self._kernels = be.build(GpuKernelSpec(key, None, be.finish_spec(spec)))
                self._rk = _gpu_kernels(self.cuda)
        self.compile_seconds = time.perf_counter() - t0


def __getattr__(name):
    """Control and CloneControl (controlled cloning with the exact reweighting) live in ezgillespz.cloning_control,
    which subclasses CloneCurrent; imported on first use so this module does not import it at load."""
    if name in ("Control", "CloneControl"):
        from . import cloning_control
        return getattr(cloning_control, name)
    raise AttributeError("module %r has no attribute %r" % (__name__, name))
