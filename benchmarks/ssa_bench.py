"""
GPU benchmark, version 2: precise reaction selection without full double precision.

Model: WEBNG's built-in ExMISA gene switch (8 species, 16 reactions), read from the BioNetGen
network text embedded below. Pass --net FILE to use another BioNetGen .net file with
mass-action rate constants.

Kernels compared (the clock is single precision except in f64):
  f64         everything in double precision (reference)
  int64       reaction rates as 64-bit fixed-point integers, reaction chosen with a 64-bit random
              integer: the choice is exact, no floating point involved
  f32fine     single precision, but the random number keeps full relative precision near zero
              (built from all 64 random bits) and the smallest rates are summed first
  f32lattice  the version-1 kernel: single precision with a 24-bit random number (known biased)
Each comes with a branching ("_branch") or table-driven ("_table") state update.

What it measures
  1. bulk statistics of every GPU kernel against a double-precision CPU reference
  2. precision: every run uses the same random numbers, so firings of each reaction can be
     compared run against run, and GPU against CPU walker by walker
  3. throughput of every kernel at several ensemble sizes, and the batched CPU baseline

Run:  python ssa_bench.py            (writes results_precise.json / .txt in the results folder)
      python ssa_bench.py --quick
"""
import argparse, json, math, os, platform, re, subprocess, sys, time, traceback
os.environ.setdefault("NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS", "0")
import numpy as np
import numba as nb
from numba import cuda

from _paths import ROOT, RESULTS
HERE = os.path.dirname(os.path.abspath(__file__))

EXMISA_NET = """
begin parameters
    1 g0 4.0
    2 g1 18.0
    3 k 1.0
    4 ha 1E-5
    5 hr 1E-1
    6 fa 1E-5
    7 fr 1.0
end parameters
begin species
    1 GeneA_00() 1
    2 GeneA_01() 0
    3 GeneA_10() 0
    4 GeneB_00() 1
    5 GeneB_01() 0
    6 GeneB_10() 0
    7 A() 4
    8 B() 18
end species
begin reactions
    1 1,7,7 3 0.5*ha #_R1
    2 3 1,7,7 fa #_reverse__R1
    3 1,8,8 2 0.5*hr #_R2
    4 2 1,8,8 fr #_reverse__R2
    5 1 1,7 g0 #_R3
    6 2 2,7 g0 #_R4
    7 3 3,7 g1 #_R5
    8 4,7,7 5 0.5*hr #_R6
    9 5 4,7,7 fr #_reverse__R6
   10 4,8,8 6 0.5*ha #_R7
   11 6 4,8,8 fa #_reverse__R7
   12 4 4,8 g0 #_R8
   13 5 5,8 g0 #_R9
   14 6 6,8 g1 #_R10
   15 7 0 k #_R11
   16 8 0 k #_R12
end reactions
"""

U = np.uint64
OVERFLOW = -(1 << 40)          # event-count marker: fixed-point total rate left its safe range

VARIANTS = {                   # name: (arithmetic, state update)
    "f64_branch": ("f64", "branch"),
    "int64_branch": ("int64", "branch"),
    "int64_table": ("int64", "table"),
    "f32fine_branch": ("f32fine", "branch"),
    "f32fine_table": ("f32fine", "table"),
    "f32lattice_branch": ("f32lattice", "branch"),
}
ARITHS = ("f64", "int64", "f32fine", "f32lattice")


# ----------------------------------------------------------------------------- model
class Model:
    """Reaction network: species initial counts, reactant lists, stoichiometry, rate constants."""

    def __init__(self, text, semantics="sbml", rate_cap=1.0e5):
        self.semantics = semantics
        sec = {}
        for name in ("parameters", "species", "reactions"):
            m = re.search(r"begin %s(.*?)end %s" % (name, name), text, re.S)
            if not m:
                raise ValueError("network text has no '%s' block" % name)
            sec[name] = [l.split("#")[0].strip() for l in m.group(1).strip().splitlines()]
            sec[name] = [l for l in sec[name] if l]
        env = {"__builtins__": {}, "exp": math.exp, "log": math.log, "sqrt": math.sqrt}
        for line in sec["parameters"]:
            _, name, expr = line.split(None, 2)
            env[name] = float(eval(expr.replace("^", "**"), env))
        self.species = [l.split(None, 2)[1].replace("()", "") for l in sec["species"]]
        self.x0 = np.array([float(eval(l.split(None, 2)[2].replace("^", "**"), env)) for l in sec["species"]])
        self.x0 = np.rint(self.x0).astype(np.int32)
        self.ns = len(self.x0)
        self.reactants, self.rates, self.labels, st = [], [], [], []
        for line in sec["reactions"]:
            _, rs, ps, expr = line.split(None, 3)
            try:
                rate = float(eval(expr.replace("^", "**"), env))
            except Exception as e:
                raise ValueError("unsupported rate law %r (only constants are handled): %s" % (expr, e))
            r = [int(v) - 1 for v in rs.split(",") if int(v) > 0]
            p = [int(v) - 1 for v in ps.split(",") if int(v) > 0]
            d = np.zeros(self.ns, np.int32)
            for v in r: d[v] -= 1
            for v in p: d[v] += 1
            self.reactants.append(r); self.rates.append(rate); st.append(d)
            self.labels.append("%s -> %s" % (" + ".join(self.species[v] for v in r) or "0",
                                             " + ".join(self.species[v] for v in p) or "0"))
        self.stoich = np.array(st, np.int32)
        self.nr = len(self.rates)
        # fixed-point scale: total rates up to rate_cap per unit time stay below 2^62
        self.scale_bits = 62 - int(math.ceil(math.log2(rate_cap)))
        self.reorder(np.argsort(self.rates, kind="stable"))

    def reorder(self, order):
        """Put reactions in the given order (smallest typical rate first, so small terms are summed first)."""
        order = list(order)
        self.reactants = [self.reactants[j] for j in order]
        self.rates = [self.rates[j] for j in order]
        self.labels = [self.labels[j] for j in order]
        self.stoich = self.stoich[order]
        self.fixed = [int(round(k * 2.0 ** self.scale_bits)) for k in self.rates]
        if min(self.fixed) < 1:
            raise ValueError("a rate constant is too small for the fixed-point scale; lower --rate-cap")
        self.fixed_error = max(abs(K / 2.0 ** self.scale_bits / k - 1.0) for K, k in zip(self.fixed, self.rates))

    def propensities(self, X):
        """Exact (float64) propensities of every reaction for every walker, on the host."""
        X = np.asarray(X, dtype=np.float64); out = np.empty((len(X), self.nr))
        for j in range(self.nr):
            a = np.full(len(X), self.rates[j]); seen = {}
            for s in self.reactants[j]:
                n = seen.get(s, 0)
                a = a * (X[:, s] if (self.semantics == "sbml" or n == 0) else (X[:, s] - n))
                seen[s] = n + 1
            if self.semantics == "sbml":
                for s, n in seen.items():
                    a = a * (X[:, s] >= n)
            out[:, j] = a
        return out

    def total_rate(self, X):
        return self.propensities(X).sum(1)

    def _terms(self, j, integer):
        """Factors of propensity j as source text.
        bng:  k*x*(x-1), the standard SSA propensity.
        sbml: k*x*x, as WEBNG's default libRoadRunner path evaluates it, set to zero when there are
              too few molecules to fire (libRoadRunner's 'nonnegative' option has the same effect)."""
        sym, cast = ("u%d", "U") if integer else ("f%d", "F")
        terms, seen = ["K%d" % j], {}
        for s in self.reactants[j]:
            n = seen.get(s, 0)
            if self.semantics == "sbml" or n == 0:
                terms.append(sym % s)
            else:
                terms.append("(%s - %s(%d))" % (sym % s, cast, n))
            seen[s] = n + 1
        if self.semantics == "sbml":
            terms += ["%s(x%d >= %d)" % (cast, s, n) for s, n in seen.items() if n > 1]
        return " * ".join(terms)

    def walker_source(self, arith, update, count=False):
        """Python source for one walker's SSA loop. The same text is compiled for CPU and for GPU."""
        ns, nr = self.ns, self.nr
        integer = arith == "int64"
        used = sorted({s for r in self.reactants for s in r})
        tot = "c%d" % (nr - 1)
        L = ["def walker(X, i, s, tau_in%s):" % (", C" if count else "")]
        L += ["    x%d = X[i, %d]" % (k, k) for k in range(ns)]
        if count:
            L += ["    n%d = 0" % j for j in range(nr)]
        L += ["    tau = T(tau_in)", "    t = T(0.0)", "    ev = 0", "    while True:"]
        L += ["        %s%d = %s(x%d)" % ("u" if integer else "f", k, "U" if integer else "F", k) for k in used]
        for j in range(nr):
            L.append("        c%d = %s%s" % (j, "" if j == 0 else "c%d + " % (j - 1), self._terms(j, integer)))
        if integer:
            L += ["        if %s == UZERO:" % tot, "            break",
                  "        if %s >= LIMIT:" % tot, "            ev = OVERFLOW", "            break"]
        else:
            L += ["        if not (%s > ZERO):" % tot, "            break"]
        for name in ("z1", "z2"):          # two splitmix64 outputs per event
            L += ["        s = s + GAMMA", "        z = s", "        z = (z ^ (z >> S30)) * M1",
                  "        z = (z ^ (z >> S27)) * M2", "        %s = z ^ (z >> S31)" % name]
        if integer:                         # r = floor(z2 * total / 2^64): uniform integer in [0, total)
            L += ["        zl = z2 & M32", "        zh = z2 >> S32",
                  "        tl = %s & M32" % tot, "        th = %s >> S32" % tot,
                  "        ll = zl * tl", "        lh = zl * th", "        hl = zh * tl",
                  "        r = zh * th + (lh >> S32) + (hl >> S32) + (((ll >> S32) + (lh & M32) + (hl & M32)) >> S32)",
                  "        totf = F(%s) * INVS" % tot]
        else:
            if arith == "f32fine":          # all 64 bits -> float: full relative precision near zero
                L += ["        r = F(z2) * INV64 * %s" % tot]
            else:                           # top bits on an even lattice
                L += ["        r = F(z2 >> SHIFT) * INV * %s" % tot]
            L += ["        if r >= %s:" % tot, "            continue", "        totf = %s" % tot]
        L += ["        u = (F(z1 >> SHIFT) + HALF) * INV",
              "        t = t + T(-F(math.log(u)) / totf)",
              "        if t > tau:", "            break"]
        L.append("        j = " + " + ".join("int(r >= c%d)" % j for j in range(nr - 1)))
        if update == "table" and not count:
            L += ["        x%d += ST[j, %d]" % (k, k) for k in range(ns)]
        else:
            for j in range(nr):
                ups = ["x%d += %d" % (k, d) for k, d in enumerate(self.stoich[j]) if d != 0]
                if count:
                    ups.append("n%d += 1" % j)
                L.append("        %s j == %d:" % ("if" if j == 0 else "elif", j))
                L += ["            " + u for u in (ups or ["pass"])]
        L += ["        ev += 1"]
        L += ["    X[i, %d] = x%d" % (k, k) for k in range(ns)]
        if count:
            L += ["    C[i, %d] = n%d" % (j, j) for j in range(nr)]
        L += ["    return s, ev"]
        return "\n".join(L)

    def make_walker(self, arith, update, count=False):
        """Return the plain-Python walker function for the given arithmetic and update style."""
        F = np.float64 if arith == "f64" else np.float32
        ns = {"math": math, "F": F, "T": F, "U": U, "ZERO": F(0.0), "HALF": F(0.5), "OVERFLOW": OVERFLOW,
              "GAMMA": U(0x9E3779B97F4A7C15), "M1": U(0xBF58476D1CE4E5B9), "M2": U(0x94D049BB133111EB),
              "S30": U(30), "S27": U(27), "S31": U(31), "S32": U(32), "M32": U(0xFFFFFFFF),
              "UZERO": U(0), "LIMIT": U(1 << 62), "INV64": F(2.0 ** -64),
              "INVS": F(2.0 ** -self.scale_bits), "ST": self.stoich.copy()}
        bits = 53 if arith == "f64" else 24
        ns["SHIFT"] = U(64 - bits); ns["INV"] = F(2.0 ** -bits)
        for j in range(self.nr):
            ns["K%d" % j] = U(self.fixed[j]) if arith == "int64" else F(self.rates[j])
        exec(self.walker_source(arith, update, count), ns)
        return ns["walker"]


def seeds_for(n, seed):
    """Independent 64-bit starting states, one per walker."""
    return np.random.default_rng(seed).integers(1, 2 ** 63 - 1, size=n, dtype=np.int64).astype(np.uint64)


# ----------------------------------------------------------------------------- engines
def make_cpu_engine(model, arith, update="branch", count=False):
    w = nb.njit(error_model="numpy")(model.make_walker(arith, update, count))
    if count:
        @nb.njit(parallel=True, error_model="numpy")
        def run(X, S, EV, C, tau):          # C receives this call's firing counts per walker
            for i in nb.prange(X.shape[0]):
                s, ev = w(X, i, S[i], tau, C)
                S[i] = s
                EV[i] += ev
        return run

    @nb.njit(parallel=True, error_model="numpy")
    def run(X, S, EV, tau):
        for i in nb.prange(X.shape[0]):
            s, ev = w(X, i, S[i], tau)
            S[i] = s
            EV[i] += ev
    return run


def make_gpu_kernel(model, arith, update="branch", count=False):
    w = cuda.jit(device=True)(model.make_walker(arith, update, count))
    nr = model.nr
    if count:
        @cuda.jit
        def kern(X, S, EV, C, CT, tau):
            i = cuda.grid(1)
            if i < X.shape[0]:
                s, ev = w(X, i, S[i], tau, C)
                S[i] = s
                EV[i] += ev
                for q in range(nr):          # C holds this launch's counts; CT accumulates
                    CT[i, q] += C[i, q]
        return kern

    @cuda.jit
    def kern(X, S, EV, PC, k, c0, c1, tau):
        i = cuda.grid(1)
        if i < X.shape[0]:
            s, ev = w(X, i, S[i], tau)
            S[i] = s
            EV[i] += ev
            PC[i, k, 0] = X[i, c0]          # progress-coordinate point, as WESTPA stores it
            PC[i, k, 1] = X[i, c1]
    return kern


def gpu_segment(kern, X, seed, tau, chunks, pc_cols, tpb=128):
    """Propagate N walkers for one segment in `chunks` launches; time only GPU work."""
    n = len(X)
    dX = cuda.to_device(np.ascontiguousarray(X, dtype=np.int32))
    dS = cuda.to_device(seeds_for(n, seed))
    dEV = cuda.to_device(np.zeros(n, np.int64))
    dPC = cuda.to_device(np.zeros((n, chunks, 2), np.int32))
    blocks = (n + tpb - 1) // tpb
    cuda.synchronize()
    t0 = time.perf_counter()
    for k in range(chunks):
        kern[blocks, tpb](dX, dS, dEV, dPC, k, pc_cols[0], pc_cols[1], tau / chunks)
    cuda.synchronize()
    t_gpu = time.perf_counter() - t0
    t0 = time.perf_counter()
    Xo = dX.copy_to_host(); pc = dPC.copy_to_host(); ev = dEV.copy_to_host()
    return Xo, ev, pc, t_gpu, time.perf_counter() - t0


def gpu_count_segment(kern, X, seed, tau, chunks, nr, tpb=128):
    n = len(X)
    dX = cuda.to_device(np.ascontiguousarray(X, dtype=np.int32))
    dS = cuda.to_device(seeds_for(n, seed))
    dEV = cuda.to_device(np.zeros(n, np.int64))
    dC = cuda.to_device(np.zeros((n, nr), np.int32))
    dCT = cuda.to_device(np.zeros((n, nr), np.int32))
    blocks = (n + tpb - 1) // tpb
    cuda.synchronize()
    t0 = time.perf_counter()
    for k in range(chunks):
        kern[blocks, tpb](dX, dS, dEV, dC, dCT, tau / chunks)
    cuda.synchronize()
    t_gpu = time.perf_counter() - t0
    return dX.copy_to_host(), dEV.copy_to_host(), dCT.copy_to_host().sum(0, dtype=np.int64), t_gpu


def cpu_segment(run, X, seed, tau, chunks):
    X = np.ascontiguousarray(X, dtype=np.int32).copy()
    S = seeds_for(len(X), seed); EV = np.zeros(len(X), np.int64)
    t0 = time.perf_counter()
    for _ in range(chunks):
        run(X, S, EV, tau / chunks)
    return X, EV, time.perf_counter() - t0


def cpu_count_segment(run, X, seed, tau, chunks, nr):
    X = np.ascontiguousarray(X, dtype=np.int32).copy()
    S = seeds_for(len(X), seed); EV = np.zeros(len(X), np.int64)
    C = np.zeros((len(X), nr), np.int32); tot = np.zeros(nr, np.int64)
    t0 = time.perf_counter()
    for _ in range(chunks):
        run(X, S, EV, C, tau / chunks)
        tot += C.sum(0, dtype=np.int64)
    return X, EV, tot, time.perf_counter() - t0


# ----------------------------------------------------------------------------- helpers
class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, *a):
        line = " ".join(str(x) for x in a)
        print(line, flush=True)
        self.f.write(line + "\n"); self.f.flush()


def stats(X, a, b):
    A = X[:, a].astype(float); B = X[:, b].astype(float)
    return {"meanA": A.mean(), "meanB": B.mean(), "stdA": A.std(), "stdB": B.std(), "pAgtB": float((A > B).mean())}


def zscores(g, c, n):
    out = {}
    for k in ("meanA", "meanB"):
        out[k] = (g[k] - c[k]) / (g["std" + k[-1]] * math.sqrt(2.0 / n))
    p = 0.5 * (g["pAgtB"] + c["pAgtB"])
    out["pAgtB"] = (g["pAgtB"] - c["pAgtB"]) / math.sqrt(max(2 * p * (1 - p) / n, 1e-30))
    return out


def pick_device(want):
    devs = list(cuda.gpus)
    names = []
    for d in devs:
        n = getattr(d, "name", "simulated device")
        names.append(n.decode() if isinstance(n, bytes) else str(n))
    idx = 0
    if want is not None and str(want).isdigit():
        idx = int(want)
    else:
        key = (want or "5060").lower()
        for i, n in enumerate(names):
            if key in n.lower():
                idx = i; break
    cuda.select_device(idx)
    return idx, names


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", help="BioNetGen .net file (default: built-in ExMISA)")
    ap.add_argument("--semantics", choices=("sbml", "bng"), default="sbml")
    ap.add_argument("--pcoords", default="6,7", help="two species indices (0-based) stored as progress coordinate")
    ap.add_argument("--tau", type=float, default=100.0)
    ap.add_argument("--rate-cap", type=float, default=1.0e5,
                    help="largest total reaction rate per walker the fixed-point kernel must hold")
    ap.add_argument("--device", default=None, help="GPU index or part of its name (default: one containing '5060', else 0)")
    ap.add_argument("--ensemble", default=os.path.join(ROOT, "data", "ensemble_iter40.npy"))
    ap.add_argument("--precision-walkers", type=int, default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny sizes, for testing the script itself")
    ap.add_argument("--no-gpu", action="store_true", help="CPU parts only")
    ap.add_argument("--max-launch-seconds", type=float, default=1.0,
                    help="keep every kernel launch shorter than this (display watchdog)")
    ap.add_argument("--out", default=os.path.join(RESULTS, "results_precise.json"))
    args = ap.parse_args()

    say = Tee(os.path.splitext(args.out)[0] + ".txt")
    model = Model(open(args.net).read() if args.net else EXMISA_NET, args.semantics, args.rate_cap)
    pcA, pcB = (int(v) for v in args.pcoords.split(","))
    tau = 2.0 if args.smoke else args.tau
    limit = args.max_launch_seconds

    if args.smoke:
        n_val, sizes, n_prec, cpu_n = 96, [64, 128], 96, 128
    elif args.quick:
        n_val, sizes, n_prec, cpu_n = 10000, [10000, 30000, 100000], 200000, 10000
    else:
        n_val, sizes, n_prec, cpu_n = 20000, [10000, 30000, 100000, 300000, 1000000], 1000000, 30000
    if args.precision_walkers:
        n_prec = args.precision_walkers

    rng = np.random.default_rng(12345)
    if os.path.exists(args.ensemble) and not args.net:
        ens = np.load(args.ensemble).astype(np.int32)
        ens_note = "%d walker states from a WEBNG run (iteration 40)" % len(ens)
    else:
        ens = np.tile(model.x0, (64, 1))
        ens_note = "no ensemble file: the model's initial state for every walker"
    # sum the typically-smallest propensities first
    model.reorder(np.argsort(model.propensities(ens).mean(0) + 1e-12 * np.array(model.rates), kind="stable"))

    R = {"version": 2, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "platform": platform.platform(),
         "python": sys.version.split()[0], "numba": nb.__version__, "numpy": np.__version__,
         "cpu": platform.processor(), "cpu_threads": nb.config.NUMBA_NUM_THREADS,
         "model": {"species": model.ns, "reactions": model.nr, "semantics": args.semantics, "tau": tau,
                   "labels": model.labels, "rates": model.rates, "scale_bits": model.scale_bits,
                   "fixed_point_rate_error": model.fixed_error}}
    say("Model: %d species, %d reactions, tau=%g, propensity semantics=%s" % (model.ns, model.nr, tau, args.semantics))
    say("Python %s, numba %s, numpy %s, CPU threads %d, %s" % (R["python"], R["numba"], R["numpy"], R["cpu_threads"], R["platform"]))
    say("Starting ensemble: " + ens_note)
    say("Fixed point: rates scaled by 2^%d; largest rounding of a rate constant %.1e (relative); safe up to a total rate of %.0f"
        % (model.scale_bits, model.fixed_error, 2.0 ** (62 - model.scale_bits)))

    def sample(n, order="sorted"):
        X = ens[rng.integers(0, len(ens), n)]
        if order == "sorted":
            X = X[np.argsort(model.total_rate(X), kind="stable")]
        return X

    def save():
        with open(args.out, "w") as f:
            json.dump(R, f, indent=1, default=float)

    def check_overflow(ev, what):
        if (ev < 0).any():
            raise RuntimeError("fixed-point total rate left its safe range in %s; raise --rate-cap" % what)

    # ---------------- CPU: reference, baseline
    say("\n[CPU] compiling ...")
    cpu = {a: make_cpu_engine(model, a) for a in ARITHS}
    cpu_cnt = {a: make_cpu_engine(model, a, count=True) for a in ARITHS}
    for a in ARITHS:
        cpu_segment(cpu[a], np.tile(model.x0, (8, 1)), 1, 0.5, 1)
        cpu_count_segment(cpu_cnt[a], np.tile(model.x0, (8, 1)), 1, 0.5, 1, model.nr)
    Xc, evc, _ = cpu_segment(cpu["f64"], np.tile(model.x0, (n_val, 1)), 777, tau, 10)
    ref = stats(Xc, pcA, pcB); ref["events"] = float(evc.mean())
    R["cpu_reference"] = ref
    say("[CPU] reference from initial state, %d walkers: mean A %.3f, mean B %.3f, P(A>B) %.4f, %.0f events/segment"
        % (n_val, ref["meanA"], ref["meanB"], ref["pAgtB"], ref["events"]))
    Xs = sample(cpu_n)
    R["cpu_baseline"] = []
    nthreads = nb.config.NUMBA_NUM_THREADS
    for a in ARITHS:
        for th in sorted({1, nthreads}):
            nb.set_num_threads(th)
            n_here = cpu_n if th > 1 else max(cpu_n // 8, 64)
            best = None
            for rep in range(2):
                _, ev, dt = cpu_segment(cpu[a], Xs[:: cpu_n // n_here], 100 + rep, tau, 10)
                check_overflow(ev, "CPU " + a)
                if best is None or dt < best[1]:
                    best = (int(ev.sum()), dt)
            row = {"arith": a, "threads": th, "walkers": n_here, "seconds": best[1], "events": best[0],
                   "events_per_s": best[0] / best[1]}
            R["cpu_baseline"].append(row)
            say("[CPU] %-10s %2d thread(s): %7d walkers in %7.3f s -> %7.1f M events/s"
                % (a, th, n_here, best[1], row["events_per_s"] / 1e6))
    nb.set_num_threads(nthreads)
    cpu_all = {a: max(r["events_per_s"] for r in R["cpu_baseline"] if r["arith"] == a) for a in ARITHS}
    cpu_f64 = cpu_all["f64"]
    save()

    # ---------------- GPU setup
    gpu = not args.no_gpu
    if gpu:
        try:
            idx, names = pick_device(args.device)
        except Exception as e:
            say("\nNo usable CUDA GPU: %r" % (e,)); R["gpu_error"] = repr(e); save(); return 2
        dev = cuda.get_current_device()
        info = {"index": idx, "name": names[idx], "all_devices": names}
        try:
            info["compute_capability"] = ".".join(str(v) for v in dev.compute_capability)
            free, total = cuda.current_context().get_memory_info()
            info["memory_total_GB"] = total / 2 ** 30; info["memory_free_GB"] = free / 2 ** 30
        except Exception as e:
            info["note"] = repr(e)
        try:
            q = subprocess.run(["nvidia-smi", "--query-gpu=index,name,driver_version,display_active,utilization.gpu,memory.used",
                                "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
            info["nvidia_smi"] = q.stdout.strip().splitlines()
        except Exception:
            pass
        R["gpu"] = info
        say("\n[GPU] device %d: %s, %.1f GB free of %.1f" % (idx, names[idx], info.get("memory_free_GB", float("nan")),
                                                            info.get("memory_total_GB", float("nan"))))
        t0 = time.perf_counter()
        kern = {v: make_gpu_kernel(model, *VARIANTS[v]) for v in VARIANTS}
        kcnt = {a: make_gpu_kernel(model, a, count=True) for a in ARITHS}
        for v in VARIANTS:
            gpu_segment(kern[v], np.tile(model.x0, (64, 1)), 1, 0.5, 1, (pcA, pcB))
        for a in ARITHS:
            gpu_count_segment(kcnt[a], np.tile(model.x0, (64, 1)), 1, 0.5, 1, model.nr)
        say("[GPU] compiled %d kernels in %.1f s" % (len(kern) + len(kcnt), time.perf_counter() - t0))

        # calibration: per-kernel rate at a small size, used only to keep every launch short
        Xcal = sample(10000 if max(sizes) >= 10000 else sizes[0])
        rate, cal_ev = {}, None
        for v in VARIANTS:
            _, ev, _, tg, _ = gpu_segment(kern[v], Xcal, 5, tau, 10, (pcA, pcB))
            check_overflow(ev, "GPU " + v)
            rate[v] = ev.sum() / tg; cal_ev = float(ev.mean())
        crate = {}
        for a in ARITHS:
            _, ev, _, tg = gpu_count_segment(kcnt[a], Xcal, 5, tau, 10, model.nr)
            crate[a] = ev.sum() / tg

        def chunks_needed(r, n, want):
            per = n * cal_ev * 1.3 / r / want
            return want if per <= limit else int(math.ceil(n * cal_ev * 1.3 / r / limit))

        # 1. bulk statistics
        say("\n[1] Bulk statistics vs CPU double-precision reference, %d walkers (|z| below about 3 means agreement)" % n_val)
        R["validation"] = []
        for v in VARIANTS:
            Xg, ev, pc, tg, _ = gpu_segment(kern[v], np.tile(model.x0, (n_val, 1)), 4242, tau, 10, (pcA, pcB))
            check_overflow(ev, "GPU " + v)
            g = stats(Xg, pcA, pcB); z = zscores(g, ref, n_val)
            ok_pc = bool((pc[:, -1, 0] == Xg[:, pcA]).all() and (pc[:, -1, 1] == Xg[:, pcB]).all())
            R["validation"].append({"variant": v, **g, "events": float(ev.mean()), "z": z,
                                    "min_count": int(Xg.min()), "pcoord_ok": ok_pc})
            say("    %-18s mean A %.3f (z %+.1f)  mean B %.3f (z %+.1f)  P(A>B) %.4f (z %+.1f)  min count %d"
                % (v, g["meanA"], z["meanA"], g["meanB"], z["meanB"], g["pAgtB"], z["pAgtB"], Xg.min()))
        save()

    # ---------------- 2. precision: same random numbers in every run
    p_chunks = 25
    if gpu:
        p_chunks = max([p_chunks] + [chunks_needed(crate[a], n_prec, p_chunks) for a in ARITHS])
    say("\n[2] Precision: %d walkers from the realistic ensemble, one segment in %d launches, same random numbers in every run"
        % (n_prec, p_chunks))
    Xp = sample(n_prec)
    runs = {}
    for a in ARITHS:
        X, ev, cnt, dt = cpu_count_segment(cpu_cnt[a], Xp, 2026, tau, p_chunks, model.nr)
        check_overflow(ev, "CPU " + a)
        runs["CPU " + a] = (X, cnt, int(ev.sum()))
        say("    CPU %-10s done: %.2f billion events in %.1f s" % (a, ev.sum() / 1e9, dt))
    twins = {}
    if gpu:
        for a in ARITHS:
            X, ev, cnt, dt = gpu_count_segment(kcnt[a], Xp, 2026, tau, p_chunks, model.nr)
            check_overflow(ev, "GPU " + a)
            runs["GPU " + a] = (X, cnt, int(ev.sum()))
            say("    GPU %-10s done: %.2f billion events in %.1f s" % (a, ev.sum() / 1e9, dt))
        # table-driven kernels must reproduce their branching twins exactly
        nt = min(n_prec, 100000)
        for a in ("int64", "f32fine"):
            ch = max(chunks_needed(rate[a + "_branch"], nt, 10), chunks_needed(rate[a + "_table"], nt, 10))
            Xb = gpu_segment(kern[a + "_branch"], Xp[:nt], 2026, tau, ch, (pcA, pcB))[0]
            Xt = gpu_segment(kern[a + "_table"], Xp[:nt], 2026, tau, ch, (pcA, pcB))[0]
            twins[a] = float((Xb == Xt).all(1).mean())
        R["table_matches_branch"] = twins
    refX, refC, _ = runs["CPU f64"]
    names = list(runs)
    say("")
    say("    Firings of each reaction: count in the CPU double-precision run, then each run's count divided by it")
    say("    %-34s %9s %12s " % ("reaction", "rate", "CPU f64") + " ".join("%14s" % n for n in names[1:]))
    R["precision"] = {"walkers": n_prec, "chunks": p_chunks, "runs": {}, "labels": model.labels}
    for j in range(model.nr):
        row = "    %-34s %9.3g %12d " % (model.labels[j][:34], model.rates[j], refC[j])
        row += " ".join("%14.5f" % (runs[n][1][j] / max(refC[j], 1)) for n in names[1:])
        say(row)
    say("    %-34s %9s %12s " % ("walkers ending in the same state", "", "100%")
        + " ".join("%13.3f%%" % (100.0 * (runs[n][0] == refX).all(1).mean()) for n in names[1:]))
    if gpu:
        say("    GPU vs CPU with the same arithmetic, walkers ending in the same state: "
            + ", ".join("%s %.4f%%" % (a, 100.0 * (runs["GPU " + a][0] == runs["CPU " + a][0]).all(1).mean()) for a in ARITHS))
        say("    Table-driven kernels identical to their branching twins: "
            + ", ".join("%s %.4f%%" % (a, 100 * v) for a, v in twins.items()))
    for n in names:
        X, cnt, evs = runs[n]
        R["precision"]["runs"][n] = {"counts": [int(c) for c in cnt], "events": evs,
                                     "same_state_as_cpu_f64": float((X == refX).all(1).mean()),
                                     **stats(X, pcA, pcB)}
        if gpu and n.startswith("GPU "):
            R["precision"]["runs"][n]["same_state_as_cpu_same_arith"] = float((X == runs["CPU " + n[4:]][0]).all(1).mean())
    save()
    if not gpu:
        say("\n--no-gpu given: stopping after CPU parts."); return

    # ---------------- 3. throughput
    say("\n[3] Throughput, billion events per second (sorted walkers, 10 launches per segment unless a kernel needs more)")
    say("    %9s " % "walkers" + " ".join("%18s" % v for v in VARIANTS))
    R["throughput"] = []
    for n in sizes:
        X = sample(n)
        cells = []
        for v in VARIANTS:
            ch = chunks_needed(rate[v], n, 10)
            if ch > 400:
                cells.append("%18s" % "skipped"); continue
            best, spent = None, 0.0
            for rep in range(3):
                Xo, ev, pc, tg, tdl = gpu_segment(kern[v], X, 1000 + rep, tau, ch, (pcA, pcB))
                check_overflow(ev, "GPU " + v)
                spent += tg
                if best is None or tg < best["seconds"]:
                    best = {"variant": v, "walkers": n, "chunks": ch, "seconds": tg, "download_seconds": tdl,
                            "events": int(ev.sum()), "events_per_s": ev.sum() / tg, "min_count": int(Xo.min())}
                if spent > 8.0:
                    break
            rate[v] = max(rate[v], best["events_per_s"])
            R["throughput"].append(best)
            cells.append("%18s" % ("%.2f (%.1fx CPU)" % (best["events_per_s"] / 1e9, best["events_per_s"] / cpu_f64)))
        say("    %9d " % n + " ".join(cells))
        save()
    say("    'x CPU' is against the double-precision CPU run on all %d threads (%.0f M events/s)" % (nthreads, cpu_f64 / 1e6))
    peak = {v: max(r["events_per_s"] for r in R["throughput"] if r["variant"] == v) for v in VARIANTS
            if any(r["variant"] == v for r in R["throughput"])}
    R["summary"] = {"gpu_peak_events_per_s": peak, "cpu_all_threads_events_per_s": cpu_all}
    say("\nPeak: " + ", ".join("%s %.2f" % (v, p / 1e9) for v, p in peak.items()) + " billion events/s")
    save()
    say("\nWrote %s" % args.out)


if __name__ == "__main__":
    try:
        with np.errstate(over="ignore"):
            code = main() or 0
    except Exception:
        tb = traceback.format_exc()
        print(tb)
        with open(os.path.join(RESULTS, "error_log.txt"), "w") as f:
            f.write(tb)
        print("The benchmark stopped with an error; the message above was saved to error_log.txt")
        code = 1
    sys.exit(code)
