r"""ezgillespz.testing.lawfuzz_gate - a law check of ANY sampler of mass-action jump processes, in seconds: does it draw
from the exact law? numpy + scipy only.

THE PACK. 20 random mass-action models in 10 families, drawn and solved exactly (finite state projection) by the
development repository's generator, frozen, and shipped here as each model's spec and the exact MARGINAL law of each of its two
reads (lawfuzz_pack/, every file md5-checked against pack.json). Solving the models again takes about an hour; testing
a sampler against the frozen laws takes seconds. Three tiers, one judge:
    gate     this module: the pack, N 1e4, controls K0-K3          seconds   per commit / any sampler
    verify   (development repository) regenerate the pack, byte-check     ~1 h      nightly (certifies the generator)
    full     (development repository) a larger set at N 1e5                 hours     on a change to a choice loop or read path

THE SAMPLER CONTRACT (what a caller writes; the only thing it writes):
    def my_sampler(spec, N, seed) -> integer array, shape (N, 2, K)
        spec   dict, the model (mNNN.json): species (order = K axis), x0 {species: count}, reactions [[reac, prod, c]]
               with reac / prod dicts {species: multiplicity}, reads t1 and t2 (= T). Mass action, BioNetGen .net convention:
               propensity = c * prod_s falling_factorial(x_s, nu_s), NO 1/nu! (BioNetGen .net rates; NOT SBML / GillesPy2
               'mass action' for 2A, which divides by 2 - convert, or K1 will be your verdict)
        N      walkers; seed  an int (use it: the gate's p-values are only reproducible if the sampler is)
        out[:, 0, :] = state at t1, out[:, 1, :] = state at t2, one walker per row, from x0 at t = 0
    A sampler that wants the model as a BioNetGen .net calls lawfuzz_gate.spec_net(spec) - never a model file from
    disk: the controls K1 / K3 plant their fault in the SPEC, so a text read from disk would not carry the plant (K1
    would then fail - loudly, but for the wrong reason).
    Name it on the command line as  path\to\file.py:func  or  package.module:func ; or pass the function to gate().
    A module may define LAWFUZZ_ID = "..." (e.g. its git hash): it is printed in the header.

THE JUDGE (= lawfuzz.py's; lawfuzz_gate_check.py G1 shows the p-values are identical on the same seeds):
    per (model, read): lawtest.gof_cats(sample, exact marginal); Holm at ALPHA 1e-4 over the sampler's tests.
    K0  the sampler, unplanted: 0 Holm rejections, 0 errors                      (the gate)
    K1  input: channels with a reactant of multiplicity 2 at 2 c (convention swap), on F2 models: caught >= 90 %
    K2  output: one more reaction at each read (one event late), on F9 models:                   caught >= 90 %
    K3  input: channel 0 at 1.05 c, all models (power; reported, no bar - at N 1e4 it is ~3 / 20: the full run's job)
    VERDICT PASS = K0 holds and K1, K2 meet their bars. Controls run ON THE SAMPLER UNDER TEST (default), so a sampler
    that cannot see its input (a hard-coded model) or that hides a late read fails here, not silently.
    Seeds: sampler 53000 + 17 i, plants 91000 + 17 i (= lawfuzz's for 'pkg', so pkg's p-values match lawfuzz's).

RUN (needs scipy: pip install ezgillespz[testing]):
    python -m ezgillespz.testing.lawfuzz_gate --sampler pkg       # this package's exact CPU kernel (the installed one)
    python -m ezgillespz.testing.lawfuzz_gate --sampler my_adapter.py:run_mine [--N 10000] [--procs 8] [--out results_x.txt]
  from Python:  from ezgillespz.testing import gate;  r = gate(my_sampler);  assert r["verdict"] == "PASS"
Exit 0 iff VERDICT PASS (never for a subset run). A Holm rejection of a sampler is a CANDIDATE defect, to be confirmed by a re-run at another
seed and 10x N against a re-derived exact law - never reported as a defect from the gate alone.

PACKAGE COPY. Ported from the development repository (lawfuzz_gate 1, 20 Nov 2026) with these changes only:
lawtest is imported from this package; the pack is package data (lawfuzz_pack/, byte for byte, md5-checked);
'pkg' is the installed ezgillespz; a changed pack raises ValueError (not SystemExit); the pack is not rebuilt here
(regeneration needs the generator and the exact solver, which stay in the development repository: a new pack arrives by PR).
The judge, the seeds and the controls are unchanged, so the p-values equal the development repository's on the same kernel
(tests/test_lawfuzz_gate.py).
1.1 (package, sweep 1 Dec 2026 F9): VERDICT PASS needs the K1 and K2 controls to have run (with them switched off a
sampler that never simulates passed); a subset run (--models) returns verdict "SMOKE PASS" / "SMOKE FAIL" and exit 1;
a NaN p on the sampler arm counts as a rejection. No p-value changes.
"""
import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np

from . import lawtest as LT

VERSION = "lawfuzz_gate 1.1 (1 Dec 2026; package copy)"
HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.join(HERE, "lawfuzz_pack")
ALPHA = 1e-4
BAR_FRAC = 0.9
N_DEFAULT = 10000
CONTROLS = ("K0", "K1", "K2", "K3")


def md5(path, n=12):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()[:n]


# ================================================================================================ the pack
def load_pack(pack=PACK):
    """The pack's models: list of (spec, [marg_read1, marg_read2]) with marg = dict {state tuple: p} in law-row order.
    Every file is checked against pack.json's md5 first (a changed pack is an error, never a silent other gate)."""
    with open(os.path.join(pack, "pack.json")) as f:
        man = json.load(f)
    bad = [n for n, h in man["files"].items() if md5(os.path.join(pack, n), 32) != h]
    if bad:
        raise ValueError("lawfuzz_gate: pack %s differs from pack.json at %s (a new pack arrives by PR, on purpose)"
                         % (pack, bad))
    models = []
    for name in man["models"]:
        with open(os.path.join(pack, name + ".json")) as f:
            spec = json.load(f)
        with open(os.path.join(pack, name + ".marg.json")) as f:
            mg = json.load(f)
        models.append((spec, [{tuple(s): p for s, p in read} for read in mg["reads"]]))
    return man, models


# ================================================================================================ helpers for samplers
def _side(d):
    return " + ".join(("%d %s" % (v, k)) if v > 1 else k for k, v in d.items()) if d else "0"


def spec_net(spec):
    """The model as a BioNetGen .net, from the SPEC (.net propensity = rate c * falling factorial)."""
    sp = spec["species"]; ix = {s: i + 1 for i, s in enumerate(sp)}
    out = ["# lawfuzz %s: rates are c = BNG .net rate (falling factorial)" % spec["name"], "begin parameters"]
    for j, (reac, prod, c) in enumerate(spec["reactions"]):
        out.append("    %d k%d %r" % (j + 1, j, float(c)))
    out += ["end parameters", "begin species"]
    out += ["    %d %s() %d" % (ix[s], s, spec["x0"].get(s, 0)) for s in sp]
    out += ["end species", "begin reactions"]
    for j, (reac, prod, c) in enumerate(spec["reactions"]):
        r = ",".join(str(ix[s]) for s, n in reac.items() for _ in range(n)) or "0"
        p = ",".join(str(ix[s]) for s, n in prod.items() for _ in range(n)) or "0"
        out.append("    %d %s %s k%d" % (j + 1, r, p, j))
    out += ["end reactions", "begin groups"]
    out += ["    %d %s_tot %d" % (ix[s], s, ix[s]) for s in sp]
    out.append("end groups")
    return "\n".join(out) + "\n"


# ================================================================================================ built-in sampler: pkg
def pkg_id():
    import ezgillespz
    where = os.path.dirname(os.path.abspath(ezgillespz.__file__))
    try:
        h = subprocess.run(["git", "-C", where, "log", "-1", "--format=%h"], capture_output=True, text=True,
                           timeout=10).stdout.strip()
    except Exception:
        h = ""
    return "ezgillespz %s%s (%s)" % (getattr(ezgillespz, "__version__", "?"), (" " + h) if h else "", where)


def run_pkg(spec, N, seed, kind=None):
    """The package's exact CPU kernel (NetModel from a .net written from the spec; CpuEngine.segment to each read).
    kind: one of ezgillespz.ENGINES, built by make_engine on the CPU, instead of CpuEngine (samplers 'pkg-<kind>';
    audit 1 Dec 2026 T1). 'pkg' itself is unchanged, so its p-values stay pinned to the development repository's."""
    import ezgillespz as ez
    from ezgillespz import network as nw
    with tempfile.TemporaryDirectory(prefix="lawfuzz_gate_") as d:
        p = os.path.join(d, spec["name"] + ".net")
        with open(p, "w") as f:
            f.write(spec_net(spec))
        m = ez.load_net(p)
    names = [s.split("(")[0] for s in m.species] if hasattr(m, "species") else None
    if names is not None and names != list(spec["species"]):
        raise RuntimeError("species order %s != spec %s" % (names, spec["species"]))
    # a constant rounded by more than RATE_TOL on this scale (KNOWN_ISSUES #34) raises: an error row, not a law rejection
    nw.choose_scale(m, spec["T"], 6, rounding="raise")
    eng = nw.CpuEngine(m, 2) if kind is None else ez.make_engine(m, kind, "cpu")
    X = np.tile(np.asarray(m.x0, np.int32), (N, 1))
    out = np.zeros((N, 2, m.ns), np.int64)
    t_prev = 0.0
    for r, t in enumerate((spec["t1"], spec["t2"])):
        res = eng.segment(X, seed * 2 + r, t - t_prev, 1)
        if (res["events"] < 0).any() or res.get("flag") is not None:
            raise OverflowError("the package kernel flagged %s" % (res.get("flag") or "overflow"))
        X = res["X"]; t_prev = t
        out[:, r, :] = X.astype(np.int64)
    return out


BUILTIN = {"pkg": (run_pkg, pkg_id)}
for _kind in ("generated", "compact", "species-centred", "reaction-centred"):          # = ezgillespz.ENGINES
    BUILTIN["pkg-" + _kind] = ((lambda k: lambda spec, N, seed: run_pkg(spec, N, seed, k))(_kind),
                               (lambda k: lambda: "%s, make_engine kind %s" % (pkg_id(), k))(_kind))


def resolve(name):
    """'pkg' | 'path\\to\\file.py:func' | 'package.module:func' -> (callable, id string)."""
    if name in BUILTIN:
        f, ident = BUILTIN[name]
        return f, ident()
    if ":" not in name.replace(":\\", "|").replace(":/", "|"):
        raise SystemExit("lawfuzz_gate: sampler %r: give 'pkg', 'file.py:func' or 'module:func'" % name)
    mod, func = name.rsplit(":", 1)
    if mod.endswith(".py"):
        path = os.path.abspath(mod)
        spec = importlib.util.spec_from_file_location("lawfuzz_sampler_%s" % md5(path), path)
        M = importlib.util.module_from_spec(spec)
        sys.path.insert(0, os.path.dirname(path))
        spec.loader.exec_module(M)
        ident = "%s md5 %s" % (path, md5(path))
    else:
        M = importlib.import_module(mod)
        ident = "%s (%s)" % (mod, getattr(M, "__file__", "?"))
    if getattr(M, "LAWFUZZ_ID", None):
        ident += " | " + str(M.LAWFUZZ_ID)
    return getattr(M, func), "%s:%s %s" % (os.path.basename(mod), func, ident)


# ================================================================================================ controls (= lawfuzz's)
def plant_spec(spec, plant):
    s = json.loads(json.dumps(spec))
    for j, r in enumerate(s["reactions"]):
        if plant == "homo2" and any(n == 2 for n in r[0].values()):
            r[2] = float(r[2]) * 2.0
        elif plant == "rate105" and j == 0:
            r[2] = float(r[2]) * 1.05
    return s


def one_more(spec, X, rng):
    sp = spec["species"]
    R = spec["reactions"]
    A = np.zeros((len(X), len(R)))
    for j, (reac, prod, c) in enumerate(R):
        a = np.full(len(X), float(c))
        for s, n in reac.items():
            x = X[:, sp.index(s)].astype(float)
            for q in range(n):
                a *= np.maximum(x - q, 0.0)
        A[:, j] = a
    tot = A.sum(1); Y = X.copy()
    u = rng.random(len(X)) * tot
    pick = (np.cumsum(A, 1) <= u[:, None]).sum(1)
    for j, (reac, prod, c) in enumerate(R):
        k = (pick == j) & (tot > 0)
        for s, n in reac.items():
            Y[k, sp.index(s)] -= n
        for s, n in prod.items():
            Y[k, sp.index(s)] += n
    return Y


def _late(f, spec, N, seed):
    obs = np.asarray(f(spec, N, seed))
    rng = np.random.default_rng(seed + 977)
    out = obs.copy()
    for r in range(obs.shape[1]):
        out[:, r, :] = one_more(spec, obs[:, r, :], rng)
    return out


PLANTS = {  # control: (families it runs on, wrapper)
    "K1": ({2}, lambda f: (lambda spec, N, seed: f(plant_spec(spec, "homo2"), N, seed))),
    "K2": ({9}, lambda f: (lambda spec, N, seed: _late(f, spec, N, seed))),
    "K3": (set(range(1, 11)), lambda f: (lambda spec, N, seed: f(plant_spec(spec, "rate105"), N, seed))),
}


def seed_for(arm, i):
    return 91000 + 17 * i if arm in PLANTS else 53000 + 17 * i


# ================================================================================================ the judge
def test_model(f, arm, spec, marg, N):
    """One (arm, model): its two read tests, or an error row. arm = 'K0' (the sampler) or a plant."""
    i = int(spec["name"][1:])
    seed = seed_for(arm, i)
    g = f if arm == "K0" else PLANTS[arm][1](f)
    t0 = time.time()
    try:
        obs = np.asarray(g(spec, N, seed))
        K = len(spec["species"])
        if obs.shape != (N, 2, K) or not np.issubdtype(obs.dtype, np.integer):
            raise ValueError("sampler returned %s %s, contract is an integer array (N, 2, K) = (%d, 2, %d)"
                             % (obs.dtype, obs.shape, N, K))
    except Exception as e:
        return dict(arm=arm, model=spec["name"], family=spec["family"], error="%s: %s" % (type(e).__name__, str(e)[:400]),
                    tb=traceback.format_exc()[-800:], seconds=time.time() - t0)
    rows = []
    for r in (0, 1):
        x = [tuple(int(v) for v in row) for row in obs[:, r, :]]
        t = LT.gof_cats(x, marg[r])
        rows.append(dict(read=r + 1, p=float(t.p), method=t.method,
                         mean=obs[:, r, :].mean(0).round(4).tolist(),
                         mean_exact=[round(sum(k[q] * p for k, p in marg[r].items()), 4) for q in range(obs.shape[2])]))
    return dict(arm=arm, model=spec["name"], family=spec["family"], N=N, seed=seed, rows=rows, seconds=time.time() - t0)


def _worker(args):
    sampler, arm, spec, marg, N = args
    f, _ = resolve(sampler)
    return test_model(f, arm, spec, marg, N)


def gate(sampler, pack=PACK, N=N_DEFAULT, controls=CONTROLS, procs=1, say=print, jsonl=None, only=None):
    """Run the gate on a sampler (a callable, or a name for resolve()). Returns dict(verdict, k0, k1, k2, k3, rows,
    candidates, header). procs > 1 needs a NAME (workers re-import it). only = a list of model names (a smoke: the
    VERDICT of a subset is printed as SMOKE, never as the gate's)."""
    if callable(sampler):
        f, ident = sampler, "%s.%s (callable)" % (getattr(sampler, "__module__", "?"), getattr(sampler, "__name__", "?"))
        if procs > 1:
            say("lawfuzz_gate: a callable runs serially (procs 1); give a name to run in parallel"); procs = 1
    else:
        f, ident = resolve(sampler)
    man, models = load_pack(pack)
    if only:
        models = [(s, m) for s, m in models if s["name"] in only]
    head =("%s md5 %s | pack %s (pack.json md5 %s; frozen manifest %s md5 %s, %s) | lawtest %s md5 %s | sampler %s | "
            "N %d | Holm %g | controls %s on the sampler" % (
                VERSION, md5(os.path.abspath(__file__)), pack, md5(os.path.join(pack, "pack.json")), man["manifest"],
                man["manifest_md5"][:12], man["manifest_frozen"], LT.VERSION, LT.MD5, ident, N, ALPHA,
                ",".join(controls)))
    say(head)
    jobs = []
    for spec, marg in models:
        for arm in ("K0",) + tuple(c for c in ("K1", "K2", "K3") if c in controls):
            if arm == "K0" or spec["family"] in PLANTS[arm][0]:
                jobs.append((arm, spec, marg))
    t0 = time.time()
    res = []
    if procs > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(procs, mp_context=mp.get_context("spawn")) as ex:
            res = list(ex.map(_worker, [(sampler, a, s, m, N) for a, s, m in jobs]))
    else:
        res = [test_model(f, a, s, m, N) for a, s, m in jobs]
    if jsonl:
        with open(jsonl, "w") as jf:
            for r in res:
                jf.write(json.dumps(r) + "\n")
    by = {}
    for r in res:
        by.setdefault(r["arm"], []).append(r)
    out = dict(header=head, rows=res, candidates={})
    say("")
    for arm in ("K0", "K1", "K2", "K3"):
        if arm not in by:
            continue
        rs = by[arm]
        tests = [(r["model"], row["read"], row["p"]) for r in rs if "rows" in r for row in r["rows"]]
        # a NaN p on the sampler arm counts as a rejection (fail safe; sweep 1 Dec F9); on a control it is a miss
        rej = LT.holm([(0.0 if (arm == "K0" and p != p) else p) for _, _, p in tests], ALPHA) if tests else []
        bad = sorted({m for (m, rd, p), x in zip(tests, rej) if x})
        errs = [r for r in rs if "error" in r]
        out["candidates"][arm] = bad
        say("%-3s %-28s %3d tests  %2d / %2d models rejected  min p %.3g  errors %d  (%.0f s)" % (
            arm, {"K0": "sampler", "K1": "planted: 2A at 2c (F2)", "K2": "planted: one event late (F9)",
                  "K3": "planted: ch 0 x 1.05 (power)"}[arm], len(tests), len(bad), len(rs),
            min((p for _, _, p in tests), default=float("nan")), len(errs), sum(r["seconds"] for r in rs)))
        for e in errs:
            say("    error %s: %s" % (e["model"], e["error"]))
        if arm == "K0":
            for m in bad:
                rr = next(r for r in rs if r["model"] == m)
                say("    CANDIDATE %s (F%d): %s" % (m, rr["family"], "; ".join(
                    "read %d p %.3g mean %s exact %s" % (w["read"], w["p"], w["mean"], w["mean_exact"]) for w in rr["rows"])))
    ok = True
    k0 = "K0" in by and not out["candidates"].get("K0") and not any("error" in r for r in by["K0"])
    ok &= k0
    out["k0"] = k0
    say("")
    say("K0: %s" % ("ok (no Holm rejection, no error)" if k0 else "FAIL"))
    missing = [arm for arm in ("K1", "K2") if arm not in controls]
    if missing:                    # the PASS rule needs both planted faults caught (sweep 1 Dec F9: controls off PASSed)
        say("%s not run: no PASS without the planted-fault controls" % "/".join(missing))
        ok = False
    for arm in ("K1", "K2"):
        if arm in controls:
            n = len({r["model"] for r in by.get(arm, []) if "rows" in r})
            need = math.ceil(BAR_FRAC * n - 1e-9)
            hit = len(out["candidates"].get(arm, []))
            good = n > 0 and hit >= need and not any("error" in r for r in by.get(arm, []))
            out[arm.lower()] = (hit, n)
            say("%s: caught %d / %d (bar >= %d) -> %s" % (arm, hit, n, need, "ok" if good else "FAIL"))
            ok &= good
    if "K3" in by:
        n = len({r["model"] for r in by["K3"] if "rows" in r})
        out["k3"] = (len(out["candidates"].get("K3", [])), n)
        say("K3 (power, no bar): caught %d / %d" % out["k3"])
    out["verdict"] = "PASS" if ok else "FAIL"
    say("wall %.1f s" % (time.time() - t0))
    if only:                       # a subset is never the gate's verdict (sweep 1 Dec F9): "SMOKE PASS" / "SMOKE FAIL"
        out["verdict"] = "SMOKE " + out["verdict"]
        say("SMOKE (models %s only, not the gate): %s" % (",".join(only), out["verdict"][6:]))
    else:
        say("VERDICT: %s" % out["verdict"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="lawfuzz gate: any sampler against the frozen fast set's exact laws")
    ap.add_argument("--sampler", default="pkg", help="pkg | pkg-<kind> (a make_engine kind) | file.py:func | module:func")
    ap.add_argument("--pack", default=PACK)
    ap.add_argument("--N", type=int, default=N_DEFAULT)
    ap.add_argument("--controls", default=",".join(CONTROLS))
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--out", default="", help="results file (and .jsonl beside it)")
    ap.add_argument("--models", default="", help="smoke only: a comma list of pack models (m020,m160)")
    a = ap.parse_args(argv)
    lines = []

    def say(s=""):
        print(s, flush=True); lines.append(s)

    controls = tuple(c for c in a.controls.split(",") if c)
    only = [m for m in a.models.split(",") if m] or None
    r = gate(a.sampler, a.pack, a.N, controls, a.procs, say, jsonl=(a.out[:-4] + ".jsonl") if a.out else None, only=only)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    return 0 if r["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
