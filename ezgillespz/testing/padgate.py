"""padgate - the lawfuzz gate's exact laws on BIG-NETWORK code paths, with no new exact solve.

The pack's 20 models have <= 4 species and <= 8 reactions, so the gate never runs: a second level of any sum tree or
bitmap, compact's bitmap pair path (owners with more than DIRECT = 8 partners) or block sums, slot allocation under
churn, partner trees (heavy=), the generated styles chosen above 32 reactions. Those paths are protected by identity
tests only (GPU = CPU, option = default), which cannot see an error both sides share.

PADDING THAT KEEPS THE LAW. For each species S of a pack model add n decoy pairs
        S + D_S_i -> S + E_S_i  (rate c)        E_S_i -> D_S_i  (rate 1)        D_S_i(0) = 1,  E_S_i(0) = 0
S is a catalyst of its decoys: no decoy reaction changes a pack species, and no pack propensity reads a decoy. The
padded process restricted to the pack's species is therefore the pack's process EXACTLY (the pack species' generator
is unchanged; the decoys are a process driven by it), and the frozen marginal laws apply to the first K columns as
they are. A second, self-checking decoy per pack species has TWO reactions on one reactant pair with different
products (S + B -> S + Y at c, S + B -> S + Z at 2c): the share of Y among their firings is Binomial(., 1/3) exactly,
tested in the sampler (branching_check) - no packaged small model and no pack model has such a pair (pairscan.py),
so the kernels' "which reaction of this pair" loop is otherwise reached by no law test. n = 9 puts every pack species
on compact's bitmap path (> DIRECT = 8 partners), n = 3 on the direct path.
With n = 9 a 4-species model becomes 88 species / 88 reactions, every pack species owns > 8 pairs, decoys
appear and vanish all the time (presence bits, compact slots), and the decoy events are in the same choice loop as the
pack's, so a wrong choice, a stale sum or a lost update on these paths moves the pack species' law.

    sampler = padgate.sampler("compact")                      # or ("species-centred", heavy=1), ("generated", style="blocked")
    r = lawfuzz_gate.gate(sampler)                            # same judge, same controls, same pinned laws
CLI: python -m ezgillespz.testing.padgate <kind> [--opt k=v ...] [--n 9] [--models m000,m180] [--N 10000]

Review of 6 Dec 2026: with the branching decoy it killed pair-choice mutants that pass every other gate (C2 at
n = 3: "31308 of 31308 firings took the first of two same-reactant reactions"; C4 at n = 9); padding alone did not.
"""
import argparse, json, os, sys, tempfile

import numpy as np


def pad_spec(spec, n=9, c=0.25):
    s = json.loads(json.dumps(spec))
    base = list(spec["species"])
    for S in base:
        for i in range(n):
            d, e = "D%s%d" % (S, i), "E%s%d" % (S, i)
            s["species"] += [d, e]
            s["x0"][d] = 1; s["x0"][e] = 0
            s["reactions"].append([{S: 1, d: 1}, {S: 1, e: 1}, c])
            s["reactions"].append([{e: 1}, {d: 1}, 1.0])
        # one BRANCHING decoy per pack species: the pair (S, B_S) has two reactions with different products, at c and 2c
        b, y, z = "B%s" % S, "Y%s" % S, "Z%s" % S
        s["species"] += [b, y, z]
        s["x0"][b] = BRANCH_X0; s["x0"][y] = 0; s["x0"][z] = 0
        s["reactions"].append([{S: 1, b: 1}, {S: 1, y: 1}, c])
        s["reactions"].append([{S: 1, b: 1}, {S: 1, z: 1}, 2 * c])
    return s


BRANCH_X0 = 3
BRANCH_Z = 5.5          # |z| bar of the branching test (one test per sampler call; two-sided p about 4e-8)


def branching_check(ps, X, K):
    """Every firing of a branching pair goes to Y with probability exactly 1/3, whatever the pack species did (the two
    reactions share their reactants, so their propensities are in ratio 1 : 2 in every state). Over all walkers and
    pack species: Y_total ~ Binomial(Y_total + Z_total, 1/3). Raises if |z| > BRANCH_Z."""
    names = list(ps["species"])
    yi = [i for i, n in enumerate(names) if i >= K and n[0] == "Y"]
    zi = [i for i, n in enumerate(names) if i >= K and n[0] == "Z"]
    y, z = int(X[:, yi].sum()), int(X[:, zi].sum())
    n = y + z
    if n < 200:
        return None
    zs = (y - n / 3.0) / (n * 2.0 / 9.0) ** 0.5
    if abs(zs) > BRANCH_Z:
        raise RuntimeError("branching decoys: %d of %d firings took the first of two same-reactant reactions, exact "
                           "law 1/3 (z %.1f): the choice inside a reactant pair is wrong" % (y, n, zs))
    return zs


def run(spec, N, seed, kind, opts, n=9, capacity=None):
    """lawfuzz_gate.run_pkg on the padded spec with make_engine options; returns the pack species' columns."""
    import ezgillespz as ez
    from ezgillespz import network as nw
    from ezgillespz.testing import lawfuzz_gate as G
    K = len(spec["species"])
    ps = pad_spec(spec, n) if n else spec
    with tempfile.TemporaryDirectory(prefix="padgate_") as d:
        p = os.path.join(d, spec["name"] + ".net")
        with open(p, "w") as f:
            f.write(G.spec_net(ps))
        m = ez.load_net(p)
    names = [x.split("(")[0] for x in m.species]
    if names != list(ps["species"]):
        raise RuntimeError("species order")
    nw.choose_scale(m, spec["T"], 6, rounding="raise")
    eng = ez.make_engine(m, kind, "cpu", **opts)
    X = np.tile(np.asarray(m.x0, np.int32), (N, 1))
    out = np.zeros((N, 2, K), np.int64)
    t_prev = 0.0
    for r, t in enumerate((spec["t1"], spec["t2"])):
        res = eng.segment(X, seed * 2 + r, t - t_prev, 1)
        if (res["events"] < 0).any() or res.get("flag") is not None:
            raise OverflowError("the package kernel flagged %s" % (res.get("flag") or "overflow"))
        if res.get("consistent") is False:
            raise RuntimeError("stored state not consistent")
        X = res["X"]; t_prev = t
        out[:, r, :] = X[:, :K].astype(np.int64)
    if n:
        branching_check(ps, X, K)
    return out


def sampler(kind, n=9, **opts):
    f = lambda spec, N, seed: run(spec, N, seed, kind, opts, n)
    f.__name__ = "pad%d-%s%s" % (n, kind, "".join(",%s=%s" % kv for kv in sorted(opts.items())))
    return f


def _val(v):
    try:
        return json.loads(v)
    except Exception:
        return v


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind")
    ap.add_argument("--opt", action="append", default=[])
    ap.add_argument("--n", type=int, default=9)
    ap.add_argument("--models", default="")
    ap.add_argument("--N", type=int, default=10000)
    ap.add_argument("--controls", default="K0,K1,K2")
    a = ap.parse_args()
    from ezgillespz.testing import lawfuzz_gate as G
    opts = {k: _val(v) for k, v in (o.split("=", 1) for o in a.opt)}
    r = G.gate(sampler(a.kind, a.n, **opts), N=a.N, controls=tuple(a.controls.split(",")),
               only=a.models.split(",") if a.models else None)
    sys.exit(0 if r["verdict"].endswith("PASS") else 1)
