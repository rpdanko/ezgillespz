"""
Exhaustive check of the Rust rule engine against a network BioNetGen generated (generate_network), for any model.

Every rule is applied to every species of BioNetGen's network and every pair of them (rbe Engine.round). The resulting
reactions, with the factor in front of the rate law, must be exactly the network's: same rule, same reactants, same
products, same factor; and every product must be a species of the network (closure). The observables' weights on
every species must equal the network's groups. The hidden source species of synthesis rules (0 -> X) is left out of
the comparison (BioNetGen writes no reactant).

  python validation/nf/net_check.py <model.xml> <model.net>
  python validation/nf/net_check.py --corpus   (every corpus model with a network; summary to results/net_check.json;
                                               the corpus holds the 64 feature models' networks, see validation/nf/README.md)
"""
import os, re, sys, json, glob, time, traceback
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
from _nfpaths import ROOT, RESULTS, corpus as corpus_dir
from ezgillespz.nf import rbengine as rb
from ezgillespz.nf import rbe_bridge


def read_groups(path):
    out, block = {}, None
    for line in open(path):
        t = line.strip()
        if t.startswith("begin "):
            block = t.split()[1]; continue
        if t.startswith("end "):
            block = None; continue
        if block != "groups" or not t or t.startswith("#"):
            continue
        parts = t.split()
        w = defaultdict(float)
        if len(parts) > 2:
            for it in parts[2].split(","):
                if "*" in it:
                    a, b = it.split("*"); w[int(b)] += float(a)
                else:
                    w[int(it)] += 1.0
        out[parts[1]] = dict(w)
    return out


def read_params(path):
    """The network's parameters (name -> value), its local-function constants included (BioNetGen writes one per
    reaction: __R1_local1 and so on)."""
    from ezgillespz import bng_expr
    env, block = {}, None
    for line in open(path):
        t = line.strip()
        if t.startswith("begin "):
            block = t.split()[1]; continue
        if t.startswith("end "):
            block = None; continue
        if block != "parameters" or not t or t.startswith("#"):
            continue
        parts = t.split("#")[0].split()
        name, expr = parts[1], "".join(parts[2:])
        try:
            node = bng_expr.parse(expr, lambda n, c: ("num", env[n]) if n in env else None)
            if node[0] == "num":
                env[name] = node[1]
        except Exception:
            pass
    return env


def read_net_functions(path):
    """The network's functions: name -> expression text."""
    out, block = {}, None
    for line in open(path):
        t = line.strip()
        if t.startswith("begin "):
            block = t.split()[1]; continue
        if t.startswith("end "):
            block = None; continue
        if block != "functions" or not t or t.startswith("#"):
            continue
        parts = t.split("#")[0].split(None, 2)
        if len(parts) == 3:
            out[parts[1].split("(")[0]] = parts[2].replace(" ", "")
    return out


def fn_value(name, funcs, params, point, depth=0):
    """Function `name` evaluated with the given parameters and every other name (observables, time) set from
    `point` (a name -> number map shared by the two sides being compared)."""
    from ezgillespz import bng_expr
    if depth > 50:
        raise ValueError("functions nested too deep")

    def resolve(n, called):
        if n in params:
            return ("num", float(params[n]))
        if n in funcs:
            return ("num", fn_value(n, funcs, params, point, depth + 1))
        return ("num", point(n))
    t = bng_expr.parse(funcs[name], resolve)
    if t[0] != "num":
        raise ValueError("not a number")
    return t[1]


def fn_classes(funcs, params, trials=3):
    """function name -> ("fn", its values at shared pseudo-random points), for functions that evaluate to numbers."""
    import zlib
    pts = []
    for k in range(trials):
        rng = {}
        def point(n, k=k, rng=rng):
            if n not in rng:
                rng[n] = 0.5 + (zlib.crc32(("%s/%d" % (n, k)).encode()) % 10000) / 200.0
            return rng[n]
        pts.append(point)
    out = {}
    for n in funcs:
        try:
            out[n] = ("fn",) + tuple(float("%.12g" % fn_value(n, funcs, params, p)) for p in pts)
        except Exception:
            pass
    return out

def max_stoich(net):
    """The cap generate_network was given (max_stoich=>{M=>12}) in the .bngl next to the network, or {}."""
    b = os.path.splitext(net)[0] + ".bngl"
    if not os.path.exists(b):
        return {}
    text = "\n".join(line.split("#", 1)[0] for line in open(b, errors="replace"))   # active lines only
    m = re.search(r"generate_network\(.*max_stoich\s*=>\s*\{([^}]*)\}", text)
    return {k.strip().strip("'\""): int(v) for k, v in re.findall(r"([\w'\"]+)\s*=>\s*(\d+)", m.group(1))} if m else {}


def check(xml, net, limit_pairs=5_000_000, by_value=False):
    """by_value: elementary rate laws compared by value (factor x rate constant, summed over rules per reactants ->
    products) rather than by the rate law's name; for XML from writers that inline evaluated constants (BNG3)."""
    eng, model = rbe_bridge.engine(xml, allow=("rate law", "TotalRate"))
    from ezgillespz.nf import local_law
    local = {i for i, r in enumerate(model.rules) if local_law.is_local(r)}
    arrh = {i for i, r in enumerate(model.rules) if r.ratelaw["type"] == "Arrhenius"}   # energy: a rate per reaction
    local_names = {model.rules[i].name for i in local | arrh}
    sp, rx = rb.read_net(net)
    ids = {}
    for i, s in sp.items():
        s2 = s
        if "@" in s2 and "::" in s2:
            s2 = s2.split("::", 1)[1]
        ids[i] = eng.add_species(s2)
    if len(set(ids.values())) != len(ids):
        return {"status": "FAIL", "why": "two network species have the same canonical key"}
    src = None
    if rb.SOURCE in model.mol_types:
        src = eng.add_species(rb.SOURCE + "()")
    key = lambda j: eng.key(j)
    known = set(ids.values())
    # reactions keyed by (rate law, reactants, products): BioNetGen merges a reaction that two rules give with the
    # same rate law into the first rule's, and drops null reactions (products the same as reactants)
    ref = defaultdict(float)
    ref_local = defaultdict(float)
    pv = read_params(net) if (local or by_value) else {}

    def kval(name, env):
        try:
            return float(name)
        except (TypeError, ValueError):
            return env.get(name)
    for r, p, f, k, rule in rx:
        a, b = tuple(sorted(key(ids[i]) for i in r)), tuple(sorted(key(ids[i]) for i in p))
        if (rule.split()[0] if rule else "") in local_names:
            if k not in pv:
                return {"status": "error: local constant %s not readable" % k}
            ref_local[(a, b)] += f * pv[k]
            continue
        if by_value and kval(k, pv) is not None:
            ref[("=", a, b)] += f * kval(k, pv)
        else:
            ref[(k, a, b)] += f
    def label(rl):
        if rl.ratelaw["type"] == "Ele":
            return rb.rate_factor(rl.k)[1] if rl.k else ""
        return rl.ratelaw.get("name") or rl.ratelaw["type"]
    labels = [label(rl) for rl in model.rules]
    xenv = {}
    if by_value:
        from ezgillespz.nf import local_law
        try:
            xenv = local_law.params(model)
        except Exception:
            xenv = {}
    allids = sorted(known) + ([src] if src is not None else [])
    t0 = time.time()
    got = defaultdict(float)
    new = set()
    got_local = defaultdict(float)
    cap = max_stoich(net)

    def over_cap(ids_):
        # a product BioNetGen's capped network leaves out (more molecules of a type than max_stoich allows)
        for x in ids_:
            k = key(x)
            for t, n in cap.items():
                if len(re.findall(r"(?<![\w])%s\(" % re.escape(t), k)) > n:
                    return True
        return False
    for r, reac, prods, f in eng.round(allids):
        if r in local:
            continue
        reac = [x for x in reac if x != src]; prods = [x for x in prods if x != src]
        if cap and over_cap(prods):
            continue
        for x in prods:
            if x not in known:
                new.add(x)
        a, b = tuple(sorted(key(x) for x in reac)), tuple(sorted(key(x) for x in prods))
        if a == b:
            continue
        if r in arrh:                                  # the engine's Arrhenius rate of this reaction
            got_local[(a, b)] += f * eng.arrh_value(r, list(reac), list(prods))
            continue
        rl = model.rules[r]
        mult = rb.rate_factor(rl.k)[0] if rl.ratelaw["type"] == "Ele" and rl.k else 1.0
        if by_value and rl.ratelaw["type"] == "Ele" and rl.k:
            v = kval(rb.rate_factor(rl.k)[1], xenv) if rb.rate_factor(rl.k)[1] else 1.0
            if v is not None:
                got[("=", a, b)] += f * mult * v
                continue
        got[(labels[r], a, b)] += f * mult
    # local rate laws: every class of every match, rate value times multiplicity
    for r in sorted(local):
        npat = len(model.rules[r].reactants)
        sets = [[(j, c) for j in allids for c in eng.class_counts(r, pi, j)] for pi in range(npat)]
        combos = [[x] for x in sets[0]] if npat == 1 else [[x, y] for x in sets[0] for y in sets[1]]
        for cmb in combos:
            ids_ = [j for (j, _) in cmb]
            ks = [c[0] for (_, c) in cmb] + [1.0]
            v = ks[0] * (ks[1] if npat == 2 else 1.0)
            for prods, m in eng.reactions_class(r, ids_, ks[0], ks[1]):
                reac = [x for x in ids_ if x != src]; prods = [x for x in prods if x != src]
                for x in prods:
                    if x not in known:
                        new.add(x)
                a, b = tuple(sorted(key(x) for x in reac)), tuple(sorted(key(x) for x in prods))
                if a != b:
                    got_local[(a, b)] += m * v
    wrong_local = []
    for kk in set(ref_local) | set(got_local):
        x, y = ref_local.get(kk, 0.0), got_local.get(kk, 0.0)
        if abs(x - y) > 1e-9 * max(1.0, abs(x)):
            wrong_local.append((kk, x, y))
    dt = time.time() - t0
    if by_value:
        # rate-law functions compared by value (BNG2 names one _rateLaw2, BNG3 __bng3_reaction_rate_RR4; equal functions
        # give equal rates): each side's function label becomes its values at shared random points
        rf = read_net_functions(net)
        gf = {n: f["expr"] for n, f in getattr(model, "functions", {}).items() if not f.get("args")}
        rcls, gcls = fn_classes(rf, pv), fn_classes(gf, xenv)

        def recl(d, cls):
            out = defaultdict(float)
            for k, v in d.items():
                c = cls.get(k[0])
                if c is not None and len(set(c[1:])) == 1:       # a constant function: compare as its value
                    out[("=",) + tuple(k[1:])] += v * c[1]
                else:
                    out[((c if c is not None else k[0]),) + tuple(k[1:])] += v
            return out
        ref, got = recl(ref, rcls), recl(got, gcls)
    missing = [k for k in ref if k not in got]
    extra = [k for k in got if k not in ref]
    wrong = [(k, ref[k], got[k]) for k in ref if k in got and abs(ref[k] - got[k]) > 1e-9 * max(1, abs(ref[k]))]
    l1 = [w for w in wrong if bng2_symmetry_artefact(*w)]       # KNOWN_ISSUES #67 (L1): BNG2's factor is the outlier
    wrong = [w for w in wrong if w not in l1]
    # observables
    obs_bad = []
    groups = read_groups(net)
    names_o = eng.observable_names()
    if names_o:
        import numpy as np
        vals = np.asarray(eng.observable_values(0)).reshape(eng.n_species(), len(names_o))
        for oi, on in enumerate(names_o):
            g = groups.get(on, {})
            for i, j in ids.items():
                if abs(vals[j, oi] - g.get(i, 0.0)) > 1e-9:
                    obs_bad.append((on, sp[i], g.get(i, 0.0), float(vals[j, oi])))
    ok = not (missing or extra or wrong or new or obs_bad or wrong_local)
    return {"status": "ok" if ok else "FAIL", "species": len(sp), "reactions": len(rx), "merged": len(ref), "seconds": dt,
            "missing": [list(map(str, m)) for m in missing[:5]], "n_missing": len(missing),
            "extra": [list(map(str, m)) for m in extra[:5]], "n_extra": len(extra),
            "wrong": [(list(map(str, k)), a, b) for k, a, b in wrong[:5]], "n_wrong": len(wrong),
            "new_species": [eng.key(x) for x in list(new)[:5]], "n_new": len(new),
            "obs_bad": obs_bad[:5], "n_obs_bad": len(obs_bad),
            "bng2_symmetry_artefact": [(list(map(str, k)), a, b) for k, a, b in l1[:5]], "n_bng2_symmetry_artefact": len(l1),
            "local_reactions": len(ref_local), "local_wrong": [(list(map(str, k)), a, b) for k, a, b in wrong_local[:5]], "n_local_wrong": len(wrong_local)}


_MOL = re.compile(r"(\w+)\(([^)]*)\)")


def _mols(species_key):
    return [(t, [re.split(r"[~!]", c)[0] for c in comps.split(",") if c]) for t, comps in _MOL.findall(species_key)]


def bng2_symmetry_artefact(k, ref, got):
    """KNOWN_ISSUES #67 (sweep 1 Dec 2026 L1): for a symmetric pair of identical reactants that creates a molecule with
    repeated identical components bonded across them (A(a) + A(a) -> A(a!1).B(x!1,x!2).A(a!2)), BNG2's network carries
    twice the CTMC factor (its induced-permutation check fixes created molecules). Such a reaction, with ours exactly half
    of BNG2's, is reported apart, not as a mismatch."""
    a, b = k[-2], k[-1]
    if len(a) != 2 or a[0] != a[1] or not abs(2.0 * got - ref) <= 1e-9 * max(1.0, abs(ref)):
        return False
    before = defaultdict(int)
    for sp in a:
        for t, _ in _mols(sp):
            before[t] += 1
    after = defaultdict(int)
    created = []
    for sp in b:
        for t, comps in _mols(sp):
            after[t] += 1
            if after[t] > before.get(t, 0) and len(comps) != len(set(comps)):
                created.append(t)
    return bool(created)


def corpus(pattern="*"):
    from concurrent.futures import ProcessPoolExecutor
    nets = sorted(glob.glob(os.path.join(corpus_dir(), pattern, "net", "*.net")))
    jobs = []
    for net in nets:
        d = os.path.dirname(os.path.dirname(net))
        name = os.path.splitext(os.path.basename(net))[0]
        jobs.append((os.path.join(d, name + ".xml"), net, os.path.basename(d)))
    res = {}
    with ProcessPoolExecutor(4) as ex:
        futs = {ex.submit(_one, x, n): tag for x, n, tag in jobs}
        for f, tag in futs.items():
            res[tag] = f.result()
    json.dump(res, open(os.path.join(RESULTS, "net_check.json"), "w"), indent=1)
    from collections import Counter
    c = Counter(v["status"] if v["status"] in ("ok", "FAIL") else v["status"].split(":")[0] for v in res.values())
    print(c)
    return res


def _one(x, n):
    try:
        return check(x, n)
    except Exception as e:
        return {"status": "error: " + str(e)[:300]}


if __name__ == "__main__":
    if sys.argv[1] == "--corpus":
        corpus(sys.argv[2] if len(sys.argv) > 2 else "*")
    else:
        print(json.dumps(check(sys.argv[1], sys.argv[2]), indent=1))
