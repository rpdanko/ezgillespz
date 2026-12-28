"""
Rings (nf.gstore_rings) and the crowded lattice (nf.gstore_lattice).

  - without ring rules, gstore_rings gives nf.gstore's walkers bit for bit;
  - a null event (unbinding a ring bond, opening a bridge) changes neither bonds nor states;
  - the lattice keeps one molecule per site and only bonds neighbours, in 2-D and in a walled box;
  - 2 L(r,r) + 2 R(l,l) on a 2 x 2 x 2 box: the sampler against the exact law of its enumerated generator, and a planted fault
    (binding at half its rate) that the same test rejects; the same with one_bond_per_pair, which the default must fail;
  - bad input is refused by name; GPU = CPU (needs CUDA).
"""
import itertools
import math
import os
from collections import Counter

import numpy as np
import pytest

from ezgillespz.nf import gstore, gstore_lattice as gl, gstore_rings as gr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XML = os.path.join(ROOT, "examples", "lattice_rings", "rings.xml")
try:
    from numba import cuda
    HAVE_CUDA = bool(cuda.is_available())
except Exception:
    HAVE_CUDA = False


def model(tmp_path, n=None, k=None, sites=3, keep=None):
    """The example with other amounts, rate constants, ligand valence, or a subset of its rules."""
    import re
    import xml.etree.ElementTree as ET
    text = re.sub(r'xmlns="[^"]*"', "", open(XML, encoding="utf-8").read())
    root = ET.fromstring(text)
    for p in root.iter("Parameter"):
        if k and p.get("id") in k:
            p.set("value", repr(k[p.get("id")])); p.attrib.pop("expr", None)
    for s, c in zip(root.iter("Species"), n or ()):
        s.set("concentration", str(c))
    rules = next(root.iter("ListOfReactionRules"))
    for r in list(rules):
        if keep is not None and r.get("name") not in keep:
            rules.remove(r)
    if sites == 2:                                       # L(r,r): drop the third site of the type and of the seed
        t = next(m for m in root.iter("MoleculeType") if m.get("id") == "L").find("ListOfComponentTypes")
        t.remove(list(t)[-1])
        c = next(root.iter("Species")).find(".//ListOfComponents")
        c.remove(list(c)[-1])
    out = tmp_path / "m.xml"
    ET.ElementTree(root).write(out)
    return str(out)


def sound(e):
    """One molecule per site, every bond between neighbours."""
    lm = e.lm
    for w in range(e.n):
        assert len(set(e.POS[w].tolist())) == lm.NM and np.array_equal(e.OCC[w][e.POS[w]], np.arange(lm.NM))
        assert (e.OCC[w] >= 0).sum() == lm.NM
        s = np.nonzero(e.PR[w] >= 0)[0]
        q = e.PR[w][s]
        assert np.array_equal(e.PR[w][q], s)
        co = np.stack(np.unravel_index(e.POS[w], lm.shape), 1)
        d = np.abs(co[s // lm.NC] - co[q // lm.NC])
        if lm.particles.boundary == "periodic":
            d = np.minimum(d, np.array(lm.shape) - d)
        assert (d.sum(1) == 1).all()


def test_no_ring_rules_same_walkers(tmp_path):
    x = model(tmp_path, keep=("bind", "unbind"))
    a = gstore.Engine(gstore.GStoreModel(x), n=8, seed=3)
    b = gr.Engine(gr.GStoreModel(x), n=8, seed=3)
    for e in (a, b):
        e.run(5.0)
    assert a.EV.sum() > 1000 and all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ("S", "EV", "PR", "ST", "CX", "IMG", "CUM"))
    assert (b.rings() == 0).all()


def test_rings_form_and_nulls_change_nothing(tmp_path):
    e = gr.Engine(gr.GStoreModel(model(tmp_path, n=(6, 9), k=dict(kb=0.3, ku=0.7, kc=0.5, ko=1.3))), n=64, seed=5)
    seen = 0
    for _ in range(150):
        pr, ev, nu = e.PR.copy(), e.EV.copy(), e.NUL.copy()
        e.run(0.02)
        one = (e.EV - ev == 1) & (e.NUL - nu == 1)
        seen += int(one.sum())
        assert np.array_equal(e.PR[one], pr[one])
    assert seen > 50 and e.rings().max() > 0 and e.flags() == 0


@pytest.mark.parametrize("shape,boundary", [((20, 20), "periodic"), ((6, 5, 5), "walls")])
def test_lattice_is_sound(tmp_path, shape, boundary):
    lm = gl.LatticeModel(model(tmp_path, n=(20, 30), k=dict(kb=0.05)), shape=shape, h=1.0, D={"L": 0.5, "R": 1.0}, boundary=boundary)
    e = gl.Engine(lm, n=8, seed=2)
    e.run(20.0)
    c = e.counts()
    assert e.flags() == 0 and all(c[k] > 0 for k in ("moves", "flexes", "binds", "closes", "nulls"))
    assert max(e.rings(w) for w in range(8)) > 0
    sound(e)


K = dict(kb=0.25, ku=0.5, kc=1.5, ko=1.1)
D, ALPHA, FLEX = {"L": 0.6, "R": 1.0}, 0.5, 0.5
SITES = list(itertools.product(range(2), repeat=3))
NEAR = [[q for q, b in enumerate(SITES) if sum(abs(x - y) for x, y in zip(a, b)) == 1] for a in SITES]


def _groups(occ, bonds):
    lab = {s: s for s, t in enumerate(occ) if t}
    for _ in lab:
        for a, b in bonds:
            lab[a] = lab[b] = min(lab[a], lab[b])
    return lab


def _moves(occ, bonds, one=False):
    lab, deg, out = _groups(occ, bonds), Counter(x for b in bonds for x in b), []
    d = {1: D["L"], 2: D["R"]}

    def to(mp):
        o = [0 if s in mp else t for s, t in enumerate(occ)]
        for s, y in mp.items():
            o[y] = occ[s]
        return tuple(o), tuple(sorted(tuple(sorted((mp.get(a, a), mp.get(b, b)))) for a, b in bonds))
    for c in set(lab.values()):
        C = [s for s in lab if lab[s] == c]
        for ax in range(3):
            for sg in (1, -1):
                y = [tuple(v + sg * (i == ax) for i, v in enumerate(SITES[s])) for s in C]
                if all(q in SITES for q in y):
                    mp = {s: SITES.index(q) for s, q in zip(C, y)}
                    if all(occ[q] == 0 or q in mp for q in mp.values()):
                        out.append((to(mp), min(d[occ[s]] for s in C) * len(C) ** -ALPHA))
    for s in deg:
        ps = {a if b == s else b for a, b in bonds if s in (a, b)}
        out += [(to({s: y}), d[occ[s]] * FLEX) for y in range(8) if occ[y] == 0 and all(y in NEAR[p] for p in ps)]
    for a in lab:
        for b in NEAR[a]:
            if occ[a] == 1 and occ[b] == 2 and deg[a] < 2 and deg[b] < 2 and not (one and tuple(sorted((a, b))) in bonds):
                k = K["kb"] * 8 / 6 if lab[a] != lab[b] else K["kc"]
                out.append(((occ, tuple(sorted(bonds + (tuple(sorted((a, b))),)))), k * (2 - deg[a]) * (2 - deg[b])))
    for q, (a, b) in enumerate(bonds):
        left = bonds[:q] + bonds[q + 1:]
        g = _groups(occ, left)
        out.append(((occ, left), K["ku"] if g[a] != g[b] else K["ko"]))
    return out


def _chi2_p(tmp_path, kb, n=20000, t=1.5, one=False, law_one=False):
    """p of the sampler's state at time t (binding constant kb, one_bond_per_pair one) under the exact law (K, law_one)."""
    pytest.importorskip("scipy")
    from scipy import sparse, stats
    from scipy.sparse.linalg import expm_multiply
    occ = (1, 2, 0, 0, 0, 0, 2, 1)
    ix, order, rows = {(occ, ()): 0}, [(occ, ())], []
    for k, s in enumerate(order):
        for y, r in _moves(*s, law_one):
            if y not in ix:
                ix[y] = len(order)
                order.append(y)
            rows.append((ix[y], k, r))
    a, b, r = (np.array(v) for v in zip(*rows))
    m = len(order)
    Q = sparse.csr_matrix((r, (a, b)), (m, m)) - sparse.diags(np.bincount(b, r, m))
    p = expm_multiply(Q.tocsc() * t, np.eye(m)[0])
    x = model(tmp_path, n=(2, 2), k=dict(K, kb=kb), sites=2)
    seeds = [s for s, _, _ in gr.XmlRules(x).seeds]
    x0 = {seeds[0]: [SITES[0], SITES[7]], seeds[1]: [SITES[1], SITES[6]]}
    e = gl.Engine(gl.LatticeModel(x, (2, 2, 2), 1.0, D, "walls", ALPHA, FLEX, x0, one_bond_per_pair=one), n=n, seed=9)
    e.run(t)
    obs = np.zeros(m)
    for w in range(n):
        o = [0] * 8
        for q, s in enumerate(e.POS[w]):
            o[s] = int(e.gm.mtype[q]) + 1
        s = np.nonzero(e.PR[w] > np.arange(e.PR.shape[1]))[0]
        bs = sorted(tuple(sorted((int(e.POS[w][i // 2]), int(e.POS[w][e.PR[w][i] // 2])))) for i in s)
        state = tuple(o), tuple(bs)
        if state not in ix:                              # a state the generator cannot reach
            return 0.0
        obs[ix[state]] += 1
    cell, acc, c = np.zeros(m, int), 0.0, 0
    for q in np.argsort(-p, kind="stable"):
        cell[q] = c
        acc += p[q] * n
        if acc >= 8:
            acc, c = 0.0, c + 1
    cell[cell == c] = max(c - 1, 0)
    ex, ob = np.bincount(cell, p) * n, np.bincount(cell, obs)
    return stats.chi2.sf(((ob - ex) ** 2 / ex).sum(), len(ex) - 1)


def test_lattice_law_is_exact(tmp_path):
    assert _chi2_p(tmp_path, K["kb"]) > 1e-4
    assert _chi2_p(tmp_path, K["kb"] / 2) < 1e-8


def test_one_bond_per_pair_law_is_exact(tmp_path):
    assert _chi2_p(tmp_path, K["kb"], one=True, law_one=True) > 1e-4
    assert _chi2_p(tmp_path, K["kb"], one=False, law_one=True) < 1e-8


def _second_bonds(e):
    out = 0
    for w in range(e.n):
        s = np.nonzero(e.PR[w] > np.arange(e.PR.shape[1]))[0]
        out += len(s) - len(set(zip((s // e.gm.NC).tolist(), (e.PR[w][s] // e.gm.NC).tolist())))
    return out


@pytest.mark.parametrize("one", [False, True])
@pytest.mark.parametrize("store", ["base", "base+coop", "lattice"])
def test_one_bond_per_pair(tmp_path, store, one):
    """Off (the default) two bonded molecules can get a second bond; on, never, and larger rings still form."""
    x = model(tmp_path, n=(20, 30), k=dict(kb=0.05))
    if store == "lattice":
        e = gl.Engine(gl.LatticeModel(x, (20, 20), 1.0, {"L": 0.5, "R": 1.0}, one_bond_per_pair=one), n=16, seed=5)
    else:
        e = gr.Engine(gr.GStoreModel(x, one_bond_per_pair=one), n=16, seed=5, variant=store)
    e.run(20.0)
    assert e.flags() == 0 and (_second_bonds(e) == 0) == one
    assert (max(e.rings(w) for w in range(16)) if store == "lattice" else e.rings().max()) > 0


@pytest.mark.parametrize("variant", ["base", "base+coop"])
def test_sparse_updates_same_walkers(tmp_path, variant):
    """Visiting only the patterns and rules an event can change gives the walkers of the full loops."""
    gm = gr.GStoreModel(model(tmp_path, n=(20, 30), k=dict(kb=0.05)))
    a, b = (gr.Engine(gm, n=8, seed=5, variant=variant, sparse=s) for s in (False, True))
    for e in (a, b):
        e.run(5.0)
    assert a.EV.sum() > 500 and a.rings().max() > 0 and a.flags() == b.flags() == 0
    assert all(np.array_equal(getattr(a, k), getattr(b, k)) for k in a.semantic_names())


@pytest.mark.parametrize("par,rule", [("kb", "bind"), ("ku", "unbind"), ("kc", "close"), ("ko", "open")])
def test_zero_rate_rule_is_dropped(tmp_path, par, rule):
    """A rule with rate constant 0 never fires: the model is the one without that rule, walker for walker (it was a
    'math domain error' from the fixed-point constants)."""
    names = ("bind", "unbind", "close", "open")
    for d in ("zero", "gone"):
        (tmp_path / d).mkdir()
    zero = model(tmp_path / "zero", k={par: 0.0})
    gone = model(tmp_path / "gone", keep=tuple(n for n in names if n != rule))
    gz, gg_ = gr.GStoreModel(zero), gr.GStoreModel(gone)
    assert gz.rule_names == gg_.rule_names and rule not in gz.rule_names and gz.rings == gg_.rings
    a, b = gr.Engine(gz, n=4, seed=5), gr.Engine(gg_, n=4, seed=5)
    for e in (a, b):
        e.run(2.0)
    assert all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ("S", "EV", "PR", "ST", "CX", "IMG", "CUM"))
    kw = dict(shape=(30, 30), h=1.0, D={"L": 1.0, "R": 2.0})
    la, lb = gl.Engine(gl.LatticeModel(zero, **kw), n=2, seed=5), gl.Engine(gl.LatticeModel(gone, **kw), n=2, seed=5)
    for e in (la, lb):
        e.run(0.05)
    assert all(np.array_equal(getattr(la, k), getattr(lb, k)) for k in ("POS", "PR", "ST"))
    sound(la)


def test_zero_and_bad_rate_constants_are_refused_by_name(tmp_path):
    with pytest.raises(gr.Refused, match="no rule with a nonzero rate constant"):
        gr.GStoreModel(model(tmp_path, k=dict(kb=0.0, ku=0.0, kc=0.0, ko=0.0)))
    with pytest.raises(gr.Refused, match="negative or non-finite"):
        gr.GStoreModel(model(tmp_path, k=dict(kc=-1.0)))


def test_refusals(tmp_path):
    x = model(tmp_path)
    for kw, word in ((dict(D={"L": 1.0}), "every molecule type"), (dict(shape=(2, 40)), "periodic side of 2"),
                     (dict(shape=(10, 10)), "750 molecules on 100 sites"), (dict(h=0.0), "h must")):
        a = dict(dict(shape=(60, 60), h=1.0, D={"L": 1.0, "R": 1.0}), **kw)
        with pytest.raises(gl.Refused, match=word):
            gl.LatticeModel(x, **a)
    if not HAVE_CUDA:
        with pytest.raises(RuntimeError, match="device='cpu'"):
            gl.Engine(gl.LatticeModel(x, (60, 60), 1.0, {"L": 1.0, "R": 1.0}), n=2, device="gpu")


@pytest.mark.skipif(not HAVE_CUDA, reason="needs CUDA")
@pytest.mark.parametrize("one", [False, True])
def test_gpu_equals_cpu(tmp_path, one):
    lm = gl.LatticeModel(model(tmp_path), (60, 60), 1.0, {"L": 1.0, "R": 2.0}, one_bond_per_pair=one)
    es = [gl.Engine(lm, n=32, seed=4, device=d, cap=c) for d, c in (("cpu", None), ("gpu", 3000))]
    for e in es:
        e.run(0.3)
    assert all(np.array_equal(getattr(es[0], k), getattr(es[1], k)) for k in es[0].ARRAYS)
