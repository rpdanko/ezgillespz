"""The package's own BNGL reader (nf.bngl_reader, nf.bngl_net): what it makes of the rules, checked against networks
worked out by hand and, where BioNetGen 2 is installed, against BioNetGen's. The whole corpus: validation/nf/
bngl_reader_check.py and bngl_net_check.py."""
import warnings

import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import bngl
from ezgillespz.nf import bngl_net, bngl_reader, rbe_version, rbengine as rb

needs_rbe = pytest.mark.skipif(rbe_version() is None, reason="the rule engine rbe is not installed")


def model(types, seeds, rules, observables="", parameters="k 2\nk2 3", functions="", more=""):
    b = lambda name, text: "begin %s\n%s\nend %s\n" % (name, text, name) if text else ""
    return (b("parameters", parameters) + b("molecule types", types) + b("seed species", seeds) + b("observables", observables)
            + b("functions", functions) + b("reaction rules", rules) + more)


def ops(rule, types="A(a,b~U~P)\nB(a,a)\nC()"):
    m = rb.Model(bngl_reader.xml_tree(model(types, "C() 1", rule)))
    return [sorted(map(str, r.ops)) for r in m.rules]


def reactions(text):
    """{(reactants, products): total rate constant} of the model's network, species as canonical keys."""
    m = gg.NetModel(bngl_net.network_text(text), "m")
    key = [rb.canonical_key(rb.parse_species(s)) for s in m.species]
    out = {}
    for r, p, k in zip(m.reactants, m.products, m.rates):
        at = " + ".join(sorted(key[i] for i in r)), " + ".join(sorted(key[i] for i in p))
        out[at] = out.get(at, 0.0) + k
    return out


def test_operations_of_a_rule():
    s = lambda *ops_: sorted(map(str, ops_))
    assert ops("A(a) + B(a) <-> A(a!1).B(a!1) k, k2") == [s(("add", (0, 0, 0), (1, 0, 0))), s(("del", (0, 0, 0), (0, 1, 0)))]
    assert ops("A(b~U) -> A(b~P) k") == [s(("state", (0, 0, 0), "P"))]
    assert ops("A(a!1).B(a!1) -> A(a) k") == [s(("delmol", ("m", 0, 1)))]          # the bond goes with the molecule
    assert ops("A(b~U) -> 0 k") == [s(("delsp", ("s", 0)))]                        # the whole species
    assert ops("A(b~U) -> 0 k DeleteMolecules") == [s(("delmol", ("m", 0, 0)))]
    assert ops("C() -> C() + A(a,b~P) k") == [s(("newmol", 0))]
    # labels decide which is which: the second A becomes the bound one
    assert ops("A%x(b~U) + A%y(b~P) -> A%y(b~P) + A%x(b~P) k") == [s(("state", (0, 0, 0), "P"))]


@pytest.mark.parametrize("text, written", [
    ("a+b*c", "a+(b*c)"), ("-a^2", "(-a)^2"), ("a^b^c", "(a^b)^c"), ("a>1&&b||c&&a", "(((a>1)&&b)||c)&&a"),
    ("if(a>0.5,1.,2)*b", "if((a>0.5),1.0,2)*b"), ("((a+b))", "a+b"), ("a - -b", "a-(-b)")])
def test_expressions_are_grouped_as_bionetgen_does(text, written):
    assert bngl_reader._whole_expression(text).text == written


@pytest.mark.parametrize("text, why", [
    (model("A(a)", "A(a) 1", "A(a) -> 0 k", more="begin compartments\nV 3 1\nend compartments\n"), "compartments"),
    (model("A(a)", "A(a) 1", "A(a) -> 0 k TotalRate"), "TotalRate"),
    (model("A(a)", "A(a) 1", "A(a) -> 0 MM(k,k2)"), "MM"),
    (model("A(a)", "A(a) 1", "%x:A(a) -> 0 f(x)", functions="f(x) k*2"), "local function"),
    (model("A(a)", "A(a) 1", "A(a) + Z() -> 0 k"), "Z has no type"),
    (model("A(a)", "A(a) 1", "A(a) -> 0 nope"), "nope"),
    (model("A(a)", "A(a) 1", "A(a!1) -> A(a) k"), "bond !1"),
    (model("A(a)", "A(a) 1", "A(a) -> 0 k surplus"), "surplus"),
    (model("A(a~x~y)", "A(a) 1", "A(a) -> 0 k"), "state of a"),
    (model("A(a)", "A(a) 1", "A(a!+) -> A(a) k"), "wildcard"),
    (model("A(a)", "A(a) 1", "A(a){MatchOnce} -> 0 k"), "attribute"),
    (model("A(a)", "A(a) time()", "A(a) -> 0 k"), "time")])
def test_left_to_bionetgen_with_the_reason(text, why):
    with pytest.raises(bngl_reader.Unsupported, match=why) as e:
        bngl_reader.xml_tree(text)
    assert "\n" not in str(e.value)


@needs_rbe
def test_factors_of_alike_reactants_and_sites():
    # two alike A: BioNetGen's factor is 1/2 per ordered pair, so 0.5 k; B has two sites, so twice k2
    got = reactions(model("A(a)\nB(a,a)", "A(a) 5\nB(a,a) 5", "A(a) + A(a) -> A(a!1).A(a!1) k\nA(a) + B(a) -> A(a!1).B(a!1) k2"))
    assert len(got) == 3 and sorted(got.values()) == [1.0, 3.0, 6.0]
    assert got[("A(a) + A(a)", "A(a!1).A(a!1)")] == 1.0
    assert next(k for (r, _), k in got.items() if ".B(" not in r and "B(" in r) == 6.0


@needs_rbe
def test_network_text_parts():
    m = gg.NetModel(bngl_net.network_text(model(
        "A(b~U~P)\nS()", "$S() 3\nA(b~U) 2*k", "S() -> S() + A(b~U) f()\nA(b~U) -> A(b~P) 2*k\n0 -> S() k\nA(b~P) -> 0 k2",
        "Molecules Up A(b~P) A(b~?)\nSpecies Any A()", functions="f() = k*Any/(1+Any)")), "m")
    i = {s: k for k, s in enumerate(m.species)}
    assert m.species == ["S()", "A(b~U)", "A(b~P)"] and list(m.fixed) == [True, False, False]
    assert m.x0.tolist() == [3, 4, 0] and m.params["_InitialConc1"] == 4 and m.params["_rateLaw1"] == 4
    assert m.groups["Up"].tolist() == [0, 1, 2] and m.groups["Any"].tolist() == [0, 1, 1]
    a = dict(zip(zip(map(tuple, m.reactants), map(tuple, m.products)), m.propensities([[3, 4, 5]])[0]))
    assert a[(i["S()"],), tuple(sorted((i["S()"], i["A(b~U)"])))] == pytest.approx(3 * 2 * 9 / 10)
    assert a[(i["A(b~U)"],), (i["A(b~P)"],)] == 16 and a[(), (i["S()"],)] == 2 and a[(i["A(b~P)"],), ()] == 15


CHAIN = model("A(b,c)", "A(b,c) 10", "A(b) + A(c) -> A(b!1).A(c!1) k")


@needs_rbe
def test_growing_network_and_limits():
    with pytest.raises(bngl_net.Growing, match="100 rounds|not finished"):
        bngl_net.network_text(CHAIN, timeout=2)
    for limits in ({"max_iter": 3}, {"max_agg": 4}, {"max_stoich": {"A": 4}}):
        with pytest.raises(bngl_reader.Unsupported, match="cuts off"):
            bngl_net.network_text(CHAIN, 20, limits)
    small = model("A(a)", "A(a) 5", "A(a) + A(a) -> A(a!1).A(a!1) k")
    assert bngl_net.network_text(small, 20, {"max_iter": 50, "max_agg": 2, "max_stoich": {"A": 2}}) == bngl_net.network_text(small)


@needs_rbe
def test_double_counted_rules_go_to_bionetgen():
    with pytest.raises(bngl_reader.Unsupported, match="alike"):
        bngl_net.network_text(model("A(a)\nB(x,x)", "A(a) 5", "A(a) + A(a) -> A(a!1).B(x!1,x!2).A(a!2) k"))


@needs_rbe
def test_no_bionetgen_needed(tmp_path, monkeypatch):
    monkeypatch.setattr(bngl, "find_bng2", lambda: None)
    p = tmp_path / "m.bngl"
    p.write_text(model("A(a)\nB(a,a)", "A(a) 50\nB(a,a) 20", "A(a) + B(a) <-> A(a!1).B(a!1) k, k2", "Species AB B(a!+)"))
    tc = gg.simulate(str(p), n=50, times=[0.0, 0.5], seed=1)
    assert tc.data.shape[1] == 50 and np.isfinite(tc.data).all()
    p.write_text(CHAIN)
    with pytest.raises(bngl.BnglError, match="ezgillespz.nf"):
        gg.load_net(str(p), bng_timeout=1)
    p.write_text(model("A(a)", "A(a) 1", "A(a) -> 0 k TotalRate"))
    with pytest.raises(bngl.BioNetGenNotFound, match="TotalRate.*pip install bionetgen"):
        gg.load_net(str(p))
    with pytest.raises(bngl.BnglError, match="TotalRate"):
        bngl.network_text(str(p), by="ezgillespz")


def _have_bng():
    try:
        return bool(bngl.find_bng2() and bngl.find_perl())
    except bngl.BnglError:
        return False


@needs_rbe
@pytest.mark.skipif(not _have_bng(), reason="BioNetGen 2 or Perl not installed")
def test_same_network_as_bionetgen(tmp_path):
    p = tmp_path / "m.bngl"
    p.write_text(model(
        "L(r,r)\nR(l,y~U~P)\nK(s,p~0~1)", "L(r,r) 30\nR(l,y~U) 20\nK(s,p~0) 10",
        "bind: L(r) + R(l) <-> L(r!1).R(l!1) k, k2\nR(l!+,y~U) -> R(l!+,y~P) f\nR(y~P) -> R(y~U) 0.5*k\n"
        "K(s) + R(l!1).L(r!1,r!2).R(l!2) -> K(s) + R(l!1).L(r!1,r) + R(l) k exclude_reactants(1,K(p~1))\n"
        "K(p~0) -> K(p~1) k\nK(p~1) -> 0 k2 DeleteMolecules\n0 -> K(s,p~0) k\n",
        "Molecules P R(y~P)\nSpecies Two L(r!+,r!+)", functions="f() if(P>3&&Two>1||P<1,k,k2)"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a, b = (gg.NetModel(bngl.network_text(str(p), by=w, cache=False), "m") for w in ("ezgillespz", "bionetgen"))
    ka, kb = ([rb.canonical_key(rb.parse_species(s)) for s in m.species] for m in (a, b))
    assert sorted(ka) == sorted(kb) and a.nr == b.nr
    to = [kb.index(k) for k in ka]
    x = np.arange(3, 3 + a.ns)
    y = np.empty_like(x)
    y[to] = x
    name = lambda m, k: sorted((sorted(k[i] for i in r), sorted(k[i] for i in p), round(v, 9)) for r, p, v in
                               zip(m.reactants, m.products, m.propensities([x if m is a else y])[0].tolist()))
    assert name(a, ka) == name(b, kb)
