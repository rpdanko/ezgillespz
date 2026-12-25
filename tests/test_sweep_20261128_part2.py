"""Regression tests for part 2 of the adversarial review of 28 Nov 2026:
SBML event thresholds and the t = 0 time event, time in an event assignment, cloning's
T / dtau and accumulator wrap, CloneControl's warnings and correction, RDME times / starts / D, the law test's NaN
p-value, BNGL forward references, the lazy ensemble's probe on functional laws, .net parameter errors and
make_engine's dropped options. CPU only."""
import math
import warnings

import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import rdme
from ezgillespz import cloning as cl
from ezgillespz.cloning_control import CloneControl, Control

# ----------------------------------------------------------------------------- SBML (P1, P2, P9)
M = 'xmlns="http://www.w3.org/1998/Math/MathML"'
TIME = '<csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time"> time </csymbol>'


def _event(eid, trig, var, val, iv="true"):
    return ('<event id="%s" useValuesFromTriggerTime="true"><trigger initialValue="%s" persistent="true"><math %s>%s'
            '</math></trigger><listOfEventAssignments><eventAssignment variable="%s"><math %s>%s</math>'
            '</eventAssignment></listOfEventAssignments></event>' % (eid, iv, M, trig, var, M, val))


def _rel(op, a, b):
    return "<apply><%s/>%s%s</apply>" % (op, a, b)


def _sp(i, c, hosu):
    return ('<species id="%s" compartment="%s" initialAmount="0" hasOnlySubstanceUnits="%s" boundaryCondition="false" '
            'constant="false"/>' % (i, c, hosu))


def _birth(rid, s):
    return ('<reaction id="%s" reversible="false" fast="false"><listOfProducts><speciesReference species="%s" '
            'stoichiometry="1" constant="true"/></listOfProducts><kineticLaw><math %s><ci>k</ci></math></kineticLaw>'
            '</reaction>' % (rid, s, M))


SBML = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
<model id="m" substanceUnits="item" extentUnits="item" timeUnits="second">
<listOfCompartments>
<compartment id="c3" size="3" constant="true" spatialDimensions="3"/>
<compartment id="c1" size="1" constant="true" spatialDimensions="3"/></listOfCompartments>
<listOfSpecies>%s</listOfSpecies>
<listOfParameters><parameter id="k" value="50" constant="true"/></listOfParameters>
<listOfReactions>%s</listOfReactions>
<listOfEvents>%s</listOfEvents>
</model></sbml>""" % (
    "".join([_sp("A", "c3", "false"), _sp("C", "c1", "false"), _sp("F1", "c1", "true"), _sp("F2", "c1", "true"),
             _sp("F3", "c1", "true"), _sp("G", "c1", "true"), _sp("H", "c1", "true")]),
    _birth("rA", "A") + _birth("rC", "C"),
    _event("e1", _rel("geq", "<ci>A</ci>", "<cn>2</cn>"), "F1", "<apply><times/><cn>3</cn><ci>A</ci></apply>")
    + _event("e2", _rel("eq", "<ci>A</ci>", "<cn>2</cn>"), "F2", "<apply><times/><cn>3</cn><ci>A</ci></apply>")
    + _event("e3", _rel("gt", "<apply><times/><cn>0.1</cn><ci>C</ci></apply>", "<cn>1.1</cn>"), "F3", "<ci>C</ci>")
    + _event("e4", _rel("geq", TIME, "<cn>0</cn>"), "G", "<cn>50</cn>", iv="false")
    + _event("e5", _rel("geq", "<ci>C</ci>", "<cn>5</cn>"), "H",
             "<apply><plus/><cn>7</cn><apply><times/><cn>0</cn>%s</apply></apply>" % TIME))


@pytest.fixture(scope="module")
def sbml_run():
    pytest.importorskip("libsbml")                                # optional: ezgillespz[sbml]
    from ezgillespz import sbml
    sm = sbml.load_sbml(SBML)
    sbml.prepare(sm, 1.0)
    snaps = dict(sbml.simulate(sm, 50, [0.0, 1.0], device="cpu", seed=1))
    return sm, snaps


def test_event_thresholds_are_exact_on_a_compartment_of_size_3(sbml_run):
    """P1: A >= 2 (concentration, size 3) fires at 6 molecules, A == 2 fires (at 6), 0.1 C > 1.1 at 12."""
    sm, snaps = sbml_run
    from ezgillespz.sbml import events as ce
    codes = [ce.trigger_code(e.trigger, sm) for e in sm.state_events]
    assert "int(x0 >= 6)" in codes and "int(x0 == 6)" in codes and "int(x1 >= 12)" in codes
    X = snaps[1.0]
    assert (sm.values(X, "A") >= 6).all() and (sm.values(X, "C") >= 12).all()   # every walker passed its threshold
    assert (sm.values(X, "F1") == 6).all() and (sm.values(X, "F2") == 6).all() and (sm.values(X, "F3") == 12).all()


def test_time_event_at_zero_with_initial_value_false_fires(sbml_run):
    """P2: time >= 0 with initialValue false fires at t = 0."""
    sm, snaps = sbml_run
    assert (sm.values(snaps[0.0], "G") == 50).all() and (sm.values(snaps[1.0], "G") == 50).all()


def test_time_in_a_state_event_assignment(sbml_run):
    """P9: an assignment that reads time works (it raised KeyError '<time>')."""
    sm, snaps = sbml_run
    assert (sm.values(snaps[1.0], "H") == 7).all()


def test_rational_multi_species_trigger_is_scaled_to_integers():
    pytest.importorskip("libsbml")
    from ezgillespz.sbml import events as ce
    assert ce._exact(1.0 / 3.0) == ce.Fraction(1, 3) and ce._exact(0.1) == ce.Fraction(1, 10)
    assert ce._exact(math.pi) == ce.Fraction(math.pi)         # no simple fraction near: the float's own value


# ----------------------------------------------------------------------------- cloning (P3, P7, P12)
BD = """begin species
    1 A 100
end species
begin reactions
    1 0 1 5000.0
    2 1 0 0.5
end reactions
"""
CYC = """begin species
    1 A 1
    2 B 0
end species
begin reactions
    1 1 2 2.0
    2 2 1 1.0
end reactions
"""


def test_cloning_refuses_T_not_a_whole_number_of_intervals():
    """P3: T 1.0 at dtau 0.3 ran 0.9 and divided by 1.0."""
    m = gg.NetModel(CYC, "cyc")
    cl.choose_bits(m, 50)
    c = cl.CloneCurrent(m, weights=[1, -1], device="cpu")
    with pytest.raises(ValueError, match="whole number of intervals"):
        c.run(np.tile(m.x0, (32, 1)), 0.1, 16, 2, 1.0, 0.3, seed=1)
    ctl = CloneControl(m, weights=[1, -1], control=Control.ones(range(m.ns)), tilt_rates=False)
    with pytest.raises(ValueError, match="whole number of intervals"):
        ctl.run(np.tile(m.x0, (32, 1)), 0.1, 16, 2, 1.0, 0.3, seed=1)
    assert cl.intervals(1.0, 0.1) == 10 and cl.intervals(0.9, 0.3) == 3


def test_current_accumulator_wrap_is_flagged():
    """P7: weights 2^20 and ~6000 events in one interval wrapped the int64 Q32 accumulator with overflow False."""
    m = gg.NetModel(BD, "bd")
    cl.choose_bits(m, 400)
    c = cl.CloneCurrent(m, weights=[1 << 20, 1 << 20], device="cpu")
    with pytest.warns(RuntimeWarning, match="overflow"):
        r = c.run(np.tile(m.x0, (32, 1)), 1e-7, 16, 2, 1.0, 0.5, seed=7)
    assert r["overflow"]
    assert not cl.current_may_wrap(np.array([1 << 32, -(1 << 32)], np.int64), np.array([10 ** 6]))


def test_clone_control_corrected_and_warnings():
    """P12: CloneControl.run(corrected=True) was accepted and ignored; R = 1 gave no warning."""
    m = gg.NetModel(CYC, "cyc")
    cl.choose_bits(m, 50)
    ctl = CloneControl(m, weights=[1, -1], control=Control.ones(range(m.ns)), tilt_rates=False)
    r = ctl.run(np.tile(m.x0, (64, 1)), 0.1, 32, 2, 1.0, 0.1, seed=3, corrected=True)
    assert "theta_corrected" in r and "correction" in r
    with pytest.warns(RuntimeWarning, match="R = 1"):
        ctl.run(np.tile(m.x0, (32, 1)), 0.1, 32, 1, 1.0, 0.1, seed=3)


# ----------------------------------------------------------------------------- RDME (P4, P10, P18)
def _lattice_engine(D=None):
    lat = rdme.Lattice((4,), periodic=False)
    return rdme.LatticeEngine(lat, ["A"], {"A": 1.0} if D is None else D, [((), ("A",), 2.0), (("A",), (), 0.5)])


def test_rdme_times_must_not_decrease():
    """P4: [1.0, 0.5, 0.5, 2.0] was run and the last snapshot was the state at 2.5."""
    e = _lattice_engine()
    e.choose_scale(np.full((4, 1), 3), 1.0)
    x0 = np.full((4, 1), 3)
    for bad in ([1.0, 0.5, 0.5, 2.0], [-1.0, 1.0], [0.5, float("nan")]):
        with pytest.raises(ValueError, match="times"):
            e.run(x0, 8, bad)
    assert len(e.run(x0, 8, [0.5, 0.5, 1.0])) == 3                 # equal times are allowed (no time passes)


def test_rdme_choose_scale_takes_one_start_per_walker():
    """P10: choose_scale((n, V, S)) raised 'cannot reshape array'."""
    e = _lattice_engine()
    x0 = np.random.default_rng(1).integers(0, 9, (10, 4, 1))
    e.choose_scale(x0, 1.0)
    assert e.run(x0, 10, [0.5, 1.0])[-1].shape == (10, 4, 1)


def test_rdme_D_is_checked():
    """P18: D for an unknown species was dropped, a negative D meant 'no hop'."""
    with pytest.raises(ValueError, match="not in the model"):
        _lattice_engine({"B": 1.0})
    with pytest.raises(ValueError, match=">= 0"):
        _lattice_engine({"A": -1.0})


# ----------------------------------------------------------------------------- law test (P5)
def test_lawtest_nan_p_value_fails_the_verdict():
    """P5: a NaN p-value among 5-sd-off samples gave PASS ('min p nan')."""
    pytest.importorskip("scipy")                                  # ezgillespz.testing needs it
    from ezgillespz.testing import lawtest as LT
    rng = np.random.default_rng(0)
    for rule in ("each", "holm"):
        R = LT.Report("nan", rule=rule)
        a, b = rng.normal(0, 1, 4000), rng.normal(0, 1, 4000)
        R.cont("ok", a, b)
        R.mean_z("nan", np.array([1.0, np.nan, 2.0]), np.array([1.0, 2.0, 3.0]))
        assert R.verdict() is False


# ----------------------------------------------------------------------------- BNGL / .net / make_engine (P6, P11, P20)
def test_bngl_forward_references_of_any_depth():
    """P6: a = b, b = c, c = d, d = 5 left a unresolved (3 passes)."""
    from ezgillespz.nf import bngl_front as bf
    b = bf.Bngl("x.bngl", "")
    b.parameters = [("a", "b"), ("b", "c"), ("c", "d"), ("d", "5")]
    assert b.value("a") == 5.0
    b = bf.Bngl("x.bngl", "")
    b.parameters = [("tf", "t1"), ("t1", "t2"), ("t2", "t3"), ("t3", "10")]
    b.actions = [bf.Action("simulate", {"t_end": "tf"}, "actions", 1)]
    assert b.t_end() == 10.0


def _net(params, rxn=" 1 0 1 j\n", pre=""):
    return (pre + "begin parameters\n%send parameters\nbegin species\n 1 A() 10\nend species\nbegin reactions\n%s"
            "end reactions\n" % (params, rxn))


@pytest.mark.parametrize("expr", ["1/0", "ln(0)", "exp(1000)", "(-8)^(1/3)", "sqrt(-1)", "1 +"])
def test_net_parameter_that_cannot_be_evaluated_names_itself(expr):
    """P11: these raised ZeroDivisionError, OverflowError, TypeError, SyntaxError ... with no parameter named.
    ('!0' was here; since audit 1 Dec A1 it is 1, as in BioNetGen - test_net_reader checks && || !.)"""
    with pytest.raises(ValueError, match="parameter k"):
        gg.NetModel(_net(" 1 k %s\n 2 j 1\n" % expr), "t")


def test_net_comment_naming_a_block_is_ignored():
    """P11: '# begin species' before the block gave IndexError."""
    m = gg.NetModel(_net(" 1 j 1\n", pre="# begin species\n"), "t")
    assert m.ns == 1 and int(m.x0[0]) == 10


def test_cpu_reaction_centred_refuses_options_instead_of_dropping_them():
    """P20: make_engine(m, 'reaction-centred', 'cpu', guard=True) returned an unguarded engine."""
    m = gg.NetModel(_net(" 1 j 1\n"), "t")
    m.set_scale(40)
    with pytest.raises(TypeError, match="no options"):
        gg.make_engine(m, "reaction-centred", "cpu", guard=True)
    gg.make_engine(m, "reaction-centred", "cpu")
