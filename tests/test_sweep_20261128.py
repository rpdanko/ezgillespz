"""Regression tests for the adversarial review of 28 Nov 2026:
N1 thin + guard on the species-centred kernel, N2 tau = NaN, N3 unchecked X / chunks, and the pilot's front-ends 1
(an SBML reversible reaction with a net law). CPU only, seconds."""
import numpy as np
import pytest

import ezgillespz as gg

NET = """begin parameters
 1 kb 50
 2 kd 1.0
 3 k2 0.01
end parameters
begin species
 1 A() 10
 2 B() 0
 3 C() 5
end species
begin reactions
 1 0 1 kb
 2 1 0 kd
 3 1,1 2 k2
 4 2 1,1 kd
 5 1,3 2,3 k2
end reactions
"""
KINDS = ["generated", "compact", "species-centred", "reaction-centred"]


@pytest.fixture(scope="module")
def model():
    m = gg.NetModel(NET, "t")
    m.set_scale(40)
    return m


@pytest.mark.parametrize("kind", KINDS)
def test_segment_refuses_bad_arguments(model, kind):
    e = gg.make_engine(model, kind, "cpu")
    X = gg.tile(model.x0, 8)
    bad = [
        (X, float("nan"), 1), (X, -1.0, 1), (X, 1.0, 0),
        (X[:, :2].copy(), 1.0, 1), (np.ascontiguousarray(np.hstack([X, X])), 1.0, 1),
        (np.full((4, 3), 2.7), 1.0, 1), (np.full((4, 3), 2 ** 32 + 5, np.int64), 1.0, 1),
    ]
    Xn = X.copy(); Xn[0, 0] = -3
    bad.append((Xn, 1.0, 1))
    for Xb, tau, chunks in bad:
        with pytest.raises(ValueError):
            e.segment(Xb, 5, tau, chunks)
    o = e.segment(X, 5, 0.5, 2)                       # good arguments still run; whole-number floats are counts
    assert o["X"].shape == X.shape
    assert e.segment(X.astype(np.float64), 5, 0.0)["X"].tolist() == X.tolist()


def test_thin_with_guard_is_refused_and_options_reach_the_cpu_engine():
    m = gg.NetModel("begin parameters\n 1 kb 100.3\n 2 kd 1.0\nend parameters\nbegin species\n 1 A() 0\nend species\n"
                    "begin reactions\n 1 0 1 kb\n 2 1 0 kd\nend reactions\n", "bd")
    m.set_scale(2)
    with pytest.raises(ValueError, match="guard"):
        gg.make_engine(m, "species-centred", "cpu", thin=True, guard=True)
    with pytest.raises(TypeError, match="reuse_workspace"):
        gg.make_engine(m, "reaction-centred", "cpu", thin=True, reuse_workspace=True)
    e = gg.make_engine(m, "species-centred", "cpu", thin=True, counts=False)
    assert e.plan.thin and e.counts is False


SBML_REV = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
<model id="rev" substanceUnits="item" extentUnits="item" timeUnits="second">
<listOfCompartments><compartment id="c" size="1" constant="true" spatialDimensions="3"/></listOfCompartments>
<listOfSpecies>
<species id="A" compartment="c" initialAmount="0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
<species id="B" compartment="c" initialAmount="100" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
</listOfSpecies>
<listOfParameters><parameter id="kf" value="1" constant="true"/><parameter id="kr" value="1" constant="true"/></listOfParameters>
<listOfReactions>
<reaction id="r" reversible="true" fast="false">
<listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants>
<listOfProducts><speciesReference species="B" stoichiometry="1" constant="true"/></listOfProducts>
<kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML">LAW</math></kineticLaw>
</reaction></listOfReactions></model></sbml>"""
MINUS = "<apply><minus/><apply><times/><ci>kf</ci><ci>A</ci></apply><apply><times/><ci>kr</ci><ci>B</ci></apply></apply>"


def test_sbml_reversible_net_law_is_split():
    pytest.importorskip("libsbml")                                # optional: ezgillespz[sbml]
    from ezgillespz import sbml
    sm = sbml.load_sbml(SBML_REV.replace("LAW", MINUS))
    assert [(r[0], r[1], r[2], r[3], r[4]) for r in sm.reactions] == [("r", [0], [1], "mass action", 1.0),
                                                                       ("r_rev", [1], [0], "mass action", 1.0)]
    m = sm.model
    m.set_scale(40)
    o = gg.make_engine(m, "compact", "cpu").segment(gg.tile(m.x0, 2000), 1, 5.0)
    assert abs(o["X"][:, 0].mean() - 50.0) < 1.0        # binomial(100, ~1/2): sd of the mean 0.11


def test_sbml_reversible_negative_law_not_of_the_form_f_minus_g_is_refused():
    pytest.importorskip("libsbml")                                # optional: ezgillespz[sbml]
    from ezgillespz import sbml
    law = "<apply><minus/><apply><times/><ci>kf</ci><ci>A</ci></apply><apply><times/><ci>kr</ci><ci>B</ci></apply><ci>kr</ci></apply>"
    with pytest.raises(sbml.SbmlError, match="reversible"):
        sbml.load_sbml(SBML_REV.replace("LAW", law))


def test_sbml_reversible_compartment_times_net_law_is_split():
    pytest.importorskip("libsbml")                                # optional: ezgillespz[sbml]
    from ezgillespz import sbml
    law = "<apply><times/><ci>c</ci>" + MINUS + "</apply>"           # how models write it: size * (kf A - kr B)
    sm = sbml.load_sbml(SBML_REV.replace("LAW", law))
    assert [(r[0], r[3], r[4]) for r in sm.reactions] == [("r", "mass action", 1.0), ("r_rev", "mass action", 1.0)]
