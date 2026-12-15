"""Audit 1 Dec 2026, part 2: A5 species indices, A4 seed reuse documented,
and the audit's minor input checks (seed values, seed composition past 1000003 steps, SBML output times, duplicate
names in a .net file)."""
import glob
import os

import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import _inputs
from ezgillespz import network as nw


def _net(params=" 1 k 1\n", species=" 1 A() 10\n 2 B() 0\n", rxn=" 1 1 2 k\n", groups=""):
    return ("begin parameters\n%send parameters\nbegin species\n%send species\nbegin reactions\n%send reactions\n"
            "%s" % (params, species, rxn, ("begin groups\n%send groups\n" % groups) if groups else ""))


# ---- A5: species indices in reactions and groups
@pytest.mark.parametrize("rxn", [" 1 -1 2 k\n", " 1 1 -1 k\n", " 1 3 2 k\n", " 1 1 3 k\n", " 1 1,x 2 k\n"])
def test_reaction_species_index_out_of_range_is_refused(rxn):
    """-1 was dropped (the reaction fired and changed nothing); past the end raised a raw IndexError."""
    with pytest.raises(ValueError, match="reaction 1"):
        gg.NetModel(_net(rxn=rxn), "t")


def test_reaction_index_zero_is_still_no_species():
    m = gg.NetModel(_net(rxn=" 1 0 2 k\n 2 1 0 k\n"), "t")
    assert m.reactants == [[], [0]] and m.products == [[1], []]


@pytest.mark.parametrize("item", ["-1", "3", "2*-1", "0"])
def test_group_species_index_out_of_range_is_refused(item):
    """-1 counted the last species; past the end raised IndexError."""
    with pytest.raises(ValueError, match="group G"):
        gg.NetModel(_net(groups=" 1 G %s\n" % item), "t")


def test_group_weights_unchanged():
    m = gg.NetModel(_net(groups=" 1 G 1,2*2\n"), "t")
    assert list(m.groups["G"]) == [1.0, 2.0]


# ---- duplicate names
def test_duplicate_parameter_is_refused():
    with pytest.raises(ValueError, match="parameter k is defined twice"):
        gg.NetModel(_net(params=" 1 k 1\n 2 k 2\n"), "t")


def test_duplicate_species_is_refused():
    with pytest.raises(ValueError, match="species A\\(\\) is listed twice"):
        gg.NetModel(_net(species=" 1 A() 10\n 2 A() 0\n"), "t")


def test_every_packaged_net_still_loads():
    root = os.path.join(os.path.dirname(gg.__file__), os.pardir, "models")
    files = sorted(glob.glob(os.path.join(root, "**", "*.net"), recursive=True))
    assert files
    for f in files:
        gg.NetModel(open(f, encoding="utf-8").read(), os.path.basename(f))


# ---- seeds
@pytest.mark.parametrize("seed", [-1, 1.5, True, "1", np.float64(2.0), np.int64(-3)])
def test_bad_seed_is_refused_by_name(seed):
    m = gg.NetModel(_net(), "t")
    m.set_scale(40)
    eng = gg.make_engine(m, "compact", "cpu")
    with pytest.raises(ValueError, match="seed"):
        eng.segment(gg.tile(m.x0, 4), seed=seed, tau=0.1)


@pytest.mark.parametrize("kind", ["generated", "compact", "species-centred", "reaction-centred"])
def test_good_seeds_still_run_every_kind(kind):
    m = gg.NetModel(_net(), "t")
    m.set_scale(40)
    eng = gg.make_engine(m, kind, "cpu")
    for seed in (0, 7, np.int64(7), np.uint64(7), 2 ** 70):
        out = eng.segment(gg.tile(m.x0, 4), seed=seed, tau=0.1)
        assert out["X"].sum() == 40
    with pytest.raises(ValueError, match="seed"):
        eng.segment(gg.tile(m.x0, 4), seed=-1, tau=0.1)


def test_step_seed_keeps_recorded_values_below_1000003():
    for seed in (0, 1, 12345):
        for k in (0, 1, 999, 1000002):
            assert _inputs.step_seed(seed, k) == seed * 1000003 + k


def test_step_seed_past_1000003_steps_does_not_repeat_the_next_run():
    """seed * 1000003 + k gave step 1000003 of run 0 the seed of step 0 of run 1."""
    small = {_inputs.step_seed(s, k) for s in range(4) for k in (0, 1, 2, 1000002)}
    far = [_inputs.step_seed(s, k) for s in range(4) for k in (1000003, 1000004, 2000006, 10 ** 9)]
    assert len(set(far)) == len(far) and not small & set(far)
    assert min(far) > max(small)
    np.random.default_rng(far[0])                          # NumPy takes it


def test_segment_docstrings_say_to_change_the_seed():
    """A4: a fixed seed in a stepping loop replays the same numbers (var 730 vs exact 49); segment had no docstring."""
    m = gg.NetModel(_net(), "t")
    m.set_scale(40)
    for kind in ("generated", "compact", "species-centred", "reaction-centred"):
        doc = type(gg.make_engine(m, kind, "cpu")).segment.__doc__ or ""
        assert "new seed" in doc, kind


# ---- SBML output times
_SBML = ('<?xml version="1.0" encoding="UTF-8"?>\n<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" '
         'level="3" version="2"><model id="bd"><listOfCompartments><compartment id="cell" size="1" constant="true"/>'
         '</listOfCompartments><listOfSpecies><species id="X" compartment="cell" initialAmount="3" '
         'hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/></listOfSpecies><listOfReactions>'
         '<reaction id="birth" reversible="false"><listOfProducts><speciesReference species="X" stoichiometry="1" '
         'constant="true"/></listOfProducts><kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><cn>10</cn>'
         '</math></kineticLaw></reaction></listOfReactions></model></sbml>\n')


def _sm():
    pytest.importorskip("libsbml")
    from ezgillespz import sbml
    sm = sbml.load_sbml(_SBML)
    gg.prepare(sm.model, target_events=200)
    return sbml, sm


@pytest.mark.parametrize("times,msg", [([], "at least one"), ([0.0, float("nan"), 1.0], "finite"),
                                       ([1.0, float("nan")], "finite"), ([1.0, float("inf")], "finite")])
def test_sbml_simulate_refuses_bad_times(times, msg):
    sbml, sm = _sm()
    with pytest.raises(ValueError, match=msg):
        list(sbml.simulate(sm, 4, times))


def test_sbml_simulate_yields_a_repeated_time_twice():
    sbml, sm = _sm()
    ts = [t for t, _ in sbml.simulate(sm, 4, [0.0, 0.5, 0.5, 1.0])]
    assert ts == [0.0, 0.5, 0.5, 1.0]
