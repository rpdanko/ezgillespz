"""Tests for exact compiled `LazyDinEngine` on `ezgillespz.nf.lazy_model.LazyRuleModel`."""

from __future__ import annotations

import glob
import math
import os
import sys

import numpy as np
import pytest

pytest.importorskip("rbe")                                        # every test here needs the rule engine

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _xml(name: str) -> str:
    sys.path.insert(0, os.path.join(ROOT, "validation", "nf"))
    import _nfpaths
    return glob.glob(os.path.join(_nfpaths.corpus(), name + "_*", name + ".xml"))[0]


def _birth_death_xml(tmp_path, k_birth=4.0, k_death=0.5, a0=10):
    p = tmp_path / "bd.xml"
    p.write_text(f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3" level="3" version="1">
  <model id="bd">
    <ListOfParameters>
      <Parameter id="kb" type="Constant" value="{k_birth}"/>
      <Parameter id="kd" type="Constant" value="{k_death}"/>
    </ListOfParameters>
    <ListOfMoleculeTypes>
      <MoleculeType id="A"><ListOfComponentTypes><ComponentType id="s"><ListOfAllowedStates><AllowedState id="0"/><AllowedState id="1"/></ListOfAllowedStates></ComponentType></ListOfComponentTypes></MoleculeType>
    </ListOfMoleculeTypes>
    <ListOfSpecies>
      <Species id="S1" concentration="{a0}" name="A(s~0)"><ListOfMolecules><Molecule id="S1_M1" name="A"><ListOfComponents><Component id="S1_M1_C1" name="s" state="0" numberOfBonds="0"/></ListOfComponents></Molecule></ListOfMolecules></Species>
    </ListOfSpecies>
    <ListOfReactionRules>
      <ReactionRule id="RR1" name="to_1" symmetry_factor="1">
        <ListOfReactantPatterns>
          <ReactantPattern id="RR1_RP1"><ListOfMolecules><Molecule id="RR1_RP1_M1" name="A"><ListOfComponents><Component id="RR1_RP1_M1_C1" name="s" state="0" numberOfBonds="0"/></ListOfComponents></Molecule></ListOfMolecules></ReactantPattern>
        </ListOfReactantPatterns>
        <ListOfProductPatterns>
          <ProductPattern id="RR1_PP1"><ListOfMolecules><Molecule id="RR1_PP1_M1" name="A"><ListOfComponents><Component id="RR1_PP1_M1_C1" name="s" state="1" numberOfBonds="0"/></ListOfComponents></Molecule></ListOfMolecules></ProductPattern>
        </ListOfProductPatterns>
        <RateLaw id="RR1_RL" type="Ele" totalrate="0"><ListOfRateConstants><RateConstant value="kb"/></ListOfRateConstants></RateLaw>
        <Map><MapItem sourceID="RR1_RP1_M1" targetID="RR1_PP1_M1"/><MapItem sourceID="RR1_RP1_M1_C1" targetID="RR1_PP1_M1_C1"/></Map>
        <ListOfOperations><StateChange site="RR1_RP1_M1_C1" finalState="1"/></ListOfOperations>
      </ReactionRule>
      <ReactionRule id="RR2" name="to_0" symmetry_factor="1">
        <ListOfReactantPatterns>
          <ReactantPattern id="RR2_RP1"><ListOfMolecules><Molecule id="RR2_RP1_M1" name="A"><ListOfComponents><Component id="RR2_RP1_M1_C1" name="s" state="1" numberOfBonds="0"/></ListOfComponents></Molecule></ListOfMolecules></ReactantPattern>
        </ListOfReactantPatterns>
        <ListOfProductPatterns>
          <ProductPattern id="RR2_PP1"><ListOfMolecules><Molecule id="RR2_PP1_M1" name="A"><ListOfComponents><Component id="RR2_PP1_M1_C1" name="s" state="0" numberOfBonds="0"/></ListOfComponents></Molecule></ListOfMolecules></ProductPattern>
        </ListOfProductPatterns>
        <RateLaw id="RR2_RL" type="Ele" totalrate="0"><ListOfRateConstants><RateConstant value="kd"/></ListOfRateConstants></RateLaw>
        <Map><MapItem sourceID="RR2_RP1_M1" targetID="RR2_PP1_M1"/><MapItem sourceID="RR2_RP1_M1_C1" targetID="RR2_PP1_M1_C1"/></Map>
        <ListOfOperations><StateChange site="RR2_RP1_M1_C1" finalState="0"/></ListOfOperations>
      </ReactionRule>
    </ListOfReactionRules>
    <ListOfObservables/><ListOfFunctions/>
  </model>
</sbml>
""", encoding="utf-8")
    return str(p)


@pytest.mark.parametrize("measure", ["relative", "flux", "bounded"])
def test_lazy_din_bit_identical_to_lazy_cpu_engine(measure):
    """LazyDinEngine must reproduce LazyCpuEngine (rules='incr', species='scan') bit-for-bit."""
    from ezgillespz.nf import lazy_model as lm_mod
    from ezgillespz.nf.lazy_din import LazyDinEngine

    xml = _xml("ft_tlbr")
    lm_ref = lm_mod.LazyRuleModel(xml)
    lm_ref.set_scale(32)
    lm_din = lm_mod.LazyRuleModel(xml)
    lm_din.set_scale(32)
    ref_eng = lm_mod.LazyCpuEngine(lm_ref, C=256, rules="incr", species="scan")
    din_eng = LazyDinEngine(lm_din, C=256, measure=measure)

    s0, x0, n0 = ref_eng.start(16)
    r_ref = ref_eng.segment(s0, x0, n0, seed=42, tau=0.25, chunks=2)
    r_din = din_eng.segment(s0, x0, n0, seed=42, tau=0.25, chunks=2)

    assert r_ref["flag"] is None and r_din["flag"] is None
    assert np.array_equal(r_ref["events"], r_din["events"])
    assert np.array_equal(r_ref["N"], r_din["N"])
    assert np.array_equal(r_ref["SID"], r_din["SID"])
    assert np.array_equal(r_ref["CNT"], r_din["CNT"])
    assert np.array_equal(r_ref["max_total"], r_din["max_total"])
    assert np.array_equal(r_din["N_FIRED"].sum(axis=1), r_din["events"])


def test_lazy_din_exact_cme_law_and_analytical_flux(tmp_path):
    """Verify both the exact CME binomial distribution AND exact analytical flux DIN on two-state isomerization."""
    from ezgillespz.nf import lazy_model as lm_mod
    from ezgillespz.nf.lazy_din import LazyDinEngine

    k1, k2, n0_mol, tau = 1.2, 0.8, 20, 1.5
    xml = _birth_death_xml(tmp_path, k_birth=k1, k_death=k2, a0=n0_mol)
    lm = lm_mod.LazyRuleModel(xml)
    lm.set_scale(32)
    eng = LazyDinEngine(lm, C=16, measure="flux")

    nw = 8192
    SID0, XC0, N0 = eng.start(nw)
    res = eng.segment(SID0, XC0, N0, seed=123, tau=tau)
    assert res["flag"] is None

    # Exact CME solution: each of the n0_mol independent molecules is in state 1 at time tau with probability
    # p1(tau) = (k1 / (k1 + k2)) * (1 - exp(-(k1 + k2) * tau)).
    p1 = (k1 / (k1 + k2)) * (1.0 - math.exp(-(k1 + k2) * tau))
    exact_mean = n0_mol * p1
    exact_var = n0_mol * p1 * (1.0 - p1)

    # Extract count of A(s~1) per walker (species id != seed species id 0)
    seed_sid = int(SID0[0, 0])
    n1 = np.zeros(nw, dtype=np.float64)
    for w in range(nw):
        for sl in range(int(res["N"][w])):
            if int(res["SID"][w, sl]) != seed_sid:
                n1[w] += float(res["CNT"][w, sl])

    z_mean = abs(n1.mean() - exact_mean) / math.sqrt(exact_var / nw)
    assert z_mean < 4.0, f"CME mean z-score too large: {z_mean:.2f} (got {n1.mean():.4f} vs {exact_mean:.4f})"
    assert abs(n1.var(ddof=1) - exact_var) / exact_var < 0.08

    # Exact analytical flux DIN: every to_1 firing changes a(to_1) by -k1 and a(to_0) by +k2;
    # every to_0 firing changes a(to_1) by +k1 and a(to_0) by -k2.
    r_to1 = res["rule_names"].index("to_1")
    r_to0 = res["rule_names"].index("to_0")
    dm = res["din_mean"]
    assert np.isclose(dm[r_to1, r_to1], -k1, rtol=1e-5)
    assert np.isclose(dm[r_to1, r_to0], +k2, rtol=1e-5)
    assert np.isclose(dm[r_to0, r_to1], +k1, rtol=1e-5)
    assert np.isclose(dm[r_to0, r_to0], -k2, rtol=1e-5)


def test_lazy_din_validation_errors(tmp_path):
    from ezgillespz.nf import lazy_model as lm_mod
    from ezgillespz.nf.lazy_din import LazyDinEngine

    lm = lm_mod.LazyRuleModel(_birth_death_xml(tmp_path))
    with pytest.raises(ValueError, match="measure"):
        LazyDinEngine(lm, C=16, measure="bad")
