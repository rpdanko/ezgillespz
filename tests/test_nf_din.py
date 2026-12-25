"""Tests for online Dynamic Influence Networks (DIN) on `ezgillespz.nf.gstore`."""

from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

try:
    from numba import cuda as _cuda
    HAVE_CUDA = bool(_cuda.is_available())
except Exception:
    HAVE_CUDA = False

try:
    from ezgillespz import _metal
    HAVE_METAL = bool(_metal.is_available())
except Exception:
    HAVE_METAL = False


def _xml(name: str) -> str:
    sys.path.insert(0, os.path.join(ROOT, "validation", "nf"))
    import _nfpaths
    return glob.glob(os.path.join(_nfpaths.corpus(), name + "_*", name + ".xml"))[0]


def _dimer_xml(tmp_path, nA=3, nB=3, kf=1.0, kr=0.5):
    p = tmp_path / "dimer.xml"
    p.write_text(f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3" level="3" version="1">
  <model id="dimer">
    <ListOfParameters>
      <Parameter id="kf" type="Constant" value="{kf}"/>
      <Parameter id="kr" type="Constant" value="{kr}"/>
    </ListOfParameters>
    <ListOfMoleculeTypes>
      <MoleculeType id="A"><ListOfComponentTypes><ComponentType id="b"/></ListOfComponentTypes></MoleculeType>
      <MoleculeType id="B"><ListOfComponentTypes><ComponentType id="b"/></ListOfComponentTypes></MoleculeType>
    </ListOfMoleculeTypes>
    <ListOfSpecies>
      <Species id="S1" concentration="{nA}" name="A(b)"><ListOfMolecules><Molecule id="S1_M1" name="A"><ListOfComponents><Component id="S1_M1_C1" name="b" numberOfBonds="0"/></ListOfComponents></Molecule></ListOfMolecules></Species>
      <Species id="S2" concentration="{nB}" name="B(b)"><ListOfMolecules><Molecule id="S2_M1" name="B"><ListOfComponents><Component id="S2_M1_C1" name="b" numberOfBonds="0"/></ListOfComponents></Molecule></ListOfMolecules></Species>
    </ListOfSpecies>
    <ListOfReactionRules>
      <ReactionRule id="RR1" name="bind" symmetry_factor="1">
        <ListOfReactantPatterns>
          <ReactantPattern id="RR1_RP1"><ListOfMolecules><Molecule id="RR1_RP1_M1" name="A"><ListOfComponents><Component id="RR1_RP1_M1_C1" name="b" numberOfBonds="0"/></ListOfComponents></Molecule></ListOfMolecules></ReactantPattern>
          <ReactantPattern id="RR1_RP2"><ListOfMolecules><Molecule id="RR1_RP2_M1" name="B"><ListOfComponents><Component id="RR1_RP2_M1_C1" name="b" numberOfBonds="0"/></ListOfComponents></Molecule></ListOfMolecules></ReactantPattern>
        </ListOfReactantPatterns>
        <ListOfProductPatterns>
          <ProductPattern id="RR1_PP1">
            <ListOfMolecules>
              <Molecule id="RR1_PP1_M1" name="A"><ListOfComponents><Component id="RR1_PP1_M1_C1" name="b" numberOfBonds="1"/></ListOfComponents></Molecule>
              <Molecule id="RR1_PP1_M2" name="B"><ListOfComponents><Component id="RR1_PP1_M2_C1" name="b" numberOfBonds="1"/></ListOfComponents></Molecule>
            </ListOfMolecules>
            <ListOfBonds><Bond id="RR1_PP1_B1" site1="RR1_PP1_M1_C1" site2="RR1_PP1_M2_C1"/></ListOfBonds>
          </ProductPattern>
        </ListOfProductPatterns>
        <RateLaw id="RR1_RL" type="Ele" totalrate="0"><ListOfRateConstants><RateConstant value="kf"/></ListOfRateConstants></RateLaw>
        <Map>
          <MapItem sourceID="RR1_RP1_M1" targetID="RR1_PP1_M1"/><MapItem sourceID="RR1_RP1_M1_C1" targetID="RR1_PP1_M1_C1"/>
          <MapItem sourceID="RR1_RP2_M1" targetID="RR1_PP1_M2"/><MapItem sourceID="RR1_RP2_M1_C1" targetID="RR1_PP1_M2_C1"/>
        </Map>
        <ListOfOperations><AddBond site1="RR1_RP1_M1_C1" site2="RR1_RP2_M1_C1"/></ListOfOperations>
      </ReactionRule>
      <ReactionRule id="RR2" name="unbind" symmetry_factor="1">
        <ListOfReactantPatterns>
          <ReactantPattern id="RR2_RP1">
            <ListOfMolecules>
              <Molecule id="RR2_RP1_M1" name="A"><ListOfComponents><Component id="RR2_RP1_M1_C1" name="b" numberOfBonds="1"/></ListOfComponents></Molecule>
              <Molecule id="RR2_RP1_M2" name="B"><ListOfComponents><Component id="RR2_RP1_M2_C1" name="b" numberOfBonds="1"/></ListOfComponents></Molecule>
            </ListOfMolecules>
            <ListOfBonds><Bond id="RR2_RP1_B1" site1="RR2_RP1_M1_C1" site2="RR2_RP1_M2_C1"/></ListOfBonds>
          </ReactantPattern>
        </ListOfReactantPatterns>
        <ListOfProductPatterns>
          <ProductPattern id="RR2_PP1"><ListOfMolecules><Molecule id="RR2_PP1_M1" name="A"><ListOfComponents><Component id="RR2_PP1_M1_C1" name="b" numberOfBonds="0"/></ListOfComponents></Molecule></ListOfMolecules></ProductPattern>
          <ProductPattern id="RR2_PP2"><ListOfMolecules><Molecule id="RR2_PP2_M1" name="B"><ListOfComponents><Component id="RR2_PP2_M1_C1" name="b" numberOfBonds="0"/></ListOfComponents></Molecule></ListOfMolecules></ProductPattern>
        </ListOfProductPatterns>
        <RateLaw id="RR2_RL" type="Ele" totalrate="0"><ListOfRateConstants><RateConstant value="kr"/></ListOfRateConstants></RateLaw>
        <Map>
          <MapItem sourceID="RR2_RP1_M1" targetID="RR2_PP1_M1"/><MapItem sourceID="RR2_RP1_M1_C1" targetID="RR2_PP1_M1_C1"/>
          <MapItem sourceID="RR2_RP1_M2" targetID="RR2_PP2_M1"/><MapItem sourceID="RR2_RP1_M2_C1" targetID="RR2_PP2_M1_C1"/>
        </Map>
        <ListOfOperations><DeleteBond site1="RR2_RP1_M1_C1" site2="RR2_RP1_M2_C1"/></ListOfOperations>
      </ReactionRule>
    </ListOfReactionRules>
    <ListOfObservables/><ListOfFunctions/>
  </model>
</sbml>
""", encoding="utf-8")
    return str(p)


@pytest.mark.parametrize("measure", ["relative", "flux", "bounded"])
def test_gstore_din_cpu_trajectory_identical_to_gstore(measure):
    from ezgillespz.nf import gstore as gs
    from ezgillespz.nf.din import GStoreDinEngine

    gm = gs.GStoreModel(_xml("ft_tlbr"))
    ref = gs.Engine(gm, n=16, seed=7, device="cpu", variant="base")
    eng = GStoreDinEngine(gm, n=16, seed=7, device="cpu", measure=measure)
    ref.run(0.5, chunks=2)
    eng.run(0.5, chunks=2)
    assert ref.flags() == 0 and eng.flags() == 0
    assert int(eng.N_FIRED.sum()) == int(eng.EV.sum())
    for k in ref.semantic_names():
        assert np.array_equal(getattr(ref, k), getattr(eng, k)), k


def test_gstore_din_exact_analytical_relative_and_flux_values(tmp_path):
    """Verify exact published Forbes et al. 2018 relative (da/a_pre) and flux (da) on 1A+1B dimer."""
    from ezgillespz.nf import gstore as gs
    from ezgillespz.nf.din import GStoreDinEngine

    # With 1A + 1B, bind fires when (A=1,B=1,AB=0) -> a_bind goes kf->0, a_unbind goes 0->kr.
    # For relative DIN: bind->bind = (0-kf)/kf = -1.0; bind->unbind has a_pre=0 so N_ACTIVATE[bind,unbind] += 1!
    # Unbind fires when (A=0,B=0,AB=1) -> a_unbind goes kr->0 (rel=-1.0), a_bind goes 0->kf (N_ACTIVATE[unbind,bind] += 1).
    gm = gs.GStoreModel(_dimer_xml(tmp_path, nA=1, nB=1, kf=2.0, kr=0.5))
    r_bind = gm.rule_names.index("bind")
    r_unbind = gm.rule_names.index("unbind")

    eng_rel = GStoreDinEngine(gm, n=16, seed=3, device="cpu", measure="relative")
    eng_rel.run(5.0, chunks=2)
    assert int(eng_rel.N_FIRED[:, r_bind].sum()) > 10
    assert int(eng_rel.N_FIRED[:, r_unbind].sum()) > 10
    d_rel = eng_rel.din(normalize="hits")
    # Every bind firing sees a_pre(bind) > 0 and drops it to 0 => exact -1.0 per firing
    assert np.isclose(d_rel[r_bind, r_bind], -1.0, atol=1e-12)
    assert np.isclose(d_rel[r_unbind, r_unbind], -1.0, atol=1e-12)
    # Zero-to-positive activations tracked explicitly in N_ACTIVATE (never inf/nan)
    assert np.isfinite(eng_rel.DIN).all()
    assert int(eng_rel.N_ACTIVATE[:, r_bind, r_unbind].sum()) == int(eng_rel.N_FIRED[:, r_bind].sum())
    assert int(eng_rel.N_ACTIVATE[:, r_unbind, r_bind].sum()) == int(eng_rel.N_FIRED[:, r_unbind].sum())

    # Exact flux DIN: every bind firing changes a_bind by -kf=-2.0 and a_unbind by +kr=+0.5
    eng_flux = GStoreDinEngine(gm, n=16, seed=3, device="cpu", measure="flux")
    eng_flux.run(5.0, chunks=2)
    d_flux = eng_flux.din(normalize="hits")
    assert np.isclose(d_flux[r_bind, r_bind], -2.0, rtol=1e-6)
    assert np.isclose(d_flux[r_bind, r_unbind], +0.5, rtol=1e-6)
    assert np.isclose(d_flux[r_unbind, r_bind], +2.0, rtol=1e-6)
    assert np.isclose(d_flux[r_unbind, r_unbind], -0.5, rtol=1e-6)

    # Multi-molecule dimer (2A+2B): bind firing from (2,2)->(1,1) changes a_bind from 4kf to 1kf => da/a_pre = -3/4
    gm2 = gs.GStoreModel(_dimer_xml(tmp_path, nA=2, nB=2, kf=1.0, kr=0.0))
    # kr=0 is dropped by gstore, leaving only bind
    eng2 = GStoreDinEngine(gm2, n=8, seed=1, device="cpu", measure="relative")
    eng2.run(10.0)
    # Every walker fires bind exactly twice: 1st gives (1-4)/4 = -0.75, 2nd gives (0-1)/1 = -1.0 => sum = -1.75
    assert (eng2.N_FIRED[:, 0] == 2).all()
    assert np.allclose(eng2.DIN[:, 0, 0], -1.75, atol=1e-12)


def test_gstore_din_reset_and_edge_cases():
    from ezgillespz.nf import gstore as gs
    from ezgillespz.nf.din import GStoreDinEngine

    gm = gs.GStoreModel(_xml("ft_tlbr"))
    with pytest.raises(ValueError, match="measure"):
        GStoreDinEngine(gm, n=2, measure="bad")

    eng0 = GStoreDinEngine(gm, n=0, device="cpu")
    eng0.run(0.1)
    assert eng0.din().shape == (gm.R, gm.R) and (eng0.din() == 0).all()
    assert eng0.activations().shape == (gm.R, gm.R)

    eng = GStoreDinEngine(gm, n=4, seed=5, device="cpu")
    eng.run(0.2)
    assert int(eng.N_FIRED.sum()) > 0
    eng.reset_din()
    assert int(eng.N_FIRED.sum()) == 0 and (eng.DIN == 0.0).all() and (eng.N_ACTIVATE == 0).all()
    assert len(eng.influence_edges()) == 0
    with pytest.raises(ValueError, match="normalize"):
        eng.din(normalize="invalid")


@pytest.mark.skipif(not HAVE_METAL, reason="Metal not available")
@pytest.mark.parametrize("measure", ["relative", "flux", "bounded"])
def test_gstore_din_metal_bit_identical_to_cpu_and_gstore(measure):
    from ezgillespz.nf import gstore as gs
    from ezgillespz.nf.din import GStoreDinEngine

    gm = gs.GStoreModel(_xml("ft_tlbr"))
    ref_gs = gs.Engine(gm, n=16, seed=13, device="cpu", variant="base")
    cpu = GStoreDinEngine(gm, n=16, seed=13, device="cpu", measure=measure)
    mtl = GStoreDinEngine(gm, n=16, seed=13, device="metal", measure=measure)
    ref_gs.run(0.5, chunks=2)
    cpu.run(0.5, chunks=2)
    mtl.run(0.5, chunks=2)
    assert cpu.flags() == 0 and mtl.flags() == 0
    for k in ref_gs.semantic_names():
        assert np.array_equal(getattr(ref_gs, k), getattr(mtl, k)), f"gstore mismatch on {k}"
    assert np.array_equal(cpu.N_FIRED, mtl.N_FIRED)
    assert np.array_equal(cpu.N_ACTIVATE, mtl.N_ACTIVATE)
    assert np.array_equal(cpu.DIN.view(np.uint64), mtl.DIN.view(np.uint64))
    assert np.array_equal(cpu.DIN_ABS.view(np.uint64), mtl.DIN_ABS.view(np.uint64))


@pytest.mark.skipif(not HAVE_CUDA, reason="CUDA not available")
@pytest.mark.parametrize("measure", ["relative", "flux", "bounded"])
def test_gstore_din_cuda_bit_identical_to_cpu_and_gstore(measure):
    from ezgillespz.nf import gstore as gs
    from ezgillespz.nf.din import GStoreDinEngine

    gm = gs.GStoreModel(_xml("ft_tlbr"))
    ref_gs = gs.Engine(gm, n=16, seed=19, device="cuda", variant="base")
    cpu = GStoreDinEngine(gm, n=16, seed=19, device="cpu", measure=measure)
    gpu = GStoreDinEngine(gm, n=16, seed=19, device="cuda", measure=measure)
    ref_gs.run(0.5, chunks=2)
    cpu.run(0.5, chunks=2)
    gpu.run(0.5, chunks=2)
    assert cpu.flags() == 0 and gpu.flags() == 0
    for k in ref_gs.semantic_names():
        assert np.array_equal(getattr(ref_gs, k), getattr(gpu, k)), f"CUDA gstore mismatch on {k}"
    assert np.array_equal(cpu.N_FIRED, gpu.N_FIRED)
    assert np.array_equal(cpu.N_ACTIVATE, gpu.N_ACTIVATE)
    assert np.array_equal(cpu.DIN.view(np.uint64), gpu.DIN.view(np.uint64))
    assert np.array_equal(cpu.DIN_ABS.view(np.uint64), gpu.DIN_ABS.view(np.uint64))


def test_gstore_din_hits_pools_over_walkers_that_never_fired(tmp_path):
    """din(normalize="hits") is influence per firing over the ensemble: a walker in which the source rule never
    fired adds nothing (it must not count as influence 0). On the 1A + 1B dimer every bind firing has relative
    influence exactly -1 on bind, so at a short tau, where most walkers never fire, the readout is still -1."""
    from ezgillespz.nf import gstore as gs
    from ezgillespz.nf.din import GStoreDinEngine

    gm = gs.GStoreModel(_dimer_xml(tmp_path, nA=1, nB=1, kf=2.0, kr=0.5))
    rb = gm.rule_names.index("bind")
    eng = GStoreDinEngine(gm, n=400, seed=11, device="cpu", measure="relative")
    eng.run(0.05)
    fired = int((eng.N_FIRED[:, rb] > 0).sum())
    assert 0 < fired < eng.n // 2                    # most walkers never fired bind
    assert eng.din("hits")[rb, rb] == -1.0
    assert eng.din_abs("hits")[rb, rb] == 1.0
    assert eng.din_se("hits")[rb, rb] == 0.0         # every firing has the same influence
    edges = {(a, b): m for a, b, m, _, _ in eng.influence_edges()}
    assert edges[("bind", "bind")] == -1.0
    # the per-walker readout is unchanged: walkers that never fired read 0
    assert (eng.din_per_walker("hits")[eng.N_FIRED[:, rb] == 0, rb, rb] == 0.0).all()
