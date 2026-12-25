"""Tests for exact rule-level causal trace recording and causal-precedence DAGs on `gstore`."""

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


def _dimer_1a2b_xml(tmp_path):
    """1A + 2B reversible dimer model (repro for unbind partner causal edge)."""
    p = tmp_path / "dimer_1a2b.xml"
    p.write_text("""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3" level="3" version="1">
  <model id="dimer_1a2b">
    <ListOfParameters>
      <Parameter id="kf" type="Constant" value="2.0"/>
      <Parameter id="kr" type="Constant" value="2.0"/>
    </ListOfParameters>
    <ListOfMoleculeTypes>
      <MoleculeType id="A"><ListOfComponentTypes><ComponentType id="b"/></ListOfComponentTypes></MoleculeType>
      <MoleculeType id="B"><ListOfComponentTypes><ComponentType id="b"/></ListOfComponentTypes></MoleculeType>
    </ListOfMoleculeTypes>
    <ListOfSpecies>
      <Species id="S1" concentration="1" name="A(b)"><ListOfMolecules><Molecule id="S1_M1" name="A"><ListOfComponents><Component id="S1_M1_C1" name="b" numberOfBonds="0"/></ListOfComponents></Molecule></ListOfMolecules></Species>
      <Species id="S2" concentration="2" name="B(b)"><ListOfMolecules><Molecule id="S2_M1" name="B"><ListOfComponents><Component id="S2_M1_C1" name="b" numberOfBonds="0"/></ListOfComponents></Molecule></ListOfMolecules></Species>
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


def _enzyme_context_xml(tmp_path):
    """Enzyme E binds substrate S, then E.S(p~u) -> E.S(p~p) where E is read-only rule context."""
    p = tmp_path / "enzyme_ctx.xml"
    p.write_text("""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3" level="3" version="1">
  <model id="enzyme_ctx">
    <ListOfParameters>
      <Parameter id="kf" type="Constant" value="10.0"/>
      <Parameter id="kcat" type="Constant" value="10.0"/>
    </ListOfParameters>
    <ListOfMoleculeTypes>
      <MoleculeType id="E"><ListOfComponentTypes><ComponentType id="a"/></ListOfComponentTypes></MoleculeType>
      <MoleculeType id="S">
        <ListOfComponentTypes>
          <ComponentType id="a"/>
          <ComponentType id="p"><ListOfAllowedStates><AllowedState id="u"/><AllowedState id="p"/></ListOfAllowedStates></ComponentType>
        </ListOfComponentTypes>
      </MoleculeType>
    </ListOfMoleculeTypes>
    <ListOfSpecies>
      <Species id="S1" concentration="1" name="E(a)"><ListOfMolecules><Molecule id="S1_M1" name="E"><ListOfComponents><Component id="S1_M1_C1" name="a" numberOfBonds="0"/></ListOfComponents></Molecule></ListOfMolecules></Species>
      <Species id="S2" concentration="1" name="S(a,p~u)"><ListOfMolecules><Molecule id="S2_M1" name="S"><ListOfComponents><Component id="S2_M1_C1" name="a" numberOfBonds="0"/><Component id="S2_M1_C2" name="p" state="u" numberOfBonds="0"/></ListOfComponents></Molecule></ListOfMolecules></Species>
    </ListOfSpecies>
    <ListOfReactionRules>
      <ReactionRule id="RR1" name="bind" symmetry_factor="1">
        <ListOfReactantPatterns>
          <ReactantPattern id="RR1_RP1"><ListOfMolecules><Molecule id="RR1_RP1_M1" name="E"><ListOfComponents><Component id="RR1_RP1_M1_C1" name="a" numberOfBonds="0"/></ListOfComponents></Molecule></ListOfMolecules></ReactantPattern>
          <ReactantPattern id="RR1_RP2"><ListOfMolecules><Molecule id="RR1_RP2_M1" name="S"><ListOfComponents><Component id="RR1_RP2_M1_C1" name="a" numberOfBonds="0"/></ListOfComponents></Molecule></ListOfMolecules></ReactantPattern>
        </ListOfReactantPatterns>
        <ListOfProductPatterns>
          <ProductPattern id="RR1_PP1">
            <ListOfMolecules>
              <Molecule id="RR1_PP1_M1" name="E"><ListOfComponents><Component id="RR1_PP1_M1_C1" name="a" numberOfBonds="1"/></ListOfComponents></Molecule>
              <Molecule id="RR1_PP1_M2" name="S"><ListOfComponents><Component id="RR1_PP1_M2_C1" name="a" numberOfBonds="1"/></ListOfComponents></Molecule>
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
      <ReactionRule id="RR2" name="phos" symmetry_factor="1">
        <ListOfReactantPatterns>
          <ReactantPattern id="RR2_RP1">
            <ListOfMolecules>
              <Molecule id="RR2_RP1_M1" name="S"><ListOfComponents><Component id="RR2_RP1_M1_C1" name="a" numberOfBonds="+"/><Component id="RR2_RP1_M1_C2" name="p" state="u" numberOfBonds="0"/></ListOfComponents></Molecule>
            </ListOfMolecules>
          </ReactantPattern>
        </ListOfReactantPatterns>
        <ListOfProductPatterns>
          <ProductPattern id="RR2_PP1">
            <ListOfMolecules>
              <Molecule id="RR2_PP1_M1" name="S"><ListOfComponents><Component id="RR2_PP1_M1_C1" name="a" numberOfBonds="+"/><Component id="RR2_PP1_M1_C2" name="p" state="p" numberOfBonds="0"/></ListOfComponents></Molecule>
            </ListOfMolecules>
          </ProductPattern>
        </ListOfProductPatterns>
        <RateLaw id="RR2_RL" type="Ele" totalrate="0"><ListOfRateConstants><RateConstant value="kcat"/></ListOfRateConstants></RateLaw>
        <Map>
          <MapItem sourceID="RR2_RP1_M1" targetID="RR2_PP1_M1"/>
          <MapItem sourceID="RR2_RP1_M1_C1" targetID="RR2_PP1_M1_C1"/>
          <MapItem sourceID="RR2_RP1_M1_C2" targetID="RR2_PP1_M1_C2"/>
        </Map>
        <ListOfOperations><StateChange site="RR2_RP1_M1_C2" finalState="p"/></ListOfOperations>
      </ReactionRule>
    </ListOfReactionRules>
    <ListOfObservables/><ListOfFunctions/>
  </model>
</sbml>
""", encoding="utf-8")
    return str(p)


def test_trace_captures_unbind_partner_and_fixes_causal_edge(tmp_path):
    """On 1A+2B dimer, unbind must record BOTH A and B so rebinding B depends on unbind, not the earlier bind."""
    from ezgillespz.nf import gstore as gs
    from ezgillespz.nf.trace import GStoreTraceEngine, causal_precedence

    gm = gs.GStoreModel(_dimer_1a2b_xml(tmp_path))
    eng = GStoreTraceEngine(gm, n=8, seed=1, device="cpu", trace_len=256)
    eng.run(10.0)
    checked_rebinds = 0
    for w in range(8):
        tr = eng.trace(w)
        assert len(tr) >= 6
        # Every single bind AND unbind event must record 2 distinct molecules (A and B)
        for ev in tr:
            assert len(ev.molecules) == 2, f"Expected 2 molecules on {ev.rule_name}, got {ev.molecules}"
            assert ev.written_molecules == ev.molecules
        # Every rebind of a molecule B after an unbind must have its direct predecessor be that unbind (not the prior bind)
        edges = causal_precedence(tr, mode="all")
        edge_map = {(s, d): mols for s, d, mols in edges}
        for j, ev in enumerate(tr):
            if ev.rule_name == "bind" and j >= 2:
                b_mol = ev.molecules[1]
                # Find the most recent prior event involving b_mol
                prev_idx = max((i for i in range(j) if b_mol in tr[i].molecules), default=None)
                if prev_idx is not None:
                    assert tr[prev_idx].rule_name == "unbind"
                    assert (prev_idx, j) in edge_map and b_mol in edge_map[(prev_idx, j)]
                    checked_rebinds += 1
    assert checked_rebinds > 10


def test_trace_captures_readonly_context_molecules(tmp_path):
    """On E.S(p~u) -> E.S(p~p), enzyme E is read-only context and must appear in molecules (not written_molecules)."""
    from ezgillespz.nf import gstore as gs
    from ezgillespz.nf.trace import GStoreTraceEngine, causal_precedence

    gm = gs.GStoreModel(_enzyme_context_xml(tmp_path))
    eng = GStoreTraceEngine(gm, n=4, seed=2, device="cpu", trace_len=16)
    eng.run(5.0)
    for w in range(4):
        tr = eng.trace(w)
        assert [ev.rule_name for ev in tr] == ["bind", "phos"]
        bind_ev, phos_ev = tr
        assert len(bind_ev.molecules) == 2 and len(bind_ev.written_molecules) == 2
        # phos touches both E and S (context + substrate), but modifies ONLY S!
        assert phos_ev.molecules == bind_ev.molecules
        assert len(phos_ev.written_molecules) == 1
        edges_all = causal_precedence(tr, mode="all")
        edges_wr = causal_precedence(tr, mode="write_to_read")
        assert edges_all == [(0, 1, bind_ev.molecules)]
        assert edges_wr == [(0, 1, bind_ev.molecules)]


def test_trace_trajectory_identical_and_ring_buffer_wraparound():
    from ezgillespz.nf import gstore as gs
    from ezgillespz.nf.trace import GStoreTraceEngine

    gm = gs.GStoreModel(_xml("ft_tlbr"))
    ref = gs.Engine(gm, n=8, seed=7, device="cpu", variant="base")
    eng = GStoreTraceEngine(gm, n=8, seed=7, device="cpu", trace_len=16)
    ref.run(0.5, chunks=2)
    eng.run(0.5, chunks=2)
    assert ref.flags() == 0 and eng.flags() == 0
    for k in ref.semantic_names():
        assert np.array_equal(getattr(ref, k), getattr(eng, k)), k
    # Ring buffer wrapped cleanly and preserves monotonic timestamps
    tr = eng.trace(0)
    assert len(tr) == min(int(eng.EV[0]), 16)
    times = [ev.time for ev in tr]
    assert times == sorted(times)
    eng.reset_trace()
    assert eng.trace(0) == []


@pytest.mark.skipif(not HAVE_METAL, reason="Metal not available")
def test_trace_metal_bit_identical_to_cpu_and_gstore():
    from ezgillespz.nf import gstore as gs
    from ezgillespz.nf.trace import GStoreTraceEngine

    gm = gs.GStoreModel(_xml("ft_tlbr"))
    ref = gs.Engine(gm, n=8, seed=13, device="cpu", variant="base")
    cpu = GStoreTraceEngine(gm, n=8, seed=13, device="cpu", trace_len=64)
    mtl = GStoreTraceEngine(gm, n=8, seed=13, device="metal", trace_len=64)
    ref.run(0.5, chunks=2)
    cpu.run(0.5, chunks=2)
    mtl.run(0.5, chunks=2)
    assert cpu.flags() == 0 and mtl.flags() == 0
    for k in ref.semantic_names():
        assert np.array_equal(getattr(ref, k), getattr(mtl, k)), k
    assert np.array_equal(cpu.TR_HEAD, mtl.TR_HEAD)
    assert np.array_equal(cpu.TR_RULE, mtl.TR_RULE)
    assert np.array_equal(cpu.TR_TIME.view(np.uint64), mtl.TR_TIME.view(np.uint64))
    assert np.array_equal(cpu.TR_M0, mtl.TR_M0)
    assert np.array_equal(cpu.TR_M1, mtl.TR_M1)
    assert np.array_equal(cpu.TR_M2, mtl.TR_M2)
    assert np.array_equal(cpu.TR_M3, mtl.TR_M3)
    assert np.array_equal(cpu.TR_WMOD, mtl.TR_WMOD)


@pytest.mark.skipif(not HAVE_CUDA, reason="CUDA not available")
def test_trace_cuda_bit_identical_to_cpu_and_gstore():
    from ezgillespz.nf import gstore as gs
    from ezgillespz.nf.trace import GStoreTraceEngine

    gm = gs.GStoreModel(_xml("ft_tlbr"))
    ref = gs.Engine(gm, n=8, seed=19, device="cuda", variant="base")
    cpu = GStoreTraceEngine(gm, n=8, seed=19, device="cpu", trace_len=64)
    gpu = GStoreTraceEngine(gm, n=8, seed=19, device="cuda", trace_len=64)
    ref.run(0.5, chunks=2)
    cpu.run(0.5, chunks=2)
    gpu.run(0.5, chunks=2)
    assert cpu.flags() == 0 and gpu.flags() == 0
    for k in ref.semantic_names():
        assert np.array_equal(getattr(ref, k), getattr(gpu, k)), k
    assert np.array_equal(cpu.TR_HEAD, gpu.TR_HEAD)
    assert np.array_equal(cpu.TR_RULE, gpu.TR_RULE)
    assert np.array_equal(cpu.TR_TIME.view(np.uint64), gpu.TR_TIME.view(np.uint64))
    assert np.array_equal(cpu.TR_M0, gpu.TR_M0)
    assert np.array_equal(cpu.TR_M1, gpu.TR_M1)
    assert np.array_equal(cpu.TR_M2, gpu.TR_M2)
    assert np.array_equal(cpu.TR_M3, gpu.TR_M3)
    assert np.array_equal(cpu.TR_WMOD, gpu.TR_WMOD)


def _partner_ctx_xml(tmp_path):
    """A(b), B(a,c), C(b). bindAB, bindBC (one-way), and unbindAB: A(b!1).B(a!1,c!+) -> A(b) + B(a,c!+). The !+ is on
    the bond pattern's PARTNER end (B), so C is a read-only participant of unbindAB reached only through B's c (the
    shape of the corpus's _reverse_* rules, e.g. example1 _reverse_2)."""
    p = tmp_path / "partner_ctx.xml"
    comp = lambda i, n, b, st="": ('<Component id="%s" name="%s"%s numberOfBonds="%s"/>'
                                   % (i, n, (' state="%s"' % st) if st else "", b))
    p.write_text(f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3" level="3" version="1">
  <model id="partner_ctx">
    <ListOfParameters>
      <Parameter id="kf" type="Constant" value="10.0"/>
      <Parameter id="kr" type="Constant" value="3.0"/>
    </ListOfParameters>
    <ListOfMoleculeTypes>
      <MoleculeType id="A"><ListOfComponentTypes><ComponentType id="b"/></ListOfComponentTypes></MoleculeType>
      <MoleculeType id="B"><ListOfComponentTypes><ComponentType id="a"/><ComponentType id="c"/></ListOfComponentTypes></MoleculeType>
      <MoleculeType id="C"><ListOfComponentTypes><ComponentType id="b"/></ListOfComponentTypes></MoleculeType>
    </ListOfMoleculeTypes>
    <ListOfSpecies>
      <Species id="S1" concentration="1" name="A(b)"><ListOfMolecules><Molecule id="S1_M1" name="A"><ListOfComponents>{comp("S1_M1_C1", "b", "0")}</ListOfComponents></Molecule></ListOfMolecules></Species>
      <Species id="S2" concentration="1" name="B(a,c)"><ListOfMolecules><Molecule id="S2_M1" name="B"><ListOfComponents>{comp("S2_M1_C1", "a", "0")}{comp("S2_M1_C2", "c", "0")}</ListOfComponents></Molecule></ListOfMolecules></Species>
      <Species id="S3" concentration="1" name="C(b)"><ListOfMolecules><Molecule id="S3_M1" name="C"><ListOfComponents>{comp("S3_M1_C1", "b", "0")}</ListOfComponents></Molecule></ListOfMolecules></Species>
    </ListOfSpecies>
    <ListOfReactionRules>
      <ReactionRule id="RR1" name="bindAB" symmetry_factor="1">
        <ListOfReactantPatterns>
          <ReactantPattern id="RR1_RP1"><ListOfMolecules><Molecule id="RR1_RP1_M1" name="A"><ListOfComponents>{comp("RR1_RP1_M1_C1", "b", "0")}</ListOfComponents></Molecule></ListOfMolecules></ReactantPattern>
          <ReactantPattern id="RR1_RP2"><ListOfMolecules><Molecule id="RR1_RP2_M1" name="B"><ListOfComponents>{comp("RR1_RP2_M1_C1", "a", "0")}</ListOfComponents></Molecule></ListOfMolecules></ReactantPattern>
        </ListOfReactantPatterns>
        <ListOfProductPatterns>
          <ProductPattern id="RR1_PP1"><ListOfMolecules>
            <Molecule id="RR1_PP1_M1" name="A"><ListOfComponents>{comp("RR1_PP1_M1_C1", "b", "1")}</ListOfComponents></Molecule>
            <Molecule id="RR1_PP1_M2" name="B"><ListOfComponents>{comp("RR1_PP1_M2_C1", "a", "1")}</ListOfComponents></Molecule>
          </ListOfMolecules><ListOfBonds><Bond id="RR1_PP1_B1" site1="RR1_PP1_M1_C1" site2="RR1_PP1_M2_C1"/></ListOfBonds></ProductPattern>
        </ListOfProductPatterns>
        <RateLaw id="RR1_RL" type="Ele" totalrate="0"><ListOfRateConstants><RateConstant value="kf"/></ListOfRateConstants></RateLaw>
        <Map><MapItem sourceID="RR1_RP1_M1" targetID="RR1_PP1_M1"/><MapItem sourceID="RR1_RP1_M1_C1" targetID="RR1_PP1_M1_C1"/><MapItem sourceID="RR1_RP2_M1" targetID="RR1_PP1_M2"/><MapItem sourceID="RR1_RP2_M1_C1" targetID="RR1_PP1_M2_C1"/></Map>
        <ListOfOperations><AddBond site1="RR1_RP1_M1_C1" site2="RR1_RP2_M1_C1"/></ListOfOperations>
      </ReactionRule>
      <ReactionRule id="RR2" name="bindBC" symmetry_factor="1">
        <ListOfReactantPatterns>
          <ReactantPattern id="RR2_RP1"><ListOfMolecules><Molecule id="RR2_RP1_M1" name="B"><ListOfComponents>{comp("RR2_RP1_M1_C1", "c", "0")}</ListOfComponents></Molecule></ListOfMolecules></ReactantPattern>
          <ReactantPattern id="RR2_RP2"><ListOfMolecules><Molecule id="RR2_RP2_M1" name="C"><ListOfComponents>{comp("RR2_RP2_M1_C1", "b", "0")}</ListOfComponents></Molecule></ListOfMolecules></ReactantPattern>
        </ListOfReactantPatterns>
        <ListOfProductPatterns>
          <ProductPattern id="RR2_PP1"><ListOfMolecules>
            <Molecule id="RR2_PP1_M1" name="B"><ListOfComponents>{comp("RR2_PP1_M1_C1", "c", "1")}</ListOfComponents></Molecule>
            <Molecule id="RR2_PP1_M2" name="C"><ListOfComponents>{comp("RR2_PP1_M2_C1", "b", "1")}</ListOfComponents></Molecule>
          </ListOfMolecules><ListOfBonds><Bond id="RR2_PP1_B1" site1="RR2_PP1_M1_C1" site2="RR2_PP1_M2_C1"/></ListOfBonds></ProductPattern>
        </ListOfProductPatterns>
        <RateLaw id="RR2_RL" type="Ele" totalrate="0"><ListOfRateConstants><RateConstant value="kf"/></ListOfRateConstants></RateLaw>
        <Map><MapItem sourceID="RR2_RP1_M1" targetID="RR2_PP1_M1"/><MapItem sourceID="RR2_RP1_M1_C1" targetID="RR2_PP1_M1_C1"/><MapItem sourceID="RR2_RP2_M1" targetID="RR2_PP1_M2"/><MapItem sourceID="RR2_RP2_M1_C1" targetID="RR2_PP1_M2_C1"/></Map>
        <ListOfOperations><AddBond site1="RR2_RP1_M1_C1" site2="RR2_RP2_M1_C1"/></ListOfOperations>
      </ReactionRule>
      <ReactionRule id="RR3" name="unbindAB" symmetry_factor="1">
        <ListOfReactantPatterns>
          <ReactantPattern id="RR3_RP1"><ListOfMolecules>
            <Molecule id="RR3_RP1_M1" name="A"><ListOfComponents>{comp("RR3_RP1_M1_C1", "b", "1")}</ListOfComponents></Molecule>
            <Molecule id="RR3_RP1_M2" name="B"><ListOfComponents>{comp("RR3_RP1_M2_C1", "a", "1")}{comp("RR3_RP1_M2_C2", "c", "+")}</ListOfComponents></Molecule>
          </ListOfMolecules><ListOfBonds><Bond id="RR3_RP1_B1" site1="RR3_RP1_M1_C1" site2="RR3_RP1_M2_C1"/></ListOfBonds></ReactantPattern>
        </ListOfReactantPatterns>
        <ListOfProductPatterns>
          <ProductPattern id="RR3_PP1"><ListOfMolecules><Molecule id="RR3_PP1_M1" name="A"><ListOfComponents>{comp("RR3_PP1_M1_C1", "b", "0")}</ListOfComponents></Molecule></ListOfMolecules></ProductPattern>
          <ProductPattern id="RR3_PP2"><ListOfMolecules><Molecule id="RR3_PP2_M1" name="B"><ListOfComponents>{comp("RR3_PP2_M1_C1", "a", "0")}{comp("RR3_PP2_M1_C2", "c", "+")}</ListOfComponents></Molecule></ListOfMolecules></ProductPattern>
        </ListOfProductPatterns>
        <RateLaw id="RR3_RL" type="Ele" totalrate="0"><ListOfRateConstants><RateConstant value="kr"/></ListOfRateConstants></RateLaw>
        <Map><MapItem sourceID="RR3_RP1_M1" targetID="RR3_PP1_M1"/><MapItem sourceID="RR3_RP1_M1_C1" targetID="RR3_PP1_M1_C1"/><MapItem sourceID="RR3_RP1_M2" targetID="RR3_PP2_M1"/><MapItem sourceID="RR3_RP1_M2_C1" targetID="RR3_PP2_M1_C1"/><MapItem sourceID="RR3_RP1_M2_C2" targetID="RR3_PP2_M1_C2"/></Map>
        <ListOfOperations><DeleteBond site1="RR3_RP1_M1_C1" site2="RR3_RP1_M2_C1"/></ListOfOperations>
      </ReactionRule>
    </ListOfReactionRules>
    <ListOfObservables/><ListOfFunctions/>
  </model>
</sbml>
""", encoding="utf-8")
    return str(p)


def test_trace_captures_context_on_bond_pattern_partner_end(tmp_path):
    """unbindAB's pattern A(b!1).B(a!1,c!+) needs B's c bound: the molecule bound there (C) is a read-only participant
    reached through the PARTNER end's context (x_ptr[2p+1]..x_ptr[2p+2]), and the write -> read edge from bindBC to
    every unbindAB runs through it."""
    from ezgillespz.nf import gstore as gs
    from ezgillespz.nf.trace import GStoreTraceEngine, causal_precedence

    gm = gs.GStoreModel(_partner_ctx_xml(tmp_path))
    t = gm.tab
    p = int(t["r_pat"][gm.rule_names.index("unbindAB"), 0])
    assert int(t["p_kind"][p]) == 1
    assert any(int(t["x_bk"][e]) == 2 for e in range(int(t["x_ptr"][2 * p + 1]), int(t["x_ptr"][2 * p + 2])))
    eng = GStoreTraceEngine(gm, n=8, seed=4, device="cpu", trace_len=512)
    eng.run(3.0)
    assert eng.flags() == 0
    checked = 0
    for w in range(eng.n):
        tr = eng.trace(w)
        assert len(tr) == int(eng.TR_HEAD[w]) <= 512                 # whole history kept
        bc = [k for k, ev in enumerate(tr) if ev.rule_name == "bindBC"]
        assert len(bc) <= 1                                         # one B, one C, no unbindBC
        edges = causal_precedence(tr, mode="write_to_read")
        for j, ev in enumerate(tr):
            if ev.rule_name != "unbindAB":
                continue
            assert ev.molecules == (0, 1, 2), ev                    # A, B and C (C via B's c!+)
            assert ev.written_molecules == (0, 1), ev               # the bond's two ends; C only read
            assert any(src == bc[0] and dst == j and 2 in shared for src, dst, shared in edges)
            checked += 1
    assert checked > 10
