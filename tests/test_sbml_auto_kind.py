"""sbml.simulate's default engine follows make_engine(kind="auto"): "generated" up to 130 reactions on the CPU
(400 on the GPU), "compact" above. Until 4 Dec 2026 it was "generated" up to GENERATED_MAX_REACTIONS (1,000), which
left Schoeberl (between the two thresholds) on the generated kernel on the CPU (J. R. Faeder's review)."""
import pytest

import ezgillespz as gg


def _births(nr):
    """One species X, nr birth reactions of rate 1 each."""
    rx = "".join('<reaction id="b%d" reversible="false"><listOfProducts><speciesReference species="X" '
                 'stoichiometry="1" constant="true"/></listOfProducts><kineticLaw><math '
                 'xmlns="http://www.w3.org/1998/Math/MathML"><cn>1</cn></math></kineticLaw></reaction>' % i
                 for i in range(nr))
    return ('<?xml version="1.0" encoding="UTF-8"?>\n<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" '
            'level="3" version="2"><model id="births"><listOfCompartments><compartment id="cell" size="1" '
            'constant="true"/></listOfCompartments><listOfSpecies><species id="X" compartment="cell" '
            'initialAmount="0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>'
            '</listOfSpecies><listOfReactions>' + rx + '</listOfReactions></model></sbml>\n')


def _run(nr, monkeypatch, **kw):
    pytest.importorskip("libsbml")
    from ezgillespz import sbml
    sm = sbml.load_sbml(_births(nr))
    assert sm.model.nr == nr
    sbml.prepare(sm, 0.1)
    seen = []
    real = gg.make_engine

    def spy(m, kind="compact", device="cpu", **k):
        eng = real(m, kind, device, **k)
        seen.append((kind, type(eng)))
        return eng
    monkeypatch.setattr(gg, "make_engine", spy)
    out = [X.copy() for _t, X in sbml.simulate(sm, 4, [0.0, 0.1], device="cpu", seed=3, **kw)]
    assert len(out) == 2 and (out[1][:, 0] >= 0).all()
    return sm.model, seen


@pytest.mark.parametrize("nr,expect", [(4, "generated"), (150, "compact")])
def test_default_kind_is_make_engine_auto(nr, expect, monkeypatch):
    m, seen = _run(nr, monkeypatch)
    assert [k for k, _ in seen] == ["auto"]
    assert seen[0][1] is type(gg.make_engine(m, expect, "cpu"))


def test_explicit_kind_still_passes_through(monkeypatch):
    m, seen = _run(150, monkeypatch, kind="generated")
    assert [k for k, _ in seen] == ["generated"]
    assert seen[0][1] is type(gg.make_engine(m, "generated", "cpu"))
