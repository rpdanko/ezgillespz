"""The Python reference rule engine (ezgillespz.nf.rbengine) follows BioNetGen's deletion convention.

A molecule replaced by a new one is written by BioNetGen as Add, AddBond to the old molecule's partner, Delete; the
partner's site is still bound when the bond is added. The Rust engine marks deleted molecules first and frees such
sites (nfengine/rust/src/engine.rs apply); the Python engine raised 'AddBond on a bound site' until 28 Oct 2026
(docs/KNOWN_ISSUES.md #43). Corpus model process_autophagy_flux, rule _R3:
Autophagosome(cargo!1).Cargo(container!1) + Lysosome() -> Autolysosome(cargo!1).Cargo(container!1).

Skipped without igraph (the Python engine's canonical keys need it).
"""
import os
import zipfile

import pytest

import ezgillespz as gg
from ezgillespz.nf import rbengine as rb

pytest.importorskip("igraph")

CORPUS = os.path.join(gg.MODELS_DIR, "nf_corpus.zip")
NAME = "process_autophagy_flux_b2b64793/process_autophagy_flux.xml"


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    d = tmp_path_factory.mktemp("autophagy")
    with zipfile.ZipFile(CORPUS) as z:
        z.extract(NAME, d)
    return rb.Model(str(d / NAME))


def _rule(model, name):
    return next(r for r in model.rules if r.name.endswith(name))


def test_replacement_rule_gives_the_bionetgen_reaction(model):
    r = _rule(model, "_R3")
    assert any(op[0] == "add" for op in r.ops) and any(op[0] == "delmol" for op in r.ops)
    cxs = [rb.parse_species("Autophagosome(cargo!1).Cargo(container!1)"), rb.parse_species("Lysosome()")]
    out = rb.rule_reactions(r, cxs)
    want = rb.parse_species("Autolysosome(cargo!1).Cargo(container!1)").key()
    assert list(out) == [(want,)]
    assert out[(want,)][0] == 1.0


def test_rules_without_bonded_deletion_unchanged(model):
    """_R2 (a new molecule bonded to a free site, the old species deleted) and _R4 (replacement without a bond)."""
    out = rb.rule_reactions(_rule(model, "_R2"), [rb.parse_species("Phagophore()"), rb.parse_species("Cargo(container)")])
    assert list(out) == [(rb.parse_species("Autophagosome(cargo!1).Cargo(container!1)").key(),)]
    out = rb.rule_reactions(_rule(model, "_R4"), [rb.parse_species("Autolysosome(cargo!1).Cargo(container!1)")])
    assert list(out) == [(rb.parse_species("Lysosome()").key(),)]
