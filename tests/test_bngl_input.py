"""load_net / simulate on a BioNetGen rule file (.bngl), its network made by BioNetGen 2 (tests/test_bngl_reader.py: by
the package's own reader, switched off here). The first group needs no BioNetGen (its call is replaced); the last group
runs BioNetGen 2 and is skipped where it or Perl is missing."""
import os
import subprocess
import warnings

import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import bngl

MODEL = """begin model
begin parameters
  kf 0.01
  kr 1
end parameters
begin molecule types
  A(b)
  B(a)
end molecule types
begin seed species
  A(b) 100
  B(a) 80
end seed species
begin observables
  Molecules AB A(b!1).B(a!1)
end observables
begin reaction rules
  A(b) + B(a) <-> A(b!1).B(a!1) kf, kr
end reaction rules
end model
"""
NET = """begin parameters
 1 kf 0.01
 2 kr 1
end parameters
begin species
 1 A(b) 100
 2 B(a) 80
 3 A(b!1).B(a!1) 0
end species
begin reactions
 1 1,2 3 kf
 2 3 1,2 kr
end reactions
begin groups
 1 AB 3
end groups
"""
CLOSED = "Iteration   0:     2 species      0 rxns\nIteration   1:     3 species      1 rxns\nIteration   2:     3 species      2 rxns\n"
GROWING = "Iteration  99:   120 species    400 rxns\nIteration 100:   122 species    410 rxns\n"


@pytest.fixture(autouse=True)
def no_own_reader(monkeypatch):
    monkeypatch.setattr(bngl, "_own_network", lambda *a: (None, "switched off"))


@pytest.fixture
def fake_bng(tmp_path, monkeypatch):
    """BioNetGen replaced by a recorder that returns NET; an empty cache folder."""
    pl = tmp_path / "bng" / "BNG2.pl"
    pl.parent.mkdir()
    pl.write_text("")
    monkeypatch.setenv("BNG2", str(pl))
    monkeypatch.setenv("EZGILLESPZ_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(bngl, "find_perl", lambda: "perl")
    calls = []

    def run(perl, bng2, text, name, timeout):
        calls.append((text, timeout))
        return NET, run.output
    run.output = CLOSED
    monkeypatch.setattr(bngl, "_run_bng", run)
    return calls, run


def write(tmp_path, text, name="m.bngl"):
    p = tmp_path / name
    p.write_text(text)
    return str(p)


def test_same_walkers_as_the_net_and_cached(tmp_path, fake_bng):
    calls, _ = fake_bng
    a = gg.simulate(write(tmp_path, MODEL), n=64, times=[0.0, 0.5], seed=3)
    b = gg.simulate(write(tmp_path, NET, "m.net"), n=64, times=[0.0, 0.5], seed=3)
    assert np.array_equal(a.data, b.data) and a.names == b.names
    gg.load_net(str(tmp_path / "m.bngl"))
    assert len(calls) == 1                                                    # the second load read the cache
    write(tmp_path, MODEL.replace("A(b) 100", "A(b) 101"))
    gg.load_net(str(tmp_path / "m.bngl"), bng_timeout=5)
    assert len(calls) == 2 and calls[1][1] == 5                               # another text is another network


@pytest.mark.parametrize("actions", [
    'begin actions\nsimulate({method=>"ssa",t_end=>5})\nend actions\n',
    'generate_network({overwrite=>1});\nsimulate_ode({t_end=>5,\\\n n_steps=>5}); writeXML()\nsaveConcentrations\nquit\n'])
def test_actions_are_not_sent_to_bionetgen(tmp_path, fake_bng, actions):
    calls, _ = fake_bng
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gg.load_net(write(tmp_path, 'version("2.2")\nsetOption("SpeciesLabel","HNauty")\n' + MODEL + actions))
    text = calls[0][0]
    assert text.startswith('version("2.2")\nsetOption(') and "reaction rules" in text
    assert text.endswith("end model\ngenerate_network({overwrite=>1})\n")


def test_backslash_in_a_comment_continues_nothing(tmp_path, fake_bng):
    calls, _ = fake_bng                                                      # it once swallowed the line after it
    gg.load_net(write(tmp_path, MODEL.replace("  kr 1\n", "  #kr 5 \\\n  kr \\  # the value is below\n  1\n")))
    assert "kr 1 end" in " ".join(calls[0][0].replace("#kr 5", "").split())


def test_limits_kept_and_state_changes_named(tmp_path, fake_bng):
    calls, _ = fake_bng
    acts = ('generate_network({max_stoich=>{"A"=>3,B=>2},max_iter=>7,overwrite=>1})\n'
            'setConcentration("A(b)",5)\n')
    with pytest.warns(UserWarning) as rec:
        gg.load_net(write(tmp_path, MODEL + acts))
    msgs = [str(w.message) for w in rec]
    assert any("setConcentration" in m for m in msgs) and any("max_iter=>7" in m for m in msgs)
    assert calls[0][0].endswith('generate_network({overwrite=>1,max_iter=>7,max_stoich=>{"A"=>3,"B"=>2}})\n')


def test_limits_never_carry_code(tmp_path, fake_bng):
    calls, _ = fake_bng                                                      # BioNetGen runs an action's text as Perl
    gg.load_net(write(tmp_path, MODEL + 'generate_network({max_iter=>system("x"),max_agg=>`y`})\n'))
    assert calls[0][0].endswith("generate_network({overwrite=>1})\n")


def test_network_that_does_not_close_is_refused(tmp_path, fake_bng):
    _, run = fake_bng
    run.output = GROWING
    p = write(tmp_path, MODEL)
    for _ in range(2):                                                       # and it is not cached
        with pytest.raises(bngl.BnglError, match="ezgillespz.nf"):
            gg.load_net(p)


@pytest.mark.parametrize("missing", ["bng", "perl"])
def test_install_message(tmp_path, monkeypatch, missing):
    monkeypatch.setattr(bngl, "find_bng2", lambda: None if missing == "bng" else "BNG2.pl")
    monkeypatch.setattr(bngl, "find_perl", lambda: None if missing == "perl" else "perl")
    with pytest.raises(bngl.BioNetGenNotFound, match="pip install bionetgen") as e:
        gg.simulate(write(tmp_path, MODEL), n=2, times=[1.0])
    assert "\n" not in str(e.value)


def test_environment_variable_that_points_nowhere(tmp_path, monkeypatch):
    monkeypatch.setenv("BNG2", str(tmp_path / "gone"))
    with pytest.raises(bngl.BioNetGenNotFound, match="BNG2"):
        bngl.find_bng2()


def test_wrong_file_types_are_named(tmp_path):
    for text, name, say in ((MODEL, "m.net", "name it .bngl"), ("<?xml version='1.0'?>\n<sbml/>", "m.xml", "SBML"),
                            ("<model/>", "m.xml", "ezgillespz.nf"), ("a,b\n1,2\n", "m.csv", "no 'begin species'")):
        with pytest.raises(ValueError, match=say):
            gg.load_net(write(tmp_path, text, name))
    with pytest.raises(ValueError, match="folder"):
        gg.load_net(str(tmp_path))
    with pytest.raises(bngl.BnglError, match="seed species"):
        gg.load_net(write(tmp_path, "begin parameters\nk 1\nend parameters\n"))
    with pytest.raises(bngl.BnglError, match="readFile"):
        gg.load_net(write(tmp_path, 'readFile({file=>"other.bngl"})\n'))


# ---- with BioNetGen 2

def _have_bng():
    try:
        return bool(bngl.find_bng2() and bngl.find_perl())
    except bngl.BnglError:
        return False


real = pytest.mark.skipif(not _have_bng(), reason="BioNetGen 2 or Perl not installed")


@real
def test_bionetgen_same_walkers_as_its_own_net(tmp_path, monkeypatch):
    monkeypatch.setenv("EZGILLESPZ_CACHE", str(tmp_path / "cache"))
    d = tmp_path / "ref"
    d.mkdir()
    write(d, MODEL + "generate_network({overwrite=>1})\n", "ref.bngl")
    subprocess.run([bngl.find_perl(), bngl.find_bng2().replace("\\", "/"), "ref.bngl"], cwd=d, check=True, capture_output=True)
    folder = tmp_path / "a folder with spaces"
    folder.mkdir()
    p = write(folder, MODEL + 'simulate({method=>"ode",t_end=>1})\n')
    a = gg.simulate(p, n=200, times=[0.1, 1.0], seed=5)
    b = gg.simulate(str(d / "ref.net"), n=200, times=[0.1, 1.0], seed=5)
    assert a.names == b.names and np.array_equal(a.data, b.data)
    assert len(os.listdir(tmp_path / "cache")) == 1


@real
def test_bionetgen_reasons(tmp_path, monkeypatch):
    monkeypatch.setenv("EZGILLESPZ_CACHE", str(tmp_path / "cache"))
    with pytest.raises(bngl.BnglError, match="does not match any declared") as e:
        gg.load_net(write(tmp_path, MODEL.replace("+ B(a) <->", "+ Z(a) <->")))
    assert "\n" not in str(e.value)
    chain = MODEL.replace("A(b)\n  B(a)", "A(b,c)\n  B(a)").replace("A(b) 100", "A(b,c) 100").replace(
        "A(b) + B(a) <-> A(b!1).B(a!1) kf, kr", "A(b) + A(c) -> A(b!1).A(c!1) kf")
    with pytest.raises(bngl.BnglError, match="had not finished"):
        gg.load_net(write(tmp_path, chain), bng_timeout=3)
    with pytest.warns(UserWarning, match="max_iter=>2"):
        assert gg.load_net(write(tmp_path, chain + "generate_network({max_iter=>2})\n")).ns == 5       # B and four chains of A
