"""The lawfuzz gate on the package's exact CPU kernel: the law of every read of 20 random mass-action models (K0), and
the planted-fault controls caught (K1: the 1/nu! convention swap; K2: one event late). ~10 s on one core.

The p-values must match the research copy's on the same kernel (tests/data/lawfuzz_pkg_pvalues.json) to 12 significant
digits (relative tolerance only, no abs_tol so exact zeros stay 0.0 and tiny p-values like 1.37e-275 stay pinned):
same seeds, same judge, so any larger difference is a change in the walkers (a fingerprint change, see
benchmarks/repro_hash.py). SciPy's chi2.sf can differ in its last few ULPs between builds (observed with scipy 1.18:
max relative diff 6.5e-15), so exact float equality would flag the math library, not the sampler.
"""
import json
import math
import os
import shutil

import pytest

pytest.importorskip("scipy")

from ezgillespz.testing import lawfuzz_gate as G  # noqa: E402

REF = os.path.join(os.path.dirname(__file__), "data", "lawfuzz_pkg_pvalues.json")


@pytest.fixture(scope="module")
def result():
    return G.gate("pkg", say=lambda s="": None)


def test_gate_passes_on_the_package_kernel(result):
    assert result["verdict"] == "PASS"
    assert result["k0"] and result["candidates"]["K0"] == []
    assert result["k1"] == (2, 2)
    assert result["k2"] == (2, 2)
    assert not any("error" in r for r in result["rows"])


def test_pvalues_equal_the_research_copy(result):
    with open(REF) as f:
        ref = json.load(f)["p"]
    got = {"%s %s %d" % (r["arm"], r["model"], w["read"]): w["p"] for r in result["rows"] for w in r["rows"]}
    assert sorted(got) == sorted(ref)
    assert len(got) == 88
    diff = {k: (got[k], ref[k]) for k in ref
            if not math.isclose(got[k], ref[k], rel_tol=1e-12, abs_tol=0.0)}
    assert not diff, diff


def test_a_modified_pack_is_refused(tmp_path):
    pack = tmp_path / "pack"
    shutil.copytree(G.PACK, pack)
    f = pack / "m020.marg.json"
    f.write_bytes(f.read_bytes().replace(b"0.", b"1.", 1))
    with pytest.raises(ValueError, match="m020.marg.json"):
        G.load_pack(str(pack))


def test_the_shipped_pack_loads():
    man, models = G.load_pack()
    assert len(models) == 20
    assert {s["family"] for s, _ in models} == set(range(1, 11))


def test_a_rounded_rate_constant_is_raised_not_sampled():
    """KNOWN_ISSUES #34 at the gate: 2A <-> B at A0 = 1e8 (theory lawbig B7) puts k = 1e-13 on a scale where it rounds
    to K = 2 (+13.7 %). The pkg sampler raises instead of returning a law the judge would reject as a kernel defect."""
    from ezgillespz.network import RateRoundingError
    spec = dict(name="b7", family=0, species=["A", "B"], x0={"A": 100000000, "B": 0},
                reactions=[[{"A": 2}, {"B": 1}, 1e-13], [{"B": 1}, {"A": 2}, 1.0]], T=4.0, t1=1.0, t2=4.0)
    with pytest.raises(RateRoundingError, match=r"A\(\) \+ A\(\) -> B\(\)"):
        G.run_pkg(spec, 8, 1)


@pytest.mark.parametrize("kind", ["generated", "compact", "species-centred", "reaction-centred"])
def test_gate_passes_on_every_make_engine_kind(kind):
    """Audit 1 Dec 2026 T1: 'pkg' runs network.CpuEngine, which make_engine never returns; every user-facing kind is
    gated too (about 15-60 s each on the CPU), with its K1 and K2 controls caught."""
    import ezgillespz
    assert kind in ezgillespz.ENGINES
    r = G.gate("pkg-" + kind, say=lambda s="": None)
    assert r["verdict"] == "PASS", r["verdict"]
    assert r["k0"] and r["candidates"]["K0"] == []
    assert r["k1"] == (2, 2) and r["k2"] == (2, 2)
    assert not any("error" in row for row in r["rows"])


# ------------------------------------------------------------------------------------------------ padded models (T2)
# Review of 6 Dec 2026: the pack's laws on big-network paths (bitmap pairs, slot churn, partner trees, generated
# styles above 32 reactions) through catalytic decoys, and the only law test of "which reaction of a reactant pair"
# (the branching decoy, Binomial(n, 1/3) checked inside the sampler). A subset of 8 models per arm; the full 20 run
# nightly.
PAD_MODELS = ["m000", "m020", "m040", "m080", "m100", "m120", "m140", "m180"]
PAD_ARMS = [("compact", 9, {}), ("compact", 3, {}), ("species-centred", 9, {}), ("species-centred", 9, {"heavy": 1}),
            ("generated", 3, {})]


@pytest.mark.parametrize("kind,n,opts", PAD_ARMS, ids=lambda a: str(a))
def test_padded_models_keep_the_law(kind, n, opts):
    from ezgillespz.testing import padgate
    # K0 (the law) and K1 (the planted convention fault); K2 (one event late) has no model in this subset for a callable
    # sampler, so a padded arm is a smoke by construction (the gate prints SMOKE), as the review ran it.
    r = G.gate(padgate.sampler(kind, n, **opts), only=PAD_MODELS, controls=("K0", "K1"), say=lambda s="": None)
    assert r["k0"] and r["candidates"]["K0"] == [], r["candidates"]
    assert not any("error" in x for x in r["rows"]), [x for x in r["rows"] if "error" in x][:1]
    hit, tot = r["k1"]
    assert tot > 0 and hit >= math.ceil(G.BAR_FRAC * tot - 1e-9), r["k1"]


def test_branching_check_catches_a_wrong_pair_choice():
    """The sampler-side check: firings all on the first of the two same-reactant reactions are refused."""
    import numpy as np
    from ezgillespz.testing import padgate
    spec = {"species": ["A"], "x0": {"A": 1}, "reactions": [[{"A": 1}, {}, 1.0]]}
    ps = padgate.pad_spec(spec, n=1)
    K, names = 1, ps["species"]
    X = np.zeros((400, len(names)), np.int64)
    X[:, names.index("YA")] = 1                            # every firing took Y: share 1 instead of 1/3
    with pytest.raises(RuntimeError, match="first of two same-reactant reactions"):
        padgate.branching_check(ps, X, K)
    X[:, names.index("YA")], X[:, names.index("ZA")] = 1, 2   # share exactly 1/3
    assert abs(padgate.branching_check(ps, X, K)) < 1e-9
