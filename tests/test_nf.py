"""The network-free engine (ezgillespz.nf): the lazy rule-level kernel, filled by the Rust rule engine as walkers go.

  - the CPU kernel gives the same end states as the frozen "kernels v1" (2026-10-06) it was taken from, on feature
    models covering synthesis, deletion, fixed species, functional rate laws (TotalRate, MM, conditional), local
    functions and the larger rule models (digests recorded from the frozen copy);
  - the GPU reproduces the CPU walker for walker: one thread per walker, and 8 lanes per walker (with the dense core
    and both update modes), as feature_check.py part 1 did on the RTX 5060 (CUDA only: the lazy kernels use Numba CUDA
    directly; on the simulator the warp functions are emulated);
  - the lazy weighted-ensemble loop runs and keeps its weights;
  - the BNGL front end parses every feature model with BNG3's grammar;
  - the Rust engine reproduces BioNetGen 2's network exactly on the corpus's feature models (validation/nf/net_check);
  - energy patterns (Arrhenius rate laws, rbe 0.6): the engine reproduces BioNetGen 2's network and rates exactly on
    the energy models (models/nf_energy.zip), the CPU kernel gives the development repository's rbe 0.6.0.dev1 walkers and
    dictionary tables (fingerprints recorded there), and the GPU reproduces the CPU.

Skipped where the Rust engine (rbe) is not installed; see nfengine/README.md.
"""
import hashlib, os, subprocess, sys, zipfile, math

import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import nf

pytestmark = pytest.mark.skipif(not nf.available(), reason="the Rust rule engine rbe is not installed (nfengine/README.md)")

FEAT = os.path.join(gg.MODELS_DIR, "features")
SIM = os.environ.get("NUMBA_ENABLE_CUDASIM") == "1"
try:
    from numba import cuda as _cuda
    HAVE_CUDA = bool(_cuda.is_available())
except Exception:
    HAVE_CUDA = False
from ezgillespz import _backend as _ezg_backend
HAVE_GPU = HAVE_CUDA or (_ezg_backend.get_backend("auto") is not None)


def _nfpaths():
    sys.path.insert(0, os.path.join(os.path.dirname(gg.MODELS_DIR), "validation", "nf"))
    import _nfpaths
    return _nfpaths


def _xml(model):
    p = os.path.join(FEAT, model + ".xml")
    if os.path.exists(p):
        return p
    p = os.path.join(gg.MODELS_DIR, "nfsim", model + ".xml")
    if os.path.exists(p):
        return p
    import glob                                                   # an energy model (models/nf_energy.zip)
    return glob.glob(os.path.join(_nfpaths().energy(), model + "_*", model + ".xml"))[0]


def _rbe_features():
    import rbe
    return getattr(rbe, "FEATURES", 0)


def _run(model, device="cpu", n=24, lanes=1, core=0, update="split", layout="aos", engine=None, from_object=False, tail=0):
    """feature_check.run (smaller): incremental rates, species scan, two segments with deferred misses and an
    event budget per launch. Returns per segment (SID, CNT, N, events), and the model. from_object: hand the
    front end an rbengine.Model through model= instead of the XML path. tail: the GPU engine's
    CPU tail (walkers still running at which it hands over to the CPU; 0 = none)."""
    from ezgillespz.nf import lazy_model as lz
    if from_object:
        from ezgillespz.nf import rbengine
        lm = lz.LazyRuleModel(_xml(model), model=rbengine.Model(_xml(model)))
    else:
        lm = lz.LazyRuleModel(_xml(model))
    a0 = max(lm.total_rate(lm.x0), 1e-3)
    lm.set_scale(62 - 16 - int(math.ceil(math.log2(a0))))
    C = 48
    if device == "gpu":
        if lanes > 1:
            if SIM:
                from ezgillespz.nf import coop_rule_kernel
                coop_rule_kernel.install_simulator_warp_functions()
            e = lz.LazyGpuEngine(lm, C, rules="incr", lanes=lanes, species="scan", tail=0, core=core, update=update)
        else:
            e = lz.LazyGpuEngine(lm, C, rules="incr", species="scan", layout=layout, tail=tail)
            if engine is not None:
                engine.append(e)
    else:
        e = lz.LazyCpuEngine(lm, C, rules="incr", species="scan", core=core)
    S = e.start(n)
    out = []
    for seg in range(2):
        o = e.segment(*S, 5 + seg, 5.0 if seg == 0 else 10.0, chunks=1, defer=True, budget=200)
        assert o["flag"] is None, o["flag"]
        S = (o["SID"], o["CNT"], o["N"])
        out.append((o["SID"], o["CNT"], o["N"], o["events"]))
    return out, lm


def _digest(out):
    h = hashlib.sha1()
    for SID, CNT, N, EV in out:
        for a, t in ((SID, np.int32), (CNT, np.uint32), (N, np.int32), (EV, np.int64)):
            h.update(np.ascontiguousarray(a, t).tobytes())
    return h.hexdigest()[:16]


# End states of _run(model, "cpu") with the frozen kernels v1 (2026-10-06, rbe 0.5.2), recorded from that copy.
FROZEN_V1 = {
    "ft_synthesis_degradation": "4dba50640529be2c",
    "ft_delete_molecules": "10c3f0405cbe9e45",
    "edg_synth_bonded_complex": "607dee6ac2176b66",
    "ft_clamped_species": "a2b02f9ee33262f3",
    "edg_fixed_competition": "51a825d9ab3eaf24",
    "ft_functional_rate": "4062d1255503f340",
    "ft_conditional_rate": "4dba50640529be2c",
    "ft_mm_ratelaw": "7566816528dcaedc",
    "tr_distinct": "37aed7b1dc13fed4",
    "ft_local_functions": "1c0b4c619a445953",
    "localfunc_3": "e89a34ce87e0ddbf",
    "ft_multisite_phospho": "22b868639fe74424",
    "ft_receptor_dimerization": "158c168837ea6ae3",
    "egfr_x0.01": "7817bafbe0b9de93",
}


def test_dictionary_guard_names_compact(monkeypatch):
    """The dictionary guard (KNOWN_ISSUES #45): fill() raises DictionaryMemoryError, naming compact(), once the process
    passes the limit; off and at its default the same run gives the frozen walkers (it reads memory only)."""
    from ezgillespz.nf import lazy_model as lz
    if lz.private_gb() is None:
        pytest.skip("this process's memory cannot be read here")
    monkeypatch.delenv("EZ_LAZY_MAX_GB", raising=False)
    monkeypatch.setattr(lz, "MAX_GB", 0)
    off, _ = _run("ft_multisite_phospho")
    monkeypatch.setattr(lz, "MAX_GB", None)
    on, _ = _run("ft_multisite_phospho")
    assert _digest(off) == _digest(on) == FROZEN_V1["ft_multisite_phospho"]
    monkeypatch.setenv("EZ_LAZY_MAX_GB", "1e-6")
    with pytest.raises(lz.DictionaryMemoryError, match="compact"):
        _run("ft_multisite_phospho")
    monkeypatch.delenv("EZ_LAZY_MAX_GB")
    monkeypatch.setattr(lz, "MAX_GB", 1e9)                      # (2): the machine short of memory, this process large
    monkeypatch.setattr(lz, "_machine_gb", lambda: (1e-6, 0.0))
    with pytest.raises(lz.DictionaryMemoryError, match="MIN_FREE"):
        _run("ft_multisite_phospho")


@pytest.mark.parametrize("model", list(FROZEN_V1))
def test_cpu_matches_frozen_v1(model):
    out, lm = _run(model)
    assert sum(int(o[3].sum()) for o in out) > 0
    assert _digest(out) == FROZEN_V1[model]


def _run_ci(xml, class_inputs):
    from ezgillespz.nf import lazy_model as lz
    lm = lz.LazyRuleModel(xml, class_inputs=class_inputs)
    a0 = max(lm.total_rate(lm.x0), 1e-3)
    lm.set_scale(62 - 16 - int(math.ceil(math.log2(a0))))
    e = lz.LazyCpuEngine(lm, 48, rules="incr", species="scan")
    S = e.start(24)
    out = []
    for seg in range(2):
        o = e.segment(*S, 5 + seg, 5.0 if seg == 0 else 10.0, chunks=1, defer=True, budget=200)
        assert o["flag"] is None, o["flag"]
        S = (o["SID"], o["CNT"], o["N"])
        out.append((o["SID"], o["CNT"], o["N"], o["events"]))
    lm._sync_rules()
    return out, lm


def test_class_inputs_keys_local_classes_by_their_inputs(tmp_path):
    """LazyRuleModel(class_inputs=True): a local rate law's classes keyed by
    the local values its factors read, reported per kernel rule (rule_inputs). Where no two inputs share a value the
    walkers are the frozen ones; a law whose two local values give one value (NbrUp 0 and 1 in (NbrUp - 0.5)^2) gets two
    kernel rules instead of one. Host evaluation of every kernel rule from its inputs
    was checked separately (bit for bit, local and energy models)."""
    import rbe
    from ezgillespz.nf import lazy_model as lz
    try:
        lz.LazyRuleModel(_xml("ft_local_functions"), class_inputs=True)
    except RuntimeError as e:
        pytest.skip(str(e))
    out, lm = _run_ci(_xml("ft_local_functions"), True)
    assert _digest(out) == FROZEN_V1["ft_local_functions"]
    for er, ins in zip(lm.keep, lm.rule_inputs):
        if er in lm.local_rules:
            assert ins is not None and ins[0]["kind"] == "local" and len(ins[0]["locals"]) == 1
        else:
            assert ins is None
    src = open(_xml("ft_local_functions")).read()
    old = "<Expression> k_base*exp(((-J)*(1-NbrUp(z)))) </Expression>"
    p = tmp_path / "ft_local_split.xml"
    p.write_text(src.replace(old, "<Expression> k_base*exp(((-J)*(NbrUp(z)-0.5)^2)) </Expression>"))
    _, off = _run_ci(str(p), False)
    _, on = _run_ci(str(p), True)
    k_off = [r for r, er in enumerate(off.keep) if er == 0]
    k_on = [r for r, er in enumerate(on.keep) if er == 0]
    assert len(k_off) == 1 and len(k_on) == 2
    assert on.kval[k_on[0]] == on.kval[k_on[1]] == off.kval[k_off[0]]
    assert sorted(on.rule_inputs[r][0]["locals"][0][0] for r in k_on) == [0.0, 1.0]


@pytest.mark.parametrize("model", ["ft_delete_molecules", "ft_functional_rate", "ft_receptor_dimerization"])
def test_model_argument_gives_the_xml_walkers(model):
    """LazyRuleModel(xml, model=<rbengine.Model>) - the hook rules built elsewhere come in by -
    gives the walkers of the XML path, and compact() keeps the model object."""
    out, lm = _run(model, from_object=True)
    assert _digest(out) == FROZEN_V1[model]
    from ezgillespz.nf import lazy_model as lz
    states = [(out[-1][0], out[-1][1], out[-1][2])]                     # one ensemble
    new_o, st_o, _ = lz.compact(lm, states)
    _, lm_x = _run(model)
    new_x, st_x, _ = lz.compact(lm_x, states)
    assert new_o._model_src is lm._model_src and new_x._model_src is None
    assert all(np.array_equal(a, b) for so, sx in zip(st_o, st_x) for a, b in zip(so, sx))


def _same(a, b):
    return all(np.array_equal(x, y) for sa, sb in zip(a, b) for x, y in zip(sa, sb))


@pytest.mark.skipif(not HAVE_GPU, reason="no GPU backend (CUDA or Metal)")
@pytest.mark.parametrize("model", ["ft_delete_molecules", "ft_clamped_species", "ft_functional_rate", "ft_local_functions"])
def test_gpu_equals_cpu(model):
    c, _ = _run(model, "cpu")
    g, _ = _run(model, "gpu")
    assert _same(c, g)


@pytest.mark.skipif(not HAVE_GPU, reason="no GPU backend (CUDA or Metal)")
@pytest.mark.parametrize("model", ["ft_multisite_phospho", "egfr_x0.01"])
def test_gpu_cpu_tail_equals_cpu(model):
    """The GPU engine's CPU tail keeps LazyCpuEngine's defer schedule (pending keys filled after the next launch, a
    launch's misses deferred unless every running walker missed), so with defer=True and a tail the lazy dictionary
    grows in the same order and species ids match. Before this fix the tail filled at once: SID differed (counts, events
    equal) on these two models at N 1024, tail N/2 (diag_tail_schedule 1)."""
    if SIM:
        pytest.skip("a CUDA schedule check at N 1024: past 2 min on the CUDA simulator even at N 64")
    n = 1024
    c, _ = _run(model, "cpu", n=n)
    g, _ = _run(model, "gpu", n=n, tail=n // 2)
    assert _same(c, g)


@pytest.mark.skipif(not HAVE_GPU, reason="no GPU backend (CUDA or Metal)")
@pytest.mark.parametrize("model,want", [("ft_functional_rate", "aos"), ("ft_local_functions", "aos"), ("ft_mm_ratelaw", "aos"),
                                        ("ft_delete_molecules", "soa")])
def test_gpu_auto_layout(model, want):
    """layout="auto" (the default) at one thread per walker: functional and local rate laws get "aos" (they were refused
    with soa / sums, so speed_bench --lanes 1 lost every functional model), others keep soa; the CPU walker for walker."""
    eng = []
    c, _ = _run(model, "cpu")
    g, _ = _run(model, "gpu", layout="auto", engine=eng)
    assert eng[0].layout == want
    assert _same(c, g)


@pytest.mark.skipif(not HAVE_GPU, reason="no GPU backend (CUDA or Metal)")
@pytest.mark.parametrize("model,core,update", [("edg_synth_bonded_complex", 0, "split"), ("ft_mm_ratelaw", 0, "lane0"),
                                               ("ft_functional_rate", 0, "split"), ("ft_delete_molecules", 16, "split")])
def test_gpu_lanes_equal_cpu(model, core, update):
    """8 GPU lanes per walker (coop_rule_kernel): identical to the one-thread CPU kernel, with the dense core too."""
    if SIM and model != "ft_functional_rate":     # the simulator's warp barriers: ~30 s for this case, 3 min to past 5 for the others
        pytest.skip("8 lanes per walker on the CUDA simulator: one case only (ft_functional_rate); all four on a GPU")
    c, _ = _run(model, "cpu", core=core)
    g, _ = _run(model, "gpu", lanes=8, core=core, update=update)
    assert _same(c, g)


@pytest.mark.skipif(not HAVE_GPU, reason="no GPU backend (CUDA or Metal)")
@pytest.mark.parametrize("lanes", [1, 8])
def test_lazy_weighted_ensemble_gpu_matches_cpu(lanes):
    """LazyWeightedEnsemble on GPU (1-lane and 8-lane) reproduces CPU walker for walker."""
    from ezgillespz.nf import we_lazy
    from ezgillespz.weighted_ensemble import RectBins
    if SIM and lanes > 1:                          # with the simulator's warp functions it ran past 30 min (hosted CI)
        pytest.skip("8 lanes on the CUDA simulator: past the 30 min watchdog; test_gpu_lanes_equal_cpu covers the lanes there")
    sc = we_lazy.LazyWeightedEnsemble(_xml("fceri_x1"), ["RecPbeta"], RectBins([np.linspace(0, 400, 9)]), 8, 0.5,
                                      device="cpu", seed=3, capacity=96, rules="incr", sort=False)
    sg = we_lazy.LazyWeightedEnsemble(_xml("fceri_x1"), ["RecPbeta"], RectBins([np.linspace(0, 400, 9)]), 8, 0.5,
                                      device="gpu", seed=3, capacity=96, rules="incr", lanes=lanes, sort=False, tail=0)
    sc.run(3); sg.run(3)
    assert sc.events == sg.events and sum(sg.events) > 0
    assert np.array_equal(sc.w, sg.w)
    assert np.array_equal(sc.ens.SID, sg.ens.SID)
    assert np.array_equal(sc.ens.CNT, sg.ens.CNT)
    assert np.array_equal(sc.ens.N, sg.ens.N)


def test_lazy_weighted_ensemble_cpu():
    from ezgillespz.nf import we_lazy
    from ezgillespz.weighted_ensemble import RectBins
    sim = we_lazy.LazyWeightedEnsemble(_xml("fceri_x1"), ["RecPbeta"], RectBins([np.linspace(0, 400, 9)]), 8, 0.5,
                                       device="cpu", seed=3, capacity=96)
    sim.run(3)
    assert sim.iteration == 3
    assert abs(sim.w.sum() - 1.0) < 1e-9
    assert sum(sim.events) > 0


def test_lazy_weighted_ensemble_compacts():
    """gc_cap (KNOWN_ISSUES #45): a compaction before every iteration; at each one every walker's species and the start
    state's are the same species (canonical keys) with the same copies, and the progress coordinate is unchanged."""
    from ezgillespz.nf import we_lazy
    from ezgillespz.weighted_ensemble import RectBins
    sim = we_lazy.LazyWeightedEnsemble(_xml("fceri_x1"), ["RecPbeta"], RectBins([np.linspace(0, 400, 9)]), 8, 0.5,
                                       device="cpu", seed=3, capacity=96, gc_cap=1)
    seen = []

    def state(s):
        e = s.ens
        walkers = [sorted((s.lm.eng.key(int(e.SID[i, j])), int(e.CNT[i, j])) for j in range(int(e.N[i])) if e.CNT[i, j])
                   for i in range(len(e))]
        start = sorted((s.lm.eng.key(int(i)), int(s.x_start[i])) for i in np.nonzero(s.x_start)[0])
        pc = e.pcoord(np.ascontiguousarray(s.obs.values())) @ s.C_pc.T
        return walkers, start, pc

    real = sim.compact

    def checked():
        before = state(sim)
        info = real()
        after = state(sim)
        assert before[0] == after[0] and before[1] == after[1]
        assert np.array_equal(before[2], after[2])
        seen.append(info)
        return info

    sim.compact = checked
    sim.run(4)
    assert sim.iteration == 4 and sim.stats["compactions"] == len(seen) >= 3
    assert all(i["after"] <= i["before"] for i in seen) and any(i["after"] < i["before"] for i in seen)
    assert abs(sim.w.sum() - 1.0) < 1e-9 and sum(sim.events) > 0


def test_lazy_weighted_ensemble_gc_auto(monkeypatch):
    """gc="auto" (the default, KNOWN_ISSUES #45): a compaction exactly when the dictionary passes
    max(GC_FLOOR, GC_RHO x the species the last compaction kept) - here with the floor and the factor lowered so a short run crosses them twice;
    the same seed compacts at the same iterations and gives the same weights (a function of the trajectory only);
    gc=None never compacts."""
    from ezgillespz.nf import we_lazy, lazy_model as lz
    from ezgillespz.weighted_ensemble import RectBins
    monkeypatch.setattr(lz, "GC_FLOOR", 12)                 # fceri_x1's dictionary: 16 species after one iteration, 88 after six
    monkeypatch.setattr(lz, "GC_RHO", 2)
    assert lz.gc_threshold(0) == 12 and lz.gc_threshold(100) == 2 * 100

    def run(gc):
        sim = we_lazy.LazyWeightedEnsemble(_xml("fceri_x1"), ["RecPbeta"], RectBins([np.linspace(0, 400, 9)]), 8, 0.5,
                                           device="cpu", seed=3, capacity=96, gc=gc)
        log, real = [], sim.compact

        def logged():
            due = lz.gc_threshold(sim._gc_kept)
            assert sim.lm.ns > due
            info = real()
            log.append((sim.iteration, info["before"], info["after"], due))
            return info

        sim.compact = logged
        for _ in range(6):
            sim.step()
        return sim, log

    a, la = run("auto")
    b, lb = run("auto")
    assert len(la) >= 2 and la == lb and np.array_equal(a.w, b.w)
    assert all(k2 > max(12, 2 * k1[2]) for k1, k2 in zip(la, [x[1] for x in la[1:]]))
    off, lo = run(None)
    assert lo == [] and off.stats["compactions"] == 0
    with pytest.raises(ValueError):
        we_lazy.LazyWeightedEnsemble(_xml("fceri_x1"), ["RecPbeta"], RectBins([np.linspace(0, 400, 9)]), 8, 0.5,
                                     device="cpu", seed=3, gc="never")


def test_kernel_cache_on_disk(tmp_path):
    """Kernels are written to the cache folder (RK_KERNEL_CACHE) and loaded from there: outside the package."""
    code = ("import math; from ezgillespz.nf import lazy_model as lz\n"
            "lm = lz.LazyRuleModel(%r); lm.set_scale(62 - 16 - int(math.ceil(math.log2(max(lm.total_rate(lm.x0), 1e-3)))))\n"
            "e = lz.LazyCpuEngine(lm, 16, rules='incr'); o = e.segment(*e.start(4), 1, 1.0)\n"
            "assert o['flag'] is None\n" % _xml("ft_synthesis_degradation"))
    env = dict(os.environ, RK_KERNEL_CACHE=str(tmp_path))
    root = os.path.dirname(gg.MODELS_DIR)
    r = subprocess.run([sys.executable, "-c", code], env=env, cwd=root, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert any(f.startswith("rkc_cpu_") and f.endswith(".py") for f in os.listdir(tmp_path))


def test_bngl_front_end_parses_the_feature_models():
    pytest.importorskip("antlr4")
    from ezgillespz.nf import bngl_front as bf
    with zipfile.ZipFile(os.path.join(gg.MODELS_DIR, "features_bngl.zip")) as z:
        names = [n for n in z.namelist() if n.endswith(".bngl")]
        assert len(names) > 50
        rejected = []
        for n in names:
            d = bf.parse(n, z.read(n).decode("utf-8"))
            if d.errors:
                rejected.append(os.path.basename(n))
    # BNG3's grammar (commit 744073e) has no pattern-level tag (%x:A(r!1).A(l!1)); BioNetGen 2 reads that model
    assert rejected == ["edg_pattern_local_fcn.bngl"], rejected
    d = bf.parse(os.path.join(gg.MODELS_DIR, "kpr", "kpr_N4.bngl"))
    assert not d.errors and d.protocol()


def test_rule_engine_reproduces_bionetgen_networks():
    """validation/nf/net_check on the corpus's 64 feature models with a BioNetGen 2 network: every rule on every
    species and pair gives exactly the network's reactions and factors. The frozen v1 recorded 62 exact and 2 refused;
    with energy patterns (rbe 0.6) ft_energy_patterns is exact too, and only the mixed-scope local function is refused."""
    import glob, json
    sys.path.insert(0, os.path.join(os.path.dirname(gg.MODELS_DIR), "validation", "nf"))
    import _nfpaths, net_check
    ref = json.load(open(os.path.join(_nfpaths.ARCHIVE, "net_check.json")))
    nets = sorted(glob.glob(os.path.join(_nfpaths.corpus(), "*", "net", "*.net")))
    assert len(nets) == 64
    got = {}
    for net in nets:
        d = os.path.dirname(os.path.dirname(net)); tag = os.path.basename(d)
        got[tag] = net_check._one(os.path.join(d, os.path.splitext(os.path.basename(net))[0] + ".xml"), net)["status"]
    now_exact = {"ft_energy_patterns_d2f6f06a"}                      # refused by the frozen v1 (energy patterns)
    assert {t: ("ok" if s == "ok" else "refused") for t, s in got.items()} == \
           {t: ("ok" if ref[t]["status"] == "ok" or t in now_exact else "refused") for t in got}
    assert sum(s == "ok" for s in got.values()) == 63


# ----------------------------------------------------------------------------- energy patterns (rbe 0.6)
needs_energy = pytest.mark.skipif(not nf.available() or _rbe_features() < 5,
                                  reason="energy patterns need rbe 0.6 (FEATURES 5)")

# validation/nf/fill_identity.one on the development repository's rbe 0.6.0.dev1 (Windows, 2026-10-07): walkers' end states and
# event counts, and every dictionary table the kernel reads. The same on Linux with the engine built from nfengine/rust
# (0.6.0-dev.2, whose faster fill changes none of them).
ENERGY_DEV1 = {
    "en_context_both_7d948bb2": ("62cc3eb4454945f6", "ad89af645fae2242", 4768),
    "en_ring_closure_61fefc3c": ("3a1037a271076858", "14be51a98ad38da9", 717),
    "en_chain_twohop_12a5483f": ("2aae19a022cee9f4", "af9fb56c1becc5fb", 926),
    "energy_allostery_mwc_d53c7ea7": ("e1ddeb513b2d0203", "589ddd562db6d324", 9446),
    "ft_energy_patterns_d2f6f06a": ("48d3d329218e8457", "5423f38548d44a88", 3126),
    "genetic_bistability_energy_d093caca": ("0d27e9c78f61dc77", "86563cffbbd3a4a7", 919),
    "en_bng3_symmetric_sites_9514232d": ("805bc170119853be", "ff757fb7823cca6f", 2011),
    "en_delete_energy_db446329": ("6cde3a7d77dca218", "8759344a4c25797d", 2348),
}


@needs_energy
@pytest.mark.parametrize("tag", list(ENERGY_DEV1))
def test_energy_matches_research_dev1(tag):
    import glob, json
    paths = _nfpaths()
    import fill_identity
    t_end = json.load(open(paths.ref("t_end.json"))).get(tag, 10.0)
    r = fill_identity.one(glob.glob(os.path.join(paths.energy(), tag, "*.xml"))[0], float(t_end))
    assert (r.get("walkers"), r.get("tables"), r.get("events")) == ENERGY_DEV1[tag], r


@needs_energy
def test_energy_models_reproduce_bionetgen_networks():
    """net_check (rates by value) on every energy model with a BioNetGen 2 network: 22 exact; the two that use
    compartments or a three-reactant rule are refused cleanly."""
    import glob
    paths = _nfpaths()
    import net_check
    got = {}
    for d in sorted(glob.glob(os.path.join(paths.energy(), "*"))):
        nets, xmls = glob.glob(os.path.join(d, "net", "*.net")), glob.glob(os.path.join(d, "*.xml"))
        if not nets or not xmls:
            continue
        try:
            got[os.path.basename(d)] = net_check.check(xmls[0], nets[0], by_value=True)["status"]
        except ValueError as e:
            assert "does not support yet" in str(e)
            got[os.path.basename(d)] = "refused"
    assert sum(v == "ok" for v in got.values()) == 22, got
    assert {t.rsplit("_", 1)[0] for t, v in got.items() if v != "ok"} <= {"energy_example1", "energy_transport_pump"}, got


@needs_energy
@pytest.mark.skipif(not HAVE_GPU, reason="no GPU backend (CUDA or Metal)")
@pytest.mark.parametrize("model", ["en_context_both", "energy_allostery_mwc", "en_ring_closure"])
def test_energy_gpu_equals_cpu(model):
    c, _ = _run(model, "cpu")
    g, _ = _run(model, "gpu")
    assert _same(c, g)
