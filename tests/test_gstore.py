"""
gstore (ezgillespz.nf.gstore): the graph store for local rule-based models through the gel point.

  - every corpus gelation model compiles from its BioNetGen XML; a model outside the class is refused by name;
  - reproducibility (INVARIANTS A4): the same seed gives the same walkers, bit for bit; another seed does not;
  - the integer counts are the local-rules chain's: for every two-pattern rule, NIMG[p1] NIMG[p2] - D_r equals the number of
    image pairs in different complexes, counted from the walker's graph;
  - the GPU default variant (base+coop) is the base walker, bit for bit, on the CPU path (park / resume);
  - the exact fallback past the rejection cap (pair_exact): with the cap at 0 every pair choice
    goes through it; it draws only valid pairs, uniformly (chi-square), and whole runs stay unflagged;
  - the default variant: base on the CPU, base+coop on the GPU;
  - GPU = CPU walker for walker (needs CUDA).
"""
import glob, os, subprocess, sys
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEL = ["ft_tlbr", "ss_tlbr_rings", "combo_symmetric_rings", "edg_branched_polymer", "ss_symmetric_homopoly",
       "nf_linear_polymer", "ss_long_polymer"]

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

HAVE_GPU = HAVE_CUDA or HAVE_METAL


def _xml(name):
    sys.path.insert(0, os.path.join(ROOT, "validation", "nf"))
    import _nfpaths
    return glob.glob(os.path.join(_nfpaths.corpus(), name + "_*", name + ".xml"))[0]


@pytest.fixture(scope="module")
def gs():
    from ezgillespz.nf import gstore
    return gstore


@pytest.mark.parametrize("name", GEL)
def test_corpus_gel_models_compile(gs, name):
    gm = gs.GStoreModel(_xml(name))
    assert gm.NM > 0 and gm.R == 2 and gm.P >= 2
    assert gm.model_id.startswith(name + " xml ")


def test_outside_the_class_is_refused_by_name(gs):
    with pytest.raises(gs.Refused, match=r"BioNetGen XML or an XmlRules"):
        gs.GStoreModel(object())                               # XML (a path) or an XmlRules only


def test_same_seed_same_walkers_other_seed_not(gs):
    gm = gs.GStoreModel(_xml("ft_tlbr"))
    a, b, c = (gs.Engine(gm, n=64, seed=s) for s in (7, 7, 8))
    for _ in range(3):
        for e in (a, b, c):
            e.run(2.0)
    for k in a.state_names():
        assert np.array_equal(getattr(a, k), getattr(b, k)), k
    assert not np.array_equal(a.S, c.S) and not np.array_equal(a.PR, c.PR)
    assert a.flags() == 0 and int(a.EV.sum()) > 0


@pytest.mark.parametrize("name", ["ft_tlbr", "ss_symmetric_homopoly"])
def test_pair_counts_are_record_26(gs, name):
    gm = gs.GStoreModel(_xml(name))
    e = gs.Engine(gm, n=8, seed=3)
    e.run(20.0, chunks=4)
    for w in range(8):
        lab = e.labels(w)
        for r in range(gm.R):
            if gm.r_npat[r] != 2:
                continue
            p1, p2 = gm.r_pat[r]
            l1, l2 = e.images(w, p1), e.images(w, p2)
            valid = sum(1 for a in l1 for b in l2 if lab[a // gm.NC] != lab[b // gm.NC])
            assert valid == len(l1) * len(l2) - int(e.DD[w, r])


def test_coop_is_base_walker_for_walker(gs):
    gm = gs.GStoreModel(_xml("ft_tlbr"))
    a = gs.Engine(gm, n=32, seed=11, variant="base")
    b = gs.Engine(gm, n=32, seed=11, variant="base+coop")
    for _ in range(3):
        a.run(2.0)
        b.run(2.0)
    for k in a.semantic_names():
        assert np.array_equal(getattr(a, k), getattr(b, k)), k


_FALLBACK = r'''
import os, sys, math, numpy as np, numba
from ezgillespz.nf import gstore
assert gstore.JMAX == 0
gm = gstore.GStoreModel(%(xml)r)
e = gstore.Engine(gm, n=1, seed=3); e.run(5.0, chunks=5)
pe = gstore._env(numba.njit)["pair_exact"]
r = [k for k in range(gm.R) if gm.r_npat[k] == 2][0]; p1, p2 = gm.r_pat[r]
lab = e.labels(0)
valid = [(a, b) for a in e.images(0, p1) for b in e.images(0, p2) if lab[a // gm.NC] != lab[b // gm.NC]]
assert len(valid) == len(e.images(0, p1)) * len(e.images(0, p2)) - int(e.DD[0, r])
idx = {(int(a), int(b)): q for q, (a, b) in enumerate(valid)}
cnt = np.zeros(len(valid)); s = gstore.U(99); N = 60 * len(valid)
for _ in range(N):
    s, a, b = pe(0, s, np.int64(r), np.int64(p1), np.int64(p2), e.IMG, e.CX, e.CM, e.DD, e.UPS, e.NIMG,
                 np.int64(gm.NC), np.int64(gm.P), gm.tab["p_off"])
    s = gstore.U(int(s) %% (1 << 64))
    cnt[idx[(int(a), int(b))]] += 1                        # KeyError = an invalid pair
x2 = float(((cnt - 60) ** 2).sum() / 60); df = len(valid) - 1
z = ((x2 / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))
assert abs(z) < 4.5, ("chi-square", x2, df, z)
w = gstore.Engine(gm, n=64, seed=5); w.run(10.0)
assert w.flags() == 0 and int(w.EV.sum()) > 0
print("OK", len(valid), round(z, 2))
'''


def test_exact_fallback_past_the_cap():
    env = dict(os.environ, GSTORE_JMAX="0", PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run([sys.executable, "-c", _FALLBACK % {"xml": _xml("ft_tlbr")}], capture_output=True, text=True,
                       env=env)
    assert r.returncode == 0 and "OK" in r.stdout, r.stderr[-2000:]


def test_default_variant_by_device(gs):
    gm = gs.GStoreModel(_xml("ft_tlbr"))
    assert gs.Engine(gm, n=4, seed=1, device="cpu").variant == "base"     # coop gains nothing on the CPU
    if HAVE_GPU:
        assert gs.Engine(gm, n=32, seed=1, device="gpu").variant == "base+coop"   # owner, 31 Oct 2026


@pytest.mark.skipif(not HAVE_GPU, reason="needs CUDA or Metal")
@pytest.mark.parametrize("variant", ["base", "base+coop"])
def test_gpu_equals_cpu(gs, variant):
    gm = gs.GStoreModel(_xml("ft_tlbr"))
    a = gs.Engine(gm, n=256, seed=5, device="cpu", variant=variant)
    b = gs.Engine(gm, n=256, seed=5, device="gpu", variant=variant)
    for _ in range(3):
        a.run(5.0)
        b.run(5.0)
    for k in a.state_names():
        assert np.array_equal(getattr(a, k), getattr(b, k)), k


@pytest.mark.skipif(not HAVE_GPU, reason="needs CUDA or Metal")
@pytest.mark.parametrize("variant", ["base", "base+coop", "base+uf+coop"])
def test_gpu_gel_equals_cpu(gs, variant):
    gm = gs.GStoreModel(gs.XmlRules(_xml("ft_tlbr")).scaled(1, 10.0))
    a = gs.Engine(gm, n=64, seed=11, device="cpu", variant=variant)
    b = gs.Engine(gm, n=64, seed=11, device="gpu", variant=variant)
    for _ in range(2):
        a.run(5.0)
        b.run(5.0)
    is_uf = "uf" in variant
    for k in a.semantic_names(labels=not is_uf):
        assert np.array_equal(getattr(a, k), getattr(b, k)), k
    for w in range(a.n):
        assert np.array_equal(a.sizes(w), b.sizes(w))
    if "coop" in variant:
        assert int(b.NCP.sum()) > 0
        assert np.array_equal(a.NCP, b.NCP)


@pytest.mark.skipif(not HAVE_GPU, reason="needs CUDA or Metal")
@pytest.mark.parametrize("name", ["edg_branched_polymer", "ss_tlbr_rings", "nf_linear_polymer"])
def test_gpu_corpus_models_equal_cpu(gs, name):
    gm = gs.GStoreModel(_xml(name))
    a = gs.Engine(gm, n=64, seed=9, device="cpu", variant="base+coop")
    b = gs.Engine(gm, n=64, seed=9, device="gpu", variant="base+coop")
    a.run(10.0, chunks=2)
    b.run(10.0, chunks=2)
    for k in a.semantic_names():
        assert np.array_equal(getattr(a, k), getattr(b, k)), k
    assert np.array_equal(a.bonds(), b.bonds()) and np.array_equal(a.largest(), b.largest())


_GPU_FALLBACK = r'''
import numpy as np
from ezgillespz.nf import gstore
assert gstore.JMAX == 0
gm = gstore.GStoreModel(%(xml)r)
for variant in ("base", "base+coop"):
    a = gstore.Engine(gm, n=64, seed=5, device="cpu", variant=variant)
    b = gstore.Engine(gm, n=64, seed=5, device="gpu", variant=variant)
    a.run(10.0)
    b.run(10.0)
    for k in a.semantic_names():
        assert np.array_equal(getattr(a, k), getattr(b, k)), (variant, k)
    assert b.flags() == 0 and int(b.EV.sum()) > 0
print("OK")
'''


@pytest.mark.skipif(not HAVE_GPU, reason="needs CUDA or Metal")
def test_gpu_exact_fallback_past_the_cap():
    env = dict(os.environ, GSTORE_JMAX="0", PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run([sys.executable, "-c", _GPU_FALLBACK % {"xml": _xml("ft_tlbr")}], capture_output=True, text=True,
                       env=env)
    assert r.returncode == 0 and "OK" in r.stdout, r.stderr[-2000:]
