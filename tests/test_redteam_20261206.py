"""
Review of 6 Dec 2026: the shipped bugs it found,
each pinned by the probe that showed it.

  C-B1  the generated kernel's forks (codegen_params' CpuEngineGP, codegen_timevar's CpuEngineGT) flag a count that
        passes 2^31 - 1 as "count" and return out["flag"], as CpuEngineG does since the 1 Dec audit (A2 / A3);
  F-B1  the network-free modules import without numba.cuda (CPU-only machines);
  N-B1  gstore refuses an oversized seed before building it, refuses a negative rate constant, drops a zero one;
  F-B2  make_engine(kind="auto") raises on an option no engine takes, and warns when it leaves out a set option;
  E5    ColonyEngine.resample warns when a parent is copied with ss=None (the copies would share the generator state).
"""
import os, subprocess, sys, warnings
import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import network as nw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = 2 ** 31 - 10
WRAP = ("begin parameters\n 1 k 1000\nend parameters\nbegin species\n 1 A() %d\nend species\n"
        "begin reactions\n 1 0 1 k\nend reactions\n" % A)


def _wrap_model():
    m = nw.NetModel(WRAP, "probe")
    m.set_scale(20)
    return m, np.full((8, 1), A, np.int64)


# ------------------------------------------------------------------------------------------------------------ C-B1
def test_codegen_params_flags_count_wrap():
    from ezgillespz import codegen_params as cp
    m, X = _wrap_model()
    out = cp.CpuEngineGP(m, cp.rate_table(m, np.array([[1000.0]]))).segment(X, np.zeros(8, np.int32), 1, 1.0)
    assert out["flag"] == "count"
    assert (out["events"] < 0).all()


def test_codegen_timevar_flags_count_wrap():
    from ezgillespz import codegen_timevar as tv
    m, X = _wrap_model()
    sched = tv.Schedule([0.0, 0.5, 1.0], {0: np.array([1000.0, 1000.0])})
    out = tv.CpuEngineGT(m, sched).segment(X, 1, 1.0)
    assert out["flag"] == "count"
    assert (out["events"] < 0).all()


def test_codegen_forks_unflagged_run_unchanged():
    """No wrap: flag None and the trajectory is the trunk's (the wrapper only reads)."""
    from ezgillespz import codegen_kernel as cg, codegen_params as cp
    m = gg.load_net("birth_death")
    m.set_scale(40)
    X = np.tile(np.asarray(m.x0, np.int64), (16, 1))
    a = cg.CpuEngineG(m).segment(X.copy(), 5, 2.0)
    b = cp.CpuEngineGP(m, cp.rate_table(m, np.asarray([m.rates], float))).segment(X.copy(), np.zeros(16, np.int32), 5, 2.0)
    assert b["flag"] is None
    assert np.array_equal(a["X"], b["X"]) and np.array_equal(a["events"], b["events"])


try:
    from ezgillespz._cuda import CUDA_IMPORT_ERROR, cuda as _cuda
    _HAVE_CUDA = CUDA_IMPORT_ERROR is None and bool(_cuda.is_available())
except Exception:
    _HAVE_CUDA = False


@pytest.mark.skipif(not _HAVE_CUDA, reason="no CUDA GPU")
def test_codegen_forks_flag_count_wrap_on_the_gpu():
    """The GPU twins (GpuEngineGP, GpuEngineGT) carry the same wrapper: flag "count", and GPU = CPU on the wrap probe."""
    from ezgillespz import codegen_params as cp, codegen_timevar as tv
    from ezgillespz._backend import get_backend
    be = get_backend("cuda")
    m, X = _wrap_model()
    KT = cp.rate_table(m, np.array([[1000.0]]))
    P = np.zeros(8, np.int32)
    g = cp.GpuEngineGP(m, KT, backend=be).segment(X.copy(), P, 1, 1.0)
    c = cp.CpuEngineGP(m, KT).segment(X.copy(), P, 1, 1.0)
    assert g["flag"] == "count" and np.array_equal(g["events"], c["events"])
    sched = tv.Schedule([0.0, 0.5, 1.0], {0: np.array([1000.0, 1000.0])})
    g = tv.GpuEngineGT(m, sched, backend=be).segment(X.copy(), 1, 1.0)
    assert g["flag"] == "count" and (g["events"] < 0).all()


# ------------------------------------------------------------------------------------------------------------ F-B1
def test_nf_imports_without_numba_cuda():
    code = ("import sys; sys.modules['numba.cuda'] = None\n"
            "import importlib\n"
            "for m in ('ezgillespz.nf.lazy_model', 'ezgillespz.nf.rule_kernel', 'ezgillespz.nf.coop_rule_kernel',"
            " 'ezgillespz.nf.gstore', 'ezgillespz.nf'):\n"
            "    importlib.import_module(m)\n"
            "from ezgillespz import _cuda\n"
            "assert _cuda.CUDA_IMPORT_ERROR is not None\n"
            "print('ok')\n")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([ROOT] + [p for p in sys.path if p]))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=ROOT, timeout=300)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-2000:]


# ------------------------------------------------------------------------------------------------------------ N-B1
def _tlbr():
    sys.path.insert(0, os.path.join(ROOT, "validation", "nf"))
    import glob, _nfpaths
    from ezgillespz.nf import gstore
    return gstore, gstore.XmlRules(glob.glob(os.path.join(_nfpaths.corpus(), "ft_tlbr_*", "ft_tlbr.xml"))[0])


def test_gstore_refuses_huge_seed_at_once():
    import time
    gs, R = _tlbr()
    t = time.time()
    with pytest.raises(gs.Refused, match="int32 site index"):
        gs.GStoreModel(R.scaled(S=10 ** 9))
    assert time.time() - t < 5.0


def test_gstore_rate_constants():
    import copy
    gs, R = _tlbr()
    n = len(gs.GStoreModel(R).rb)
    neg = copy.copy(R); neg._rb = [copy.copy(r) for r in R._rb]; neg._rb[0].k = -1.0
    with pytest.raises(gs.Refused, match="negative or non-finite"):
        gs.GStoreModel(neg)
    zero = copy.copy(R); zero._rb = [copy.copy(r) for r in R._rb]; zero._rb[0].k = 0.0
    gm = gs.GStoreModel(zero)                                  # was 'math domain error'
    assert len(gm.rb) == n - 1 and R._rb[0].name not in gm.rule_names


# ------------------------------------------------------------------------------------------------------------ F-B2
def test_auto_refuses_misspelled_option():
    m = gg.load_net("birth_death")
    m.set_scale(40)
    with pytest.raises(TypeError, match="gaurd"):
        gg.make_engine(m, "auto", gaurd=True)
    with pytest.raises(TypeError):
        gg.make_engine(m, "generated", gaurd=True)             # as before: an explicit kind already raised


def test_auto_warns_when_it_leaves_out_a_set_option():
    m = gg.load_net("birth_death")
    m.set_scale(40)
    from ezgillespz import codegen_kernel as cg, compact_kernel as ck
    import inspect
    only_compact = sorted(set(inspect.signature(ck.CpuEngine5.__init__).parameters)
                          - set(inspect.signature(cg.CpuEngineG.__init__).parameters))
    if not only_compact:
        pytest.skip("every compact option is a generated option")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gg.make_engine(m, "auto")                              # nothing set: no warning
    k = only_compact[0]
    with pytest.warns(UserWarning, match="left out"):
        gg.make_engine(m, "auto", **{k: 1})


# -------------------------------------------------------------------------------------------------------------- E5
def test_colony_resample_warns_on_shared_streams():
    from ezgillespz import colony as col
    m = col.ColonyModel(["A", "P", "T"], ["S"])
    m.pool_reaction(90.0, delta={"S": +1})
    m.pool_reaction(1.0, reactant="S", delta={"S": -1})
    m.cell_reaction(0.025, cell=("T",), pool="S", delta={"A": +1}, pool_delta={"S": -1}, name="uptake")
    m.cell_reaction(1.0, cell=("A",), delta={"A": -1, "P": +1}, action="divide", name="conversion")
    m.cell_reaction(0.02, cell=(), action="remove", name="washout")
    m.division("P", 40, copy=())
    eng = col.ColonyEngine(m, C=64, bits=40)
    st = eng.init(8, cells=[0, 0, 1], n0=8, pool=[100], seed=1)
    st = eng.run(st, 1.0)
    with pytest.warns(RuntimeWarning, match="ss="):
        eng.resample(st, np.array([0, 0, 0, 0, 4, 5, 6, 7]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        eng.resample(st, np.arange(8))                         # a permutation: no warning
        from ezgillespz import species_kernel as sk
        ss = sk.seeds_for(8, 99)
        eng.resample(st, np.array([0, 0, 0, 0, 4, 5, 6, 7]), ss=ss)   # fresh streams: no warning
