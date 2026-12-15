"""
Review of 6 Dec 2026, safety batch:

  T-B3  count=True is checked against the state: X_end - X_start = counts x (net stoichiometry), and the counts sum to
        the events, on every kind that returns counts (before, every count test compared two variants, so counts
        stuck at 1 passed);
  T-B4  the per-test watchdog in conftest.py ends a hung run with a traceback instead of hanging it;
  T7    repro_hash --reference fails on a case the reference does not hold, unless --allow-unpinned;
  S4    CpuEngine3(check=False) leaves out the consistency rebuild and gives the same walkers.
"""
import json, os, subprocess, sys
import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import species_kernel as sk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KINDS = ["compact", "species-centred", "reaction-centred"]


def _net_stoich(m):
    N = np.zeros((m.nr, m.ns), np.int64)
    for j in range(m.nr):
        for p in range(m.sp[j], m.sp[j + 1]):
            N[j, m.si[p]] += int(m.sv[p])
    return N


def _env():
    return dict(os.environ, PYTHONPATH=os.pathsep.join([ROOT] + [p for p in sys.path if p]))


# ------------------------------------------------------------------------------------------------------------ T-B3
@pytest.mark.parametrize("name", ["exmisa", "erk_activation", "Motivating_example"])
@pytest.mark.parametrize("kind", KINDS)
def test_counts_explain_the_state(kind, name):
    m = gg.load_net(name)
    tau = gg.prepare(m, 300)
    X0 = gg.tile(m.x0, 128)
    o = gg.make_engine(m, kind, "cpu").segment(X0, 4, tau, chunks=3, count=True)
    assert o["flag"] is None
    C = np.asarray(o["counts"], np.int64)
    assert C.shape == (128, m.nr)
    assert (C >= 0).all() and np.array_equal(C.sum(axis=1), np.asarray(o["events"], np.int64))
    assert np.array_equal(np.asarray(o["X"], np.int64) - X0, C @ _net_stoich(m))
    assert (C.sum(axis=0) > 0).sum() > 1                       # more than one reaction fired: not a trivial pass


@pytest.mark.skipif(not gg.gpu_available(), reason="no GPU")
@pytest.mark.parametrize("kind", KINDS)
def test_counts_explain_the_state_gpu(kind):
    m = gg.load_net("erk_activation")
    tau = gg.prepare(m, 300)
    X0 = gg.tile(m.x0, 512)
    o = gg.make_engine(m, kind, "gpu").segment(X0, 4, tau, count=True)
    C = np.asarray(o["counts"], np.int64)
    assert o["flag"] is None and np.array_equal(C.sum(axis=1), np.asarray(o["events"], np.int64))
    assert np.array_equal(np.asarray(o["X"], np.int64) - X0, C @ _net_stoich(m))


# ------------------------------------------------------------------------------------------------------------ T-B4
def test_watchdog_ends_a_hung_test(tmp_path):
    t = tmp_path / "test_hang.py"
    t.write_text("import time\n\ndef test_hangs():\n    while True:\n        time.sleep(0.05)\n")
    (tmp_path / "conftest.py").write_bytes(open(os.path.join(ROOT, "tests", "conftest.py"), "rb").read())
    log = tmp_path / "hang.txt"
    env = dict(_env(), EZG_TEST_TIMEOUT="2", EZG_TEST_TIMEOUT_LOG=str(log))
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(t)], cwd=tmp_path,
                       capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode != 0
    text = log.read_text()
    assert "test_hang.py::test_hangs ran past 2 s" in text and "test_hangs" in text.split("follows", 1)[1], text[-1500:]


# -------------------------------------------------------------------------------------------------------------- T7
def test_repro_hash_fails_on_a_case_the_reference_lacks(tmp_path):
    rh = os.path.join(ROOT, "benchmarks", "repro_hash.py")
    base = [sys.executable, rh, "--devices", "cpu", "--models", "birth_death", "--gstore", ""]
    ref = tmp_path / "ref.json"
    r = subprocess.run(base + ["--smoke", "--out", str(ref)], cwd=ROOT, capture_output=True, text=True, env=_env(),
                       timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    R = json.loads(ref.read_text())
    kinds = list(R["models"]["birth_death"]["kernels"])
    assert len(kinds) > 1
    r = subprocess.run(base + ["--reference", str(ref), "--out", str(tmp_path / "same.json")], cwd=ROOT,
                       capture_output=True, text=True, env=_env(), timeout=600)
    assert r.returncode == 0 and "NOT PINNED" not in r.stdout, r.stdout[-2000:]
    del R["models"]["birth_death"]["kernels"][kinds[0]]        # a reference without one kernel
    cut = tmp_path / "cut.json"
    cut.write_text(json.dumps(R))
    r = subprocess.run(base + ["--reference", str(cut), "--out", str(tmp_path / "a.json")], cwd=ROOT,
                       capture_output=True, text=True, env=_env(), timeout=600)
    assert r.returncode == 1 and "NOT PINNED" in r.stdout and ("birth_death / %s" % kinds[0]) in r.stdout, r.stdout[-2000:]
    r = subprocess.run(base + ["--reference", str(cut), "--allow-unpinned", "--out", str(tmp_path / "b.json")],
                       cwd=ROOT, capture_output=True, text=True, env=_env(), timeout=600)
    assert r.returncode == 0 and "NOT PINNED" in r.stdout, r.stdout[-2000:]


# -------------------------------------------------------------------------------------------------------------- S4
def test_species_check_opt_in(monkeypatch):
    """S4: the check is off by default outside the suite, on with EZG_CHECK_STATE=1 or check=True; same walkers."""
    m = gg.load_net("erk_activation")
    tau = gg.prepare(m, 20)
    X = gg.tile(m.x0, 256)
    monkeypatch.delenv("EZG_CHECK_STATE", raising=False)
    d = sk.CpuEngine3(m).segment(X, 9, tau)
    e = sk.CpuEngine3(m, check=True).segment(X, 9, tau)
    monkeypatch.setenv("EZG_CHECK_STATE", "1")
    f = sk.CpuEngine3(m).segment(X, 9, tau)
    assert d["consistent"] is None and e["consistent"] is True and f["consistent"] is True
    for o in (e, f):
        assert np.array_equal(d["X"], o["X"]) and np.array_equal(d["events"], o["events"])


def test_species_check_off_same_walkers():
    m = gg.load_net("erk_activation")
    tau = gg.prepare(m, 20)
    X = gg.tile(m.x0, 256)
    a = sk.CpuEngine3(m).segment(X, 9, tau)
    b = sk.CpuEngine3(m, check=False).segment(X, 9, tau)
    c = gg.make_engine(m, "species-centred", "cpu", check=False).segment(X, 9, tau)
    assert a["consistent"] is True and b["consistent"] is None and c["consistent"] is None
    for o in (b, c):
        assert np.array_equal(a["X"], o["X"]) and np.array_equal(a["events"], o["events"])
