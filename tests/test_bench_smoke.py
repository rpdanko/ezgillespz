"""The benchmark harness still launches through the engine's current interface.  Skipped without a CUDA GPU.

benchmarks/diag_bench.py launched the engine's kernels directly through attributes (_init, _walk, dev) that the
engine lost with the backend interface (Metal port, 5 Oct 2026); it then printed 'FAILED: AttributeError' on
every model for three weeks while the suite step said ok (engine_bench 4.8).  This test runs
its smoke mode on one small model in a child process, so a change to the engine's launch interface fails here
instead of in the next paper run.  About 25 s on the CUDA simulator.
"""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM = os.environ.get("NUMBA_ENABLE_CUDASIM") == "1"
try:
    from ezgillespz._cuda import CUDA_IMPORT_ERROR, cuda as _cuda

    HAVE_CUDA = CUDA_IMPORT_ERROR is None and (SIM or bool(_cuda.is_available()))
except Exception:
    HAVE_CUDA = False

pytestmark = pytest.mark.skipif(not HAVE_CUDA, reason="no CUDA GPU (or CUDA simulator)")


def test_diag_bench_smoke(tmp_path):
    out = tmp_path / "results_diag.json"
    cmd = [sys.executable, os.path.join(ROOT, "benchmarks", "diag_bench.py"), "--smoke", "--models", "exmisa",
           "--walkers", "64", "--out", str(out)]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=900)
    text = p.stdout + p.stderr
    assert p.returncode == 0, text[-3000:]
    assert "FAILED:" not in text, text[-3000:]
    summary = text.split("Summary", 1)
    assert len(summary) == 2, "no Summary table:\n" + text[-3000:]
    assert any(line.split()[:1] == ["exmisa"] for line in summary[1].splitlines()), text[-3000:]
    assert out.exists()
