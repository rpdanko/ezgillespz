"""The PTX the GPU runs has no instruction that would break GPU = CPU (INVARIANTS A5, A2).

For every kernel of the reference cases (ezgillespz.ptx_audit.CASES: each engine, compact layouts, functional rate laws,
the rule-level kernels, the network-free kernels with one and eight lanes):
  - no fma.*, *.ftz*, *.approx* instruction (A5: Numba CUDA contracts a*b + c into fma.rn.f64 even without fastmath);
  - for models without functional rate laws, no integer comparison carried out in float64 -- the way floating point
    enters a choice loop (A2: exact only below 2^53, fixed-point totals reach 2^62);
  - for every model, the same read from Numba's typed IR, with the source line (B7: no int64 compared with a uint64);
    on the CPU copies too, without a GPU (test_cpu_kernels_compare_integers_as_integers).
The PTX checked is the one after link-time optimisation (numba-cuda's default with nvJitLink), the code that runs.

Ported from an earlier GPU suite's no-floating-point test. The kernels are compiled in a fresh
process, so that kernels another test compiled first are not missed. Known defects on main are strict xfails: when one
is fixed the test fails until its entry in KNOWN is removed.
"""
import json
import os
import subprocess
import sys
import tempfile

import pytest

from ezgillespz import ptx_audit as pa

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM = os.environ.get("NUMBA_ENABLE_CUDASIM") == "1"
try:
    from ezgillespz._cuda import CUDA_IMPORT_ERROR, cuda as _cuda

    HAVE_CUDA = CUDA_IMPORT_ERROR is None and bool(_cuda.is_available()) and not SIM
except Exception:
    HAVE_CUDA = False
needs_cuda = pytest.mark.skipif(not HAVE_CUDA, reason="no CUDA GPU (PTX is not produced on the simulator or Metal)")

# (case, check) -> why it fails on main; each is an open fix to the engine. Empty since KNOWN_ISSUES #28
# (functional evaluators compiled without LTO and FMA: _cuda.kernel_nofma) and #29 (unsigned scalars launched as their
# declared type: _backend._CudaPair._args) were fixed.
KNOWN = {}


# ---------------------------------------------------------------------------------------------- the reader itself

PTX = """
\t.reg .f64 \t%fd<9>;
\tld.param.f64 \t%fd1, [p_tau];
$L__BB0_1:
\tld.global.u64 \t%rd2, [%rd1];
\tcvt.rn.f64.s64 \t%fd2, %rd3;
\tcvt.rn.f64.u64 \t%fd3, %rd2;
\tsetp.geu.f64 \t%p1, %fd2, %fd3;
\t@%p1 bra \t$L__BB0_1;
\tfma.rn.f64 \t%fd4, %fd2, %fd3, 0d3FF0000000000000;   // contracted
\tdiv.approx.ftz.f32 \t%f1, %f2, %f3;
\tadd.f64 \t%fd5, %fd5, %fd4;
\tsetp.gt.f64 \t%p2, %fd5, %fd1;
\t@%p2 bra \t$L__BB0_2;
\tbra.uni \t$L__BB0_1;
$L__BB0_2:
\tret;
"""


def test_reader_finds_each_kind():
    assert [x.split()[0] for x in pa.forbidden(PTX)] == ["fma.rn.f64", "div.approx.ftz.f32"]
    assert pa.int_as_float(PTX) == ["setp.geu.f64 \t%p1, %fd2, %fd3;"]      # not the clock's t > tau
    assert len(pa.innermost_loops(PTX)) == 1                                  # the inner scan, not the event loop
    assert [x.split()[0] for x in pa.loop_float(PTX)] == ["cvt.rn.f64.s64", "cvt.rn.f64.u64", "setp.geu.f64"]
    clean = "\n".join(l for l in PTX.splitlines() if "fma" not in l and "approx" not in l and "cvt" not in l)
    assert pa.forbidden(clean) == [] and pa.int_as_float(clean) == []


def test_typed_reader_on_cpu():
    """B7 without a GPU: int64 < uint64 is typed as a float64 comparison; uint64 < uint64 and int64 < int32 are not."""
    import numba as nb
    import numpy as np

    @nb.njit
    def lt(x, y):
        return x < y

    lt(np.int64(3), np.uint64(5))
    lt(np.uint64(3), np.uint64(5))
    lt(np.int64(3), np.int32(5))
    found = pa.typed_int_as_float(lt)
    assert len(found) == 1 and found[0].startswith("lt:") and "int64 vs uint64" in found[0], found


_CPU = {}


def _cpu_report():
    """python -m ezgillespz.ptx_audit --cpu in a fresh process with an empty Numba cache: a function loaded from the
    disk cache has no typed IR, and a kernel compiled by an earlier test would not be seen as the case's own."""
    if not _CPU:
        d = tempfile.mkdtemp()
        out = os.path.join(d, "cpu.json")
        env = dict(os.environ, NUMBA_CACHE_DIR=os.path.join(d, "cache"))
        env.pop("NUMBA_ENABLE_CUDASIM", None)
        p = subprocess.run([sys.executable, "-m", "ezgillespz.ptx_audit", "--cpu", "--json", out], cwd=ROOT, env=env,
                           capture_output=True, text=True, timeout=1800)
        if not os.path.exists(out):
            raise RuntimeError("ptx_audit --cpu wrote no report:\n" + p.stdout[-3000:] + p.stderr[-3000:])
        with open(out) as f:
            _CPU.update(json.load(f))
    return _CPU


@pytest.mark.parametrize("case", list(pa.CPU_CASES))
def test_cpu_kernels_compare_integers_as_integers(case):
    """B7 on the CPU copies, on every runner: no int64 compared with a uint64 in any function the engine compiled. The
    GPU copies are checked by test_package_kernels_ptx[...-typed_int_as_float]: one source, but the launch types differ."""
    fs = _cpu_report()[case]
    assert "error" not in fs, fs.get("error")
    assert any(f.split(".")[-1].startswith(("walk", "run_walk", "walker")) for f in fs), list(fs)
    bad = {f: v for f, v in fs.items() if v}
    assert not bad, bad


# --------------------------------------------------------------------------------- the reader on compiled kernels


@needs_cuda
def test_audit_is_red_on_a_kernel_compiled_with_fma():
    """Numba's default contracts a*b + 1 into fma.rn.f64; fastmath adds .ftz/.approx; int64 < uint64 goes through
    float64. The audit must see all three in the code that runs -- and see nothing in an integer kernel."""
    import numpy as np
    from numba import cuda

    @cuda.jit
    def k_fma(a):
        a[0] = a[0] * a[1] + 1.0

    @cuda.jit(fastmath=True)  # agentlint: allow AL1 - deliberate: the audit must see .ftz/.approx (negative control)
    def k_fast(a):
        a[0] = a[0] / a[1]

    @cuda.jit
    def k_mixed(x, y, o):
        o[0] = 1 if x[0] < y[0] else 0

    @cuda.jit
    def k_int(x, y, o):
        o[0] = 1 if x[0] < y[0] else 0

    d = cuda.to_device(np.array([1.1, 1.3]))
    k_fma[1, 1](d)
    k_fast[1, 1](cuda.to_device(np.array([1.1, 1.3], np.float32)))     # .ftz/.approx are single-precision forms
    o = cuda.to_device(np.zeros(1, np.int64))
    k_mixed[1, 1](cuda.to_device(np.array([3], np.int64)), cuda.to_device(np.array([5], np.uint64)), o)
    k_int[1, 1](cuda.to_device(np.array([3], np.uint64)), cuda.to_device(np.array([5], np.uint64)), o)
    assert any(x.startswith("fma.rn.f64") for x in pa.audit(k_fma)["forbidden"])
    assert any(".ftz" in x or ".approx" in x for x in pa.audit(k_fast)["forbidden"])
    assert pa.audit(k_mixed)["int_as_float"] and pa.audit(k_mixed)["typed_int_as_float"]
    r = pa.audit(k_int)
    assert r["forbidden"] == [] and r["int_as_float"] == [] and r["loop_float"] == [] and r["typed_int_as_float"] == []


# ------------------------------------------------------------------------------------------ the package's kernels

_REPORT = {}


def _report():
    if not _REPORT:
        fd, out = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        os.remove(out)
        env = dict(os.environ, NUMBA_CACHE_DIR=tempfile.mkdtemp())   # cached kernels have no typed IR (B7)
        p = subprocess.run([sys.executable, "-m", "ezgillespz.ptx_audit", "--json", out], cwd=ROOT, env=env,
                           capture_output=True, text=True, timeout=1800)
        if not os.path.exists(out):
            raise RuntimeError("ptx_audit wrote no report:\n" + p.stdout[-3000:] + p.stderr[-3000:])
        with open(out) as f:
            _REPORT.update(json.load(f))
        os.remove(out)
    return _REPORT


def _params():
    out = []
    for case, (_run, fn, _rbe) in pa.CASES.items():
        for check in ("forbidden",) + (() if fn else ("int_as_float",)) + ("typed_int_as_float",):
            why = KNOWN.get((case, check))
            marks = [pytest.mark.xfail(strict=True, reason="known on main: " + why)] if why else []
            out.append(pytest.param(case, check, marks=marks, id="%s-%s" % (case, check)))
    return out


@needs_cuda
@pytest.mark.parametrize("case,check", _params())
def test_package_kernels_ptx(case, check):
    ks = _report()[case]
    if "skipped" in ks:
        pytest.skip(ks["skipped"])
    assert "error" not in ks, ks.get("error")
    assert ks, "no kernel compiled for %s" % case
    bad = {name.rsplit(".", 1)[-1]: r[check][:4] for name, r in ks.items() if r.get(check)}
    assert not bad, bad
