"""The AMD (HIP) backend's kernels have no operation that would break GPU = CPU - the AMD twin of test_ptx.py.

Every kernel source the HIP backend builds for the reference cases (each engine kind, compact layouts, functional rate
laws) is emitted without a GPU: a capture backend records `_hip.hip_source(spec)` where HipBackend.build would compile
it (test_hip_sources_emit, runs everywhere). Where a ROCm clang is installed (amdclang++), each source is compiled with
the backend's own flags to optimised LLVM IR (device side) and AMDGPU assembly, and:
  - the IR has no rounding-changing operation: no llvm.fma / llvm.fmuladd / llvm.amdgcn.rcp / fdiv.fast call, and no
    contract / reassoc / afn / arcp / fast flag on a floating-point instruction. nnan / ninf / nsz
    are value-class facts LLVM infers (an int -> float conversion is never NaN) and change no rounding: reported, allowed;
  - every kernel keeps single-precision denormals (.amdhsa_float_denorm_mode_32 3).
The AMD ISA itself is not counted: it lowers int -> float conversion and IEEE division with v_fma internally (exact by
construction), so v_fma counts cannot show contraction; the IR can.
test_hip_ir_audit_sees_fast_math is the control: the audit must find contraction in a multiply-add compiled with
-ffast-math. EZG_HIP_PLANT=fastmath compiles the real kernels with -ffast-math too, and test_hip_ir_no_rounding_changes
must then fail (the gate's planted run).
"""
import os
import re
import shutil
import subprocess
import tempfile

import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import _backend as B


def _clang():
    root = os.environ.get("ROCM_PATH", "/opt/rocm")
    for q in (os.path.join(root, "bin", "amdclang++"), os.path.join(root, "llvm", "bin", "clang++"),
              shutil.which("amdclang++") or ""):
        if q and os.path.exists(q):
            return q
    return None


CLANG = _clang()
needs_clang = pytest.mark.skipif(CLANG is None, reason="no ROCm clang (amdclang++): the HIP IR is not produced here")
ARCH = os.environ.get("EZG_HIP_ARCH", "gfx1201")

# (model, kind, make_engine keywords): each engine kind, functional rate laws (tabulated + dmath), compact layouts
CASES = [(m, k, {}) for m in ("exmisa", "schlogl", "Motivating_example") for k in gg.ENGINES]
CASES += [("toggle2_fn", k, {}) for k in ("generated", "compact")]
CASES += [("hill3_fn", k, {}) for k in ("generated", "compact")]
CASES += [("Motivating_example", "compact", {"layout": lay}) for lay in ("sums", "scan", "slots", "core", "all")]


class _Stop(Exception):
    pass


class _Arr:
    """Host stand-in for a device array (the capture backend never launches)."""

    def __init__(self, shape, dtype, host=None):
        self.a = np.zeros(shape, dtype) if host is None else np.array(host, dtype)
        self.shape, self.dtype, self.size, self.nbytes = self.a.shape, self.a.dtype, self.a.size, self.a.nbytes

    def copy_to_host(self, *a, **k):
        return self.a.copy()

    def copy_from(self, x):
        self.a[...] = x

    copy_to_device = copy_from

    def __len__(self):
        return self.shape[0]


def _capture_backend():
    from ezgillespz._hip import HipBackend, hip_source

    class Capture(HipBackend):
        def __init__(self):
            self.arch = ARCH
            self.sources = []

        def device_name(self):
            return "capture (%s)" % ARCH

        def to_device(self, arr):
            a = np.asarray(arr)
            return _Arr(a.shape, a.dtype, host=a)

        def device_array(self, shape, dtype):
            return _Arr(shape, dtype)

        def synchronize(self):
            pass

        def memory_budget(self):
            return 8 * 2 ** 30

        def build(self, spec):
            self.sources.append(hip_source(spec)[0])
            raise _Stop()

    return Capture()


def _emit(model, kind, kw, monkeypatch):
    """The HIP source `kind` builds for `model`. Every kernel cache in the package is emptied for the call (the engines
    keep module-level _CACHE dicts beside the backend's): a kernel an earlier test compiled for the real card would
    otherwise be reused, and the capture backend would never see a build."""
    import sys
    for mod in list(sys.modules.values()):
        if getattr(mod, "__name__", "").startswith("ezgillespz") and isinstance(getattr(mod, "_CACHE", None), dict):
            monkeypatch.setattr(mod, "_CACHE", {})
    cap = _capture_backend()
    monkeypatch.setattr(B, "get_backend", lambda name="auto": None if name == "cpu" else cap)
    m = gg.load_net(model)
    tau = gg.prepare(m, 10)
    with pytest.raises(_Stop):
        gg.make_engine(m, kind, "gpu", **kw).segment(gg.tile(m.x0, 64), 7, tau)
    assert len(cap.sources) == 1
    return cap.sources[0]


def _tag(c):
    return "%s-%s%s" % (c[0], c[1], "".join("-%s=%s" % kv for kv in sorted(c[2].items())))


@pytest.mark.parametrize("case", CASES, ids=_tag)
def test_hip_sources_emit(case, monkeypatch):
    """The HIP backend writes a source for every reference case: entry kernels, no Metal address-space words left,
    contraction off by pragma; the species kernel's init functions, which return no value, are emitted void (typed
    long they fell off their end - UB in C++ - and clang made the kernel unreachable on gfx1201)."""
    src = _emit(*case, monkeypatch)
    if case[1] == "species-centred":
        assert re.search(r"static __device__ void init\d", src), "a function without return emitted non-void"
    if case[0] == "hill3_fn":
        for fn in ("dexp", "dlog", "dpow", "dtanh"):
            assert re.search(r"static __device__ double %s\(" % fn, src), "missing dmath helper %s" % fn
    assert '#pragma clang fp contract(off)' in src.splitlines()[0]
    assert 'extern "C" __global__ void' in src
    assert not re.search(r"\b(device|constant|thread)\s+[A-Za-z_]\w*\s*\*", src), "Metal address space left"
    assert "metal::" not in src and "[[" not in src


def _compile(src, flags, what):
    w = tempfile.mkdtemp(prefix="ezg_hipir_")
    try:
        p = os.path.join(w, "k.hip")
        with open(p, "w") as f:
            f.write("#include <hip/hip_runtime.h>\n" + src)
        out = os.path.join(w, "k.out")
        r = subprocess.run([CLANG, "-x", "hip", "--cuda-device-only", "--offload-arch=" + ARCH] + list(flags)
                           + (["-S", "-emit-llvm"] if what == "ir" else ["-S"]) + ["-o", out, p],
                           capture_output=True, text=True)
        assert r.returncode == 0, "amdclang++ failed:\n" + r.stderr[-3000:]
        return open(out).read()
    finally:
        shutil.rmtree(w, ignore_errors=True)


VALUE_FLAGS = ("nnan", "ninf", "nsz")


def ir_rounding_changes(ir):
    """Rounding-changing operations in optimised LLVM IR: fma-like intrinsics and fast-math flags (value-class flags left out)."""
    hits = {}
    for nm in ("llvm.fma.", "llvm.fmuladd.", "llvm.amdgcn.rcp.", "llvm.amdgcn.fdiv.fast"):
        n = len(re.findall(r"call [^\n]*@" + re.escape(nm), ir))
        if n:
            hits[nm.rstrip(".")] = n
    for m in re.finditer(r"=\s+(?:fadd|fsub|fmul|fdiv|frem|fneg|fptrunc|fpext|call)((?:\s+(?:fast|contract|afn|reassoc|arcp|nnan|ninf|nsz))+)\s", ir):
        for fl in m.group(1).split():
            if fl not in VALUE_FLAGS:
                hits[fl] = hits.get(fl, 0) + 1
    return hits


def _flags():
    from ezgillespz._hip import FLAGS
    if os.environ.get("EZG_HIP_PLANT") == "fastmath":          # the gate's planted control: this must turn red
        return [f for f in FLAGS if f not in ("-ffp-contract=off", "-fno-fast-math")] + ["-ffast-math", "-ffp-contract=fast"]
    return FLAGS


@needs_clang
@pytest.mark.parametrize("case", CASES, ids=_tag)
def test_hip_ir_no_rounding_changes(case, monkeypatch):
    src = _emit(*case, monkeypatch)
    flags = _flags()
    hits = ir_rounding_changes(_compile(src, flags, "ir"))
    assert not hits, "%s: rounding-changing IR %s" % (_tag(case), hits)
    modes = set(re.findall(r"\.amdhsa_float_denorm_mode_32\s+(\d+)", _compile(src, flags, "asm")))
    assert modes == {"3"}, "%s: float32 denormal mode %s (3 = kept)" % (_tag(case), sorted(modes))


@needs_clang
def test_hip_ir_audit_sees_fast_math():
    """Control: the audit finds contraction / fast-math when it is there, and none with the backend's flags."""
    from ezgillespz._hip import FLAGS
    src = ('extern "C" __global__ void muladd(const double* a, const double* b, double* o) '
           '{ int i = threadIdx.x; o[i] = a[i] * b[i] + o[i] / a[i]; }')
    assert not ir_rounding_changes(_compile(src, FLAGS, "ir"))
    assert ir_rounding_changes(_compile(src, ["-O3", "-ffast-math", "-ffp-contract=fast"], "ir"))


def test_hip_refusals_and_env_cpu(monkeypatch):
    """Unported engines refuse HIP cleanly, and EZG_BACKEND=cpu disables GPU discovery consistently."""
    from ezgillespz import codegen_timevar as cgt
    cap = _capture_backend()
    m = gg.load_net("exmisa")
    gg.prepare(m, 10)
    sched = cgt.Schedule([0.0, 1.0, 2.0], {0: [1.0, 2.0]})
    with pytest.raises(NotImplementedError, match="no AMD \\(HIP\\) path yet"):
        cgt.GpuEngineGT(m, sched, backend=cap)
    monkeypatch.setenv("EZG_BACKEND", "cpu")
    assert gg.gpu_available() is False
    assert gg.gpu_backend() is None
