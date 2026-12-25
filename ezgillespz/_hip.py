r"""The AMD GPU backend: the package's kernels transpiled to HIP C++, compiled by hiprtc and launched through `_hiprt`.

A third GpuBackend beside CUDA and Metal. The Metal transpiler (`_py2msl.Transpiler`) already turns the package's
Python kernels into C-like source; HIP keeps everything Metal has to drop or rewrite:
  - float64 stays float64 (Metal maps it to float32): the clock `t` is the CPU's double;
  - no `integer_clock` rewrite (Metal's integer-tick clock): the clock line is the CPU's own;
  - no table blob or scalar struct (Metal's 31-buffer limit): one kernel parameter per array, table and scalar;
  - always `-ffp-contract=off`, no fast math; IEEE single-precision division; float32 denormals kept.
The MSL text becomes HIP through a small prelude (type names, as_type, popcount / mulhi / clz) and a few rewrites of
address-space words; the entry kernels are written here, as the Metal backend writes its own. So GPU = CPU walker for
walker holds on AMD as on CUDA (tests/test_gpu.py's exact bar), and tests/test_hip_ir.py audits the compiled IR.

    be = ezgillespz._backend.get_backend("hip")                 # or EZG_BACKEND=hip for device="gpu"
    eng = ezgillespz.make_engine(model, "compact", backend=be)

Supported: the species-centred, compact, generated and reaction-centred engines (the KernelSpec engines; they take
their generic, CUDA-shaped host path here, since `name` is "hip"), the RDME warp engine (rdme/_hip_rdme.py) and the
network-free engines (nf/_hip_nf.py: LazyGpuEngine, gstore, din, trace), whose Metal kernels `_hip_msl` converts. Engines with other host paths (the
one-lane RDME engine, cloning, growth, SBML events) refuse this backend for now (`_backend.refuse_hip`).
Requirements: Linux, ROCm with libhiprtc.so and libamdhip64.so (found under $ROCM_PATH/lib or /opt/rocm/lib).
Tested on gfx1201 (RDNA4, wave32).

Environment: EZG_HIP_ARCH (offload target; default the device's own, from rocminfo), EZG_HIP_RESIDENT_MB /
EZG_HIP_RESIDENT_MIN (walkers kept in flight per launch, see resident_walkers).
"""
import ast
import os
import re

import numpy as np

from . import _backend as B
from . import _hiprt
from ._backend import GpuArray, GpuBackend, GpuKernelPair, GpuKernelSpec, KernelSpec, _fn_name

FLAGS = ["-O3", "-ffp-contract=off", "-fno-fast-math", "-Wno-parentheses-equality"]

_CTYPE = {np.dtype("uint64"): "ulong", np.dtype("int64"): "long", np.dtype("int32"): "int", np.dtype("uint32"): "uint",
          np.dtype("float32"): "float", np.dtype("float64"): "double", np.dtype("bool"): "bool",
          np.dtype("uint8"): "uchar", np.dtype("int8"): "char", np.dtype("uint16"): "ushort", np.dtype("int16"): "short"}
_NP = {v: k for k, v in _CTYPE.items()}


def ctype_of(dt):
    t = _CTYPE.get(np.dtype(dt))
    if t is None:
        raise TypeError("no HIP type for dtype %r" % (dt,))
    return t


PRELUDE = r"""
#define ulong unsigned long long
#define uint unsigned int
#define uchar unsigned char
#define ushort unsigned short
#ifndef INFINITY
#define INFINITY __builtin_huge_val()
#endif
#ifndef NAN
#define NAN __builtin_nan("")
#endif
struct Ret_f64_frexp { double f0; long f1; };
__device__ __forceinline__ Ret_f64_frexp f64_frexp(double x) { int e = 0; double m = frexp(x, &e); return Ret_f64_frexp{m, (long)e}; }
template <class T, class S> __device__ __forceinline__ T as_type(S s) { return __builtin_bit_cast(T, s); }
template <class T> __device__ __forceinline__ T select(T a, T b, bool c) { return c ? b : a; }
__device__ __forceinline__ int popcount(ulong x) { return __popcll(x); }
__device__ __forceinline__ ulong mulhi(ulong a, ulong b) { return __umul64hi(a, b); }
__device__ __forceinline__ int clz(ulong x) { return x ? __clzll((long long)x) : 64; }
__device__ __forceinline__ int ctz(ulong x) { return x ? __ffsll((long long)x) - 1 : 64; }
"""


def msl_to_hip(text):
    """The transpiler's MSL text as HIP C++: address-space words dropped, program-scope constants on the device,
    static functions as device functions, metal:: names as HIP's own."""
    t = text
    t = re.sub(r"(?m)^constant ", "__device__ const ", t)
    t = re.sub(r"\bconst device\b", "const", t)
    t = re.sub(r"\bconstant\s+(?=[A-Za-z_][A-Za-z0-9_ ]*\*)", "const ", t)     # a `constant T*` parameter
    t = re.sub(r"\bdevice\s+(?=[A-Za-z_][A-Za-z0-9_ ]*\*)", "", t)             # a `device T*` parameter / local
    t = re.sub(r"\bthread\s+(?=[A-Za-z_])", "", t)
    t = re.sub(r"(?m)^static (?!__device__)", "static __device__ ", t)
    t = t.replace("metal::", "")
    t = t.replace("#include <metal_stdlib>", "").replace("using namespace metal;", "")
    return t


# ------------------------------------------------------------------------------------------------- arrays
class HipArray(GpuArray):
    """A device buffer with the members the engines use (numba-cuda's DeviceNDArray names)."""

    def __init__(self, rt, shape, dtype, host=None):
        shape = (int(shape),) if np.isscalar(shape) else tuple(int(v) for v in shape)
        self.rt, self.shape, self.dtype = rt, shape, np.dtype(dtype)
        self.size = int(np.prod(shape)) if shape else 1
        self.nbytes = self.size * self.dtype.itemsize
        self.buf = rt.empty(shape, self.dtype) if host is None else rt.to_device(np.ascontiguousarray(host, self.dtype))

    @property
    def ndim(self):
        return len(self.shape)

    def __len__(self):
        return self.shape[0]

    def copy_to_host(self, ary=None, stream=0):
        out = self.buf.get()
        if ary is not None:
            ary[...] = out
            return ary
        return out

    def copy_from(self, arr):
        a = np.ascontiguousarray(arr, self.dtype)
        if a.nbytes != self.nbytes:
            raise ValueError("copy_from: %d bytes into a %d-byte buffer" % (a.nbytes, self.nbytes))
        if a.nbytes:
            import ctypes as C
            self.rt._ck(self.rt.hip.hipMemcpyHtoD(self.buf.ptr, a.ctypes.data_as(C.c_void_p), C.c_size_t(a.nbytes)),
                        "hipMemcpyHtoD")

    copy_to_device = copy_from

    def __del__(self):
        try:
            self.buf.free()
        except Exception:
            pass


# ------------------------------------------------------------------------------------------------- backend
class HipBackend(GpuBackend):
    """AMD GPUs through ROCm: the kernels transpiled to HIP C++, compiled by hiprtc, launched by the module API."""

    name = "hip"
    _rt = None

    def __init__(self):
        if HipBackend._rt is None:
            HipBackend._rt = _hiprt.Runtime()
        self.rt = HipBackend._rt
        self.arch = os.environ.get("EZG_HIP_ARCH", "") or _device_arch()

    @staticmethod
    def is_available() -> bool:
        try:
            if HipBackend._rt is None:
                HipBackend._rt = _hiprt.Runtime()
            return True
        except Exception:
            return False

    def device_name(self):
        return "%s (%s)" % (self.rt.name, self.arch)

    def to_device(self, arr):
        a = np.ascontiguousarray(arr)
        return HipArray(self.rt, a.shape, a.dtype, host=a)

    def device_array(self, shape, dtype):
        return HipArray(self.rt, shape, dtype)

    def synchronize(self):
        self.rt.sync()

    def device_function(self, fn):
        from ._metal import MetalDevFn          # the transpiler's marker for "a device function"
        return MetalDevFn(fn)

    def device_function_type(self):
        from ._metal import MetalDevFn
        return MetalDevFn

    def memory_budget(self):
        try:
            return int(0.5 * self.rt.mem_info()[0])
        except Exception:
            return 2 * 2 ** 30

    def finish_spec(self, spec: KernelSpec) -> KernelSpec:
        """Types for the transpiler, keeping float64 (MetalBackend.finish_spec without its float32 demotion)."""
        state_arrays = {}
        elem = {nm: ctype_of(dt) for nm, (dt, _ln) in spec.arrays.items()}
        for nm, arr in spec.tables:
            a = np.asarray(arr)
            elem[nm] = ctype_of(a.dtype)
            if a.ndim > 1:
                state_arrays[nm] = a.shape[1]
        declared = dict(spec.scalars)
        declared.setdefault(spec.nwalkers, np.int64)
        scalars = {nm: ctype_of(dt) for nm, dt in declared.items()}
        marker = self.device_function_type()
        closure = {"math": __import__("math")}
        seen, queue = set(), [spec.fn]
        while queue:
            fn = queue.pop()
            code = getattr(fn.fn, "__code__", None)
            names = code.co_freevars if code is not None else ()
            for var, cell in zip(names, getattr(fn.fn, "__closure__", None) or ()):
                try:
                    v = cell.cell_contents
                except ValueError:
                    continue
                if not isinstance(v, marker) or not getattr(v, "__name__", None):
                    continue
                closure.setdefault(var, v)
                closure.setdefault(v.__name__, v)
                if v.__name__.startswith("_"):
                    closure.setdefault(v.__name__.lstrip("_"), v)
                if id(v) not in seen:
                    seen.add(id(v))
                    queue.append(v)
        closure.update(spec.constants)
        closure.update({"U": np.uint64, "I64": np.int64, "F": np.float32, "T": np.float64})
        for nm, (_dt, ln) in spec.arrays.items():
            state_arrays.setdefault(nm, ln)
        spec.backend_state = {"elem": elem, "scalars": scalars, "arrays": state_arrays,
                              "tables": dict(spec.tables), "closure": closure,
                              "module_globals": spec.module_globals,
                              "fixed_scalars": dict(getattr(spec, "fixed_scalars", {}) or {})}
        return spec

    def build(self, spec: GpuKernelSpec) -> GpuKernelPair:
        key = ("hip", self.arch) + self._cache_key(spec, values=True)
        pair = B._CACHE.get(key)
        if pair is None:
            src, kinit, kwalk = hip_source(spec)
            pair = _HipPair(self, src, kinit, kwalk, spec)
            B._CACHE[key] = pair
        return pair


def _device_arch():
    """The device's offload target (gfx...). hipGetDeviceProperties' struct layout moves between ROCm releases, so
    ask rocminfo (it ships with ROCm) once."""
    import subprocess
    try:
        out = subprocess.run(["rocminfo"], capture_output=True, text=True, timeout=60).stdout
    except Exception as e:
        raise _hiprt.HipError("cannot run rocminfo to find the GPU's target (%s); set EZG_HIP_ARCH, e.g. gfx1201" % e)
    m = re.search(r"^\s+Name:\s+(gfx[0-9a-f]+)", out, re.M)
    if m is None:
        raise _hiprt.HipError("rocminfo names no gfx target; set EZG_HIP_ARCH, e.g. gfx1201")
    return m.group(1)


# ------------------------------------------------------------------------------------------------- source
def hip_source(spec: GpuKernelSpec):
    """Both kernels of `spec` as one HIP C++ source; (source, init entry, walk entry), each entry
    (name, [(param, kind, ctype)]). Pure Python: runs without a GPU (tests/test_hip_ir.py emits every kernel)."""
    from ._py2msl import Transpiler, function_ast

    init, walk = spec.init, spec.walk
    ks = [k for k in (init, walk) if k is not None]

    def merge(field):
        out = {}
        for k in ks:
            out.update(k.backend_state[field])
        return out

    scalars, arrays, elem = merge("scalars"), merge("arrays"), merge("elem")
    tables, closure, gbl = merge("tables"), merge("closure"), merge("module_globals")

    tp = Transpiler(gbl, closure, native={"popc": ("popcount", "int"), "mulhi": ("mulhi", "ulong"),
                                          "clz64": ("clz", "int"), "ctz": ("ctz", "int"),
                                          "_i32": ("int", "int")},
                    float_type="double", agx_opts=frozenset())
    tp._arrays = dict(elem)
    tp._const_ptrs = set(tables)
    tp._const_qual = "const"
    tp._index32 = False
    tp._fixed_scalars = {}
    tp._hoisted_by_fn = {}

    def ptypes(k):
        d = {}
        for nm in k.params():
            if nm in k.subs:
                src = k.subs[nm]
                d[nm] = elem[src] if src is not None else "int"
            elif nm in elem:
                d[nm] = elem[nm]
            elif nm in scalars:
                d[nm] = scalars[nm]
            else:
                raise KeyError("kernel parameter %r has no type" % nm)
        return d

    texts, live, asts = [], {}, {}
    for k in ks:
        a = tp._prune_ast(function_ast(k.fn.fn))
        refs = {n.id for st in a.body for n in ast.walk(st) if isinstance(n, ast.Name)}
        a.args.args = [x for x in a.args.args if x.arg in refs]
        live[k.entry_name] = [x.arg for x in a.args.args]
        asts[k.entry_name] = a
    tp._fn_params = {_fn_name(k.fn): live[k.entry_name] for k in ks}
    for k in ks:
        a = asts[k.entry_name]
        pt = {nm: ptypes(k)[nm] for nm in live[k.entry_name]}
        texts.append(tp._emit_static_fn(a, pt, tp._infer_fn(a, pt), name=_fn_name(k.fn),
                                        array_params={nm: pt[nm] for nm in pt if nm in tp._arrays}))

    def entry(k):
        fn_nm = _fn_name(k.fn)
        lp = live[k.entry_name]
        drops = tp._fn_drop_args.get(fn_nm, set())
        need = set(lp) & set(k.arrays)
        for nm in lp:
            if nm in k.subs and k.subs[nm] is not None:
                need.add(k.subs[nm])
        for _op, arr, _f in k.writeback:
            need.add(arr)
        if k.skip_if_negative:
            need.add(k.skip_if_negative)
        sig = [(nm, "array", elem[nm]) for nm in k.array_order() if nm in need]
        sig += [(nm, "table", elem[nm]) for nm in lp if nm in tables]
        need_s = {k.nwalkers}
        for pos, nm in enumerate(lp):
            if pos in drops:
                continue
            if nm in scalars:
                need_s.add(nm)
            if nm in tp._arrays:
                ln = arrays.get(nm, 1)
                if isinstance(ln, str) and ln in scalars:
                    need_s.add(ln)
        sig += [(nm, "scalar", scalars[nm]) for nm in scalars if nm in need_s]
        params = [("const %s* __restrict__ %s" if kind == "table" else "%s* %s" if kind == "array" else "%s %s")
                  % (ct, nm) for nm, kind, ct in sig]
        # grid-stride over walkers: the launch may cap the grid (resident walkers, _HipPair._launch); each walker
        # still runs the same code on the same data, so results are bit-identical to one thread per walker
        body = ["    const long _stride = (long)gridDim.x * (long)blockDim.x;",
                "    for (long gid = (long)blockIdx.x * (long)blockDim.x + (long)threadIdx.x; gid < (long)%s; gid += _stride) {"
                % k.nwalkers]
        if k.skip_if_negative:
            body.append("    if (%s[gid] < 0) continue;" % k.skip_if_negative)
        args = []
        for pos, nm in enumerate(lp):
            if pos in drops:
                continue
            if nm in k.subs:
                src = k.subs[nm]
                args.append("(int)gid" if src is None else "%s[gid]" % src)
            elif nm in tp._arrays:
                ln = arrays.get(nm, 1)
                ln = 1 if ln is None else ln
                args += [nm, "(long)%s" % ln]
            else:
                args.append(nm)
        call = "%s(%s)" % (fn_nm, ", ".join(args))
        if k.ret == "scalar":
            body.append("    %s[gid] = %s;" % (k.writeback[0][1], call))
        elif k.writeback:
            body.append("    %s _r = %s;" % (tp._fn_ret[fn_nm], call))
            for op, arr, field in k.writeback:
                v = "_r.f%d" % field
                body.append({"set": "    {a}[gid] = {v};", "add": "    {a}[gid] += {v};",
                             "max": "    if ({v} > {a}[gid]) {a}[gid] = {v};",
                             "add_or_set": "    if ({v} < 0) {a}[gid] = {v}; else {a}[gid] += {v};"}[op]
                            .format(a=arr, v=v))
        else:
            body.append("    %s;" % call)
        body.append("    }")
        text = ('extern "C" __global__ void %s(\n    %s)\n{\n%s\n}\n'
                % (k.entry_name, ",\n    ".join(params), "\n".join(body)))
        return text, (k.entry_name, sig)

    e_init = entry(init) if init is not None else None
    e_walk = entry(walk)
    msl = ("".join(tp.const_array_defs()) + "".join(tp._struct_defs) + "".join(tp._emitted_fns) + "".join(texts))
    src = ("#pragma clang fp contract(off)\n" + PRELUDE + msl_to_hip(msl)
           + (e_init[0] if e_init else "") + e_walk[0])
    return src, (e_init[1] if e_init else None), e_walk[1]


# ------------------------------------------------------------------------------------------------- launch
STATS = {"launches": 0, "capped": 0}          # capped: launches whose grid was smaller than one thread per walker


def resident_walkers(bytes_per_walker, n, tpb):
    """How many walkers to keep in flight per launch. With one thread per walker, large ensembles outgrow the card's
    caches and throughput falls (RX 9070 XT: 1.3-2.9x slower at 64k walkers than in 16k slices), so the launch caps the
    grid and the entry kernels stride: at least EZG_HIP_RESIDENT_MIN walkers (16,384), more while their per-walker state
    fits EZG_HIP_RESIDENT_MB (16), never more than n; a multiple of tpb. EZG_HIP_RESIDENT_MB=0: no cap. Results do not
    depend on it (each walker runs the same code on the same data)."""
    mb = float(os.environ.get("EZG_HIP_RESIDENT_MB", "16"))
    lo = int(os.environ.get("EZG_HIP_RESIDENT_MIN", "16384"))
    if mb <= 0 or bytes_per_walker <= 0:
        return n
    r = max(lo, int(mb * 2 ** 20 / bytes_per_walker))
    return max(tpb, min(n, -(-r // tpb) * tpb))


class _HipPair(GpuKernelPair):
    def __init__(self, be, src, kinit, kwalk, spec):
        self.be, self.src = be, src
        self.nwalkers = spec.walk.nwalkers
        self.module = be.rt.compile(src, ["--offload-arch=" + be.arch] + FLAGS, name="ezg_%s.hip" % kwalk[0])
        self.k_init = (self.module.function(kinit[0]), kinit[1]) if kinit else None
        self.k_walk = (self.module.function(kwalk[0]), kwalk[1])
        self.tables = {}
        for k in (spec.init, spec.walk):
            if k is not None:
                for nm, a in k.tables:
                    if nm not in self.tables:
                        a = np.ascontiguousarray(a)
                        self.tables[nm] = be.to_device(a if a.size else np.zeros(1, a.dtype))

    def _launch(self, ks, blocks, tpb, arrays, scalars):
        fn, sig = ks
        args = []
        for nm, kind, ct in sig:
            if kind == "array":
                args.append(arrays[nm].buf)
            elif kind == "table":
                args.append(self.tables[nm].buf)
            else:
                args.append(_NP[ct].type(scalars[nm]))
        n = int(scalars.get(self.nwalkers, blocks * tpb))
        per = sum(arrays[nm].nbytes for nm, kind, _ in sig
                  if kind == "array" and len(arrays[nm].shape) and arrays[nm].shape[0] == n) / max(n, 1)
        cap = resident_walkers(per, n, int(tpb))
        grid = int(min(blocks, -(-cap // int(tpb))))
        STATS["launches"] += 1
        STATS["capped"] += grid < -(-n // int(tpb))
        if grid > 0:
            self.be.rt.launch(fn, (grid,), (int(tpb),), args)

    def launch_init(self, blocks, tpb, arrays, scalars):
        if self.k_init is not None:
            self._launch(self.k_init, blocks, tpb, arrays, scalars)

    def launch_walk(self, blocks, tpb, arrays, scalars, repeat: int = 1):
        for _ in range(int(repeat)):
            self._launch(self.k_walk, blocks, tpb, arrays, scalars)
