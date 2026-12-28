"""The GPU backend abstraction: one interface, two implementations (CUDA and Metal).

Each kernel in this package exists once, as Python (species_kernel.build3, compact_kernel.build5,
codegen_kernel.walker_source).  The CPU engines hand that Python to Numba; the GPU engines describe the same
kernels to a backend through a KernelSpec and the backend turns the description into something launchable:

    CudaBackend   wraps the kernels in @cuda.jit device and entry functions, one device array per argument.
    MetalBackend  transpiles them to Metal Shading Language (_py2msl) and packs the read-only tables and the
                  per-launch scalars into two buffers, because MSL allows 31 buffer bindings per kernel and
                  these kernels take more arguments than that.

Both return a GpuKernelPair whose launch_* methods take the per-walker arrays and the per-launch scalars, so the
engine classes contain no backend-specific code.  A third backend means one more GpuBackend.
"""

from __future__ import annotations

import abc
import ast
import hashlib
import os
import struct

import numpy as np

# ---------------------------------------------------------------------------------------------- the spec


class KernelSpec:
    """One GPU kernel (an "init" or a "walk"), described without reference to any backend.

    fn         the Python device function; its own parameter list gives the argument order.
    scalars    {name: numpy dtype} — the parameters that are per-launch scalars.
    tables     [(name, array)] — the read-only tables the function reads.
    arrays     {name: (numpy dtype, row length or an MSL expression)} — the per-walker device arrays the entry
               binds; a 2-D array reaches fn as (pointer, row stride).  An expression-valued stride is for a
               layout whose stride is only known per run — the transposed one, where it is the walker count.
    subs       {parameter: array name or None} — parameters the entry fills per thread; None is the thread's
               own index.  ``{"i": None, "s": "S"}`` = the walker's index, and its element of S.
    writeback  [(op, array, field)] — writes of the returned tuple: op is "set", "add", "max", or "add_or_set"
               (a negative value is a flag to store as it is, anything else is added).
    constants  {name: value} — extra constants the kernel body reads (Metal inlines them).
    nwalkers   name of the scalar holding the walker count (Metal reads it; CUDA reads an array's shape).
    """

    __slots__ = ("name", "entry_name", "fn", "scalars", "tables", "arrays", "subs", "writeback",
                 "constants", "fixed_scalars", "nwalkers", "module_globals", "backend_state", "ret",
                 "skip_if_negative", "nofma")

    def __init__(self, name, fn, scalars, tables, arrays, subs=None, writeback=(), constants=None,
                 fixed_scalars=None, nwalkers="nwalkers", module_globals=None, ret="tuple",
                 skip_if_negative=None, nofma=False):
        self.name = name
        self.entry_name = name
        self.fn = fn
        self.scalars = dict(scalars)
        self.tables = list(tables)
        self.arrays = dict(arrays)
        self.subs = dict(subs or {})
        self.writeback = list(writeback)
        self.constants = dict(constants or {})
        self.fixed_scalars = dict(fixed_scalars or {})
        self.nwalkers = nwalkers
        self.module_globals = module_globals or {}
        self.ret = ret                           # "tuple" (MSL struct) or "scalar"
        self.skip_if_negative = skip_if_negative # a flagged walker is left alone
        self.nofma = bool(nofma)                 # floating point that must round as on the CPU (functional rate laws):
                                                 # CUDA compiles the kernel without LTO and FMA (_cuda.kernel_nofma)
        self.backend_state = {}                 # filled in by the backend

    def params(self):
        """The device function's parameter names, in order."""
        code = self.fn.fn.__code__ if hasattr(self.fn, "fn") else self.fn.__code__
        return list(code.co_varnames[:code.co_argcount])

    def array_order(self):
        """Per-walker arrays, in the order the entry takes them."""
        return list(self.arrays)

    def guard_array(self):
        """The array whose leading dimension is the number of walkers (CUDA's bounds check).

        A transposed array's row length is the walker count, so its leading dimension is the capacity
        instead — the first such array cannot be the guard.
        """
        for nm, (_dt, ln) in self.arrays.items():
            if ln != "nwalkers":
                return nm
        return next(iter(self.arrays))


class GpuKernelSpec:
    """The two kernels of one engine (init and walk) plus a cache key."""

    __slots__ = ("key", "init", "walk", "index32")

    def __init__(self, key, init: KernelSpec, walk: KernelSpec, index32: bool = False):
        self.key, self.init, self.walk, self.index32 = key, init, walk, bool(index32)


# ------------------------------------------------------------------------------------------- the interface


class GpuArray(abc.ABC):
    """An array in GPU-visible memory.

    MetalArray implements this; numba-cuda's DeviceNDArray satisfies it structurally (CUDA owns the type, so it
    cannot inherit here), and the engines only ever use the members below.
    """

    shape = ()
    dtype = None

    @abc.abstractmethod
    def copy_to_host(self) -> np.ndarray:
        ...

    @abc.abstractmethod
    def copy_from(self, arr: np.ndarray):
        ...


class GpuKernelPair(abc.ABC):
    """The two kernels of an engine, launched through one backend-specific call."""

    @abc.abstractmethod
    def launch_init(self, blocks, tpb, arrays: dict, scalars: dict):
        ...

    @abc.abstractmethod
    def launch_walk(self, blocks, tpb, arrays: dict, scalars: dict):
        ...


class GpuBackend(abc.ABC):
    """Everything the engines need from a GPU."""

    name = "?"

    @staticmethod
    @abc.abstractmethod
    def is_available() -> bool:
        ...

    @abc.abstractmethod
    def device_name(self) -> str:
        ...

    @abc.abstractmethod
    def to_device(self, arr: np.ndarray) -> GpuArray:
        ...

    @abc.abstractmethod
    def device_array(self, shape, dtype) -> GpuArray:
        ...

    @abc.abstractmethod
    def synchronize(self):
        ...

    @abc.abstractmethod
    def device_function(self, fn):
        """Mark a Python function as a device function — the `jit` argument of build3/build5."""

    @abc.abstractmethod
    def device_function_type(self):
        """The marker class device_function() returns, or None if the backend has none."""

    @abc.abstractmethod
    def finish_spec(self, spec: KernelSpec) -> KernelSpec:
        """Fill in whatever this backend needs beyond the shared description."""

    @abc.abstractmethod
    def build(self, spec: GpuKernelSpec) -> GpuKernelPair:
        ...

    @abc.abstractmethod
    def memory_budget(self) -> int:
        ...

    @staticmethod
    def _cache_key(spec: GpuKernelSpec, values=True):
        """The engine's own cache key, the device functions it names, and a digest of everything the compiled code
        bakes in: generated source, the literals of the environment it was executed in (a generated kernel's rate
        constants), scalar constants, per-walker array types and the tables' names and types. values=True also hashes
        the table contents, for a backend whose compiled object holds the tables (Metal packs them into its buffer);
        CUDA keeps tables per engine instead (CudaBackend.build), so one compiled kernel serves every parameter set of
        a structure."""
        return (spec.key,
                _fn_name(spec.init.fn) if spec.init else None,
                _fn_name(spec.walk.fn),
                _spec_digest(spec, values))

    def __repr__(self):
        return "<%s %s>" % (type(self).__name__, self.device_name())

    def integer_intrinsics(self):
        """Optional native (popcount64, unsigned-mul-high64) device functions.

        Kernels retain portable exact fallbacks for CPU, Metal and CUDA simulation.
        """
        return None, None

    def clz_intrinsic(self):
        """Optional native count-leading-zeros device function."""
        return None


_CACHE = {}


def _hash_value(h, nm, v):
    if isinstance(v, (bool, int, float, str, np.generic)):
        h.update(("%s=%r|" % (nm, v)).encode())
    elif isinstance(v, np.ndarray):                    # a global array is baked into the code (CUDA constant memory)
        a = np.ascontiguousarray(v)
        h.update(("%s|%s|%s|" % (nm, a.dtype.str, a.shape)).encode())
        h.update(a.tobytes())


def _spec_digest(spec: GpuKernelSpec, values=True) -> str:
    """A digest of the tables, array widths, scalar types and constants of both kernels of a spec."""
    h = hashlib.blake2b(digest_size=20)
    for k in (spec.init, spec.walk):
        if k is None:
            h.update(b"-|")
            continue
        h.update(_fn_name(k.fn).encode() + b"|")
        raw = getattr(k.fn, "py_func", None) or getattr(k.fn, "fn", None) or k.fn
        src = getattr(raw, "__ezg_src__", None)
        if src:
            h.update(src.encode())
        env = getattr(raw, "__ezg_env__", None) or {}
        for nm in sorted(env):                          # literals of generated source (rate constants)
            _hash_value(h, "env:" + nm, env[nm])
        for nm, a in k.tables:
            a = np.asarray(a)
            if values:
                a = np.ascontiguousarray(a)
                h.update(("%s|%s|%s|" % (nm, a.dtype.str, a.shape)).encode())
                h.update(a.tobytes())
            else:
                h.update(("%s|%s|%d|" % (nm, a.dtype.str, a.ndim)).encode())
        for nm in sorted(k.constants):
            _hash_value(h, nm, k.constants[nm])
        for nm in sorted(k.scalars):                    # per-launch scalar types (the entry's signature)
            h.update(("%s:%s|" % (nm, np.dtype(k.scalars[nm]).str)).encode())
        for nm, (dt, ln) in k.arrays.items():
            # CUDA's entry source uses a row length only to tell item-major arrays ("nwalkers") from walker-major ones
            ln = ln if values else ("nwalkers" if ln == "nwalkers" else "rows")
            h.update(("%s:%s:%s|" % (nm, np.dtype(dt).str, ln)).encode())
        h.update(repr(sorted(k.fixed_scalars.items(), key=lambda kv: kv[0])).encode())
    return h.hexdigest()


def _indent(text: str, prefix: str) -> str:
    """Indent every line, including the first (the body of an `if` needs one more level)."""
    return "\n".join(prefix + l if l.strip() else l for l in text.splitlines())


def _fn_name(fn) -> str:
    """The device function's Python name, whether it is wrapped by numba-cuda or not."""
    return getattr(fn, "fn", fn).__name__


def entry_params(spec: KernelSpec):
    """The entry kernel's parameter names, in the order `entry_source` takes them.

    The device function's own order, with each `subs` parameter replaced by the array it reads (the
    walker's own index takes no parameter) and any writeback-only array inserted after its source.
    The launch builds its call from this same list, so the two cannot drift apart.
    """
    params, seen = [], set()
    for p in spec.params():
        if p in spec.subs:
            src = spec.subs[p]
            if src is None:                          # the walker's own index
                continue
            params.append(src)
            seen.add(src)
            for _op, arr, _f in spec.writeback:      # writeback-only arrays follow the source
                if arr not in seen and arr not in spec.subs.values():
                    params.append(arr)
                    seen.add(arr)
        else:
            params.append(p)
    return params


def _entry_kinds(spec: KernelSpec):
    """`entry_params` with each name classified as the array, scalar or table that supplies it."""
    arrays, scalars = set(spec.arrays), set(spec.scalars)
    return [(nm, "array" if nm in arrays else "scalar" if nm in scalars else "table")
            for nm in entry_params(spec)]


# ----------------------------------------------------------------------------------------------- CUDA


class CudaBackend(GpuBackend):
    """Numba CUDA: @cuda.jit device functions and entry kernels, one device array per argument."""

    name = "cuda"

    def __init__(self):
        from ._cuda import cuda
        self.cuda = cuda

    @staticmethod
    def is_available() -> bool:
        try:
            from ._cuda import CUDA_IMPORT_ERROR, cuda
            return CUDA_IMPORT_ERROR is None and bool(cuda.is_available())
        except Exception:
            return False

    def device_name(self) -> str:
        try:
            return self.cuda.get_current_device().name.decode()
        except Exception:
            return "CUDA device"

    def to_device(self, arr):
        return self.cuda.to_device(np.ascontiguousarray(arr))

    def device_array(self, shape, dtype):
        return self.cuda.device_array(shape, dtype)

    def synchronize(self):
        self.cuda.synchronize()

    def device_function(self, fn):
        return self.cuda.jit(device=True)(fn)

    def device_function_type(self):
        return None                      # Numba compiles the call sites it generates itself

    def integer_intrinsics(self):
        """(popcount, high product) as libdevice device functions, or (None, None) for the portable helpers."""
        ops = self._native_ops()
        return ops["popc"], ops["mulhi"]

    def clz_intrinsic(self):
        return self._native_ops()["clz"]

    def _native_ops(self):
        """libdevice popcll / umul64hi / clzll, used only after they have reproduced exact integer answers on the
        device (edge cases and random inputs), as cpu_intrinsics does on the CPU; any failure, a missing libdevice,
        or Numba's CUDA simulator (which does not execute libdevice) leaves the portable helpers in place."""
        ops = getattr(self, "_native", None)
        if ops is None:
            ops = {"popc": None, "mulhi": None, "clz": None}
            simulated = False
            try:
                from numba import config
                simulated = bool(config.ENABLE_CUDASIM)
            except Exception:
                pass
            from ._cuda import cuda_popc64, cuda_umul64hi, cuda_clz64
            if not simulated and cuda_popc64 is not None:
                try:
                    cand = {"popc": self.cuda.jit(device=True)(cuda_popc64),
                            "mulhi": self.cuda.jit(device=True)(cuda_umul64hi),
                            "clz": self.cuda.jit(device=True)(cuda_clz64)}
                    if self._natives_agree(cand):
                        ops = cand
                except Exception:
                    pass
            self._native = ops
        return ops

    def _natives_agree(self, cand):
        src = ("def _ezg_check(a, b, op, om, oc):\n"
               "    i = cuda.grid(1)\n"
               "    if i < a.shape[0]:\n"
               "        op[i] = np.uint64(popc(a[i]))\n"
               "        om[i] = np.uint64(mulhi(a[i], b[i]))\n"
               "        oc[i] = np.uint64(clz(a[i]))\n")
        env = {"cuda": self.cuda, "np": np, "popc": cand["popc"], "mulhi": cand["mulhi"], "clz": cand["clz"]}
        exec(compile(src, "<ezgillespz intrinsic check>", "exec"), env)
        k = self.cuda.jit(env["_ezg_check"])
        edge = np.array([0, 1, 2, 3, (1 << 32) - 1, 1 << 32, (1 << 32) + 1, (1 << 63) - 1, 1 << 63, (1 << 64) - 1],
                        dtype=np.uint64)
        rng = np.random.default_rng(12345)
        rnd = rng.integers(0, np.iinfo(np.uint64).max, 2000, dtype=np.uint64, endpoint=True)
        rnd >>= rng.integers(0, 64, 2000).astype(np.uint64)
        a = np.concatenate([np.repeat(edge, len(edge)), rnd])
        b = np.concatenate([np.tile(edge, len(edge)), rnd[::-1].copy()])
        n = len(a)
        da, db = self.cuda.to_device(a), self.cuda.to_device(b)
        op, om, oc = (self.cuda.device_array(n, np.uint64) for _ in range(3))
        k[(n + 127) // 128, 128](da, db, op, om, oc)
        self.cuda.synchronize()
        p, mh, cz = op.copy_to_host(), om.copy_to_host(), oc.copy_to_host()
        for x, y, pv, mv, cv in zip(a.tolist(), b.tolist(), p.tolist(), mh.tolist(), cz.tolist()):
            if pv != bin(x).count("1") or mv != (x * y) >> 64 or cv != 64 - x.bit_length():
                return False
        return True

    def finish_spec(self, spec):
        return spec

    def memory_budget(self):
        try:
            return 0.5 * self.cuda.current_context().get_memory_info()[0]
        except Exception:
            return 2 * 2 ** 30

    def entry_source(self, spec: KernelSpec) -> str:
        """The @cuda.jit wrapper for one kernel, written from the spec.  Executed to compile it."""
        call_args = []
        for p in spec.params():
            if p in spec.subs:
                src = spec.subs[p]
                call_args.append("i" if src is None else "%s[i]" % src)
            else:
                call_args.append(p)
        kernel_params = entry_params(spec)
        fn_name = _fn_name(spec.fn)
        if spec.ret == "scalar":
            op, arr, _f = spec.writeback[0]
            body = "    %s[i] = %s(%s)" % (arr, fn_name, ", ".join(call_args))
        elif spec.writeback:
            fields = ["f%d" % f for _op, _a, f in spec.writeback]
            body = "    %s = %s(%s)" % (", ".join(fields), fn_name, ", ".join(call_args))
            for (op, arr, _f), v in zip(spec.writeback, fields):
                if op == "set":
                    body += "\n    %s[i] = %s" % (arr, v)
                elif op == "add":
                    body += "\n    %s[i] += %s" % (arr, v)
                elif op == "max":
                    body += "\n    if %s > %s[i]: %s[i] = %s" % (v, arr, arr, v)
                elif op == "add_or_set":            # a negative value is a flag, not a count
                    body += "\n    if %s < 0: %s[i] = %s" % (v, arr, v)
                    body += "\n    else: %s[i] += %s" % (arr, v)

        else:
            body = "    %s(%s)" % (fn_name, ", ".join(call_args))
        skip = ("    if {a}[i] < 0:\n        return\n").format(a=spec.skip_if_negative) \
            if spec.skip_if_negative else ""
        return ("def {name}({params}):\n"
                "    i = cuda.grid(1)\n"
                "    if i < {guard}.shape[0]:\n"
                "{skip}{body}\n").format(name=spec.entry_name, params=", ".join(kernel_params),
                                         guard=spec.guard_array(), body=_indent(body, "    "),
                                         skip=(_indent(skip, "    ") + "\n") if skip else "")   # _indent drops the newline

    def _entry(self, spec: KernelSpec):
        source = self.entry_source(spec)
        env = {"cuda": self.cuda, _fn_name(spec.fn): spec.fn, "np": np}
        exec(compile(source, "<ezgillespz %s>" % spec.entry_name, "exec"), env)
        kernel = self.cuda.jit(env[spec.entry_name])
        if spec.nofma:
            from ._cuda import kernel_nofma
            kernel = kernel_nofma(kernel)
        return kernel

    def build(self, spec: GpuKernelSpec) -> GpuKernelPair:
        key = ("cuda",) + self._cache_key(spec, values=False)
        code = _CACHE.get(key)
        if code is None:
            code = (self._entry(spec.init) if spec.init else None, self._entry(spec.walk),
                    _entry_kinds(spec.init) if spec.init else [], _entry_kinds(spec.walk),
                    {n: t for k in (spec.init, spec.walk) if k is not None for n, t in k.scalars.items()})
            _CACHE[key] = code
        tables = {}
        host_tables = {}
        for k in (spec.init, spec.walk):
            if k is not None:
                for n, a in k.tables:
                    tables[n] = self.to_device(a)
                    host_tables[n] = a
        return _CudaPair(code[0], code[1], tables, code[2], code[3], code[4],
                         host_tables=host_tables, cuda=self.cuda)


class _CudaPair(GpuKernelPair):
    """Both kernels, launched by walking the entry parameter list `entry_source` was written from."""

    def __init__(self, k_init, k_walk, tables, init_params, walk_params, scalar_types=None, host_tables=None, cuda=None):
        self.k_init, self.k_walk, self.tables = k_init, k_walk, tables
        self._walked = False
        # The static tables live on the device that was current at build. The pair is cached by spec, not by device,
        # so after network.pick_device switches devices the next engine would launch on another device's memory
        # (sweep 29 Nov G2): the tables are uploaded once more for each device the pair is launched on.
        self._cuda, self._host_tables = cuda, host_tables
        self._dev = self._device_key()
        self._by_dev = {self._dev: tables}
        self.init_params, self.walk_params = init_params, walk_params
        # An unsigned scalar is launched as its declared type. A Python int would be typed int64 by Numba CUDA, and an
        # int64 meeting a uint64 in the kernel is compared in float64 (exact only below 2^53; KNOWN_ISSUES #29), while
        # the CPU copy of the same source receives the uint64. (The engines keep Python ints: Metal packs those.)
        self.unsigned = {n: np.dtype(t).type for n, t in (scalar_types or {}).items() if np.dtype(t).kind == "u"}

    def _device_key(self):
        if self._cuda is None:
            return None
        try:
            return getattr(self._cuda.current_context().device, "id", None)     # the simulator's device: None
        except Exception:
            return None

    def _tables_here(self):
        if self._host_tables is None:
            return self.tables
        dev = self._device_key()
        t = self._by_dev.get(dev)
        if t is None:
            t = self._by_dev[dev] = {n: self._cuda.to_device(np.ascontiguousarray(a)) for n, a in self._host_tables.items()}
        return t

    def set_table(self, name, arr):
        """Replace one static table (on the current device; the other devices' copies are dropped and remade)."""
        arr = np.ascontiguousarray(arr)
        if self._host_tables is not None:
            self._host_tables[name] = arr.copy()
            here = self._tables_here()
            for dev in [d for d in self._by_dev if self._by_dev[d] is not here]:
                del self._by_dev[dev]
        else:
            here = self.tables
        here[name] = (self._cuda or __import__("numba").cuda).to_device(arr)

    def _args(self, params, arrays, scalars):
        out = []
        tables = self._tables_here()
        for nm, kind in params:
            if kind == "array":
                out.append(arrays[nm])
            elif kind == "table":
                out.append(tables[nm])
            elif nm in self.unsigned:
                out.append(self.unsigned[nm](scalars[nm]))
            else:
                out.append(scalars[nm])
        return out

    def launch_init(self, blocks, tpb, arrays, scalars):
        if self.k_init is None or blocks == 0:          # no walkers: CUDA refuses a zero grid (sweep 29 Nov G1)
            return
        self.k_init[blocks, tpb](*self._args(self.init_params, arrays, scalars))

    def launch_walk(self, blocks, tpb, arrays, scalars):
        if blocks == 0:
            return
        if not self._walked:                            # the first launch compiles (see _deep)
            from ._deep import deep_recursion
            with deep_recursion():
                self.k_walk[blocks, tpb](*self._args(self.walk_params, arrays, scalars))
            self._walked = True
            return
        self.k_walk[blocks, tpb](*self._args(self.walk_params, arrays, scalars))


# ---------------------------------------------------------------------------------------------- Metal


_METAL_SCALAR_FORMAT = {
    "ulong": "Q", "long": "q", "uint": "I", "int": "i",
    "float": "f", "double": "d", "bool": "?", "uchar": "B", "char": "b",
    "ushort": "H", "short": "h",
}


def _metal_scalar_format_value(msl_type, value):
    try:
        fmt = _METAL_SCALAR_FORMAT[msl_type]
    except KeyError as exc:
        raise TypeError("unsupported MSL scalar type %r" % msl_type) from exc
    if fmt == "Q":
        value = int(value)
    elif fmt in ("q", "i", "I", "B", "b", "H", "h"):
        value = int(value)
    elif fmt in ("f", "d"):
        value = float(value)
    return fmt, value


def _pack_metal_scalar(msl_type, value):
    """Pack one value according to its declared MSL ABI type."""
    fmt, value = _metal_scalar_format_value(msl_type, value)
    return struct.pack("<" + fmt, value)


def _pack_metal_scalar_into(buffer, offset, msl_type, value):
    fmt, value = _metal_scalar_format_value(msl_type, value)
    struct.pack_into("<" + fmt, buffer, offset, value)


def _exact_msl_literal(msl_type, value):
    """Exact compile-time MSL literal for a fixed scalar."""
    if msl_type == "ulong":
        return f"0x{int(value) & 0xFFFFFFFFFFFFFFFF:016X}UL"
    if msl_type == "long":
        return f"{int(value)}L"
    if msl_type == "uint":
        return f"{int(value) & 0xFFFFFFFF}U"
    if msl_type == "int":
        return f"{int(value)}"
    if msl_type == "float":
        fv = float(np.float32(value))
        return fv.hex() + "f"
    if msl_type == "bool":
        return "true" if value else "false"
    if msl_type == "uchar":
        return f"(uchar)({int(value) & 0xFF})"
    if msl_type == "char":
        return f"(char)({int(value)})"
    if msl_type == "ushort":
        return f"(ushort)({int(value) & 0xFFFF})"
    if msl_type == "short":
        return f"(short)({int(value)})"
    raise TypeError("unsupported fixed MSL scalar type %r" % msl_type)


def _scalar_struct_def(scal_names, scal_types):
    """Build an MSL struct definition whose fields sit at byte offsets i*8 (matching s_off)."""
    lines = ["struct _Scalars {"]
    for idx, nm in enumerate(scal_names):
        mt = scal_types[nm]
        lines.append(f"    {mt} {nm};")
        if mt in ("uint", "int", "float"):
            lines.append(f"    uint _pad{idx};")
        elif mt in ("ushort", "short"):
            lines.append(f"    ushort _pad{idx}a; uint _pad{idx}b;")
        elif mt in ("uchar", "char", "bool"):
            lines.append(f"    uchar _pad{idx}[7];")
    if not scal_names:
        lines.append("    long _dummy;")
    lines.append("};\n")
    return "\n".join(lines)


_I32_SCALARS = frozenset({
    "ns", "nr", "nwords", "nz", "ngen", "bshift", "nlev", "C", "nown",
    "nobs", "ngrp", "do_count", "nwalkers",
    "P", "R", "W", "use_bm", "hmask",
})


def _is_walker_idx_ast(node: ast.AST, wparam: str) -> bool:
    if isinstance(node, ast.Name) and node.id == wparam:
        return True
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "U" and len(node.args) == 1
            and isinstance(node.args[0], ast.Name) and node.args[0].id == wparam):
        return True
    return False


def _analyze_hoist(specs: list[KernelSpec], entry_asts: dict[str, ast.FunctionDef],
                   state: dict, tp) -> tuple[dict[str, set[str]], dict[str, list[str]]]:
    """AST-verified interprocedural analysis of per-walker 2-D arrays eligible for row-pointer hoisting."""
    from ._py2msl import function_ast

    fn_asts: dict[str, ast.FunctionDef] = {}
    fn_params: dict[str, list[str]] = {}
    queue: list[str] = []

    for k in specs:
        nm = _fn_name(k.fn)
        if nm not in fn_asts:
            fn_ast = entry_asts[nm]
            fn_asts[nm] = fn_ast
            fn_params[nm] = [a.arg for a in fn_ast.args.args]
            queue.append(nm)

    while queue:
        cur = queue.pop()
        for node in ast.walk(fn_asts[cur]):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                dep = node.func.id
                if dep not in fn_asts and dep not in tp._native:
                    devfn = tp._find_devfn(dep)
                    if devfn is not None:
                        dep_ast = tp._prune_ast(function_ast(devfn.fn))
                        fn_asts[dep] = dep_ast
                        fn_params[dep] = [a.arg for a in dep_ast.args.args]
                        queue.append(dep)

    parent_maps: dict[str, dict[ast.AST, ast.AST]] = {}
    assigned_sets: dict[str, set[str]] = {}
    for nm, f_ast in fn_asts.items():
        pmap: dict[ast.AST, ast.AST] = {}
        for parent in ast.walk(f_ast):
            for child in ast.iter_child_nodes(parent):
                pmap[child] = parent
        parent_maps[nm] = pmap
        assigned_sets[nm] = tp._assigned_names(f_ast)

    call_sites: dict[str, list[tuple[str, ast.Call]]] = {nm: [] for nm in fn_asts}
    for caller, f_ast in fn_asts.items():
        for node in ast.walk(f_ast):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                callee = node.func.id
                if callee in fn_asts:
                    call_sites[callee].append((caller, node))

    entry_names: set[str] = set()
    wparam_of: dict[str, str | None] = {nm: None for nm in fn_asts}
    hoisted: dict[str, set[str]] = {nm: set() for nm in fn_asts}

    for k in specs:
        nm = _fn_name(k.fn)
        entry_names.add(nm)
        wparams = [p for p, src in k.subs.items() if src is None]
        if len(wparams) == 1 and wparams[0] not in assigned_sets[nm]:
            wparam_of[nm] = wparams[0]
            cands = {
                p for p in fn_params[nm]
                if p in k.arrays
                and p not in k.subs
                and isinstance(state["arrays"].get(p), (int, np.integer))
                and int(state["arrays"][p]) >= 1
            }
            hoisted[nm] = cands

    for nm in fn_asts:
        if nm not in entry_names:
            hoisted[nm] = set(fn_params[nm])

    def _local_ok(fn_name: str, wparam: str, p: str) -> bool:
        if not wparam or wparam in assigned_sets[fn_name] or p in assigned_sets[fn_name]:
            return False
        f_ast = fn_asts[fn_name]
        pmap = parent_maps[fn_name]
        for node in ast.walk(f_ast):
            if not (isinstance(node, ast.Name) and node.id == p):
                continue
            parent = pmap.get(node)
            if isinstance(parent, ast.Subscript) and parent.value is node:
                sl = parent.slice
                if not (isinstance(sl, ast.Tuple) and len(sl.elts) == 2
                        and _is_walker_idx_ast(sl.elts[0], wparam)):
                    return False
            elif (isinstance(parent, ast.Call) and isinstance(parent.func, ast.Name)
                  and parent.func.id in fn_asts and any(a is node for a in parent.args)):
                callee = parent.func.id
                cparams = fn_params[callee]
                cw = wparam_of.get(callee)
                if not cw:
                    return False
                cw_pos = cparams.index(cw)
                if cw_pos >= len(parent.args) or not _is_walker_idx_ast(parent.args[cw_pos], wparam):
                    return False
                for pos, arg in enumerate(parent.args):
                    if arg is node:
                        if pos >= len(cparams) or cparams[pos] not in hoisted[callee]:
                            return False
            else:
                return False
        return True

    for _ in range(10):
        changed = False
        for callee in fn_asts:
            if callee in entry_names:
                continue
            sites = call_sites[callee]
            if not sites:
                if hoisted[callee]:
                    hoisted[callee] = set()
                    changed = True
                continue
            cparams = fn_params[callee]
            common_wpos = None
            for caller, call in sites:
                cw = wparam_of.get(caller)
                if not cw:
                    common_wpos = set()
                    break
                wpos_here = {pos for pos, arg in enumerate(call.args)
                             if pos < len(cparams) and _is_walker_idx_ast(arg, cw)}
                common_wpos = wpos_here if common_wpos is None else (common_wpos & wpos_here)
            if common_wpos and len(common_wpos) >= 1:
                w = cparams[min(common_wpos)]
                if w not in assigned_sets[callee] and wparam_of[callee] != w:
                    wparam_of[callee] = w
                    changed = True
        if not changed:
            break

    for _ in range(20):
        changed = False
        for callee in fn_asts:
            if callee in entry_names:
                continue
            sites = call_sites[callee]
            cw = wparam_of.get(callee)
            if not sites or not cw:
                if hoisted[callee]:
                    hoisted[callee] = set()
                    changed = True
                continue
            cparams = fn_params[callee]
            new_set = set()
            for pos, cp in enumerate(cparams):
                if cp not in hoisted[callee] or cp == cw:
                    continue
                ok = True
                for caller, call in sites:
                    if pos >= len(call.args):
                        ok = False
                        break
                    arg = call.args[pos]
                    if not (isinstance(arg, ast.Name) and arg.id in hoisted[caller]):
                        ok = False
                        break
                if ok and _local_ok(callee, cw, cp):
                    new_set.add(cp)
            if new_set != hoisted[callee]:
                hoisted[callee] = new_set
                changed = True
        for nm in entry_names:
            w = wparam_of.get(nm)
            if not w:
                continue
            new_set = {p for p in hoisted[nm] if _local_ok(nm, w, p)}
            if new_set != hoisted[nm]:
                hoisted[nm] = new_set
                changed = True
        if not changed:
            break

    return hoisted, fn_params


class MetalBackend(GpuBackend):
    """Apple Metal: the same kernels, transpiled to MSL; read-only tables in `constant` space and
    per-launch scalars passed inline via `setBytes` as a `constant` struct."""

    name = "metal"

    def __init__(self):
        from . import _metal
        self._metal = _metal

    @staticmethod
    def is_available() -> bool:
        try:
            from . import _metal
            return _metal.is_available()
        except Exception:
            return False

    def device_name(self):
        return self._metal.device_name()

    def to_device(self, arr):
        return self._metal.to_device(arr)

    def device_array(self, shape, dtype):
        return self._metal.device_array(shape, dtype)

    def scratch_array(self, shape, dtype):
        """GPU-only per-walker scratch buffer in Private storage (no CPU memset or page-table mapping)."""
        return self._metal.device_array(
            shape, dtype, storage_mode=self._metal.STORAGE_PRIVATE, zero=False
        )

    def synchronize(self):
        self._metal.synchronize()

    def device_function(self, fn):
        return self._metal.MetalDevFn(fn)

    def device_function_type(self):
        return self._metal.MetalDevFn

    def memory_budget(self):
        try:
            info = self._metal.device_info()
            rec = int(info.get("recommended_max_working_set_size", 0))
            if rec > 0:
                used = max(int(info.get("current_allocated_size", 0)),
                           int(info.get("live_buffer_bytes", 0)))
                return int(0.5 * max(rec - used, 0))
        except Exception:
            pass
        try:
            return int(0.5 * self._metal.current_context().get_memory_info()[0])
        except Exception:
            return 2 * 2 ** 30

    def finish_spec(self, spec: KernelSpec) -> KernelSpec:
        """Work out MSL types, and drop double precision (MSL has none on Apple silicon)."""
        from . import _metal

        state_arrays = {}
        elem = {nm: _metal.msl_type_of(dt) for nm, (dt, _ln) in spec.arrays.items()}
        for nm, arr in spec.tables:
            a = np.asarray(arr)
            elem[nm] = _metal.msl_type_of(a.dtype)
            if a.ndim > 1:
                state_arrays[nm] = a.shape[1]
        for nm, arr in spec.tables:
            if np.asarray(arr).dtype == np.float64 and arr.size:
                arr = np.ascontiguousarray(arr).astype(np.uint64)
                spec.tables = [(n, arr if n == nm else a) for n, a in spec.tables]
                elem[nm] = "ulong"

        declared = dict(spec.scalars)
        declared.setdefault(spec.nwalkers, np.int64)
        scalars = {}
        for nm, dt in declared.items():
            dt = np.float32 if np.dtype(dt) == np.float64 else dt
            mt = _metal.msl_type_of(dt)
            if nm in _I32_SCALARS and mt == "long":
                mt = "int"
            scalars[nm] = mt
        arrays = {}
        for nm, (dt, ln) in spec.arrays.items():
            arrays[nm] = ((np.float32 if np.dtype(dt) == np.float64 else dt), ln)

        marker = self.device_function_type()
        closure = {"math": __import__("math"), "U": np.uint64, "I64": np.int64,
                   "F": np.float32, "T": np.float32}
        constants = {k: (np.float32(v) if isinstance(v, (float, np.float64)) else v)
                     for k, v in spec.constants.items()}
        if marker is not None:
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
        closure.update(constants)
        closure.update({"U": np.uint64, "I64": np.int64, "F": np.float32, "T": np.float32})

        for nm, (_dt, ln) in arrays.items():
            state_arrays.setdefault(nm, ln)
        spec.backend_state = {"elem": elem, "scalars": scalars, "arrays": state_arrays,
                              "tables": dict(spec.tables), "closure": closure,
                              "module_globals": spec.module_globals,
                              "fixed_scalars": dict(spec.fixed_scalars)}
        return spec

    def build(self, spec: GpuKernelSpec) -> GpuKernelPair:
        from ._py2msl import agx_opt_flags
        tbl_const = os.environ.get("EZG_METAL_TBL_CONST", "1").strip() != "0"
        use_hoist = os.environ.get("EZG_METAL_HOIST", "1").strip() != "0"
        use_fixed = os.environ.get("EZG_METAL_FIXED", "1").strip() != "0"
        b_storage = os.environ.get("EZG_METAL_B_STORAGE", "auto").strip().lower()
        env_idx32 = os.environ.get("EZG_METAL_INDEX32")
        idx32 = (env_idx32 == "1") if env_idx32 is not None else bool(getattr(spec, "index32", False))
        key = ("metal", tuple(sorted(agx_opt_flags())), tbl_const, use_hoist, use_fixed, b_storage, int(idx32)) + self._cache_key(spec)
        pair = _CACHE.get(key)
        if pair is None:
            compiled = _metal_compile(spec, index32=idx32)
            pair = _MetalPair(self, *compiled)
            _CACHE[key] = pair
        return pair


def _metal_compile(spec: GpuKernelSpec, index32: bool = False):
    """Transpile both kernels of `spec` into one MSL source."""
    from ._py2msl import Transpiler, agx_opt_flags, agx_rewrite_ast, function_ast, integer_clock

    init, walk = spec.init, spec.walk
    specs_list = [k for k in (init, walk) if k is not None]
    primary = specs_list[0]
    state = dict(primary.backend_state)

    def merge(field):
        both = [k.backend_state[field] for k in specs_list]
        out = dict(both[0])
        for d in both[1:]:
            out.update(d)
        return out

    scalars, arrays, elem = merge("scalars"), merge("arrays"), merge("elem")
    tables, closure, gbl = merge("tables"), merge("closure"), merge("module_globals")
    raw_fixed = merge("fixed_scalars")
    state["scalars"], state["arrays"], state["elem"], state["tables"] = scalars, arrays, elem, tables
    state["closure"], state["module_globals"] = closure, gbl

    agx_opts = agx_opt_flags()
    tbl_const = os.environ.get("EZG_METAL_TBL_CONST", "1").strip() != "0"
    use_hoist = os.environ.get("EZG_METAL_HOIST", "1").strip() != "0"
    use_fixed = os.environ.get("EZG_METAL_FIXED", "1").strip() != "0"
    tbl_qual = "constant" if tbl_const else "const device"

    tp = Transpiler(state["module_globals"], state["closure"],
                    native={"popc": ("popcount", "int"), "mulhi": ("mulhi", "ulong"),
                            "clz64": ("clz", "int"), "ctz": ("ctz", "int")},
                    float_type="float", agx_opts=agx_opts)
    tp._arrays = dict(state["elem"])
    tp._const_ptrs = set(state["tables"])
    tp._const_qual = tbl_qual
    tp._index32 = bool(index32)
    tp._small_2d_tables = {
        nm for nm, arr in state["tables"].items()
        if np.asarray(arr).ndim > 1 and np.asarray(arr).size < (1 << 31)
    }

    fixed_map: dict[str, tuple[str, object, str]] = {}
    if use_fixed:
        for nm, val in raw_fixed.items():
            if nm in scalars:
                mt = scalars[nm]
                fixed_map[nm] = (mt, val, _exact_msl_literal(mt, val))
    tp._fixed_scalars = fixed_map

    nlog_obj = closure.get("nlog", gbl.get("nlog"))
    is_nlog_int = (nlog_obj is not None
                   and getattr(getattr(nlog_obj, "fn", nlog_obj), "__name__", "") in ("_nlog_int", "_nlog_clz"))

    def ptypes(k):
        d = {}
        for nm in k.params():
            if nm in k.subs:
                src = k.subs[nm]
                d[nm] = state["elem"][src] if src is not None else "int"
                continue
            if nm in state["elem"]:
                d[nm] = state["elem"][nm]
            elif nm in state["scalars"]:
                d[nm] = state["scalars"][nm]
            else:
                raise KeyError("kernel parameter %r has no type" % nm)
        return d

    # Pass 1: transform, prune, and collect live params for every entry kernel
    entry_asts: dict[str, ast.FunctionDef] = {}
    entry_pts: dict[str, dict[str, str]] = {}
    entry_u32: dict[str, set[str]] = {}
    clocked: dict[str, bool] = {}
    live_params: dict[str, list[str]] = {}
    all_used_tables: set[str] = set()

    for k in specs_list:
        pt = ptypes(k)
        raw_nlog = ("nlog" in agx_opts and "combscale" in agx_opts and is_nlog_int)
        ast_fn, cinfo = integer_clock(function_ast(k.fn.fn),
                                      fast_conv=("fastconv" in agx_opts),
                                      raw_nlog=raw_nlog)
        uses_clock = cinfo["uses_clock"]
        if "mulhi_j" in agx_opts:
            ast_fn, u32_vars = agx_rewrite_ast(ast_fn)
        else:
            u32_vars = set()
        ast_fn = tp._prune_ast(ast_fn)
        if uses_clock:
            ast_fn.args.args.append(ast.arg(arg="clkscale", annotation=None))
            ast_fn.args.args.append(ast.arg(arg="tauticks", annotation=None))
            pt["clkscale"] = "float"
            pt["tauticks"] = "long"
            scalars.setdefault("clkscale", "float")
            scalars.setdefault("tauticks", "long")
            if cinfo["combined_invs"]:
                ast_fn.args.args.append(ast.arg(arg="clkscale_eff", annotation=None))
                pt["clkscale_eff"] = "float"
                scalars.setdefault("clkscale_eff", "float")
                tp.ensure_agx_nlog_helpers()
            if cinfo["used_u64_to_f32"] or cinfo["used_fast_ticks"]:
                tp.ensure_agx_clock_helpers(u64_to_f32=cinfo["used_u64_to_f32"],
                                            fast_ticks=cinfo["used_fast_ticks"])
        refs = {n.id for stmt in ast_fn.body for n in ast.walk(stmt) if isinstance(n, ast.Name)}
        kept = [a for a in ast_fn.args.args if a.arg in refs]
        ast_fn.args.args = kept
        live_names = [a.arg for a in kept]
        live_params[k.entry_name] = live_names
        for nm in live_names:
            if nm in state["tables"]:
                all_used_tables.add(nm)
        clocked[k.entry_name] = uses_clock
        fn_nm = _fn_name(k.fn)
        entry_asts[fn_nm] = ast_fn
        entry_pts[fn_nm] = {nm: pt[nm] for nm in live_names if nm in pt}
        entry_u32[fn_nm] = u32_vars

    # Interprocedural pointer hoisting on pruned ASTs
    if use_hoist:
        hoisted_by_fn, fn_params = _analyze_hoist(specs_list, entry_asts, state, tp)
    else:
        hoisted_by_fn = {}
        fn_params = {fn_nm: [a.arg for a in a_fn.args.args] for fn_nm, a_fn in entry_asts.items()}
    tp._hoisted_by_fn = hoisted_by_fn
    tp._fn_params = fn_params

    # Optional register or bank-conflict-free SoA threadgroup SRAM promotion for tiny B[nown] in walk
    b_storage = os.environ.get("EZG_METAL_B_STORAGE", "auto").strip().lower()
    tg_b_width = 0
    if walk is not None and b_storage != "global":
        w_fn = _fn_name(walk.fn)
        w_ast = entry_asts[w_fn]
        if ("B" in hoisted_by_fn.get(w_fn, set())
                and state["elem"].get("B") == "ulong"
                and isinstance(state["arrays"].get("B"), (int, np.integer))):
            b_w = int(state["arrays"]["B"])
            # Verify B is never passed to any callee inside walk
            b_passed = any(
                isinstance(n, ast.Call) and any(isinstance(a, ast.Name) and a.id == "B" for a in n.args)
                for n in ast.walk(w_ast)
            )
            if not b_passed and b_w >= 1:
                if (b_storage == "reg" and b_w <= 8) or (b_storage == "auto" and b_w <= 8):
                    tp._reg_arrs[w_fn] = ("B", b_w)
                elif b_storage == "tg" and b_w <= 48:
                    tp._tg_arrs[w_fn] = "B"
                    tg_b_width = b_w

    # Pass 2: emit static device functions
    texts = []
    for k in specs_list:
        fn_nm = _fn_name(k.fn)
        ast_fn = entry_asts[fn_nm]
        pt_live = entry_pts[fn_nm]
        tp._u32_vars = entry_u32[fn_nm]
        texts.append(tp._emit_static_fn(ast_fn, pt_live, tp._infer_fn(ast_fn, pt_live), name=fn_nm,
                                        array_params={nm: pt_live[nm] for nm in pt_live if nm in tp._arrays}))
        tp._u32_vars = set()

    # Pack live read-only tables into one buffer at 8-byte aligned offsets
    live_tables = {nm: arr for nm, arr in state["tables"].items() if nm in all_used_tables}
    tbl = bytearray()
    t_off = {}
    for nm, arr in live_tables.items():
        while len(tbl) % 8:
            tbl.append(0)
        t_off[nm] = len(tbl)
        tbl += np.ascontiguousarray(arr).tobytes()

    use_fc_docount = (
        walk is not None
        and "do_count" in live_params.get(walk.entry_name, ())
        and "do_count" not in fixed_map
    )

    # Determine runtime scalars actually needed by at least one entry kernel
    used_runtime_scals: set[str] = set()
    for k in specs_list:
        fn_nm = _fn_name(k.fn)
        lp = live_params[k.entry_name]
        drops = tp._fn_drop_args.get(fn_nm, set())
        used_runtime_scals.add(k.nwalkers)
        for pos, nm in enumerate(lp):
            if pos in drops:
                continue
            if nm in scalars:
                used_runtime_scals.add(nm)
            if nm in tp._arrays and nm not in hoisted_by_fn.get(fn_nm, set()):
                ln = state["arrays"].get(nm, 1)
                if isinstance(ln, str) and ln in scalars:
                    used_runtime_scals.add(ln)
    if use_fc_docount:
        used_runtime_scals.discard("do_count")
    runtime_scalars = {nm: mt for nm, mt in scalars.items() if nm in used_runtime_scals}
    scal_names = list(runtime_scalars)

    fmt = _METAL_SCALAR_FORMAT

    def kernel(k, ordered: bool = False):
        fn_nm = _fn_name(k.fn)
        lp = live_params[k.entry_name]
        lp_set = set(lp)
        drops = tp._fn_drop_args.get(fn_nm, set())
        k_hoisted = hoisted_by_fn.get(fn_nm, set())

        needed_arrs = set(lp_set & set(k.arrays))
        for nm in lp:
            if nm in k.subs and k.subs[nm] is not None:
                needed_arrs.add(k.subs[nm])
        for _op, arr, _f in k.writeback:
            needed_arrs.add(arr)
        if k.skip_if_negative:
            needed_arrs.add(k.skip_if_negative)
        arr_order = [nm for nm in k.array_order() if nm in needed_arrs]

        lines, sig = [], []
        for pos, nm in enumerate(arr_order):
            mt = state["elem"][nm]
            lines.append("    device %s* %s [[buffer(%d)]]" % (mt, nm, pos))
            sig.append((nm, "array", mt, fmt[mt]))
        n = len(lines)
        lines.append("    %s uchar* tbl [[buffer(%d)]]" % (tbl_qual, n))
        sig.append(("tbl", "array", "uchar", "B")); n += 1
        lines.append("    constant _Scalars& _scl [[buffer(%d)]]" % n)
        sig.append(("scl", "bytes", "uchar", "B")); n += 1
        if ordered:
            lines.append("    const device uint* _ezg_ord [[buffer(%d)]]" % n)
            sig.append(("_ezg_ord", "array", "uint", "I")); n += 1
        k_tg_arr = tp._tg_arrs.get(fn_nm)
        if k_tg_arr is not None:
            lines.append("    threadgroup ulong* _B_tg [[threadgroup(0)]]")
            lines.append("    uint _lid [[thread_position_in_threadgroup]]")
            lines.append("    uint _tgsz [[threads_per_threadgroup]]")
        lines.append("    uint gid [[thread_position_in_grid]]")

        needed_scals = {k.nwalkers}
        for pos, nm in enumerate(lp):
            if pos in drops:
                continue
            if nm in scalars:
                needed_scals.add(nm)
            if nm in tp._arrays and nm not in k_hoisted:
                ln = state["arrays"].get(nm, 1)
                if isinstance(ln, str) and ln in scalars:
                    needed_scals.add(ln)

        nw_t = runtime_scalars[k.nwalkers]
        if nw_t == "int":
            body = ["    if (gid >= (uint)_scl.%s) return;" % k.nwalkers]
        else:
            body = ["    if ((long)gid >= (long)_scl.%s) return;" % k.nwalkers]
        wid = "_wid" if ordered else "gid"
        if ordered:
            body.append("    uint _wid = _ezg_ord[gid];")
        if k.skip_if_negative:
            body.append("    if (%s[%s] < 0) return;" % (k.skip_if_negative, wid))
        for nm, mt in runtime_scalars.items():
            if nm in needed_scals:
                body.append("    %s %s = _scl.%s;" % (mt, nm, nm))
        if use_fc_docount and "do_count" in needed_scals:
            body.append("    %s do_count = (%s)_fc_do_count;" % (scalars["do_count"], scalars["do_count"]))
        for nm in live_tables:
            if nm in lp_set:
                body.append("    %s %s* %s = (%s %s*)(tbl + %dUL);"
                            % (tbl_qual, state["elem"][nm], nm, tbl_qual, state["elem"][nm], t_off[nm]))
        if k_hoisted:
            for nm in lp:
                if nm in k_hoisted:
                    mt = state["elem"][nm]
                    ln = int(state["arrays"][nm])
                    body.append("    device %s* %s_row = %s + (ulong)%s * %dUL;" % (mt, nm, nm, wid, ln))
        if k_tg_arr is not None:
            tg_ln = int(state["arrays"][k_tg_arr])
            body.append("    threadgroup ulong* %s_tg = _B_tg + _lid;" % k_tg_arr)
            body.append("    for (int _bi = 0; _bi < %d; _bi++) %s_tg[(uint)_bi * _tgsz] = %s_row[_bi];"
                        % (tg_ln, k_tg_arr, k_tg_arr))

        args = []
        for pos, nm in enumerate(lp):
            if pos in drops:
                continue
            if nm in k.subs:
                src = k.subs[nm]
                args.append("(int)%s" % wid if src is None else "%s[%s]" % (src, wid))
            elif nm in tp._arrays:
                if nm == k_tg_arr:
                    args += ["%s_tg" % nm, "(int)_tgsz"]
                elif nm in k_hoisted:
                    args.append("%s_row" % nm)
                else:
                    ln = state["arrays"].get(nm, 1)
                    args += [nm, str(ln) if isinstance(ln, (int, np.integer)) else ln]
            else:
                args.append(nm)
        if k.ret == "scalar":
            op, arr, _f = k.writeback[0]
            body.append("    %s[%s] = %s(%s);" % (arr, wid, fn_nm, ", ".join(args)))
        elif k.writeback:
            ret = tp._fn_ret[fn_nm]
            body.append("    %s _r = %s(%s);" % (ret, fn_nm, ", ".join(args)))
            for op, arr, field in k.writeback:
                v = "_r.f%d" % field
                if op == "set":
                    body.append("    %s[%s] = %s;" % (arr, wid, v))
                elif op == "add":
                    body.append("    %s[%s] += %s;" % (arr, wid, v))
                elif op == "max":
                    body.append("    if (%s > %s[%s]) %s[%s] = %s;" % (v, arr, wid, arr, wid, v))
                elif op == "add_or_set":
                    body.append("    if (%s < 0) %s[%s] = %s; else %s[%s] += %s;" % (v, arr, wid, v, arr, wid, v))
        else:
            body.append("    %s(%s);" % (fn_nm, ", ".join(args)))
        if k_tg_arr is not None:
            tg_ln = int(state["arrays"][k_tg_arr])
            body.append("    for (int _bi = 0; _bi < %d; _bi++) %s_row[_bi] = %s_tg[(uint)_bi * _tgsz];"
                        % (tg_ln, k_tg_arr, k_tg_arr))
        entry_nm = ("%s_ord" % k.entry_name) if ordered else k.entry_name
        return ("kernel void %s(\n    " % entry_nm + ",\n    ".join(lines) + ")\n{\n"
                + "\n".join(body) + "\n}\n"), sig, arr_order

    k_init = kernel(init) if init is not None else None
    k_walk = kernel(walk)
    k_walk_ord = kernel(walk, ordered=True)
    header = "#include <metal_stdlib>\n"
    if any(k.nofma for k in specs_list):
        header += "#pragma clang fp contract(off)\n"
    header += "using namespace metal;\n\n"
    if use_fc_docount:
        header += "constant long _fc_do_count [[function_constant(0)]];\n"
    header += _scalar_struct_def(scal_names, runtime_scalars) + "\n"
    msl = (header
           + "".join(tp.const_array_defs())
           + "".join(tp.agx_helper_defs())
           + "".join(tp._struct_defs) + "".join(tp._emitted_fns) + "".join(texts)
           + (k_init[0] if k_init else "") + k_walk[0] + k_walk_ord[0])
    tables = {nm: np.ascontiguousarray(a) for nm, a in live_tables.items()}
    first = (init.entry_name, k_init[1], k_init[2]) if init is not None else (None, None, [])
    const_invs = (float(raw_fixed["invs"]) if "invs" in raw_fixed
                  else (float(closure["INVS"]) if "INVS" in closure else None))
    return (msl, first, (walk.entry_name, k_walk[1], k_walk[2]), tables, runtime_scalars,
            const_invs, use_fc_docount, tg_b_width, ("%s_ord" % walk.entry_name, k_walk_ord[1], k_walk_ord[2]))


# ---------------------------------------------------------------------------
# Opt-in 256-bucket CLZ LPT GPU walker sort (0.05 ms on Apple Silicon; 100% bit-exact)
# ---------------------------------------------------------------------------

_SORT_MSL = """
#include <metal_stdlib>
using namespace metal;

static inline uint ezg_prop_bucket(ulong tot) {
    if (tot == 0UL) return 255u;
    ulong lz = clz(tot);
    ulong shift = (lz < 61UL) ? (61UL - lz) : 0UL;
    uint sub = (uint)((tot >> shift) & 3UL);
    uint b = ((uint)lz << 2) | (3u - sub);
    return b < 254u ? b : 254u;
}

kernel void ezg_hist_tot(
    const device ulong* TOT [[buffer(0)]],
    device atomic_uint* hist [[buffer(1)]],
    constant uint4& params [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint n = params.x;
    if (gid >= n) return;
    uint b = ezg_prop_bucket(TOT[gid]);
    atomic_fetch_add_explicit(&hist[b], 1u, memory_order_relaxed);
}

kernel void ezg_hist_tree(
    const device ulong* W [[buffer(0)]],
    device atomic_uint* hist [[buffer(1)]],
    constant uint4& params [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint n = params.x;
    if (gid >= n) return;
    ulong stride = (ulong)params.y;
    ulong root_off = (ulong)params.z;
    uint b = ezg_prop_bucket(W[(ulong)gid * stride + root_off]);
    atomic_fetch_add_explicit(&hist[b], 1u, memory_order_relaxed);
}

kernel void ezg_bucket_scan(
    device uint* hist [[buffer(0)]],
    device uint* offs [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    uint c = hist[tid];
    hist[tid] = 0u;
    uint sg_off = simd_prefix_exclusive_sum(c);
    uint sg_sum = simd_sum(c);
    threadgroup uint sg_totals[8];
    if (lane == 0u) sg_totals[sgid] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        uint v = (lane < 8u) ? sg_totals[lane] : 0u;
        uint p = simd_prefix_exclusive_sum(v);
        if (lane < 8u) sg_totals[lane] = p;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    offs[tid] = sg_totals[sgid] + sg_off;
}

kernel void ezg_scatter_tot(
    const device ulong* TOT [[buffer(0)]],
    device atomic_uint* offs [[buffer(1)]],
    device uint* order [[buffer(2)]],
    constant uint4& params [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint n = params.x;
    if (gid >= n) return;
    uint b = ezg_prop_bucket(TOT[gid]);
    uint pos = atomic_fetch_add_explicit(&offs[b], 1u, memory_order_relaxed);
    order[pos] = gid;
}

kernel void ezg_scatter_tree(
    const device ulong* W [[buffer(0)]],
    device atomic_uint* offs [[buffer(1)]],
    device uint* order [[buffer(2)]],
    constant uint4& params [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint n = params.x;
    if (gid >= n) return;
    ulong stride = (ulong)params.y;
    ulong root_off = (ulong)params.z;
    uint b = ezg_prop_bucket(W[(ulong)gid * stride + root_off]);
    uint pos = atomic_fetch_add_explicit(&offs[b], 1u, memory_order_relaxed);
    order[pos] = gid;
}
"""

_SORT_KERNELS = None


def _get_sort_kernels():
    global _SORT_KERNELS
    if _SORT_KERNELS is None:
        from ._metal import MetalKernel
        _h_sig = [("src", "array", "ulong", "Q"), ("hist", "array", "uint", "I"), ("params", "bytes", "uchar", "B")]
        _s_sig = [("hist", "array", "uint", "I"), ("offs", "array", "uint", "I")]
        _sc_sig = [("src", "array", "ulong", "Q"), ("offs", "array", "uint", "I"),
                   ("order", "array", "uint", "I"), ("params", "bytes", "uchar", "B")]
        _SORT_KERNELS = {
            "hist_tot": MetalKernel(_SORT_MSL, "ezg_hist_tot", _h_sig),
            "hist_tree": MetalKernel(_SORT_MSL, "ezg_hist_tree", _h_sig),
            "scan": MetalKernel(_SORT_MSL, "ezg_bucket_scan", _s_sig),
            "scatter_tot": MetalKernel(_SORT_MSL, "ezg_scatter_tot", _sc_sig),
            "scatter_tree": MetalKernel(_SORT_MSL, "ezg_scatter_tree", _sc_sig),
        }
    return _SORT_KERNELS


class MetalSortWorkspace:
    """Reusable private/shared scratch buffers for 256-bucket CLZ LPT GPU walker sort."""

    def __init__(self, cap: int = 0):
        self.cap = 0
        self.hist = None
        self.offs = None
        self.order = None
        self.ctr = None
        if cap > 0:
            self.ensure(cap)

    def ensure(self, n: int):
        from . import _metal
        if self.hist is None:
            self.hist = _metal.device_array(256, np.uint32, zero=True)
            self.offs = _metal.device_array(256, np.uint32, storage_mode=_metal.STORAGE_PRIVATE, zero=False)
            self.ctr = _metal.device_array(4, np.uint32, zero=True)
        if n > self.cap:
            if self.order is not None:
                self.order.release()
            self.order = _metal.device_array(max(int(n), 256), np.uint32,
                                             storage_mode=_metal.STORAGE_PRIVATE, zero=False)
            self.cap = max(int(n), 256)

    def release(self):
        for nm in ("hist", "offs", "order", "ctr"):
            a = getattr(self, nm, None)
            if a is not None:
                a.release()
                setattr(self, nm, None)
        self.cap = 0


def build_metal_sort_ops(mode: str, src_buf, n: int, sort_ws: MetalSortWorkspace,
                         stride: int = 0, root_off: int = 0) -> list[dict]:
    """Build 3 single-CB compute ops producing descending-propensity `sort_ws.order[0..n-1]`."""
    import struct
    sort_ws.ensure(n)
    sk = _get_sort_kernels()
    pbytes = struct.pack("<IIII", int(n), int(stride), int(root_off), 0)
    sb = (int(n) + 255) // 256
    h_k = sk["hist_tot"] if mode == "tot" else sk["hist_tree"]
    sc_k = sk["scatter_tot"] if mode == "tot" else sk["scatter_tree"]
    return [
        {"kernel": h_k, "blocks": sb, "tpb": 256, "args": (src_buf, sort_ws.hist, pbytes)},
        {"kernel": sk["scan"], "blocks": 1, "tpb": 256, "args": (sort_ws.hist, sort_ws.offs)},
        {"kernel": sc_k, "blocks": sb, "tpb": 256, "args": (src_buf, sort_ws.offs, sort_ws.order, pbytes)},
    ]


_METAL_SCALAR_STRUCTS = {
    mt: (struct.Struct("<" + fmt).pack_into, float if fmt in ("f", "d") else (bool if fmt == "?" else int))
    for mt, fmt in _METAL_SCALAR_FORMAT.items()
}


class _MetalPair(GpuKernelPair):
    def __init__(self, backend, msl, init, walk, tables, scalars, const_invs=None,
                 use_fc_docount=False, tg_b_width=0, walk_ord=None):
        from . import _metal
        from ._metal import MetalKernel
        from ._py2msl import clock_scale, clock_threshold
        import threading

        self._metal = _metal
        self._clock_scale = clock_scale
        self._clock_threshold = clock_threshold
        self._use_fc_docount = bool(use_fc_docount)
        self._tg_b_width = int(tg_b_width)
        walk_fc = ((0, 0),) if self._use_fc_docount else None
        self.k_init = MetalKernel(msl, init[0], init[1]) if init[0] else None
        self.k_walk = MetalKernel(msl, walk[0], walk[1], default_fc=walk_fc)
        self.k_walk_ord = (MetalKernel(msl, walk_ord[0], walk_ord[1], default_fc=walk_fc)
                           if walk_ord is not None else None)
        self._init_order, self._walk_order = init[2], walk[2]
        self._const_invs = const_invs
        self._sort_ws = None
        blob = bytearray()
        self.t_off = {}
        for nm, arr in tables.items():
            while len(blob) % 8:
                blob.append(0)
            self.t_off[nm] = len(blob)
            blob += np.ascontiguousarray(arr).tobytes()
        if not blob:
            blob.extend(b"\x00" * 8)
        self.tbl = backend.to_device(np.frombuffer(bytes(blob), np.uint8))
        self.s_types = dict(scalars)
        self.s_off = {nm: i * 8 for i, nm in enumerate(scalars)}
        self.scal = None
        self._scalar_view = np.zeros(max(len(self.s_off), 1) * 8, np.uint8)
        self._has_clkscale = "clkscale" in self.s_off
        self._has_clkscale_eff = "clkscale_eff" in self.s_off
        self._scalar_packers = self._build_scalar_packers()
        self._launch_lock = threading.RLock()

    def _build_scalar_packers(self):
        out = []
        for nm, off in self.s_off.items():
            mt = self.s_types[nm]
            entry = _METAL_SCALAR_STRUCTS.get(mt)
            if entry is None:
                raise TypeError("unsupported MSL scalar type %r" % mt)
            out.append((nm, off, entry[0], entry[1]))
        return tuple(out)

    def _write_scalars(self, scalars):
        has_cs = getattr(self, "_has_clkscale", "clkscale" in self.s_off)
        has_cse = getattr(self, "_has_clkscale_eff", "clkscale_eff" in self.s_off)
        if (has_cs or has_cse) and "clkscale" not in scalars:
            cs_fn = getattr(self, "_clock_scale", None)
            ct_fn = getattr(self, "_clock_threshold", None)
            if cs_fn is None or ct_fn is None:
                from ._py2msl import clock_scale as cs_fn, clock_threshold as ct_fn
            tau = scalars.get("tau", 1.0)
            cs = cs_fn(tau)
            extra = {"clkscale": cs, "tauticks": ct_fn(tau)}
            if has_cse and "clkscale_eff" not in scalars:
                invs_val = float(scalars["invs"]) if "invs" in scalars else self._const_invs
                with np.errstate(over="ignore", under="ignore"):
                    extra["clkscale_eff"] = float(np.float32(float(cs) * (2.0 ** -30) / float(invs_val)))
            scalars = dict(scalars, **extra)
        elif has_cse and "clkscale_eff" not in scalars:
            invs_val = float(scalars["invs"]) if "invs" in scalars else self._const_invs
            with np.errstate(over="ignore", under="ignore"):
                cs_eff = float(np.float32(float(scalars["clkscale"]) * (2.0 ** -30) / float(invs_val)))
            scalars = dict(scalars, clkscale_eff=cs_eff)
        packers = getattr(self, "_scalar_packers", None)
        if packers is None:
            packers = self._build_scalar_packers()
        sv = self._scalar_view
        for nm, off, pack_into, conv in packers:
            val = scalars.get(nm)
            if val is not None:
                pack_into(sv, off, conv(val))

    def _launch(self, kernel, order, blocks, tpb, arrays, scalars, fc=None, tg_bytes=0, repeat: int = 1):
        with self._launch_lock:
            self._write_scalars(scalars)
            args = tuple(arrays[nm] for nm in order) + (self.tbl, self._scalar_view)
            if repeat == 1 and kernel._sig_fast:
                kernel._dispatch_fast(kernel._compile(fc), int(blocks), int(tpb), False, int(tg_bytes), args)
            elif fc is not None or tg_bytes > 0:
                kernel.specialize(fc, blocks, tpb, tg_bytes=tg_bytes)(*args, repeat=repeat)
            else:
                kernel[blocks, tpb](*args, repeat=repeat)

    def launch_init(self, blocks, tpb, arrays, scalars):
        if self.k_init is None:
            return
        self._launch(self.k_init, self._init_order, blocks, tpb, arrays, scalars)

    def launch_walk(self, blocks, tpb, arrays, scalars, repeat: int = 1):
        fc = ((0, int(bool(scalars.get("do_count", 0)))),) if self._use_fc_docount else None
        tg_bytes = self._tg_b_width * int(tpb) * 8 if self._tg_b_width else 0
        self._launch(self.k_walk, self._walk_order, blocks, tpb, arrays, scalars,
                     fc=fc, tg_bytes=tg_bytes, repeat=repeat)

    def launch_init_and_walk(self, blocks, tpb, init_arrays, walk_arrays, scalars, chunks=1, gpu_sort=False):
        """Encode k_init followed by optional GPU CLZ-LPT sort + `chunks` dispatches of k_walk into one CB."""
        self.launch_segment(blocks, tpb, init_arrays, blocks, tpb, walk_arrays, scalars,
                            chunks=chunks, gpu_sort=gpu_sort)

    def launch_segment(self, init_blocks, init_tpb, init_arrays, walk_blocks, walk_tpb, walk_arrays,
                       scalars, chunks=1, gpu_sort=False):
        """Fuse k_init + optional 256-bucket CLZ LPT GPU sort + `chunks` dispatches of k_walk into one CB."""
        _metal = self._metal
        fc = ((0, int(bool(scalars.get("do_count", 0)))),) if self._use_fc_docount else None
        tg_bytes = self._tg_b_width * int(walk_tpb) * 8 if self._tg_b_width else 0
        nw = int(scalars.get("nwalkers", 0))
        use_sort = bool(gpu_sort and self.k_walk_ord is not None and "TOT" in walk_arrays and nw > 32)
        with self._launch_lock:
            self._write_scalars(scalars)
            ops = []
            if self.k_init is not None:
                i_args = tuple(init_arrays[nm] for nm in self._init_order) + (self.tbl, self._scalar_view)
                ops.append({
                    "kernel": self.k_init,
                    "blocks": int(init_blocks),
                    "tpb": int(init_tpb),
                    "args": i_args,
                    "fc": None,
                    "tg_bytes": 0,
                    "repeat": 1,
                })
            if use_sort:
                if self._sort_ws is None:
                    self._sort_ws = MetalSortWorkspace(nw)
                ops.extend(build_metal_sort_ops("tot", walk_arrays["TOT"], nw, self._sort_ws))
                w_args = (tuple(walk_arrays[nm] for nm in self._walk_order)
                          + (self.tbl, self._scalar_view, self._sort_ws.order))
                w_kern = self.k_walk_ord
            else:
                w_args = tuple(walk_arrays[nm] for nm in self._walk_order) + (self.tbl, self._scalar_view)
                w_kern = self.k_walk
            ops.append({
                "kernel": w_kern,
                "blocks": int(walk_blocks),
                "tpb": int(walk_tpb),
                "args": w_args,
                "fc": fc,
                "tg_bytes": tg_bytes,
                "repeat": int(chunks),
            })
            _metal.dispatch_batch(ops, single_encoder=True)

    def launch_tiled_segment(self, tiles, tpb, chunks=1, gpu_sort=False):
        """Fuse multiple walker tiles' (k_init, optional GPU sort, k_walk * chunks) into ONE Metal CB.

        Each entry in `tiles` is `(blocks, init_arrays, walk_arrays, scalars)`.
        All tiles share a single serial compute encoder, so private scratch buffers of size
        `tile_n` are safely reused tile-by-tile with zero host sync and zero extra memory.
        """
        _metal = self._metal
        tg_bytes = self._tg_b_width * int(tpb) * 8 if self._tg_b_width else 0
        with self._launch_lock:
            ops = []
            for blocks, init_arrays, walk_arrays, scalars in tiles:
                fc = ((0, int(bool(scalars.get("do_count", 0)))),) if self._use_fc_docount else None
                self._write_scalars(scalars)
                sview = self._scalar_view.copy()
                nw = int(scalars.get("nwalkers", 0))
                use_sort = bool(gpu_sort and self.k_walk_ord is not None and "TOT" in walk_arrays and nw > 32)
                if self.k_init is not None:
                    i_args = tuple(init_arrays[nm] for nm in self._init_order) + (self.tbl, sview)
                    ops.append({
                        "kernel": self.k_init,
                        "blocks": int(blocks),
                        "tpb": int(tpb),
                        "args": i_args,
                        "fc": None,
                        "tg_bytes": 0,
                        "repeat": 1,
                    })
                if use_sort:
                    if self._sort_ws is None:
                        self._sort_ws = MetalSortWorkspace(nw)
                    ops.extend(build_metal_sort_ops("tot", walk_arrays["TOT"], nw, self._sort_ws))
                    w_args = (tuple(walk_arrays[nm] for nm in self._walk_order)
                              + (self.tbl, sview, self._sort_ws.order))
                    w_kern = self.k_walk_ord
                else:
                    w_args = tuple(walk_arrays[nm] for nm in self._walk_order) + (self.tbl, sview)
                    w_kern = self.k_walk
                ops.append({
                    "kernel": w_kern,
                    "blocks": int(blocks),
                    "tpb": int(tpb),
                    "args": w_args,
                    "fc": fc,
                    "tg_bytes": tg_bytes,
                    "repeat": int(chunks),
                })
            _metal.dispatch_batch(ops, single_encoder=True)


# ------------------------------------------------------------------------------------------- the selector


def _env_backend():
    return os.environ.get("EZG_BACKEND", "").strip().lower()


def gpu_available():
    """True if device="gpu" finds a GPU: the backend EZG_BACKEND names, or without it CUDA or Metal ("cpu": False)."""
    env = _env_backend()
    if env == "cpu":
        return False
    if env in ("hip", "amd", "rocm"):
        from ._hip import HipBackend
        return HipBackend.is_available()
    if env == "cuda":
        return CudaBackend.is_available()
    if env == "metal":
        return MetalBackend.is_available()
    return CudaBackend.is_available() or MetalBackend.is_available()


def why_no_gpu():
    """Why device="gpu" finds no GPU on this machine (a sentence), or None exactly when gpu_available()."""
    if gpu_available():
        return None
    import importlib.util
    import sys
    env = _env_backend()
    if env == "cpu":
        return "EZG_BACKEND=cpu turns the GPU off"
    if env in ("hip", "amd", "rocm"):
        return "EZG_BACKEND asks for the AMD (HIP) backend, which found no ROCm GPU (it needs libamdhip64.so and libhiprtc.so)"
    if env == "metal":
        return "EZG_BACKEND asks for the Metal backend, which found no Apple GPU (it needs macOS on Apple silicon and xcrun clang)"
    if sys.platform == "darwin" and env != "cuda":
        return "no Apple GPU was found by the Metal backend (it needs macOS on Apple silicon and xcrun clang)"
    from ._cuda import CUDA_IMPORT_ERROR
    if CUDA_IMPORT_ERROR is not None:
        return "numba.cuda could not be imported (%s: %s)" % (type(CUDA_IMPORT_ERROR).__name__, CUDA_IMPORT_ERROR)
    if importlib.util.find_spec("numba_cuda") is None:
        return 'numba-cuda is not installed; for an NVIDIA GPU: pip install "ezgillespz[gpu]"'
    return ("numba-cuda is installed but sees no CUDA GPU (no NVIDIA GPU, or its driver is missing or too old; "
            "numba.cuda.detect() says more)")


def no_gpu_error(what=None):
    """The RuntimeError every GPU engine raises when no GPU backend is found: what failed, why, and the CPU way out."""
    return RuntimeError("%sno GPU backend available: %s. device='cpu' runs on every CPU thread."
                        % (what + ": " if what else "", why_no_gpu() or "no GPU backend was found"))


def get_backend(name: str = "auto") -> "GpuBackend | None":
    """The backend to use: "cuda", "metal", "hip", "auto", or None for the CPU ("cpu").

    "auto" is CUDA if present, else Metal, unless the environment variable EZG_BACKEND names a backend
    (cuda / metal / hip / cpu): then "auto" (and so device="gpu") resolves to that one. The AMD backend ("hip") is
    opt-in this way until every engine has a HIP path; engines without one refuse it (refuse_hip)."""
    name = (name or "auto").lower()
    if name == "auto":
        env = os.environ.get("EZG_BACKEND", "").strip().lower()
        if env and env != "auto":
            name = env
    if name in ("cuda", "gpu"):
        return CudaBackend()
    if name == "metal":
        return MetalBackend()
    if name in ("hip", "amd", "rocm"):
        from ._hip import HipBackend
        return HipBackend()
    if name == "cpu":
        return None
    if name != "auto":
        raise ValueError("unknown GPU backend %r; use 'auto', 'cuda', 'metal', 'hip' or 'cpu'" % name)
    if CudaBackend.is_available():
        return CudaBackend()
    if MetalBackend.is_available():
        return MetalBackend()
    return None


def refuse_hip(be, what, instead=""):
    """Raise for an engine that has no HIP (AMD) path yet. Engines that build through KernelSpec run on HIP; engines
    with their own host code (the one-lane RDME engine, cloning, growth, SBML events) call this
    first; `instead` names an engine that does run there."""
    if be is not None and getattr(be, "name", be) == "hip":            # a backend, or its name
        raise NotImplementedError(
            "%s has no AMD (HIP) path yet; the HIP backend runs the species-centred, compact, generated and "
            "reaction-centred engines, the RDME warp engine, the network-free engine and the graph store. %s%s."
            % (what, (instead + "; or use device='cpu' here") if instead else "Use device='cpu' here", " (EZG_BACKEND=hip sends device='gpu' to HIP; unset it for CUDA or Metal)"
               if os.environ.get("EZG_BACKEND", "").strip().lower() in ("hip", "amd", "rocm") else ""))


def gpu_backend_name() -> str:
    """The backend `device="gpu"` resolves to on this machine."""
    b = get_backend("auto")
    return b.name if b else "cpu"


# ----------------------------------------------------------------------------- device buffers kept between segments
class _ReuseDevice:
    """Device buffers kept between segments, for an engine built with reuse_workspace=True (generated and rule-level
    GPU engines; the compact engine keeps its own named workspace). Segments allocate in the same order, so the k-th
    allocation of a segment takes the buffer of the k-th allocation of the previous segment when shape and dtype
    match, and a new one otherwise. Uploads overwrite a reused buffer entirely; arrays allocated without contents hold
    leftovers, as fresh device memory holds garbage, and every kernel writes them before reading. Results are copied
    to the host before a segment returns."""
    def __init__(self, be):
        self.be, self.slots, self.k = be, [], 0

    def start(self):
        self.k = 0
        return self

    def _get(self, shape, dtype):
        shape = tuple(int(v) for v in (shape if isinstance(shape, (tuple, list)) else (shape,)))
        dt, k = np.dtype(dtype), self.k
        self.k += 1
        if k < len(self.slots) and self.slots[k][0] == shape and self.slots[k][1] == dt:
            return self.slots[k][2]
        buf = self.be.device_array(shape, dt)
        if k < len(self.slots):
            self.slots[k] = (shape, dt, buf)
        else:
            self.slots.append((shape, dt, buf))
        return buf

    def device_array(self, shape, dtype):
        return self._get(shape, dtype)

    def to_device(self, a):
        a = np.ascontiguousarray(a)
        buf = self._get(a.shape, a.dtype)
        if hasattr(buf, "copy_to_device"):            # numba-cuda
            buf.copy_to_device(a)
        else:                                         # the Metal wrapper
            buf.copy_from(a)
        return buf

    def __getattr__(self, name):                      # synchronize, name, ... from the backend itself
        return getattr(self.be, name)


class _Direct:
    def __init__(self, be):
        self.be = be

    def start(self):
        return self.be


def reusing(be, enabled=True):
    """`.start()` gives the handle a segment allocates through: buffers kept between segments if enabled (the engine's
    reuse_workspace option; off by default), the backend itself otherwise."""
    return _ReuseDevice(be) if enabled else _Direct(be)
