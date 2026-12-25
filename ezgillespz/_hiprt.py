r"""Compile HIP C++ at run time (hiprtc) and launch it (HIP module API) through ctypes - no Python package needed.

ROCm ships libhiprtc.so and libamdhip64.so; this module binds the calls the HIP backend (`_hip.py`) needs, so the
package's AMD path depends on nothing that pip must fetch. Linux ROCm only.

    from ezgillespz import _hiprt
    rt = _hiprt.Runtime()                                  # hipInit + device 0
    mod = rt.compile(src, ["-O3", "-ffp-contract=off"])    # hiprtc -> code object -> hipModuleLoadData
    f = mod.function("kern")
    d = rt.to_device(np_array); o = rt.empty(n, np.uint64)
    rt.launch(f, grid, block, [d, o, np.uint32(n)])        # device buffers and numpy scalars, in parameter order
    rt.sync(); host = o.get()

Errors raise HipError with the API name and the HIP error string; a compile failure carries hiprtc's log.
"""
import ctypes as C
import os

import numpy as np

_CT = {"u8": C.c_uint64, "i8": C.c_int64, "u4": C.c_uint32, "i4": C.c_int32, "f4": C.c_float, "f8": C.c_double,
       "u2": C.c_uint16, "i2": C.c_int16, "u1": C.c_uint8, "i1": C.c_int8, "b1": C.c_bool}


class HipError(RuntimeError):
    pass


def _lib(names):
    roots = [os.environ.get("ROCM_PATH", ""), "/opt/rocm"]
    last = None
    for nm in names:
        for r in roots:
            p = os.path.join(r, "lib", nm) if r else nm
            try:
                return C.CDLL(p)
            except OSError as e:
                last = e
        try:
            return C.CDLL(nm)
        except OSError as e:
            last = e
    raise HipError("cannot load %s: %s" % (names, last))


class DeviceArray:
    def __init__(self, rt, ptr, nbytes, dtype, shape):
        self.rt, self.ptr, self.nbytes, self.dtype, self.shape = rt, ptr, nbytes, np.dtype(dtype), tuple(shape)

    def get(self):
        out = np.empty(self.shape, self.dtype)
        if self.nbytes:
            self.rt._ck(self.rt.hip.hipMemcpyDtoH(out.ctypes.data_as(C.c_void_p), self.ptr, C.c_size_t(self.nbytes)),
                        "hipMemcpyDtoH")
        return out

    def free(self):
        if self.ptr:
            self.rt.hip.hipFree(self.ptr)
            self.ptr = None


class _HostBlock:
    """Page-locked host memory; freed when the last numpy view of it goes."""

    def __init__(self, hip, ptr):
        self.hip, self.ptr = hip, ptr

    def __del__(self):
        try:
            self.hip.hipHostFree(C.c_void_p(self.ptr))
        except Exception:
            pass


class Module:
    def __init__(self, rt, handle, code, log):
        self.rt, self.handle, self.code, self.log = rt, handle, code, log

    def function(self, name):
        f = C.c_void_p()
        self.rt._ck(self.rt.hip.hipModuleGetFunction(C.byref(f), self.handle, name.encode()), "hipModuleGetFunction")
        return f


class Runtime:
    def __init__(self, device=0):
        self.hip = _lib(["libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6"])
        self.rtc = _lib(["libhiprtc.so", "libhiprtc.so.7", "libhiprtc.so.6"])
        h, r = self.hip, self.rtc
        h.hipGetErrorString.restype = C.c_char_p
        r.hiprtcGetErrorString.restype = C.c_char_p
        h.hipModuleLaunchKernel.argtypes = [C.c_void_p] + [C.c_uint] * 6 + [C.c_uint, C.c_void_p,
                                                                            C.POINTER(C.c_void_p), C.c_void_p]
        h.hipMemcpyHtoD.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t]
        h.hipMemcpyDtoH.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t]
        h.hipFree.argtypes = [C.c_void_p]
        h.hipMemset.argtypes = [C.c_void_p, C.c_int, C.c_size_t]
        h.hipHostMalloc.argtypes = [C.POINTER(C.c_void_p), C.c_size_t, C.c_uint]
        h.hipHostFree.argtypes = [C.c_void_p]
        h.hipModuleLoadData.argtypes = [C.POINTER(C.c_void_p), C.c_void_p]
        h.hipModuleGetFunction.argtypes = [C.POINTER(C.c_void_p), C.c_void_p, C.c_char_p]
        self._ck(h.hipInit(0), "hipInit")
        n = C.c_int()
        self._ck(h.hipGetDeviceCount(C.byref(n)), "hipGetDeviceCount")
        if n.value <= device:
            raise HipError("no HIP device %d (%d found)" % (device, n.value))
        self._ck(h.hipSetDevice(device), "hipSetDevice")
        buf = C.create_string_buffer(256)
        self._ck(h.hipDeviceGetName(buf, 256, device), "hipDeviceGetName")
        self.name = buf.value.decode(errors="replace")
        v = C.c_int()
        self._ck(h.hipRuntimeGetVersion(C.byref(v)), "hipRuntimeGetVersion")
        self.runtime_version = v.value

    def _ck(self, err, what):
        if err:
            s = self.hip.hipGetErrorString(err)
            raise HipError("%s failed: %d %s" % (what, err, s.decode() if s else "?"))

    # ------------------------------------------------------------------ compile
    def compile(self, src, options=(), name="kern.hip"):
        r = self.rtc
        prog = C.c_void_p()
        e = r.hiprtcCreateProgram(C.byref(prog), src.encode(), name.encode(), 0, None, None)
        if e:
            raise HipError("hiprtcCreateProgram: %s" % r.hiprtcGetErrorString(e).decode())
        opts = (C.c_char_p * len(options))(*[o.encode() for o in options])
        e = r.hiprtcCompileProgram(prog, len(options), opts)
        n = C.c_size_t()
        r.hiprtcGetProgramLogSize(prog, C.byref(n))
        lg = C.create_string_buffer(max(1, n.value))
        r.hiprtcGetProgramLog(prog, lg)
        log = lg.value.decode(errors="replace")
        if e:
            r.hiprtcDestroyProgram(C.byref(prog))
            raise HipError("hiprtcCompileProgram: %s\n%s" % (r.hiprtcGetErrorString(e).decode(), log))
        r.hiprtcGetCodeSize(prog, C.byref(n))
        code = C.create_string_buffer(n.value)
        r.hiprtcGetCode(prog, code)
        r.hiprtcDestroyProgram(C.byref(prog))
        mod = C.c_void_p()
        self._ck(self.hip.hipModuleLoadData(C.byref(mod), code), "hipModuleLoadData")
        return Module(self, mod, code.raw, log)

    # ------------------------------------------------------------------ memory
    def empty(self, shape, dtype):
        shape = (shape,) if np.isscalar(shape) else tuple(shape)
        nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        p = C.c_void_p()
        self._ck(self.hip.hipMalloc(C.byref(p), C.c_size_t(max(1, nbytes))), "hipMalloc")
        return DeviceArray(self, p, nbytes, dtype, shape)

    def to_device(self, a):
        a = np.ascontiguousarray(a)
        d = self.empty(a.shape, a.dtype)
        if a.nbytes:
            self._ck(self.hip.hipMemcpyHtoD(d.ptr, a.ctypes.data_as(C.c_void_p), C.c_size_t(a.nbytes)),
                     "hipMemcpyHtoD")
        return d

    def host_array(self, shape, dtype):
        """An uninitialised numpy array in page-locked memory (copies to and from the GPU at full rate); an ordinary
        array when none can be had."""
        dtype = np.dtype(dtype)
        nbytes = int(np.prod(shape)) * dtype.itemsize
        p = C.c_void_p()
        if not nbytes or self.hip.hipHostMalloc(C.byref(p), C.c_size_t(nbytes), C.c_uint(0)) or not p.value:
            return np.empty(shape, dtype)
        raw = type("_HostBuf", (C.c_ubyte * nbytes,), {}).from_address(p.value)
        raw.block = _HostBlock(self.hip, p.value)                # every view's base chain holds raw
        return np.frombuffer(raw, np.uint8).view(dtype).reshape(shape)

    def upload(self, d, offset, host_ptr, nbytes):
        """nbytes from host address host_ptr into device array d at byte `offset`."""
        self._ck(self.hip.hipMemcpyHtoD(C.c_void_p(d.ptr.value + offset), C.c_void_p(host_ptr), C.c_size_t(nbytes)),
                 "hipMemcpyHtoD")

    def download(self, d, host_ptr, nbytes):
        self._ck(self.hip.hipMemcpyDtoH(C.c_void_p(host_ptr), d.ptr, C.c_size_t(nbytes)), "hipMemcpyDtoH")

    def zero(self, d):
        if d.nbytes:
            self._ck(self.hip.hipMemset(d.ptr, 0, C.c_size_t(d.nbytes)), "hipMemset")

    def mem_info(self):
        free, total = C.c_size_t(), C.c_size_t()
        self._ck(self.hip.hipMemGetInfo(C.byref(free), C.byref(total)), "hipMemGetInfo")
        return free.value, total.value

    # ------------------------------------------------------------------ launch
    def launch(self, fn, grid, block, args, shared=0):
        keep = []
        for a in args:
            if isinstance(a, DeviceArray):
                keep.append(C.c_void_p(a.ptr.value))
            elif isinstance(a, bytes):                           # a struct passed by value, packed to its C layout
                keep.append(C.create_string_buffer(a, len(a)))
            elif isinstance(a, np.generic):
                keep.append(_CT[a.dtype.str[1:]](a.item()))
            else:
                raise TypeError("launch takes DeviceArray, numpy scalars or bytes (a struct), not %r" % type(a))
        params = (C.c_void_p * len(keep))(*[C.cast(C.pointer(k), C.c_void_p) for k in keep])
        g = tuple(grid) + (1,) * (3 - len(tuple(grid)))
        b = tuple(block) + (1,) * (3 - len(tuple(block)))
        self._ck(self.hip.hipModuleLaunchKernel(fn, *g, *b, shared, None, params, None), "hipModuleLaunchKernel")

    def sync(self):
        self._ck(self.hip.hipDeviceSynchronize(), "hipDeviceSynchronize")
