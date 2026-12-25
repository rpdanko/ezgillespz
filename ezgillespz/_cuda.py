"""numba.cuda if it can be imported, otherwise a stand-in, so that the CPU engines work on machines without CUDA.

numba-cuda raises at import time when it cannot find the CUDA runtime library (for example, numba-cuda installed
without its [cu12] extra on a machine with no CUDA toolkit). The GPU engines then fail with a clear message when
they are built; everything that runs on the CPU is unaffected.

libdevice is imported separately: if it is missing, only the native integer intrinsics below are unavailable
(the kernels fall back to their portable helpers); CUDA itself still works.
"""
try:
    from numba import cuda
    CUDA_IMPORT_ERROR = None
except Exception as _e:                                    # pragma: no cover - depends on the machine
    CUDA_IMPORT_ERROR = _e

    class _NoCuda:
        def is_available(self):
            return False

        def __getattr__(self, name):
            raise ImportError("numba.cuda could not be imported (%s: %s). The GPU engines need numba-cuda with the CUDA "
                              "runtime: pip install \"numba-cuda[cu12]\". The CPU engines work without it."
                              % (type(CUDA_IMPORT_ERROR).__name__, CUDA_IMPORT_ERROR))

    cuda = _NoCuda()

cuda_popc64 = cuda_umul64hi = cuda_clz64 = None
LIBDEVICE_IMPORT_ERROR = None
if CUDA_IMPORT_ERROR is None:
    try:
        from numba.cuda import libdevice
        import numpy as np

        # Native NVIDIA integer operations used in every SSA event. Plain functions; CudaBackend compiles them as
        # device functions lazily and checks them on the device against exact integer answers before use.
        def cuda_popc64(v):
            return libdevice.popcll(np.int64(v))

        def cuda_umul64hi(a, b):
            return np.uint64(libdevice.umul64hi(np.int64(a), np.int64(b)))

        def cuda_clz64(v):
            return libdevice.clzll(np.int64(v))
    except Exception as _e:                                # pragma: no cover - depends on the installation
        LIBDEVICE_IMPORT_ERROR = _e


_NOFMA = []


def install_nofma():
    """After this, a GPU kernel whose final code NVVM generates (a kernel compiled without link-time optimisation) is
    compiled without fused multiply-add, so its floating-point arithmetic rounds as on the CPU. Kernels linked with LTO
    are not touched: for those nvJitLink generates the final code with its own FMA setting (on), and an fma=0 given to
    NVVM for the LTO-IR does not reach it (docs/KNOWN_ISSUES.md #28). So a kernel that needs this has to be compiled
    without LTO as well: kernel_nofma() does both."""
    if _NOFMA:
        return
    try:
        from numba.cuda.cudadrv import nvvm
    except Exception:
        return
    orig = getattr(nvvm, "compile_ir", None)
    if orig is None:
        return

    def compile_ir(llvmir, **options):
        if "gen-lto" not in options and not options.get("fastmath"):
            options["fma"] = False
        return orig(llvmir, **options)
    nvvm.compile_ir = compile_ir
    _NOFMA.append(orig)


def kernel_nofma(kernel):
    """A CUDA kernel made by cuda.jit and not yet compiled -> the same kernel, set to be compiled without link-time
    optimisation and without fused multiply-add (install_nofma). For every GPU kernel whose code does floating-point
    arithmetic that has to round as on the CPU: the functional-rate evaluators of the generated, compact and network-free
    kernels (KernelSpec(nofma=True); nf.fn_kernel's generated modules). Device functions need nothing: they are compiled
    with the kernel that calls them.

    Why not cuda.jit(lto=False): in numba-cuda 0.30 the decorator form @cuda.jit(lto=False) drops the option (the kernel
    is still linked with LTO, and FMA comes back in the code that runs); only cuda.jit(func, lto=False) keeps it. This
    sets the dispatcher's option directly, which is what that call does. tests/test_ptx.py checks the code that runs."""
    install_nofma()
    opts = getattr(kernel, "targetoptions", None)
    if opts is None:                    # the CUDA simulator's kernels: nothing is compiled
        return kernel
    if not _NOFMA:
        raise RuntimeError("kernel_nofma: this numba-cuda has no numba.cuda.cudadrv.nvvm.compile_ir to patch, so "
                           "fused multiply-add cannot be switched off and GPU = CPU would not hold for this kernel "
                           "(tested with numba-cuda 0.30; docs/KNOWN_ISSUES.md #28)")
    if getattr(kernel, "overloads", None):
        raise RuntimeError("kernel_nofma: the kernel is already compiled")
    opts["lto"] = False
    return kernel

