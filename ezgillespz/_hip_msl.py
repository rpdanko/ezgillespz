r"""The package's hand-written Metal kernels as HIP C++ (AMD GPUs).

`_hip.hip_source` covers the kernels written once in Python and transpiled. Some engines instead carry a Metal kernel
written by hand (rdme/_metal_rdme.py, nf/_metal_nf.py, nf/_gstore_metal.py), because a group of lanes works on each walker: it shuffles between the lanes of
a SIMD group, takes ballots, and keeps its clock in Soft-FP64 since Metal has no doubles. An RDNA wavefront in wave32
mode is as wide as a Metal SIMD group (32 lanes), so the same cooperative code maps lane for lane:
  - simd_shuffle / simd_shuffle_up / simd_ballot -> __shfl / __shfl_up / __ballot at width 32; simdgroup_barrier -> a
    wavefront fence and the wave barrier;
  - the [[buffer(n)]] / [[thread_*]] signature -> an extern "C" __global__ function with its thread indices computed;
  - the Soft-FP64 clock block -> the same functions on native doubles. Soft-FP64 is IEEE-754 round-to-nearest-even, so
    the bits are the same (additions and comparisons only: there is no product to contract, and contraction is off).
    A source that also holds the Soft-FP64 math functions (functional rate laws) keeps both blocks as they are: integer
    code, so the bits are Metal's and the CPU's;
  - simd_sum / simd_prefix_inclusive_sum -> shuffles, for integers only (nf/_gstore_metal);
  - function constants -> constants of the specialised source; a `constant S& x` parameter -> the struct by value, or
    with struct_buffers a pointer to it in a device buffer.
What is not covered raises ValueError at conversion, never a kernel that could differ.

    src, names = msl_kernel_to_hip(msl_text)            # pure Python: runs without a GPU
"""
import re

from ._hip import FLAGS, msl_to_hip

WAVE_FLAGS = FLAGS + ["-mno-wavefrontsize64", "-std=c++17"]

WAVE_PRELUDE = r"""
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 32
#error "lanes-per-walker kernels need wave32 (a Metal SIMD group is 32 lanes)"
#endif
#define ulong unsigned long long
#define uint unsigned int
#define uchar unsigned char
#define ushort unsigned short
struct alignas(8) mu_uint2 { uint x, y; __host__ __device__ constexpr mu_uint2() : x(0), y(0) {}
                  __host__ __device__ constexpr mu_uint2(uint a, uint b) : x(a), y(b) {} };
struct alignas(8) mu_int2 { int x, y; __host__ __device__ constexpr mu_int2() : x(0), y(0) {}
                 __host__ __device__ constexpr mu_int2(int a, int b) : x(a), y(b) {} };
struct alignas(16) mu_uint4 { uint x, y, z, w; __host__ __device__ constexpr mu_uint4() : x(0), y(0), z(0), w(0) {}
                  __host__ __device__ constexpr mu_uint4(uint a, uint b, uint c, uint d) : x(a), y(b), z(c), w(d) {} };
struct alignas(16) mu_int4 { int x, y, z, w; __host__ __device__ constexpr mu_int4() : x(0), y(0), z(0), w(0) {}
                 __host__ __device__ constexpr mu_int4(int a, int b, int c, int d) : x(a), y(b), z(c), w(d) {} };
template <class T, class S> __device__ __forceinline__ T as_type(S s) { return __builtin_bit_cast(T, s); }
template <class T> __device__ __forceinline__ T select(T a, T b, bool c) { return c ? b : a; }
__device__ __forceinline__ uint popcount(uint x) { return (uint)__popc(x); }
__device__ __forceinline__ ulong popcount(ulong x) { return (ulong)__popcll(x); }
__device__ __forceinline__ uint clz(uint x) { return x ? (uint)__clz((int)x) : 32u; }
__device__ __forceinline__ ulong clz(ulong x) { return x ? (ulong)__clzll((long long)x) : 64ull; }
__device__ __forceinline__ uint ctz(uint x) { return x ? (uint)(__ffs((int)x) - 1) : 32u; }
__device__ __forceinline__ ulong ctz(ulong x) { return x ? (ulong)(__ffsll((long long)x) - 1) : 64ull; }
__device__ __forceinline__ ulong mulhi(ulong a, ulong b) { return __umul64hi(a, b); }
__device__ __forceinline__ uint mulhi(uint a, uint b) { return __umulhi(a, b); }
template <class T> __device__ __forceinline__ T _mu_shfl(T v, uint l) {
    if constexpr (sizeof(T) == 8) { return __builtin_bit_cast(T, __shfl(__builtin_bit_cast(long long, v), (int)l, 32)); }
    else if constexpr (sizeof(T) == 4) { return __builtin_bit_cast(T, __shfl(__builtin_bit_cast(int, v), (int)l, 32)); }
    else { return (T)__shfl((int)v, (int)l, 32); }
}
template <class T> __device__ __forceinline__ T _mu_shfl_up(T v, uint d) {
    if constexpr (sizeof(T) == 8) { return __builtin_bit_cast(T, __shfl_up(__builtin_bit_cast(long long, v), d, 32)); }
    else if constexpr (sizeof(T) == 4) { return __builtin_bit_cast(T, __shfl_up(__builtin_bit_cast(int, v), d, 32)); }
    else { return (T)__shfl_up((int)v, d, 32); }
}
__device__ __forceinline__ void _mu_wave_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}
"""

# added when a source uses them (nf/_gstore_metal). Integers only: their sum does not depend on the order of the lanes
WAVE_SUMS = r"""
template <class T> __device__ __forceinline__ T _mu_wave_sum(T v) {
    static_assert(__is_integral(T), "simd_sum: integers only");
    for (uint m = 16; m > 0; m >>= 1) v += _mu_shfl(v, (uint)__lane_id() ^ m);
    return v;
}
template <class T> __device__ __forceinline__ T _mu_wave_prefix_sum(T v) {
    static_assert(__is_integral(T), "simd_prefix_inclusive_sum: integers only");
    const uint lane = (uint)__lane_id();
    for (uint d = 1; d < 32u; d <<= 1) {
        const T y = _mu_shfl_up(v, d);
        if (lane >= d) v += y;
    }
    return v;
}
"""

# nf/_f64_msl.F64_CLOCK_MSL's functions, by the same names, on native doubles
F64_CLOCK_HIP = r"""
typedef ulong f64_t;
__device__ const ulong F64_SIGN = 0x8000000000000000UL;
__device__ const ulong F64_EXP  = 0x7FF0000000000000UL;
__device__ const ulong F64_MANT = 0x000FFFFFFFFFFFFFUL;
__device__ const ulong F64_INF  = 0x7FF0000000000000UL;
__device__ const ulong F64_QNAN = 0x7FF8000000000000UL;
static __device__ __forceinline__ double _mu_d(f64_t a) { return __builtin_bit_cast(double, a); }
static __device__ __forceinline__ f64_t _mu_b(double a) { return __builtin_bit_cast(f64_t, a); }
static __device__ __forceinline__ bool f64_isnan(f64_t a) { return (a & ~F64_SIGN) > F64_INF; }
static __device__ __forceinline__ f64_t f64_neg(f64_t a) { return a ^ F64_SIGN; }
static __device__ __forceinline__ f64_t f64_fabs(f64_t a) { return a & ~F64_SIGN; }
static __device__ __forceinline__ f64_t f64_from_f32(float x) { return _mu_b((double)x); }
static __device__ __forceinline__ f64_t f64_add(f64_t a, f64_t b) { return _mu_b(_mu_d(a) + _mu_d(b)); }
static __device__ __forceinline__ f64_t f64_add_pos_f32(f64_t a, float b) { return _mu_b(_mu_d(a) + (double)b); }
static __device__ __forceinline__ f64_t f64_sub(f64_t a, f64_t b) { return _mu_b(_mu_d(a) - _mu_d(b)); }
static __device__ __forceinline__ bool f64_eq(f64_t a, f64_t b) { return _mu_d(a) == _mu_d(b); }
static __device__ __forceinline__ bool f64_ne(f64_t a, f64_t b) { return _mu_d(a) != _mu_d(b); }
static __device__ __forceinline__ bool f64_lt(f64_t a, f64_t b) { return _mu_d(a) < _mu_d(b); }
static __device__ __forceinline__ bool f64_le(f64_t a, f64_t b) { return _mu_d(a) <= _mu_d(b); }
static __device__ __forceinline__ bool f64_gt(f64_t a, f64_t b) { return _mu_d(a) > _mu_d(b); }
static __device__ __forceinline__ bool f64_ge(f64_t a, f64_t b) { return _mu_d(a) >= _mu_d(b); }
"""

_FC = re.compile(r"(?m)^\s*constant\s+(\w+)\s+(\w+)\s*\[\[\s*function_constant\((\d+)\)\s*\]\]\s*;")
_SIG = re.compile(r"kernel\s+void\s+(\w+)\s*\((.*?)\)\s*\{", re.S)
_INDEX = {"thread_position_in_grid": "(uint)(blockIdx.x * blockDim.x + threadIdx.x)",
          "thread_index_in_simdgroup": "(uint)__lane_id()",
          "threadgroup_position_in_grid": "(uint)blockIdx.x",
          "thread_position_in_threadgroup": "(uint)threadIdx.x",
          "simdgroup_index_in_threadgroup": "(uint)(threadIdx.x / 32u)",
          "threads_per_threadgroup": "(uint)blockDim.x"}


def require_wave32(arch, what):
    """Raise unless `arch` runs wave32: RDNA (gfx10 and later) does, GCN and CDNA (gfx9xx) have 64-lane waves only."""
    if not re.match(r"gfx1\d[0-9a-f]{2}$", arch):
        raise NotImplementedError("%s needs a GPU with 32-lane wavefronts (RDNA, gfx10 or later); this one is %s. "
                                  "Use device='cpu' here." % (what, arch))


def _sig_params(params, src):
    """A kernel's parameter list with its preprocessor conditionals resolved. gstore_params writes
    `#if HAS_PARAMS` / `#else` / `#endif` between parameters; a directive cannot stay inside the converted signature,
    so each `#if NAME` is decided here from the source's own `#define NAME <integer>`."""
    if "#" not in params:
        return params
    out, live = [], []
    for line in params.split("\n"):
        w = line.strip()
        m = re.match(r"#\s*if\s+(\w+)$", w)
        if m:
            d = re.search(r"(?m)^[ \t]*#[ \t]*define[ \t]+%s[ \t]+(-?\d+)[ \t]*$" % m.group(1), src)
            if not d:
                raise ValueError("kernel signature: #if %s without a '#define %s <integer>' in the source" % (m.group(1),) * 2)
            live.append(int(d.group(1)) != 0)
        elif re.match(r"#\s*else$", w) and live:
            live[-1] = not live[-1]
        elif re.match(r"#\s*endif$", w) and live:
            live.pop()
        elif w.startswith("#"):
            raise ValueError("kernel signature: directive not handled: %r" % w)
        elif all(live):
            out.append(line)
    if live:
        raise ValueError("kernel signature: #if without #endif")
    return "\n".join(out)


def writable_buffers(src, name):
    """Positions, among kernel `name`'s [[buffer]] parameters, of those it may write (`device T*`, not const)."""
    for m in _SIG.finditer(src):
        if m.group(1) == name:
            bufs = [q for q in _sig_params(m.group(2), src).split(",") if re.search(r"\[\[\s*buffer\(", q)]
            return tuple(i for i, q in enumerate(bufs)
                         if not re.match(r"\s*(constant\b|const\s+device\b|device\s+const\b)", q))
    raise ValueError("no kernel %s in the Metal source" % name)


def _signature(params, struct_buffers=False):
    """(HIP parameter list, the lines that compute the thread indices) of an MSL kernel's parameter list."""
    out, pre = [], []
    for p in [q.strip() for q in params.split(",") if q.strip()]:
        m = re.match(r"(.*?)\s*\[\[\s*(\w+)(?:\((\d+)\))?\s*\]\]$", p, re.S)
        if not m:
            raise ValueError("kernel parameter without an attribute: %r" % p)
        decl, attr = m.group(1).strip(), m.group(2)
        if attr == "buffer":
            st = re.match(r"constant\s+(\w+)\s*&\s*(\w+)$", decl)
            if st and struct_buffers:
                out.append("const %s* __restrict__ _p_%s" % st.groups())
                pre.append("    const %s& %s = *_p_%s;" % (st.group(1), st.group(2), st.group(2)))
            elif st:                                                       # a struct: by value
                out.append("%s %s" % st.groups())
            else:
                out.append(re.sub(r"\b(device|constant)\s+", "", re.sub(r"\bconst\s+device\b", "const", decl)))
        elif attr in _INDEX:
            pre.append("    uint %s = %s;" % (decl.split()[-1], _INDEX[attr]))
        else:
            raise ValueError("kernel attribute not handled: [[%s]] in %r" % (attr, p))
    return out, pre


def msl_kernel_to_hip(src, constants=(), struct_buffers=False):
    """A hand-written Metal kernel source as HIP C++: (source, kernel names). constants: ((index, value), ...) of the
    Metal function constants (one not given is 0, as in an unspecialised Metal pipeline)."""
    from .nf import _f64_msl
    t = src
    if _f64_msl.F64_CLOCK_MSL in t:
        if _f64_msl.F64_MATH_MSL not in t:                                 # the math functions use the soft block's internals
            t = t.replace(_f64_msl.F64_CLOCK_MSL, F64_CLOCK_HIP)
    elif re.search(r"\bf64_\w+\s*\(", t) or ("f64_t" in t and "typedef ulong f64_t;" not in t):
        raise ValueError("Soft-FP64 used without the clock block")
    fc = {int(k): int(v) for k, v in constants}
    t = _FC.sub(lambda m: "static __device__ constexpr %s %s = %d;" % (m.group(1), m.group(2), fc.get(int(m.group(3)), 0)), t)
    names = []

    def entry(m):
        params, pre = _signature(_sig_params(m.group(2), src), struct_buffers)
        names.append(m.group(1))
        return 'extern "C" __global__ void %s(\n    %s)\n{\n%s\n' % (m.group(1), ",\n    ".join(params), "\n".join(pre))

    t = _SIG.sub(entry, t)
    if not names:
        raise ValueError("no kernel in the Metal source")
    t = re.sub(r"\(ulong\)\s*\(simd_vote::vote_t\)\s*simd_ballot\(", "(ulong)__ballot(", t)
    t = re.sub(r"\(simd_vote::vote_t\)\s*(?=simd_ballot\()", "", t)
    t = re.sub(r"\bsimd_ballot\(", "(ulong)__ballot(", t)
    t = re.sub(r"\bsimd_shuffle_up\(", "_mu_shfl_up(", t)
    t = re.sub(r"\bsimd_shuffle\(", "_mu_shfl(", t)
    sums = WAVE_SUMS if re.search(r"\bsimd_(sum|prefix_inclusive_sum)\(", t) else ""
    t = re.sub(r"\bsimd_prefix_inclusive_sum\(", "_mu_wave_prefix_sum(", t)
    t = re.sub(r"\bsimd_sum\(", "_mu_wave_sum(", t)
    t = re.sub(r"(?m)^inline\b", "static __device__ inline", t)
    t = re.sub(r"\bsimdgroup_barrier\(\s*mem_flags::\w+\s*\)", "_mu_wave_sync()", t)
    t = re.sub(r"\b(u?int[24])\b", r"mu_\1", t)
    t = re.sub(r"(?m)^\s*#pragma\s+clang\s+fp\s+contract\(\w+\)\s*$", "", t)       # one at the top covers it all
    left = re.findall(r"\b(simd_\w+|simdgroup_\w+|quad_\w+|threadgroup_barrier|atomic_\w+|threadgroup|function_constant)\b", t)
    if left:
        raise ValueError("Metal constructs without a HIP form here: %s" % ", ".join(sorted(set(left))))
    return "#pragma clang fp contract(off)\n" + WAVE_PRELUDE + sums + msl_to_hip(t), names
