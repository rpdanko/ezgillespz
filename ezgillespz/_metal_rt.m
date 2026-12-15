/* Minimal Metal host runtime for ezgillespz, called from Python through ctypes.
 *
 * The whole point is to keep the Python side dependency-free: one Objective-C file compiled with the Xcode
 * command-line tools into a dylib, exposing plain C functions for compiling Metal Shading Language, allocating
 * buffers and dispatching compute kernels. Objects handed to Python are retained here and freed by mrt_release.
 *
 * Every entry point that creates or touches Objective-C / Metal objects wraps its body in @autoreleasepool
 * because Python's main thread does not run an NSRunLoop; otherwise NS_RETURNS_INNER_POINTER methods like
 * -[MTLBuffer contents] and transient command buffers/encoders would accumulate in an undrained root pool.
 *
 * Compile:  xcrun clang -fobjc-arc -O2 -dynamiclib -framework Metal -framework Foundation -o rt.dylib rt.m
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <os/lock.h>
#import <stdatomic.h>
#import <stdlib.h>
#import <string.h>

static _Thread_local char g_err[262144];
static os_unfair_lock g_buffer_lock = OS_UNFAIR_LOCK_INIT;
static _Atomic(uint64_t) g_live_buffer_bytes = 0;

/* ---------------------------------------------------------------------------
 * Strictly bounded, thread-safe MTLBuffer recycler/pool
 *
 * Buckets buffers by (storage_mode, sub-power-of-2 size class) with at most
 * 12.5% internal fragmentation above 4 KiB. Popped LIFO per bucket for
 * cache/TLB warmth; evicted globally LRU when adding a buffer would exceed
 * g_pool_max_bytes. Buffers larger than g_pool_max_single are never cached.
 * --------------------------------------------------------------------------- */

#define POOL_NUM_MODES   6
#define POOL_NUM_BUCKETS 160
#define LIVE_HASH_BITS   11
#define LIVE_HASH_SIZE   (1U << LIVE_HASH_BITS)
#define LIVE_HASH_MASK   (LIVE_HASH_SIZE - 1U)

typedef struct mrt_buf_node {
    void *ptr;                        /* CF-retained id<MTLBuffer> */
    void *dev;                        /* non-owning MTLDevice pointer */
    size_t alloc_len;                 /* b.length */
    uint8_t mode;                     /* 0..5 */
    uint8_t poolable;                 /* 1 if allocated to bucket size & <= max_single */
    int16_t bucket_idx;               /* 0..POOL_NUM_BUCKETS-1, or -1 */
    struct mrt_buf_node *hash_next;   /* live hash chain */
    struct mrt_buf_node *bucket_prev; /* pool bucket DLL */
    struct mrt_buf_node *bucket_next;
    struct mrt_buf_node *lru_prev;    /* global LRU DLL (head = MRU, tail = LRU) */
    struct mrt_buf_node *lru_next;
} mrt_buf_node_t;

static mrt_buf_node_t *g_live_ht[LIVE_HASH_SIZE];
static mrt_buf_node_t *g_pool_buckets[POOL_NUM_MODES][POOL_NUM_BUCKETS];
static mrt_buf_node_t *g_lru_head = NULL;
static mrt_buf_node_t *g_lru_tail = NULL;

static uint64_t g_pool_max_bytes  = 256ULL * 1024ULL * 1024ULL;
static uint64_t g_pool_max_single = 128ULL * 1024ULL * 1024ULL;
static int      g_pool_cfg_init   = 0;

static uint64_t g_pooled_bytes    = 0;
static uint64_t g_pooled_count    = 0;
static uint64_t g_pool_hits       = 0;
static uint64_t g_pool_misses     = 0;
static uint64_t g_pool_evictions  = 0;

static inline size_t _ptr_hash(const void *p) {
    uintptr_t x = (uintptr_t)p;
    x ^= x >> 16;
    x *= (uintptr_t)0x9E3779B97F4A7C15ULL;
    return (size_t)((x >> (64 - LIVE_HASH_BITS)) & LIVE_HASH_MASK);
}

static inline int _pool_enabled(void) {
    const char *e = getenv("EZG_METAL_BUF_POOL");
    if (!e || !e[0]) return 1;
    if ((e[0] == '0' && e[1] == '\0') ||
        strcmp(e, "false") == 0 || strcmp(e, "FALSE") == 0 ||
        strcmp(e, "off") == 0 || strcmp(e, "OFF") == 0) {
        return 0;
    }
    return 1;
}

static void _pool_init_limits_locked(void) {
    if (g_pool_cfg_init) return;
    g_pool_cfg_init = 1;
    const char *em = getenv("EZG_METAL_BUF_POOL_MAX_MB");
    if (em && em[0]) {
        char *end = NULL;
        long long mb = strtoll(em, &end, 10);
        if (end != em && *end == '\0' && mb >= 0 && mb <= 4096) {
            g_pool_max_bytes = (uint64_t)mb * 1024ULL * 1024ULL;
        }
    }
    const char *es = getenv("EZG_METAL_BUF_POOL_MAX_SINGLE_MB");
    if (es && es[0]) {
        char *end = NULL;
        long long mb = strtoll(es, &end, 10);
        if (end != es && *end == '\0' && mb >= 0 && mb <= 4096) {
            g_pool_max_single = (uint64_t)mb * 1024ULL * 1024ULL;
        }
    }
    if (g_pool_max_single > g_pool_max_bytes) {
        g_pool_max_single = g_pool_max_bytes;
    }
}

static inline int _pool_bucket(size_t sz, size_t *bucket_sz_out) {
    if (sz <= 256) {
        *bucket_sz_out = 256;
        return 0;
    }
    if (sz <= 4096) {
        unsigned msb = 63U - (unsigned)__builtin_clzll((unsigned long long)(sz - 1));
        *bucket_sz_out = (size_t)1ULL << (msb + 1U);
        return (int)(msb - 7U);
    }
    unsigned msb = 63U - (unsigned)__builtin_clzll((unsigned long long)(sz - 1));
    if (msb > 30U) {
        *bucket_sz_out = sz;
        return -1;
    }
    unsigned shift = msb - 3U;
    size_t step = (size_t)1ULL << shift;
    size_t q = (sz + step - 1U) >> shift;
    *bucket_sz_out = q << shift;
    int idx = 5 + (int)(msb - 12U) * 8 + (int)(q - 9U);
    return (idx >= 0 && idx < POOL_NUM_BUCKETS) ? idx : -1;
}

static inline void _live_insert_locked(mrt_buf_node_t *node) {
    size_t h = _ptr_hash(node->ptr);
    node->hash_next = g_live_ht[h];
    g_live_ht[h] = node;
}

static inline mrt_buf_node_t *_live_remove_locked(void *p) {
    size_t h = _ptr_hash(p);
    mrt_buf_node_t **pp = &g_live_ht[h];
    while (*pp) {
        mrt_buf_node_t *cur = *pp;
        if (cur->ptr == p) {
            *pp = cur->hash_next;
            cur->hash_next = NULL;
            return cur;
        }
        pp = &cur->hash_next;
    }
    return NULL;
}

static inline void _pool_unlink_locked(mrt_buf_node_t *node) {
    /* Unlink from bucket DLL */
    if (node->bucket_prev) {
        node->bucket_prev->bucket_next = node->bucket_next;
    } else {
        g_pool_buckets[node->mode][node->bucket_idx] = node->bucket_next;
    }
    if (node->bucket_next) {
        node->bucket_next->bucket_prev = node->bucket_prev;
    }
    node->bucket_prev = NULL;
    node->bucket_next = NULL;

    /* Unlink from global LRU DLL */
    if (node->lru_prev) {
        node->lru_prev->lru_next = node->lru_next;
    } else {
        g_lru_head = node->lru_next;
    }
    if (node->lru_next) {
        node->lru_next->lru_prev = node->lru_prev;
    } else {
        g_lru_tail = node->lru_prev;
    }
    node->lru_prev = NULL;
    node->lru_next = NULL;

    g_pooled_bytes -= node->alloc_len;
    g_pooled_count -= 1;
}

static inline void _pool_push_locked(mrt_buf_node_t *node) {
    /* Push to bucket head (LIFO for cache/TLB locality) */
    mrt_buf_node_t *bh = g_pool_buckets[node->mode][node->bucket_idx];
    node->bucket_prev = NULL;
    node->bucket_next = bh;
    if (bh) bh->bucket_prev = node;
    g_pool_buckets[node->mode][node->bucket_idx] = node;

    /* Push to global LRU head (MRU) */
    node->lru_prev = NULL;
    node->lru_next = g_lru_head;
    if (g_lru_head) {
        g_lru_head->lru_prev = node;
    } else {
        g_lru_tail = node;
    }
    g_lru_head = node;

    g_pooled_bytes += node->alloc_len;
    g_pooled_count += 1;
}

static void _free_detached_nodes(mrt_buf_node_t *list) {
    if (!list) return;
    @autoreleasepool {
        while (list) {
            mrt_buf_node_t *next = list->lru_next;
            id obj = CFBridgingRelease(list->ptr);
            (void)obj;
            free(list);
            list = next;
        }
    }
}

void mrt_pool_clear(void) {
    mrt_buf_node_t *detached = NULL;
    os_unfair_lock_lock(&g_buffer_lock);
    detached = g_lru_head;
    g_lru_head = NULL;
    g_lru_tail = NULL;
    memset(g_pool_buckets, 0, sizeof(g_pool_buckets));
    g_pooled_bytes = 0;
    g_pooled_count = 0;
    os_unfair_lock_unlock(&g_buffer_lock);
    _free_detached_nodes(detached);
}

void ezg_metal_pool_clear(void) {
    mrt_pool_clear();
}

uint64_t mrt_pool_bytes(void) {
    os_unfair_lock_lock(&g_buffer_lock);
    uint64_t v = g_pooled_bytes;
    os_unfair_lock_unlock(&g_buffer_lock);
    return v;
}

uint64_t mrt_pool_count(void) {
    os_unfair_lock_lock(&g_buffer_lock);
    uint64_t v = g_pooled_count;
    os_unfair_lock_unlock(&g_buffer_lock);
    return v;
}

void mrt_pool_stats(uint64_t *bytes_out, uint64_t *count_out,
                    uint64_t *hits_out, uint64_t *misses_out,
                    uint64_t *evictions_out,
                    uint64_t *max_bytes_out, uint64_t *max_single_out) {
    os_unfair_lock_lock(&g_buffer_lock);
    _pool_init_limits_locked();
    if (bytes_out)      *bytes_out      = g_pooled_bytes;
    if (count_out)      *count_out      = g_pooled_count;
    if (hits_out)       *hits_out       = g_pool_hits;
    if (misses_out)     *misses_out     = g_pool_misses;
    if (evictions_out)  *evictions_out  = g_pool_evictions;
    if (max_bytes_out)  *max_bytes_out  = g_pool_max_bytes;
    if (max_single_out) *max_single_out = g_pool_max_single;
    os_unfair_lock_unlock(&g_buffer_lock);
}

void mrt_pool_configure(uint64_t max_bytes, uint64_t max_single_bytes) {
    mrt_buf_node_t *evict_list = NULL;
    os_unfair_lock_lock(&g_buffer_lock);
    g_pool_cfg_init = 1;
    g_pool_max_bytes = max_bytes;
    g_pool_max_single = max_single_bytes <= max_bytes ? max_single_bytes : max_bytes;
    /* Pass 1: evict entries exceeding max_single so smaller LRU buffers are not needlessly dropped. */
    mrt_buf_node_t *cur = g_lru_tail;
    while (cur) {
        mrt_buf_node_t *prev = cur->lru_prev;
        if (cur->alloc_len > g_pool_max_single) {
            _pool_unlink_locked(cur);
            g_pool_evictions += 1;
            cur->lru_next = evict_list;
            evict_list = cur;
        }
        cur = prev;
    }
    /* Pass 2: evict globally LRU until pooled_bytes fits within max_bytes. */
    while (g_lru_tail && g_pooled_bytes > g_pool_max_bytes) {
        mrt_buf_node_t *old = g_lru_tail;
        _pool_unlink_locked(old);
        g_pool_evictions += 1;
        old->lru_next = evict_list;
        evict_list = old;
    }
    os_unfair_lock_unlock(&g_buffer_lock);
    _free_detached_nodes(evict_list);
}

static void seterr(NSString *s) {
    if (!s) {
        if (g_err[0] != '\0') g_err[0] = '\0';
        return;
    }
    const char *u = s.UTF8String;
    snprintf(g_err, sizeof g_err, "%s", u ? u : "unknown error");
}

const char *mrt_error(void) {
    return g_err;
}

/* The system device is a process-wide singleton; it never needs releasing. */
void *mrt_device(void) {
    static id<MTLDevice> dev = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ dev = MTLCreateSystemDefaultDevice(); });
    if (!dev) {
        seterr(@"MTLCreateSystemDefaultDevice returned nil (no Metal device)");
        return NULL;
    }
    seterr(nil);
    return (__bridge void *)dev;
}

const char *mrt_device_name(void) {
    static char name_buf[256];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        @autoreleasepool {
            id<MTLDevice> dev = (__bridge id<MTLDevice>)mrt_device();
            snprintf(name_buf, sizeof name_buf, "%s", (dev && dev.name) ? (dev.name.UTF8String ?: "") : "");
        }
    });
    return name_buf;
}

uint64_t mrt_device_recommended_max_working_set_size(void) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)mrt_device();
        if (!dev) return 0;
        if (@available(macOS 10.15, *)) return dev.recommendedMaxWorkingSetSize;
        return 0;
    }
}

uint64_t mrt_device_current_allocated_size(void) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)mrt_device();
        if (!dev) return 0;
        if (@available(macOS 10.13, *)) return dev.currentAllocatedSize;
        return 0;
    }
}

void mrt_release(void *p) {
    if (!p) return;
    mrt_buf_node_t *evict_list = NULL;
    os_unfair_lock_lock(&g_buffer_lock);
    mrt_buf_node_t *node = _live_remove_locked(p);
    if (node) {
        atomic_fetch_sub(&g_live_buffer_bytes, (uint64_t)node->alloc_len);
        _pool_init_limits_locked();
        if (node->poolable &&
            node->bucket_idx >= 0 &&
            node->bucket_idx < POOL_NUM_BUCKETS &&
            node->mode < POOL_NUM_MODES &&
            _pool_enabled() &&
            g_pool_max_bytes > 0 &&
            (uint64_t)node->alloc_len <= g_pool_max_single &&
            (uint64_t)node->alloc_len <= g_pool_max_bytes) {
            uint64_t avail_limit = g_pool_max_bytes - (uint64_t)node->alloc_len;
            while (g_lru_tail && g_pooled_bytes > avail_limit) {
                mrt_buf_node_t *old = g_lru_tail;
                _pool_unlink_locked(old);
                g_pool_evictions += 1;
                old->lru_next = evict_list;
                evict_list = old;
            }
            if (g_pooled_bytes <= avail_limit) {
                _pool_push_locked(node);
                os_unfair_lock_unlock(&g_buffer_lock);
                if (evict_list) _free_detached_nodes(evict_list);
                return;
            }
        }
        os_unfair_lock_unlock(&g_buffer_lock);
        if (evict_list) _free_detached_nodes(evict_list);
        free(node);
        @autoreleasepool {
            id obj = CFBridgingRelease(p);
            (void)obj;
        }
        return;
    }
    os_unfair_lock_unlock(&g_buffer_lock);
    @autoreleasepool {
        id obj = CFBridgingRelease(p);
        (void)obj;
    }
}

uint64_t mrt_live_buffer_bytes(void) { return atomic_load(&g_live_buffer_bytes); }

/* Compile MSL source into a library. Returns NULL and fills mrt_error() on failure. */
void *mrt_library(void *dev, const char *src) {
    @autoreleasepool {
        NSError *err = nil;
        NSString *source = [NSString stringWithUTF8String:src];
        if (!source) {
            seterr(@"MSL source is not valid UTF-8");
            return NULL;
        }
        MTLCompileOptions *opts = [MTLCompileOptions new];
        // no fast math: the fixed-point arithmetic and the log are exactness-critical
        if (@available(macOS 15.0, *))
            opts.mathMode = MTLMathModeSafe;
        else
            opts.fastMathEnabled = NO;
        id<MTLLibrary> lib = [(__bridge id<MTLDevice>)dev newLibraryWithSource:source options:opts error:&err];
        if (!lib) {
            seterr(err ? err.localizedDescription : @"library compilation failed");
            return NULL;
        }
        seterr(nil);
        return (__bridge_retained void *)lib;
    }
}

/* Compute pipeline for a function in a compiled library, with optional int64 function constants
 * and optional threadGroupSizeIsMultipleOfThreadExecutionWidth hint.
 */
void *mrt_pipeline_fc_ex(void *lib, const char *name,
                         const int64_t *vals, const int *idxs, int nconst,
                         int tg_mult_of_tew) {
    @autoreleasepool {
        NSError *err = nil;
        NSString *fname = [NSString stringWithUTF8String:name];
        id<MTLLibrary> library = (__bridge id<MTLLibrary>)lib;
        id<MTLFunction> fn = nil;
        if (nconst > 0 && vals && idxs) {
            MTLFunctionConstantValues *fcv = [MTLFunctionConstantValues new];
            for (int i = 0; i < nconst; i++) {
                int64_t v = vals[i];
                [fcv setConstantValue:&v type:MTLDataTypeLong atIndex:(NSUInteger)idxs[i]];
            }
            fn = [library newFunctionWithName:fname constantValues:fcv error:&err];
            if (!fn) {
                seterr(err ? err.localizedDescription
                           : [NSString stringWithFormat:@"function '%@' specialization failed", fname]);
                return NULL;
            }
        } else {
            fn = [library newFunctionWithName:fname];
            if (!fn) {
                seterr([NSString stringWithFormat:@"function '%@' not found in the library", fname]);
                return NULL;
            }
        }
        MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
        desc.computeFunction = fn;
        desc.label = fname;
        if (tg_mult_of_tew) {
            desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
        }
        id<MTLComputePipelineState> ps = [library.device
            newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone
            reflection:nil error:&err];
        if (!ps) {
            seterr(err ? err.localizedDescription : @"pipeline creation failed");
            return NULL;
        }
        seterr(nil);
        return (__bridge_retained void *)ps;
    }
}

void *mrt_pipeline_fc(void *lib, const char *name, const int64_t *vals, const int *idxs, int nconst) {
    return mrt_pipeline_fc_ex(lib, name, vals, idxs, nconst, 0);
}

void *mrt_pipeline_ex(void *lib, const char *name, int tg_mult_of_tew) {
    return mrt_pipeline_fc_ex(lib, name, NULL, NULL, 0, tg_mult_of_tew);
}

void *mrt_pipeline(void *lib, const char *name) {
    return mrt_pipeline_fc_ex(lib, name, NULL, NULL, 0, 0);
}

NSUInteger mrt_pipeline_thread_execution_width(void *pipe) {
    @autoreleasepool {
        return [(__bridge id<MTLComputePipelineState>)pipe threadExecutionWidth];
    }
}

NSUInteger mrt_pipeline_max_total_threads_per_threadgroup(void *pipe) {
    @autoreleasepool {
        return [(__bridge id<MTLComputePipelineState>)pipe maxTotalThreadsPerThreadgroup];
    }
}

NSUInteger mrt_pipeline_static_threadgroup_memory_length(void *pipe) {
    @autoreleasepool {
        return [(__bridge id<MTLComputePipelineState>)pipe staticThreadgroupMemoryLength];
    }
}

/* Allocate a Metal buffer with the requested storage/cache/hazard options:
 *   mode 0: Shared (default)
 *   mode 1: Shared | HazardTrackingModeUntracked
 *   mode 2: Private
 *   mode 3: Private | HazardTrackingModeUntracked
 *   mode 4: Shared | CPUCacheModeWriteCombined
 *   mode 5: Shared | CPUCacheModeWriteCombined | HazardTrackingModeUntracked
 */
void *mrt_buffer_opts(void *dev, size_t length, int mode) {
    if (!dev) {
        seterr(@"null Metal device");
        return NULL;
    }
    int norm_mode = (mode >= 0 && mode < POOL_NUM_MODES) ? mode : 0;
    size_t req = length > 0 ? length : 1;
    size_t bucket_sz = req;
    int bidx = -1;
    int try_pool = 0;

    if (_pool_enabled()) {
        bidx = _pool_bucket(req, &bucket_sz);
        os_unfair_lock_lock(&g_buffer_lock);
        _pool_init_limits_locked();
        if (bidx >= 0 && g_pool_max_bytes > 0 && (uint64_t)bucket_sz <= g_pool_max_single) {
            try_pool = 1;
            mrt_buf_node_t *hit = g_pool_buckets[norm_mode][bidx];
            while (hit && (hit->dev != dev || hit->alloc_len < req)) {
                hit = hit->bucket_next;
            }
            if (hit) {
                _pool_unlink_locked(hit);
                _live_insert_locked(hit);
                atomic_fetch_add(&g_live_buffer_bytes, (uint64_t)hit->alloc_len);
                g_pool_hits += 1;
                os_unfair_lock_unlock(&g_buffer_lock);
                return hit->ptr;
            }
            g_pool_misses += 1;
        }
        os_unfair_lock_unlock(&g_buffer_lock);
    }

    @autoreleasepool {
        MTLResourceOptions opts = MTLResourceStorageModeShared;
        switch (norm_mode) {
            case 1: opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked; break;
            case 2: opts = MTLResourceStorageModePrivate; break;
            case 3: opts = MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked; break;
            case 4: opts = MTLResourceStorageModeShared | MTLResourceCPUCacheModeWriteCombined; break;
            case 5: opts = MTLResourceStorageModeShared | MTLResourceCPUCacheModeWriteCombined | MTLResourceHazardTrackingModeUntracked; break;
            default: opts = MTLResourceStorageModeShared; break;
        }
        size_t alloc_req = try_pool ? bucket_sz : req;
        id<MTLBuffer> b = [(__bridge id<MTLDevice>)dev newBufferWithLength:(NSUInteger)alloc_req
                                                                   options:opts];
        if (!b) {
            /* If allocation failed while the pool holds cached buffers, drain the pool and retry once. */
            if (mrt_pool_bytes() > 0) {
                mrt_pool_clear();
                b = [(__bridge id<MTLDevice>)dev newBufferWithLength:(NSUInteger)alloc_req
                                                             options:opts];
            }
            if (!b) {
                seterr(@"buffer allocation failed");
                return NULL;
            }
        }
        mrt_buf_node_t *node = (mrt_buf_node_t *)calloc(1, sizeof(mrt_buf_node_t));
        if (!node) {
            seterr(@"buffer metadata allocation failed");
            return NULL;
        }
        void *retained = (__bridge_retained void *)b;
        size_t actual_len = (size_t)b.length;
        int can_pool = try_pool && (actual_len >= bucket_sz);
        node->ptr = retained;
        node->dev = dev;
        node->alloc_len = actual_len;
        node->mode = (uint8_t)norm_mode;
        node->poolable = (uint8_t)(can_pool ? 1 : 0);
        node->bucket_idx = (int16_t)(can_pool ? bidx : -1);

        os_unfair_lock_lock(&g_buffer_lock);
        _live_insert_locked(node);
        atomic_fetch_add(&g_live_buffer_bytes, (uint64_t)node->alloc_len);
        os_unfair_lock_unlock(&g_buffer_lock);
        seterr(nil);
        return retained;
    }
}

/* A shared-storage buffer: on Apple silicon the CPU sees the same memory the GPU reads and writes. */
void *mrt_buffer(void *dev, size_t length) {
    return mrt_buffer_opts(dev, length, 0);
}

int mrt_blit_copy(void *queue, void *src, void *dst, size_t nbytes) {
    @autoreleasepool {
        if (nbytes == 0) { seterr(nil); return 0; }
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (!cb || !blit) { seterr(@"blit command encoder creation failed"); return -1; }
        [blit copyFromBuffer:(__bridge id<MTLBuffer>)src sourceOffset:0
                    toBuffer:(__bridge id<MTLBuffer>)dst destinationOffset:0
                        size:(NSUInteger)nbytes];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) { seterr(cb.error.localizedDescription); return -1; }
        seterr(nil);
        return 0;
    }
}

int mrt_blit_fill(void *queue, void *dst, size_t nbytes, uint8_t value) {
    @autoreleasepool {
        if (nbytes == 0) { seterr(nil); return 0; }
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (!cb || !blit) { seterr(@"blit command encoder creation failed"); return -1; }
        [blit fillBuffer:(__bridge id<MTLBuffer>)dst range:NSMakeRange(0, (NSUInteger)nbytes) value:value];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) { seterr(cb.error.localizedDescription); return -1; }
        seterr(nil);
        return 0;
    }
}

void *mrt_contents(void *buf) {
    @autoreleasepool {
        return [(__bridge id<MTLBuffer>)buf contents];
    }
}

size_t mrt_length(void *buf) {
    @autoreleasepool {
        return [(__bridge id<MTLBuffer>)buf length];
    }
}

uint64_t mrt_gpu_address(void *buf) {
    @autoreleasepool {
        if (!buf) return 0;
        if (@available(macOS 13.0, *))
            return [(__bridge id<MTLBuffer>)buf gpuAddress];
        return 0;
    }
}

void *mrt_queue(void *dev) {
    @autoreleasepool {
        id<MTLCommandQueue> q = [(__bridge id<MTLDevice>)dev newCommandQueue];
        if (!q) {
            seterr(@"command queue creation failed");
            return NULL;
        }
        seterr(nil);
        return (__bridge_retained void *)q;
    }
}

static void _record_gpu_seconds(id<MTLCommandBuffer> cb, double *gpu_seconds) {
    if (!gpu_seconds) return;
    if (@available(macOS 10.15, *)) {
        CFTimeInterval start = cb.GPUStartTime;
        CFTimeInterval end = cb.GPUEndTime;
        *gpu_seconds = end > start ? end - start : 0.0;
    } else {
        *gpu_seconds = 0.0;
    }
}

static inline BOOL _supports_non_uniform_tg(id<MTLDevice> dev) {
    static BOOL cached = NO;
    static void *cached_dev = NULL;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        id<MTLDevice> sys_dev = (__bridge id<MTLDevice>)mrt_device();
        cached_dev = (__bridge void *)sys_dev;
        if (@available(macOS 10.15, *)) {
            cached = sys_dev ? [sys_dev supportsFamily:MTLGPUFamilyApple4] : NO;
        }
    });
    if ((__bridge void *)dev == cached_dev) return cached;
    if (@available(macOS 10.15, *)) {
        return [dev supportsFamily:MTLGPUFamilyApple4];
    }
    return NO;
}

static void _dispatch_1d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> ps,
                         size_t count, size_t tpb, int by_threads) {
    if (by_threads) {
        if (_supports_non_uniform_tg(ps.device)) {
            [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpb, 1, 1)];
        } else {
            size_t groups = (count + tpb - 1) / tpb;
            [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpb, 1, 1)];
        }
    } else {
        [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpb, 1, 1)];
    }
}

static inline void _bind_buffers_l(id<MTLComputeCommandEncoder> enc,
                                   void **bufs, const int *buf_idxs,
                                   const long *buf_offsets, int nbufs) {
    if (nbufs <= 0 || !bufs || !buf_idxs) return;
    if (nbufs <= 31) {
        int contiguous = 1;
        for (int i = 0; i < nbufs; i++) {
            if (buf_idxs[i] != i) { contiguous = 0; break; }
        }
        if (contiguous) {
            __unsafe_unretained id<MTLBuffer> tmp_b[31];
            NSUInteger tmp_o[31];
            if (buf_offsets) {
                for (int i = 0; i < nbufs; i++) {
                    tmp_b[i] = (__bridge id<MTLBuffer>)bufs[i];
                    tmp_o[i] = (NSUInteger)buf_offsets[i];
                }
            } else {
                for (int i = 0; i < nbufs; i++) {
                    tmp_b[i] = (__bridge id<MTLBuffer>)bufs[i];
                    tmp_o[i] = 0;
                }
            }
            [enc setBuffers:tmp_b offsets:tmp_o withRange:NSMakeRange(0, (NSUInteger)nbufs)];
            return;
        }
    }
    for (int i = 0; i < nbufs; i++) {
        if (buf_idxs[i] < 0) continue;
        [enc setBuffer:(__bridge id<MTLBuffer>)bufs[i]
                offset:(buf_offsets ? (NSUInteger)buf_offsets[i] : 0)
               atIndex:(NSUInteger)buf_idxs[i]];
    }
}

static inline void _bind_buffers_sz(id<MTLComputeCommandEncoder> enc,
                                    void **bufs, const int *buf_idxs,
                                    const size_t *buf_offsets, int nbufs) {
    if (nbufs <= 0 || !bufs || !buf_idxs) return;
    if (nbufs <= 31) {
        int contiguous = 1;
        for (int i = 0; i < nbufs; i++) {
            if (buf_idxs[i] != i) { contiguous = 0; break; }
        }
        if (contiguous) {
            __unsafe_unretained id<MTLBuffer> tmp_b[31];
            NSUInteger tmp_o[31];
            if (buf_offsets) {
                for (int i = 0; i < nbufs; i++) {
                    tmp_b[i] = (__bridge id<MTLBuffer>)bufs[i];
                    tmp_o[i] = (NSUInteger)buf_offsets[i];
                }
            } else {
                for (int i = 0; i < nbufs; i++) {
                    tmp_b[i] = (__bridge id<MTLBuffer>)bufs[i];
                    tmp_o[i] = 0;
                }
            }
            [enc setBuffers:tmp_b offsets:tmp_o withRange:NSMakeRange(0, (NSUInteger)nbufs)];
            return;
        }
    }
    for (int i = 0; i < nbufs; i++) {
        if (buf_idxs[i] < 0) continue;
        [enc setBuffer:(__bridge id<MTLBuffer>)bufs[i]
                offset:(buf_offsets ? (NSUInteger)buf_offsets[i] : 0)
               atIndex:(NSUInteger)buf_idxs[i]];
    }
}

static inline void _use_resources_ro(id<MTLComputeCommandEncoder> enc, void **res, int nres) {
    if (!res || nres <= 0) return;
    __unsafe_unretained id<MTLResource> stack_buf[64];
    int cnt = 0;
    for (int i = 0; i < nres; i++) {
        if (res[i]) {
            if (cnt < 64) {
                stack_buf[cnt++] = (__bridge id<MTLResource>)res[i];
            } else {
                [enc useResource:(__bridge id<MTLBuffer>)res[i] usage:MTLResourceUsageRead];
            }
        }
    }
    if (cnt > 0) {
        [enc useResources:stack_buf count:(NSUInteger)cnt usage:MTLResourceUsageRead];
    }
}

/* Asynchronous single compute dispatch with optional buffer offsets and read-only indirect resources. */
void *mrt_submit_res(void *queue, void *pipe, size_t groups, size_t tpb,
                     void **bufs, int *buf_idxs, long *buf_offsets, int nbufs,
                     void **res, int nres,
                     void *scal, int *scal_idxs, long *scal_offsets, int nscal) {
    @autoreleasepool {
        if (!queue || !pipe) { seterr(@"null queue or pipeline"); return NULL; }
        id<MTLCommandQueue> q  = (__bridge id<MTLCommandQueue>)queue;
        id<MTLComputePipelineState> ps = (__bridge id<MTLComputePipelineState>)pipe;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!cb || !enc) { seterr(@"command buffer/encoder creation failed"); return NULL; }
        [enc setComputePipelineState:ps];
        _bind_buffers_l(enc, bufs, buf_idxs, buf_offsets, nbufs);
        _use_resources_ro(enc, res, nres);
        if (scal && nscal > 0 && scal_idxs && scal_offsets)
            for (int j = 0; j < nscal; j++)
                if (scal_idxs[j] >= 0)
                    [enc setBuffer:(__bridge id<MTLBuffer>)scal
                            offset:(NSUInteger)scal_offsets[j]
                           atIndex:(NSUInteger)scal_idxs[j]];
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpb, 1, 1)];
        [enc endEncoding];
        [cb commit];
        seterr(nil);
        return (__bridge_retained void *)cb;
    }
}

/* Full single-kernel synchronous dispatch supporting non-uniform threads, per-buffer byte offsets,
 * indirect read-only resources (Metal 3 bindless pointers), inline setBytes, and scalar slab bindings.
 */
int mrt_dispatch_full(void *queue, void *pipe, size_t count, size_t tpb, int by_threads,
                      void **bufs, int *buf_idxs, long *buf_offsets, int nbufs,
                      void **res, int nres,
                      const void *inline_bytes, size_t inline_len, int inline_idx,
                      void *scal, int *scal_idxs, long *scal_offsets, int nscal,
                      size_t tg_bytes,
                      double *gpu_seconds) {
    @autoreleasepool {
        if (!queue || !pipe) { seterr(@"null queue or pipeline"); return -1; }
        if (count == 0) { if (gpu_seconds) *gpu_seconds = 0.0; seterr(nil); return 0; }
        id<MTLCommandQueue> q  = (__bridge id<MTLCommandQueue>)queue;
        id<MTLComputePipelineState> ps = (__bridge id<MTLComputePipelineState>)pipe;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!cb || !enc) { seterr(@"command buffer/encoder creation failed"); return -1; }
        if (ps.label) cb.label = ps.label;
        [enc setComputePipelineState:ps];
        _bind_buffers_l(enc, bufs, buf_idxs, buf_offsets, nbufs);
        _use_resources_ro(enc, res, nres);
        if (inline_bytes && inline_len > 0 && inline_idx >= 0)
            [enc setBytes:inline_bytes length:(NSUInteger)inline_len atIndex:(NSUInteger)inline_idx];
        if (scal && nscal > 0 && scal_idxs && scal_offsets)
            for (int j = 0; j < nscal; j++)
                if (scal_idxs[j] >= 0)
                    [enc setBuffer:(__bridge id<MTLBuffer>)scal
                            offset:(NSUInteger)scal_offsets[j]
                           atIndex:(NSUInteger)scal_idxs[j]];
        if (tg_bytes > 0)
            [enc setThreadgroupMemoryLength:(NSUInteger)tg_bytes atIndex:0];
        _dispatch_1d(enc, ps, count, tpb, by_threads);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        _record_gpu_seconds(cb, gpu_seconds);
        if (cb.error) { seterr(cb.error.localizedDescription); return -1; }
        seterr(nil);
        return 0;
    }
}

int mrt_dispatch_ex(void *queue, void *pipe, size_t groups, size_t tpb,
                    void **bufs, int *buf_idxs, int nbufs,
                    const void *inline_bytes, size_t inline_len, int inline_idx,
                    void *scal, int *scal_idxs, long *scal_offsets, int nscal,
                    double *gpu_seconds) {
    return mrt_dispatch_full(queue, pipe, groups, tpb, 0,
                             bufs, buf_idxs, NULL, nbufs,
                             NULL, 0,
                             inline_bytes, inline_len, inline_idx,
                             scal, scal_idxs, scal_offsets, nscal,
                             0,
                             gpu_seconds);
}

int mrt_dispatch_res(void *queue, void *pipe, size_t groups, size_t tpb,
                     void **bufs, int *buf_idxs, long *buf_offsets, int nbufs,
                     void **res, int nres,
                     void *scal, int *scal_idxs, long *scal_offsets, int nscal,
                     double *gpu_seconds) {
    return mrt_dispatch_full(queue, pipe, groups, tpb, 0,
                             bufs, buf_idxs, buf_offsets, nbufs,
                             res, nres,
                             NULL, 0, -1,
                             scal, scal_idxs, scal_offsets, nscal,
                             0,
                             gpu_seconds);
}

int mrt_dispatch_threads(void *queue, void *pipe, size_t total_threads, size_t tpb,
                         void **bufs, int *buf_idxs, int nbufs,
                         void *scal, int *scal_idxs, long *scal_offsets, int nscal,
                         double *gpu_seconds) {
    return mrt_dispatch_full(queue, pipe, total_threads, tpb, 1,
                             bufs, buf_idxs, NULL, nbufs,
                             NULL, 0,
                             NULL, 0, -1,
                             scal, scal_idxs, scal_offsets, nscal,
                             0,
                             gpu_seconds);
}

int mrt_dispatch(void *queue, void *pipe, size_t groups, size_t tpb,
                 void **bufs, int *buf_idxs, int nbufs,
                 void *scal, int *scal_idxs, long *scal_offsets, int nscal,
                 double *gpu_seconds) {
    return mrt_dispatch_full(queue, pipe, groups, tpb, 0,
                             bufs, buf_idxs, NULL, nbufs,
                             NULL, 0,
                             NULL, 0, -1,
                             scal, scal_idxs, scal_offsets, nscal,
                             0,
                             gpu_seconds);
}

/* Batched compute dispatch: encode multiple compute ops (e.g., init + chunks*walk) into a single
 * MTLCommandBuffer, either inside one compute encoder with buffer barriers (single_encoder != 0)
 * or separate compute encoders in the same command buffer (single_encoder == 0).
 * Supports inline setBytes, indirect read-only resources, non-uniform dispatchThreads, threadgroup
 * memory length, and async wait.
 */
typedef struct {
    void *pipe;
    size_t count;          /* groups if by_threads == 0, else total_threads */
    size_t tpb;
    int by_threads;
    void **bufs;
    size_t *buf_offsets;   /* optional; NULL means all 0 */
    int *buf_idxs;
    int nbufs;
    void **res;            /* optional read-only indirect resources */
    int nres;
    const void *inline_bytes;
    size_t inline_len;
    int inline_idx;
    size_t tg_bytes;       /* optional dynamic threadgroup memory length at index 0 */
    int repeat;
} mrt_op_t;

static id<MTLCommandBuffer> _encode_batch_cb(void *queue, const mrt_op_t *ops, int nops, int single_encoder) {
    if (!queue || nops < 0 || (nops > 0 && !ops)) {
        seterr(@"invalid batch arguments");
        return nil;
    }
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
    id<MTLCommandBuffer> cb = [q commandBuffer];
    if (!cb) { seterr(@"command buffer creation failed"); return nil; }
    if (single_encoder) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) { seterr(@"compute encoder creation failed"); return nil; }
        int dispatched = 0;
        for (int k = 0; k < nops; k++) {
            const mrt_op_t *op = &ops[k];
            if (op->count == 0 || op->repeat <= 0) continue;
            if (!op->pipe) { [enc endEncoding]; seterr(@"null pipeline in batch op"); return nil; }
            id<MTLComputePipelineState> ps = (__bridge id<MTLComputePipelineState>)op->pipe;
            [enc setComputePipelineState:ps];
            _bind_buffers_sz(enc, op->bufs, op->buf_idxs, op->buf_offsets, op->nbufs);
            _use_resources_ro(enc, op->res, op->nres);
            if (op->inline_bytes && op->inline_len > 0 && op->inline_idx >= 0) {
                [enc setBytes:op->inline_bytes length:(NSUInteger)op->inline_len
                      atIndex:(NSUInteger)op->inline_idx];
            }
            if (op->tg_bytes > 0) {
                [enc setThreadgroupMemoryLength:(NSUInteger)op->tg_bytes atIndex:0];
            }
            for (int r = 0; r < op->repeat; r++) {
                if (dispatched > 0) {
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                _dispatch_1d(enc, ps, op->count, op->tpb, op->by_threads);
                dispatched++;
            }
        }
        [enc endEncoding];
    } else {
        for (int k = 0; k < nops; k++) {
            const mrt_op_t *op = &ops[k];
            if (op->count == 0 || op->repeat <= 0) continue;
            if (!op->pipe) { seterr(@"null pipeline in batch op"); return nil; }
            id<MTLComputePipelineState> ps = (__bridge id<MTLComputePipelineState>)op->pipe;
            for (int r = 0; r < op->repeat; r++) {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (!enc) { seterr(@"compute encoder creation failed"); return nil; }
                [enc setComputePipelineState:ps];
                _bind_buffers_sz(enc, op->bufs, op->buf_idxs, op->buf_offsets, op->nbufs);
                _use_resources_ro(enc, op->res, op->nres);
                if (op->inline_bytes && op->inline_len > 0 && op->inline_idx >= 0) {
                    [enc setBytes:op->inline_bytes length:(NSUInteger)op->inline_len
                          atIndex:(NSUInteger)op->inline_idx];
                }
                if (op->tg_bytes > 0) {
                    [enc setThreadgroupMemoryLength:(NSUInteger)op->tg_bytes atIndex:0];
                }
                _dispatch_1d(enc, ps, op->count, op->tpb, op->by_threads);
                [enc endEncoding];
            }
        }
    }
    [cb commit];
    return cb;
}

void *mrt_submit_batch(void *queue, const mrt_op_t *ops, int nops, int single_encoder) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = _encode_batch_cb(queue, ops, nops, single_encoder);
        if (!cb) return NULL;
        seterr(nil);
        return (__bridge_retained void *)cb;
    }
}

int mrt_wait_cb(void *cb_ptr, double *gpu_seconds) {
    @autoreleasepool {
        if (!cb_ptr) { seterr(@"null command buffer"); return -1; }
        id<MTLCommandBuffer> cb = CFBridgingRelease(cb_ptr);
        [cb waitUntilCompleted];
        _record_gpu_seconds(cb, gpu_seconds);
        if (cb.error) { seterr(cb.error.localizedDescription); return -1; }
        seterr(nil);
        return 0;
    }
}

typedef struct {
    void *pipe;
    size_t groups;
    size_t tpb;
    void **bufs;
    long *buf_offsets;
    int *buf_idxs;
    int nbufs;
    int repeat;
} mrt_res_op_t;

void *mrt_submit_batch_res(void *queue, const mrt_res_op_t *ops, int nops, void **res, int nres) {
    @autoreleasepool {
        if (!queue || nops < 0 || (nops > 0 && !ops)) {
            seterr(@"invalid batch_res arguments");
            return NULL;
        }
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!cb || !enc) { seterr(@"command buffer/encoder creation failed"); return NULL; }
        _use_resources_ro(enc, res, nres);
        int dispatched = 0;
        for (int k = 0; k < nops; k++) {
            const mrt_res_op_t *op = &ops[k];
            if (op->groups == 0 || op->repeat <= 0) continue;
            if (!op->pipe) { [enc endEncoding]; seterr(@"null pipeline in batch_res op"); return NULL; }
            id<MTLComputePipelineState> ps = (__bridge id<MTLComputePipelineState>)op->pipe;
            [enc setComputePipelineState:ps];
            _bind_buffers_l(enc, op->bufs, op->buf_idxs, op->buf_offsets, op->nbufs);
            for (int r = 0; r < op->repeat; r++) {
                if (dispatched > 0) {
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                [enc dispatchThreadgroups:MTLSizeMake(op->groups, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(op->tpb, 1, 1)];
                dispatched++;
            }
        }
        [enc endEncoding];
        [cb commit];
        seterr(nil);
        return (__bridge_retained void *)cb;
    }
}

int mrt_dispatch_batch(void *queue, const mrt_op_t *ops, int nops, int single_encoder,
                       double *gpu_seconds) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = _encode_batch_cb(queue, ops, nops, single_encoder);
        if (!cb) return -1;
        [cb waitUntilCompleted];
        _record_gpu_seconds(cb, gpu_seconds);
        if (cb.error) { seterr(cb.error.localizedDescription); return -1; }
        seterr(nil);
        return 0;
    }
}

/* Multi-slice concurrent dispatch for per-parameter-set constant-buffer binding (GpuEngineGP).
 * Each slice s binds kt_buf at byte offset kt_offsets[s] (must be 256-byte aligned for constant AS),
 * binds a 2-int64 header {slice_offs[s], slice_counts[s]} inline via setBytes at slice_idx,
 * and dispatches ceil(slice_counts[s] / tpb) threadgroups inside one concurrent compute encoder.
 */
int mrt_dispatch_slices(void *queue, void *pipe, size_t tpb,
                        void **bufs, int *buf_idxs, int nbufs,
                        const void *inline_bytes, size_t inline_len, int inline_idx,
                        void *kt_buf, int kt_idx, int slice_idx,
                        const long *kt_offsets, const long *slice_offs,
                        const long *slice_counts, int nslices, int concurrent,
                        int repeat, double *gpu_seconds) {
    @autoreleasepool {
        if (!queue || !pipe) { seterr(@"null queue or pipeline"); return -1; }
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        id<MTLComputePipelineState> ps = (__bridge id<MTLComputePipelineState>)pipe;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        if (!cb) { seterr(@"command buffer creation failed"); return -1; }
        id<MTLBuffer> kt = (__bridge id<MTLBuffer>)kt_buf;
        int nrep = repeat > 0 ? repeat : 1;
        for (int r = 0; r < nrep; r++) {
            id<MTLComputeCommandEncoder> enc = nil;
            if (concurrent) {
                if (@available(macOS 10.14, *))
                    enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            }
            if (!enc) enc = [cb computeCommandEncoder];
            if (!enc) { seterr(@"compute encoder creation failed"); return -1; }
            [enc setComputePipelineState:ps];
            _bind_buffers_l(enc, bufs, buf_idxs, NULL, nbufs);
            if (inline_bytes && inline_len > 0 && inline_idx >= 0)
                [enc setBytes:inline_bytes length:inline_len atIndex:(NSUInteger)inline_idx];
            for (int s = 0; s < nslices; s++) {
                long cnt = slice_counts[s];
                if (cnt <= 0) continue;
                long hdr[2] = { slice_offs[s], cnt };
                size_t tpb_s = (size_t)cnt < tpb ? (((size_t)cnt + 31) & ~(size_t)31) : tpb;
                if (tpb_s < 32) tpb_s = 32;
                if (tpb_s > tpb) tpb_s = tpb;
                size_t groups = ((size_t)cnt + tpb_s - 1) / tpb_s;
                [enc setBuffer:kt offset:(NSUInteger)kt_offsets[s] atIndex:(NSUInteger)kt_idx];
                [enc setBytes:hdr length:sizeof(hdr) atIndex:(NSUInteger)slice_idx];
                [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpb_s, 1, 1)];
            }
            [enc endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        _record_gpu_seconds(cb, gpu_seconds);
        if (cb.error) { seterr(cb.error.localizedDescription); return -1; }
        seterr(nil);
        return 0;
    }
}
