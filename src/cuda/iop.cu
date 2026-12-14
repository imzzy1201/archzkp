#include "archzkp/iop/iop.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace archzkp::cuda {

namespace {

inline void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error in ") + what + ": " + cudaGetErrorString(err));
    }
}

inline size_t align_up_256(size_t n) noexcept {
    return (n + 255ULL) & ~size_t(255ULL);
}

inline uint32_t host_ctz_u64(uint64_t x) noexcept {
    if (x == 0ULL) return 64U;
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_ctzll(x));
#else
    uint32_t n = 0U;
    while ((x & 1ULL) == 0ULL) {
        x >>= 1U;
        ++n;
    }
    return n;
#endif
}

inline uint32_t host_popcount_u64(uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_popcountll(x));
#else
    uint32_t n = 0U;
    while (x != 0ULL) {
        x &= (x - 1ULL);
        ++n;
    }
    return n;
#endif
}

template <typename T>
struct DeviceBuf {
    T* ptr = nullptr;
    size_t cap = 0;

    DeviceBuf() = default;
    explicit DeviceBuf(size_t count, const char* what) { alloc(count, what); }
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    DeviceBuf(DeviceBuf&& o) noexcept : ptr(o.ptr), cap(o.cap) {
        o.ptr = nullptr;
        o.cap = 0;
    }
    DeviceBuf& operator=(DeviceBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            cap = o.cap;
            o.ptr = nullptr;
            o.cap = 0;
        }
        return *this;
    }
    ~DeviceBuf() { reset(); }

    void alloc(size_t count, const char* what) {
        reset();
        if (count > 0) {
            check_cuda(cudaMalloc(&ptr, count * sizeof(T)), what);
            cap = count;
        }
    }
    void ensure(size_t count, const char* what) {
        if (count > cap) {
            alloc(count, what);
        }
    }
    void reset() noexcept {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
            ptr = nullptr;
            cap = 0;
        }
    }
    T* get() const noexcept { return ptr; }
    size_t capacity() const noexcept { return cap; }
};

// ============================================================================
// Persistent IOP GPU Context: Pinned Staging, Zero-Copy Cache, Reusable Arena
// ============================================================================

struct CachedRange {
    uintptr_t host_begin = 0;
    uintptr_t host_end = 0;
    uintptr_t dev_base = 0;
    size_t elem_size = 0;
};

struct IopGpuContext {
    static constexpr size_t kStageBytes = 32ULL << 20;           // 32 MiB x 2 pinned staging = 64 MiB
    static constexpr size_t kMaxRetainedArenaBytes = 20ULL << 30;  // Keep up to 20 GiB across IOP calls (freed pre-PCS)
    static constexpr unsigned kMaxReduceBlocks = 1056U;          // 8 * 132 SMs on Hopper H200

    bool initialized = false;
    cudaStream_t stream = nullptr;
    cudaEvent_t ev_stage[2] = {nullptr, nullptr};
    uint8_t* h_stage[2] = {nullptr, nullptr};
    bool stage_pending[2] = {false, false};
    uint32_t next_stage_slot = 0U;
    ExtField* h_scalar_out = nullptr;  // Pinned 16-ExtField readback buffer (384 B)
    uint32_t* h_pole_out = nullptr;    // Pinned 4 B pole flag readback

    // Main reusable HBM3e slab arena shared by CudaZeroCheckSession & CudaLogUpGkrTree
    uint8_t* d_arena = nullptr;
    size_t arena_cap = 0;
    bool arena_in_use = false;

    // Small persistent auxiliary device workspace (reused across ZeroCheck & LogUp-GKR rounds)
    ExtField* d_eq_lo = nullptr;
    size_t cap_eq_lo = 0;
    ExtField* d_eq_hi = nullptr;
    size_t cap_eq_hi = 0;
    ExtField* d_bout = nullptr;
    size_t cap_bout = 0;
    ExtField* d_out4 = nullptr;
    ExtField* d_tau = nullptr;
    size_t cap_tau = 0;
    uint32_t* d_pole = nullptr;
    bool aux_in_use = false;

    // Active zero-copy HBM3e host->device cached ranges (from ScopedGpuTreeDataCache)
    std::vector<CachedRange> cached_ranges;

    void ensure_init() {
        if (initialized) return;
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "iop create stream");
        for (int i = 0; i < 2; ++i) {
            check_cuda(cudaEventCreateWithFlags(&ev_stage[i], cudaEventDisableTiming), "iop create stage event");
        }
        check_cuda(cudaMallocHost(&h_scalar_out, 16ULL * sizeof(ExtField)), "iop mallocHost h_scalar_out");
        check_cuda(cudaMallocHost(&h_pole_out, sizeof(uint32_t)), "iop mallocHost h_pole_out");
        check_cuda(cudaMalloc(&d_out4, 4ULL * sizeof(ExtField)), "iop malloc d_out4");
        check_cuda(cudaMalloc(&d_pole, sizeof(uint32_t)), "iop malloc d_pole");
        cap_bout = 4ULL * kMaxReduceBlocks;
        check_cuda(cudaMalloc(&d_bout, cap_bout * sizeof(ExtField)), "iop malloc d_bout");
        cap_tau = 64ULL;
        check_cuda(cudaMalloc(&d_tau, cap_tau * sizeof(ExtField)), "iop malloc d_tau");
        initialized = true;
    }

    void ensure_staging() {
        ensure_init();
        if (h_stage[0] == nullptr) {
            check_cuda(cudaMallocHost(&h_stage[0], kStageBytes), "iop mallocHost stage0");
            check_cuda(cudaMallocHost(&h_stage[1], kStageBytes), "iop mallocHost stage1");
        }
    }

    void ensure_eq_bufs(size_t n_lo, size_t n_hi) {
        ensure_init();
        if (n_lo > cap_eq_lo) {
            if (d_eq_lo != nullptr) (void)cudaFree(d_eq_lo);
            const size_t alloc_n = std::max<size_t>(n_lo, 1ULL << 16);
            check_cuda(cudaMalloc(&d_eq_lo, alloc_n * sizeof(ExtField)), "iop malloc d_eq_lo");
            cap_eq_lo = alloc_n;
        }
        if (n_hi > cap_eq_hi) {
            if (d_eq_hi != nullptr) (void)cudaFree(d_eq_hi);
            const size_t alloc_n = std::max<size_t>(n_hi, 1ULL << 16);
            check_cuda(cudaMalloc(&d_eq_hi, alloc_n * sizeof(ExtField)), "iop malloc d_eq_hi");
            cap_eq_hi = alloc_n;
        }
    }

    void ensure_tau_cap(size_t n) {
        ensure_init();
        if (n > cap_tau) {
            if (d_tau != nullptr) (void)cudaFree(d_tau);
            const size_t alloc_n = std::max<size_t>(n, 64ULL);
            check_cuda(cudaMalloc(&d_tau, alloc_n * sizeof(ExtField)), "iop malloc d_tau");
            cap_tau = alloc_n;
        }
    }

    // Fast double-buffered pinned H2D upload using OpenMP host memcpy + overlapped DMA!
    // Copies out of `src_host` into pinned staging before returning, so caller may free `src_host` immediately.
    void upload_host_to_dev(void* dst_dev, const void* src_host, size_t bytes, bool sync_after = true) {
        if (bytes == 0) return;
        ensure_staging();
        const auto* src_b = static_cast<const uint8_t*>(src_host);
        auto* dst_b = static_cast<uint8_t*>(dst_dev);
        for (size_t off = 0; off < bytes; off += kStageBytes) {
            const size_t take = std::min(kStageBytes, bytes - off);
            const uint32_t slot = next_stage_slot;
            next_stage_slot ^= 1U;
            if (stage_pending[slot]) {
                check_cuda(cudaEventSynchronize(ev_stage[slot]), "iop upload stage sync");
                stage_pending[slot] = false;
            }
            if (take >= (1ULL << 20)) {
                iop_host_parallel_memcpy(h_stage[slot], src_b + off, take);
            } else {
                std::memcpy(h_stage[slot], src_b + off, take);
            }
            check_cuda(cudaMemcpyAsync(dst_b + off, h_stage[slot], take, cudaMemcpyHostToDevice, stream),
                       "iop upload stage h2d");
            check_cuda(cudaEventRecord(ev_stage[slot], stream), "iop upload stage event");
            stage_pending[slot] = true;
        }
        if (sync_after) {
            check_cuda(cudaStreamSynchronize(stream), "iop upload sync");
            stage_pending[0] = false;
            stage_pending[1] = false;
        }
    }

    uint8_t* acquire_arena(size_t need_bytes, DeviceBuf<uint8_t>& owned_fallback, bool& borrowed_out) {
        ensure_init();
        borrowed_out = false;
        if (need_bytes == 0) return nullptr;
        const size_t aligned_need = align_up_256(need_bytes);
        if (!arena_in_use) {
            if (aligned_need > arena_cap) {
                if (d_arena != nullptr) {
                    check_cuda(cudaStreamSynchronize(stream), "iop arena grow sync");
                    (void)cudaFree(d_arena);
                    d_arena = nullptr;
                    arena_cap = 0;
                }
                const size_t gran = (64ULL << 20);
                size_t alloc_bytes = ((aligned_need + gran - 1ULL) / gran) * gran;
                if (alloc_bytes < aligned_need) alloc_bytes = aligned_need;
                cudaError_t err = cudaMalloc(&d_arena, alloc_bytes);
                if (err != cudaSuccess) {
                    (void)cudaGetLastError();
                    alloc_bytes = aligned_need;
                    check_cuda(cudaMalloc(&d_arena, alloc_bytes), "iop malloc d_arena");
                }
                arena_cap = alloc_bytes;
            }
            arena_in_use = true;
            borrowed_out = true;
            return d_arena;
        }
        owned_fallback.alloc(aligned_need, "iop malloc fallback arena");
        return owned_fallback.get();
    }

    void release_arena(bool borrowed) noexcept {
        if (!borrowed) return;
        arena_in_use = false;
        if (d_arena != nullptr && arena_cap > kMaxRetainedArenaBytes) {
            if (stream != nullptr) (void)cudaStreamSynchronize(stream);
            (void)cudaFree(d_arena);
            d_arena = nullptr;
            arena_cap = 0;
        }
    }

    template <typename T>
    const T* lookup_cached_dev_ptr(const T* host_ptr, size_t count) const noexcept {
        if (host_ptr == nullptr || count == 0 || cached_ranges.empty()) return nullptr;
        const uintptr_t h_beg = reinterpret_cast<uintptr_t>(host_ptr);
        const uintptr_t bytes = count * sizeof(T);
        if (h_beg > UINTPTR_MAX - bytes) return nullptr;
        const uintptr_t h_end = h_beg + bytes;
        for (const auto& r : cached_ranges) {
            if (h_beg >= r.host_begin && h_end <= r.host_end) {
                const uintptr_t off = h_beg - r.host_begin;
                if ((off % alignof(T)) == 0U) {
                    return reinterpret_cast<const T*>(r.dev_base + off);
                }
            }
        }
        return nullptr;
    }

    void release_scratch() noexcept {
        if (!initialized) return;
        if (stream != nullptr) (void)cudaStreamSynchronize(stream);
        stage_pending[0] = false;
        stage_pending[1] = false;
        if (!arena_in_use && d_arena != nullptr) {
            (void)cudaFree(d_arena);
            d_arena = nullptr;
            arena_cap = 0;
        }
        if (!aux_in_use) {
            if (d_eq_lo != nullptr) {
                (void)cudaFree(d_eq_lo);
                d_eq_lo = nullptr;
                cap_eq_lo = 0;
            }
            if (d_eq_hi != nullptr) {
                (void)cudaFree(d_eq_hi);
                d_eq_hi = nullptr;
                cap_eq_hi = 0;
            }
        }
        if (h_stage[0] != nullptr) {
            (void)cudaFreeHost(h_stage[0]);
            h_stage[0] = nullptr;
        }
        if (h_stage[1] != nullptr) {
            (void)cudaFreeHost(h_stage[1]);
            h_stage[1] = nullptr;
        }
    }
};

// Intentionally leaked singleton pointer: avoids CUDA driver calls during static exit destruction.
IopGpuContext& iop_ctx() {
    static IopGpuContext* g_ctx = new IopGpuContext();
    return *g_ctx;
}

// ============================================================================
// Device Helpers: Warp Reduction, Shared Mem, Bit-Run Extraction (0 B Spills)
// ============================================================================

__device__ __forceinline__ ExtField dev_warp_reduce_ext(ExtField v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const uint64_t r0 = __shfl_down_sync(0xFFFFFFFFU, v.c0.v, offset);
        const uint64_t r1 = __shfl_down_sync(0xFFFFFFFFU, v.c1.v, offset);
        const uint64_t r2 = __shfl_down_sync(0xFFFFFFFFU, v.c2.v, offset);
        v.c0 += Fp::from_raw_unchecked(r0);
        v.c1 += Fp::from_raw_unchecked(r1);
        v.c2 += Fp::from_raw_unchecked(r2);
    }
    return v;
}

__device__ __forceinline__ void dev_store_smem_ext(uint64_t* base, unsigned slot, const ExtField& e) {
    base[3U * slot + 0U] = e.c0.v;
    base[3U * slot + 1U] = e.c1.v;
    base[3U * slot + 2U] = e.c2.v;
}

__device__ __forceinline__ ExtField dev_load_smem_ext(const uint64_t* base, unsigned slot) {
    return ExtField(Fp::from_raw_unchecked(base[3U * slot + 0U]),
                    Fp::from_raw_unchecked(base[3U * slot + 1U]),
                    Fp::from_raw_unchecked(base[3U * slot + 2U]));
}

// Encodes up to 4 contiguous bit runs in scalar fields (zero indexed local arrays!).
struct BitRunDesc {
    uint64_t full_mask = 0ULL;
    uint64_t run_mask0 = 0ULL;
    uint64_t run_mask1 = 0ULL;
    uint64_t run_mask2 = 0ULL;
    uint64_t run_mask3 = 0ULL;
    uint8_t n_runs = 0U;  // 0=const, 1..4=runs, 255=identity, 254=generic __ffsll fallback
    uint8_t src_shift0 = 0U;
    uint8_t src_shift1 = 0U;
    uint8_t src_shift2 = 0U;
    uint8_t src_shift3 = 0U;
    uint8_t dst_shift0 = 0U;
    uint8_t dst_shift1 = 0U;
    uint8_t dst_shift2 = 0U;
    uint8_t dst_shift3 = 0U;
};

inline BitRunDesc make_bit_run_desc(uint64_t mask, uint32_t dom_bits) noexcept {
    BitRunDesc d{};
    d.full_mask = mask;
    if (mask == 0ULL) {
        d.n_runs = 0U;
        return d;
    }
    const uint64_t full_dom_mask = (dom_bits >= 64U) ? ~0ULL : ((1ULL << dom_bits) - 1ULL);
    if (mask == full_dom_mask) {
        d.n_runs = 255U;
        return d;
    }

    uint64_t rem = mask;
    uint32_t dst = 0U;
    uint32_t count = 0U;
    while (rem != 0ULL) {
        const uint32_t src = host_ctz_u64(rem);
        const uint64_t shifted = rem >> src;
        const uint64_t inv = ~shifted;
        const uint32_t width = (inv == 0ULL) ? (64U - src) : host_ctz_u64(inv);
        const uint64_t rmask = (width >= 64U) ? ~0ULL : ((1ULL << width) - 1ULL);
        if (count == 0U) {
            d.src_shift0 = static_cast<uint8_t>(src);
            d.dst_shift0 = static_cast<uint8_t>(dst);
            d.run_mask0 = rmask;
        } else if (count == 1U) {
            d.src_shift1 = static_cast<uint8_t>(src);
            d.dst_shift1 = static_cast<uint8_t>(dst);
            d.run_mask1 = rmask;
        } else if (count == 2U) {
            d.src_shift2 = static_cast<uint8_t>(src);
            d.dst_shift2 = static_cast<uint8_t>(dst);
            d.run_mask2 = rmask;
        } else if (count == 3U) {
            d.src_shift3 = static_cast<uint8_t>(src);
            d.dst_shift3 = static_cast<uint8_t>(dst);
            d.run_mask3 = rmask;
        } else {
            d.n_runs = 254U;
            return d;
        }
        ++count;
        dst += width;
        const uint64_t clear_bits = (width >= 64U) ? ~0ULL : (rmask << src);
        rem &= ~clear_bits;
    }
    d.n_runs = static_cast<uint8_t>(count);
    return d;
}

__device__ __forceinline__ uint64_t dev_compact_bits_fast(uint64_t x, const BitRunDesc& d) {
    if (d.n_runs == 255U) return x;
    if (d.n_runs == 0U) return 0ULL;
    if (d.n_runs == 1U) {
        return (x >> d.src_shift0) & d.run_mask0;
    }
    if (d.n_runs == 2U) {
        return (((x >> d.src_shift0) & d.run_mask0) << d.dst_shift0) |
               (((x >> d.src_shift1) & d.run_mask1) << d.dst_shift1);
    }
    if (d.n_runs == 3U) {
        return (((x >> d.src_shift0) & d.run_mask0) << d.dst_shift0) |
               (((x >> d.src_shift1) & d.run_mask1) << d.dst_shift1) |
               (((x >> d.src_shift2) & d.run_mask2) << d.dst_shift2);
    }
    if (d.n_runs == 4U) {
        return (((x >> d.src_shift0) & d.run_mask0) << d.dst_shift0) |
               (((x >> d.src_shift1) & d.run_mask1) << d.dst_shift1) |
               (((x >> d.src_shift2) & d.run_mask2) << d.dst_shift2) |
               (((x >> d.src_shift3) & d.run_mask3) << d.dst_shift3);
    }
    uint64_t m = d.full_mask;
    uint64_t res = 0ULL;
    uint32_t out_bit = 0U;
    while (m != 0ULL) {
        const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(m)) - 1);
        res |= ((x >> bit) & 1ULL) << out_bit;
        ++out_bit;
        m &= (m - 1ULL);
    }
    return res;
}

// ============================================================================
// GPU Split-Eq / Kronecker-Eq & Single-Block Final Reduction Kernels
// ============================================================================

// Generates BOTH eq_lo (blockIdx.y == 0) and eq_hi (blockIdx.y == 1) in a single launch!
// Supports m_lo, m_hi <= 16 (covers all Gruen split-eq tables up to ell = 33).
__global__ __launch_bounds__(256) void build_split_eq_pair_kernel(const ExtField* __restrict__ pt,
                                                                  uint32_t m_lo,
                                                                  uint32_t m_hi,
                                                                  ExtField* __restrict__ eq_lo,
                                                                  ExtField* __restrict__ eq_hi) {
    __shared__ uint64_t s_pt[16 * 3];
    __shared__ uint64_t s_a[256 * 3];
    __shared__ uint64_t s_b[256 * 3];

    const unsigned tid = threadIdx.x;
    const bool is_hi = (blockIdx.y != 0U);
    const uint32_t m = is_hi ? m_hi : m_lo;
    const ExtField* src_pt = is_hi ? (pt + m_lo) : pt;
    ExtField* out = is_hi ? eq_hi : eq_lo;

    if (m == 0U) {
        if (blockIdx.x == 0U && tid == 0U) {
            out[0] = ExtField::one();
        }
        return;
    }

    if (tid < m) {
        dev_store_smem_ext(s_pt, tid, src_pt[tid]);
    }
    __syncthreads();

    const uint32_t m0 = m >> 1U;
    const uint32_t m1 = m - m0;
    const unsigned n0 = 1U << m0;
    const unsigned n1 = 1U << m1;
    const ExtField one = ExtField::one();

    if (tid < n0) {
        ExtField acc = one;
        for (uint32_t b = 0U; b < m0; ++b) {
            const ExtField p = dev_load_smem_ext(s_pt, b);
            acc *= (((tid >> b) & 1U) != 0U) ? p : (one - p);
        }
        dev_store_smem_ext(s_a, tid, acc);
    }
    if (tid < n1) {
        ExtField acc = one;
        for (uint32_t b = 0U; b < m1; ++b) {
            const ExtField p = dev_load_smem_ext(s_pt, m0 + b);
            acc *= (((tid >> b) & 1U) != 0U) ? p : (one - p);
        }
        dev_store_smem_ext(s_b, tid, acc);
    }
    __syncthreads();

    const size_t n_total = size_t(1) << m;
    const size_t lo_mask = static_cast<size_t>(n0 - 1U);
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = gid; idx < n_total; idx += stride) {
        out[idx] = dev_load_smem_ext(s_a, static_cast<unsigned>(idx & lo_mask)) *
                   dev_load_smem_ext(s_b, static_cast<unsigned>(idx >> m0));
    }
}

__global__ __launch_bounds__(256) void build_eq_table_small_kernel(const ExtField* __restrict__ pt,
                                                                   uint32_t m,
                                                                   ExtField* __restrict__ out) {
    __shared__ uint64_t s_pt[16 * 3];
    __shared__ uint64_t s_a[256 * 3];
    __shared__ uint64_t s_b[256 * 3];

    const unsigned tid = threadIdx.x;
    if (m == 0U) {
        if (blockIdx.x == 0U && tid == 0U) {
            out[0] = ExtField::one();
        }
        return;
    }

    if (tid < m) {
        dev_store_smem_ext(s_pt, tid, pt[tid]);
    }
    __syncthreads();

    const uint32_t m0 = m >> 1U;
    const uint32_t m1 = m - m0;
    const unsigned n0 = 1U << m0;
    const unsigned n1 = 1U << m1;
    const ExtField one = ExtField::one();

    if (tid < n0) {
        ExtField acc = one;
        for (uint32_t b = 0U; b < m0; ++b) {
            const ExtField p = dev_load_smem_ext(s_pt, b);
            acc *= (((tid >> b) & 1U) != 0U) ? p : (one - p);
        }
        dev_store_smem_ext(s_a, tid, acc);
    }
    if (tid < n1) {
        ExtField acc = one;
        for (uint32_t b = 0U; b < m1; ++b) {
            const ExtField p = dev_load_smem_ext(s_pt, m0 + b);
            acc *= (((tid >> b) & 1U) != 0U) ? p : (one - p);
        }
        dev_store_smem_ext(s_b, tid, acc);
    }
    __syncthreads();

    const size_t n_total = size_t(1) << m;
    const size_t lo_mask = static_cast<size_t>(n0 - 1U);
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = gid; idx < n_total; idx += stride) {
        out[idx] = dev_load_smem_ext(s_a, static_cast<unsigned>(idx & lo_mask)) *
                   dev_load_smem_ext(s_b, static_cast<unsigned>(idx >> m0));
    }
}

__global__ void kronecker_mul_ext_kernel(const ExtField* __restrict__ eq_lo,
                                         const ExtField* __restrict__ eq_hi,
                                         uint32_t m_lo,
                                         size_t n_total,
                                         ExtField* __restrict__ out) {
    const size_t lo_mask = (size_t(1) << m_lo) - 1ULL;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = gid; idx < n_total; idx += stride) {
        out[idx] = eq_lo[idx & lo_mask] * eq_hi[idx >> m_lo];
    }
}

template <int K>
__global__ __launch_bounds__(256) void reduce_block_sums_ext_k_kernel(const ExtField* __restrict__ block_in,
                                                                      unsigned num_blocks,
                                                                      ExtField* __restrict__ out_k) {
    __shared__ uint64_t s_red[4][8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;

    ExtField a0 = ExtField::zero();
    ExtField a1 = ExtField::zero();
    ExtField a2 = ExtField::zero();
    ExtField a3 = ExtField::zero();

    for (unsigned b = tid; b < num_blocks; b += 256U) {
        a0 += block_in[K * b + 0U];
        if constexpr (K >= 2) a1 += block_in[K * b + 1U];
        if constexpr (K >= 3) a2 += block_in[K * b + 2U];
        if constexpr (K >= 4) a3 += block_in[K * b + 3U];
    }

    a0 = dev_warp_reduce_ext(a0);
    if constexpr (K >= 2) a1 = dev_warp_reduce_ext(a1);
    if constexpr (K >= 3) a2 = dev_warp_reduce_ext(a2);
    if constexpr (K >= 4) a3 = dev_warp_reduce_ext(a3);

    if (lane == 0U) {
        dev_store_smem_ext(s_red[0], warp, a0);
        if constexpr (K >= 2) dev_store_smem_ext(s_red[1], warp, a1);
        if constexpr (K >= 3) dev_store_smem_ext(s_red[2], warp, a2);
        if constexpr (K >= 4) dev_store_smem_ext(s_red[3], warp, a3);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_red[0], lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        if (lane == 0U) out_k[0] = b0;
        if constexpr (K >= 2) {
            ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_red[1], lane) : ExtField::zero();
            b1 = dev_warp_reduce_ext(b1);
            if (lane == 0U) out_k[1] = b1;
        }
        if constexpr (K >= 3) {
            ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_red[2], lane) : ExtField::zero();
            b2 = dev_warp_reduce_ext(b2);
            if (lane == 0U) out_k[2] = b2;
        }
        if constexpr (K >= 4) {
            ExtField b3 = (lane < 8U) ? dev_load_smem_ext(s_red[3], lane) : ExtField::zero();
            b3 = dev_warp_reduce_ext(b3);
            if (lane == 0U) out_k[3] = b3;
        }
    }
}

void launch_build_split_eq_pair(const ExtField* d_pt,
                                uint32_t m_lo,
                                uint32_t m_hi,
                                ExtField* d_eq_lo,
                                ExtField* d_eq_hi,
                                cudaStream_t stream) {
    ARCHZKP_CHECK(m_lo <= 16U && m_hi <= 16U);
    const size_t max_n = size_t(1) << std::max(m_lo, m_hi);
    const unsigned blocks_x = static_cast<unsigned>(std::min<size_t>((max_n + 255ULL) / 256ULL, 256ULL));
    build_split_eq_pair_kernel<<<dim3(blocks_x, 2U), 256, 0, stream>>>(d_pt, m_lo, m_hi, d_eq_lo, d_eq_hi);
    check_cuda(cudaGetLastError(), "build_split_eq_pair_kernel");
}

void launch_build_eq_table_gpu(const ExtField* d_pt,
                               uint32_t m,
                               ExtField* d_out,
                               IopGpuContext& ctx) {
    if (m <= 16U) {
        const size_t n = size_t(1) << m;
        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((n + 255ULL) / 256ULL, 256ULL));
        build_eq_table_small_kernel<<<blocks, 256, 0, ctx.stream>>>(d_pt, m, d_out);
        check_cuda(cudaGetLastError(), "build_eq_table_small_kernel");
        return;
    }
    ARCHZKP_CHECK(m <= 32U);
    const uint32_t m_lo = m / 2U;
    const uint32_t m_hi = m - m_lo;
    const size_t n_lo = size_t(1) << m_lo;
    const size_t n_hi = size_t(1) << m_hi;
    ctx.ensure_eq_bufs(n_lo, n_hi);
    launch_build_split_eq_pair(d_pt, m_lo, m_hi, ctx.d_eq_lo, ctx.d_eq_hi, ctx.stream);
    const size_t n_total = size_t(1) << m;
    const unsigned blocks = static_cast<unsigned>(std::min<size_t>((n_total + 255ULL) / 256ULL, 65535ULL));
    kronecker_mul_ext_kernel<<<blocks, 256, 0, ctx.stream>>>(ctx.d_eq_lo, ctx.d_eq_hi, m_lo, n_total, d_out);
    check_cuda(cudaGetLastError(), "kronecker_mul_ext_kernel");
}

// ============================================================================
// Core Folding & LogUp-GKR Layer Kernels (General + Fused Unit-P / Unit-Fp)
// ============================================================================

__global__ void fold_mle_ext_kernel(const ExtField* __restrict__ in_vals,
                                    size_t half,
                                    ExtField challenge,
                                    ExtField* __restrict__ out_vals) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < half; i += stride) {
        const ExtField v0 = in_vals[2 * i];
        const ExtField v1 = in_vals[2 * i + 1];
        out_vals[i] = v0 + challenge * (v1 - v0);
    }
}

__global__ void lift_fold_mle_fp_kernel(const Fp* __restrict__ in_vals,
                                        size_t half,
                                        ExtField challenge,
                                        ExtField* __restrict__ out_vals) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < half; i += stride) {
        const Fp v0 = in_vals[2 * i];
        const Fp v1 = in_vals[2 * i + 1];
        out_vals[i] = ExtField(v0) + challenge * (v1 - v0);
    }
}

__global__ void logup_gkr_fold4_kernel(const ExtField* __restrict__ p0_in,
                                       const ExtField* __restrict__ q0_in,
                                       const ExtField* __restrict__ p1_in,
                                       const ExtField* __restrict__ q1_in,
                                       size_t half,
                                       ExtField challenge,
                                       ExtField* __restrict__ p0_out,
                                       ExtField* __restrict__ q0_out,
                                       ExtField* __restrict__ p1_out,
                                       ExtField* __restrict__ q1_out) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < half; i += stride) {
        const size_t i0 = 2 * i;
        const size_t i1 = i0 + 1;
        {
            const ExtField a = p0_in[i0];
            p0_out[i] = a + challenge * (p0_in[i1] - a);
        }
        {
            const ExtField a = q0_in[i0];
            q0_out[i] = a + challenge * (q0_in[i1] - a);
        }
        {
            const ExtField a = p1_in[i0];
            p1_out[i] = a + challenge * (p1_in[i1] - a);
        }
        {
            const ExtField a = q1_in[i0];
            q1_out[i] = a + challenge * (q1_in[i1] - a);
        }
    }
}

__global__ void logup_gkr_fold2_kernel(const ExtField* __restrict__ q0_in,
                                       const ExtField* __restrict__ q1_in,
                                       size_t half,
                                       ExtField challenge,
                                       ExtField* __restrict__ q0_out,
                                       ExtField* __restrict__ q1_out) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < half; i += stride) {
        const size_t i0 = 2 * i;
        const size_t i1 = i0 + 1;
        {
            const ExtField a = q0_in[i0];
            q0_out[i] = a + challenge * (q0_in[i1] - a);
        }
        {
            const ExtField a = q1_in[i0];
            q1_out[i] = a + challenge * (q1_in[i1] - a);
        }
    }
}

__global__ void logup_gkr_reduce_layer_kernel(const ExtField* __restrict__ p_in,
                                              const ExtField* __restrict__ q_in,
                                              size_t half,
                                              ExtField* __restrict__ p_out,
                                              ExtField* __restrict__ q_out) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t x = idx; x < half; x += stride) {
        const ExtField p0 = p_in[x];
        const ExtField q0 = q_in[x];
        const ExtField p1 = p_in[x + half];
        const ExtField q1 = q_in[x + half];
        p_out[x] = p0 * q1 + p1 * q0;
        q_out[x] = q0 * q1;
    }
}

// Algebraic linear-X factoring cuts Ext*Ext muls from 16 down to 12 per pair and drops register pressure!
//   t(X) = p0(X) + lambda * q0(X)  =>  t(2) = 2*t(1) - t(0)
//   F(X) = t(X) * q1(X) + p1(X) * q0(X)
__global__ __launch_bounds__(256) void logup_gkr_round_evals_kernel(const ExtField* __restrict__ p0,
                                                                    const ExtField* __restrict__ q0,
                                                                    const ExtField* __restrict__ p1,
                                                                    const ExtField* __restrict__ q1,
                                                                    const ExtField* __restrict__ eq_lo,
                                                                    const ExtField* __restrict__ eq_hi,
                                                                    size_t lo_mask,
                                                                    uint32_t log2_n_lo,
                                                                    size_t half,
                                                                    ExtField lambda_k,
                                                                    ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    ExtField acc2 = ExtField::zero();

    for (size_t idx = gid; idx < half; idx += stride) {
        const ExtField w = eq_lo[idx & lo_mask] * eq_hi[idx >> log2_n_lo];
        const size_t i0 = 2 * idx;
        const size_t i1 = i0 + 1;

        const ExtField q0_0 = q0[i0];
        const ExtField q0_1 = q0[i1];
        const ExtField q1_0 = q1[i0];
        const ExtField q1_1 = q1[i1];
        const ExtField p1_0 = p1[i0];
        const ExtField p1_1 = p1[i1];

        const ExtField t0 = p0[i0] + lambda_k * q0_0;
        const ExtField t1 = p0[i1] + lambda_k * q0_1;

        acc0 += w * (t0 * q1_0 + p1_0 * q0_0);
        acc1 += w * (t1 * q1_1 + p1_1 * q0_1);

        const ExtField t2 = (t1 + t1) - t0;
        const ExtField q0_2 = (q0_1 + q0_1) - q0_0;
        const ExtField q1_2 = (q1_1 + q1_1) - q1_0;
        const ExtField p1_2 = (p1_1 + p1_1) - p1_0;
        acc2 += w * (t2 * q1_2 + p1_2 * q0_2);
    }

    acc0 = dev_warp_reduce_ext(acc0);
    acc1 = dev_warp_reduce_ext(acc1);
    acc2 = dev_warp_reduce_ext(acc2);

    if (lane == 0U) {
        dev_store_smem_ext(s_f0, warp, acc0);
        dev_store_smem_ext(s_f1, warp, acc1);
        dev_store_smem_ext(s_f2, warp, acc2);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        b2 = dev_warp_reduce_ext(b2);
        if (lane == 0U) {
            block_out[3 * blockIdx.x + 0] = b0;
            block_out[3 * blockIdx.x + 1] = b1;
            block_out[3 * blockIdx.x + 2] = b2;
        }
    }
}

// Fast unit-numerator (p0 == p1 == 1) round evaluator for bottom layer rounds r >= 1:
//   t(X) = 1 + lambda * q0(X)  =>  t(2) = 2*t(1) - t(0)
//   F(X) = q0(X) + t(X) * q1(X)   (50% less HBM reads, 9 Ext*Ext instead of 16!)
__global__ __launch_bounds__(256) void logup_gkr_round_evals_unit_p_kernel(const ExtField* __restrict__ q0,
                                                                           const ExtField* __restrict__ q1,
                                                                           const ExtField* __restrict__ eq_lo,
                                                                           const ExtField* __restrict__ eq_hi,
                                                                           size_t lo_mask,
                                                                           uint32_t log2_n_lo,
                                                                           size_t half,
                                                                           ExtField lambda_k,
                                                                           ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    ExtField acc2 = ExtField::zero();

    for (size_t idx = gid; idx < half; idx += stride) {
        const ExtField w = eq_lo[idx & lo_mask] * eq_hi[idx >> log2_n_lo];
        const size_t i0 = 2 * idx;
        const size_t i1 = i0 + 1;

        const ExtField q0_0 = q0[i0];
        const ExtField q0_1 = q0[i1];
        const ExtField q1_0 = q1[i0];
        const ExtField q1_1 = q1[i1];

        ExtField t0 = lambda_k * q0_0;
        t0.c0 += Fp::one();
        ExtField t1 = lambda_k * q0_1;
        t1.c0 += Fp::one();

        acc0 += w * (q0_0 + t0 * q1_0);
        acc1 += w * (q0_1 + t1 * q1_1);

        const ExtField t2 = (t1 + t1) - t0;
        const ExtField q0_2 = (q0_1 + q0_1) - q0_0;
        const ExtField q1_2 = (q1_1 + q1_1) - q1_0;
        acc2 += w * (q0_2 + t2 * q1_2);
    }

    acc0 = dev_warp_reduce_ext(acc0);
    acc1 = dev_warp_reduce_ext(acc1);
    acc2 = dev_warp_reduce_ext(acc2);

    if (lane == 0U) {
        dev_store_smem_ext(s_f0, warp, acc0);
        dev_store_smem_ext(s_f1, warp, acc1);
        dev_store_smem_ext(s_f2, warp, acc2);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        b2 = dev_warp_reduce_ext(b2);
        if (lane == 0U) {
            block_out[3 * blockIdx.x + 0] = b0;
            block_out[3 * blockIdx.x + 1] = b1;
            block_out[3 * blockIdx.x + 2] = b2;
        }
    }
}

// ============================================================================
// GPU-Resident Gruen ZeroCheck RPN Evaluator Kernels (0 B Spills on sm_90a)
// ============================================================================

struct GpuZcColMeta {
    BitRunDesc desc{};
    const Fp* fp_ptr = nullptr;
    const ExtField* ext_ptr = nullptr;
    uint8_t is_fp = 0U;
    uint8_t has_lsb = 0U;
};

// Compact 16-byte instruction for pure-Fp & Horner-batched pure-Fp Round 0 kernels
struct GpuPolyInstFp {
    uint8_t op = 0U;
    uint32_t arg = 0U;
    Fp imm_fp = Fp::zero();
};

static constexpr uint8_t kOpHornerEmitFirstPair = 17U;
static constexpr uint8_t kOpHornerEmitRel = 18U;
static constexpr size_t kMaxHornerRels = 32U;

// Pure-register 8-slot stack (scalar fields s0..s7 -> zero local-memory spills!)
struct RegStack8Ext {
    ExtField s0, s1, s2, s3, s4, s5, s6, s7;
    uint32_t sp = 0U;

    __device__ __forceinline__ void push(const ExtField& v) {
        if (sp == 0U) s0 = v;
        else if (sp == 1U) s1 = v;
        else if (sp == 2U) s2 = v;
        else if (sp == 3U) s3 = v;
        else if (sp == 4U) s4 = v;
        else if (sp == 5U) s5 = v;
        else if (sp == 6U) s6 = v;
        else s7 = v;
        ++sp;
    }

    __device__ __forceinline__ ExtField pop() {
        --sp;
        if (sp == 0U) return s0;
        if (sp == 1U) return s1;
        if (sp == 2U) return s2;
        if (sp == 3U) return s3;
        if (sp == 4U) return s4;
        if (sp == 5U) return s5;
        if (sp == 6U) return s6;
        return s7;
    }

    __device__ __forceinline__ ExtField peek() const {
        const uint32_t top = sp - 1U;
        if (top == 0U) return s0;
        if (top == 1U) return s1;
        if (top == 2U) return s2;
        if (top == 3U) return s3;
        if (top == 4U) return s4;
        if (top == 5U) return s5;
        if (top == 6U) return s6;
        return s7;
    }
};

struct TmpBank4Ext {
    ExtField t0, t1, t2, t3;

    __device__ __forceinline__ void store(uint32_t slot, const ExtField& v) {
        if (slot == 0U) t0 = v;
        else if (slot == 1U) t1 = v;
        else if (slot == 2U) t2 = v;
        else t3 = v;
    }

    __device__ __forceinline__ ExtField load(uint32_t slot) const {
        if (slot == 0U) return t0;
        if (slot == 1U) return t1;
        if (slot == 2U) return t2;
        return t3;
    }
};

struct RegStack8Fp {
    Fp s0, s1, s2, s3, s4, s5, s6, s7;
    uint32_t sp = 0U;

    __device__ __forceinline__ void push(Fp v) {
        if (sp == 0U) s0 = v;
        else if (sp == 1U) s1 = v;
        else if (sp == 2U) s2 = v;
        else if (sp == 3U) s3 = v;
        else if (sp == 4U) s4 = v;
        else if (sp == 5U) s5 = v;
        else if (sp == 6U) s6 = v;
        else s7 = v;
        ++sp;
    }

    __device__ __forceinline__ Fp pop() {
        --sp;
        if (sp == 0U) return s0;
        if (sp == 1U) return s1;
        if (sp == 2U) return s2;
        if (sp == 3U) return s3;
        if (sp == 4U) return s4;
        if (sp == 5U) return s5;
        if (sp == 6U) return s6;
        return s7;
    }

    __device__ __forceinline__ Fp peek() const {
        const uint32_t top = sp - 1U;
        if (top == 0U) return s0;
        if (top == 1U) return s1;
        if (top == 2U) return s2;
        if (top == 3U) return s3;
        if (top == 4U) return s4;
        if (top == 5U) return s5;
        if (top == 6U) return s6;
        return s7;
    }
};

struct TmpBank4Fp {
    Fp t0, t1, t2, t3;

    __device__ __forceinline__ void store(uint32_t slot, Fp v) {
        if (slot == 0U) t0 = v;
        else if (slot == 1U) t1 = v;
        else if (slot == 2U) t2 = v;
        else t3 = v;
    }

    __device__ __forceinline__ Fp load(uint32_t slot) const {
        if (slot == 0U) return t0;
        if (slot == 1U) return t1;
        if (slot == 2U) return t2;
        return t3;
    }
};

__device__ __forceinline__ ExtField dev_load_zc_col_ext(const GpuZcColMeta& m, uint64_t x, uint32_t k) {
    const uint64_t cidx = dev_compact_bits_fast(x, m.desc);
    if (m.is_fp != 0U) {
        if (m.has_lsb == 0U) {
            return ExtField(m.fp_ptr[cidx]);
        }
        if (k == 0U) return ExtField(m.fp_ptr[2ULL * cidx]);
        if (k == 1U) return ExtField(m.fp_ptr[2ULL * cidx + 1ULL]);
        const Fp v0 = m.fp_ptr[2ULL * cidx];
        const Fp v1 = m.fp_ptr[2ULL * cidx + 1ULL];
        const Fp d = v1 - v0;
        return (k == 2U) ? ExtField(v1 + d) : ExtField(v1 + d + d);
    }
    if (m.has_lsb == 0U) {
        return m.ext_ptr[cidx];
    }
    if (k == 0U) return m.ext_ptr[2ULL * cidx];
    if (k == 1U) return m.ext_ptr[2ULL * cidx + 1ULL];
    const ExtField v0 = m.ext_ptr[2ULL * cidx];
    const ExtField v1 = m.ext_ptr[2ULL * cidx + 1ULL];
    const ExtField d = v1 - v0;
    return (k == 2U) ? (v1 + d) : (v1 + d + d);
}

__device__ __forceinline__ Fp dev_load_zc_col_fp(const GpuZcColMeta& m, uint64_t x, uint32_t k) {
    const uint64_t cidx = dev_compact_bits_fast(x, m.desc);
    if (m.has_lsb == 0U) {
        return m.fp_ptr[cidx];
    }
    if (k == 0U) return m.fp_ptr[2ULL * cidx];
    if (k == 1U) return m.fp_ptr[2ULL * cidx + 1ULL];
    const Fp v0 = m.fp_ptr[2ULL * cidx];
    const Fp v1 = m.fp_ptr[2ULL * cidx + 1ULL];
    const Fp d = v1 - v0;
    return (k == 2U) ? (v1 + d) : (v1 + d + d);
}

// Single shared ExtField*ExtField multiplier inside RPN loop + __shared__ hoisted metadata/program (0 B spills!)
template <bool IsEqMode>
__global__ __launch_bounds__(256) void zc_rpn_eval_ext_kernel(const GpuZcColMeta* __restrict__ priv_meta,
                                                              uint32_t n_priv,
                                                              const GpuZcColMeta* __restrict__ pub_meta,
                                                              uint32_t n_pub,
                                                              const GpuPolyInst* __restrict__ prog,
                                                              uint32_t prog_len,
                                                              uint32_t degree,
                                                              const ExtField* __restrict__ eq_lo,
                                                              const ExtField* __restrict__ eq_hi,
                                                              size_t lo_mask,
                                                              uint32_t log2_n_lo,
                                                              size_t half_dom,
                                                              ExtField* __restrict__ block_out) {
    __shared__ GpuZcColMeta s_priv[CudaZeroCheckSession::kMaxPrivCols];
    __shared__ GpuZcColMeta s_pub[CudaZeroCheckSession::kMaxPubCols];
    __shared__ GpuPolyInst s_prog[CudaZeroCheckSession::kMaxProgLen];
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];
    __shared__ uint64_t s_f3[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;

    if (tid < n_priv) s_priv[tid] = priv_meta[tid];
    if (tid < n_pub) s_pub[tid] = pub_meta[tid];
    if (tid < prog_len) s_prog[tid] = prog[tid];
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    ExtField acc2 = ExtField::zero();
    ExtField acc3 = ExtField::zero();

    for (size_t idx = gid; idx < half_dom; idx += stride) {
        const uint64_t x = static_cast<uint64_t>(idx);
        ExtField w = ExtField::one();
        if constexpr (IsEqMode) {
            w = eq_lo[idx & lo_mask] * eq_hi[idx >> log2_n_lo];
        }

#pragma unroll 1
        for (uint32_t k = 0U; k <= degree; ++k) {
            RegStack8Ext st{};
            TmpBank4Ext tmps{};

#pragma unroll 1
            for (uint32_t pc = 0U; pc < prog_len; ++pc) {
                const GpuPolyInst inst = s_prog[pc];
                bool do_mul = false;
                bool has_add = false;
                ExtField mul_a = ExtField::zero();
                ExtField mul_b = ExtField::zero();
                ExtField mul_add = ExtField::zero();

                switch (inst.op) {
                    case GpuPolyOp::LOAD_PRIV:
                        st.push(dev_load_zc_col_ext(s_priv[inst.arg], x, k));
                        break;
                    case GpuPolyOp::LOAD_PUB:
                        st.push(dev_load_zc_col_ext(s_pub[inst.arg], x, k));
                        break;
                    case GpuPolyOp::CONST_EXT:
                        st.push(inst.imm);
                        break;
                    case GpuPolyOp::CONST_FP:
                        st.push(ExtField(inst.imm.c0));
                        break;
                    case GpuPolyOp::ADD: {
                        const ExtField b = st.pop();
                        const ExtField a = st.pop();
                        st.push(a + b);
                        break;
                    }
                    case GpuPolyOp::SUB: {
                        const ExtField b = st.pop();
                        const ExtField a = st.pop();
                        st.push(a - b);
                        break;
                    }
                    case GpuPolyOp::MUL:
                        mul_b = st.pop();
                        mul_a = st.pop();
                        do_mul = true;
                        break;
                    case GpuPolyOp::NEG:
                        st.push(-st.pop());
                        break;
                    case GpuPolyOp::DUP:
                        st.push(st.peek());
                        break;
                    case GpuPolyOp::SWAP: {
                        const ExtField b = st.pop();
                        const ExtField a = st.pop();
                        st.push(b);
                        st.push(a);
                        break;
                    }
                    case GpuPolyOp::SQUARE:
                        mul_a = st.pop();
                        mul_b = mul_a;
                        do_mul = true;
                        break;
                    case GpuPolyOp::ONE_MINUS:
                        st.push(ExtField::one() - st.pop());
                        break;
                    case GpuPolyOp::SCALE_FP:
                        st.push(st.pop() * inst.imm.c0);
                        break;
                    case GpuPolyOp::ADD_FP: {
                        ExtField a = st.pop();
                        a.c0 += inst.imm.c0;
                        st.push(a);
                        break;
                    }
                    case GpuPolyOp::HORNER_STEP:
                        mul_add = st.pop();
                        mul_a = st.pop();
                        mul_b = inst.imm;
                        do_mul = true;
                        has_add = true;
                        break;
                    case GpuPolyOp::STORE_TMP:
                        tmps.store(inst.arg, st.pop());
                        break;
                    case GpuPolyOp::LOAD_TMP:
                        st.push(tmps.load(inst.arg));
                        break;
                }
                if (do_mul) {
                    ExtField prod = mul_a * mul_b;
                    if (has_add) prod += mul_add;
                    st.push(prod);
                }
            }

            ExtField val = st.pop();
            if constexpr (IsEqMode) {
                val = w * val;
            }
            if (k == 0U) acc0 += val;
            else if (k == 1U) acc1 += val;
            else if (k == 2U) acc2 += val;
            else acc3 += val;
        }
    }

    acc0 = dev_warp_reduce_ext(acc0);
    acc1 = dev_warp_reduce_ext(acc1);
    acc2 = dev_warp_reduce_ext(acc2);
    acc3 = dev_warp_reduce_ext(acc3);

    if (lane == 0U) {
        dev_store_smem_ext(s_f0, warp, acc0);
        dev_store_smem_ext(s_f1, warp, acc1);
        dev_store_smem_ext(s_f2, warp, acc2);
        dev_store_smem_ext(s_f3, warp, acc3);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
        ExtField b3 = (lane < 8U) ? dev_load_smem_ext(s_f3, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        b2 = dev_warp_reduce_ext(b2);
        b3 = dev_warp_reduce_ext(b3);
        if (lane == 0U) {
            block_out[4 * blockIdx.x + 0] = b0;
            block_out[4 * blockIdx.x + 1] = b1;
            block_out[4 * blockIdx.x + 2] = b2;
            block_out[4 * blockIdx.x + 3] = b3;
        }
    }
}

// Fast Delayed-Extension Pure-Fp RPN Kernel (compact 16 B bytecode in smem, 0 B spills!)
template <bool IsEqMode>
__global__ __launch_bounds__(256) void zc_rpn_eval_fp_kernel(const GpuZcColMeta* __restrict__ priv_meta,
                                                             uint32_t n_priv,
                                                             const GpuZcColMeta* __restrict__ pub_meta,
                                                             uint32_t n_pub,
                                                             const GpuPolyInstFp* __restrict__ prog,
                                                             uint32_t prog_len,
                                                             uint32_t degree,
                                                             const ExtField* __restrict__ eq_lo,
                                                             const ExtField* __restrict__ eq_hi,
                                                             size_t lo_mask,
                                                             uint32_t log2_n_lo,
                                                             size_t half_dom,
                                                             ExtField* __restrict__ block_out) {
    __shared__ GpuZcColMeta s_priv[CudaZeroCheckSession::kMaxPrivCols];
    __shared__ GpuZcColMeta s_pub[CudaZeroCheckSession::kMaxPubCols];
    __shared__ GpuPolyInstFp s_prog[CudaZeroCheckSession::kMaxProgLen];
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];
    __shared__ uint64_t s_f3[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;

    if (tid < n_priv) s_priv[tid] = priv_meta[tid];
    if (tid < n_pub) s_pub[tid] = pub_meta[tid];
    if (tid < prog_len) s_prog[tid] = prog[tid];
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    ExtField acc2 = ExtField::zero();
    ExtField acc3 = ExtField::zero();

    for (size_t idx = gid; idx < half_dom; idx += stride) {
        const uint64_t x = static_cast<uint64_t>(idx);
        ExtField w = ExtField::one();
        if constexpr (IsEqMode) {
            w = eq_lo[idx & lo_mask] * eq_hi[idx >> log2_n_lo];
        }

#pragma unroll 1
        for (uint32_t k = 0U; k <= degree; ++k) {
            RegStack8Fp st{};
            TmpBank4Fp tmps{};

#pragma unroll 1
            for (uint32_t pc = 0U; pc < prog_len; ++pc) {
                const GpuPolyInstFp inst = s_prog[pc];
                switch (static_cast<GpuPolyOp>(inst.op)) {
                    case GpuPolyOp::LOAD_PRIV:
                        st.push(dev_load_zc_col_fp(s_priv[inst.arg], x, k));
                        break;
                    case GpuPolyOp::LOAD_PUB:
                        st.push(dev_load_zc_col_fp(s_pub[inst.arg], x, k));
                        break;
                    case GpuPolyOp::CONST_FP:
                        st.push(inst.imm_fp);
                        break;
                    case GpuPolyOp::ADD: {
                        const Fp b = st.pop();
                        const Fp a = st.pop();
                        st.push(a + b);
                        break;
                    }
                    case GpuPolyOp::SUB: {
                        const Fp b = st.pop();
                        const Fp a = st.pop();
                        st.push(a - b);
                        break;
                    }
                    case GpuPolyOp::MUL: {
                        const Fp b = st.pop();
                        const Fp a = st.pop();
                        st.push(a * b);
                        break;
                    }
                    case GpuPolyOp::NEG:
                        st.push(-st.pop());
                        break;
                    case GpuPolyOp::DUP:
                        st.push(st.peek());
                        break;
                    case GpuPolyOp::SWAP: {
                        const Fp b = st.pop();
                        const Fp a = st.pop();
                        st.push(b);
                        st.push(a);
                        break;
                    }
                    case GpuPolyOp::SQUARE: {
                        const Fp a = st.pop();
                        st.push(a * a);
                        break;
                    }
                    case GpuPolyOp::ONE_MINUS:
                        st.push(Fp::one() - st.pop());
                        break;
                    case GpuPolyOp::SCALE_FP:
                        st.push(st.pop() * inst.imm_fp);
                        break;
                    case GpuPolyOp::ADD_FP:
                        st.push(st.pop() + inst.imm_fp);
                        break;
                    case GpuPolyOp::STORE_TMP:
                        tmps.store(inst.arg, st.pop());
                        break;
                    case GpuPolyOp::LOAD_TMP:
                        st.push(tmps.load(inst.arg));
                        break;
                    default:
                        break;
                }
            }

            const Fp val = st.pop();
            if (val.v != 0ULL) {
                if constexpr (IsEqMode) {
                    const ExtField term = w * val;
                    if (k == 0U) acc0 += term;
                    else if (k == 1U) acc1 += term;
                    else if (k == 2U) acc2 += term;
                    else acc3 += term;
                } else {
                    if (k == 0U) acc0.c0 += val;
                    else if (k == 1U) acc1.c0 += val;
                    else if (k == 2U) acc2.c0 += val;
                    else acc3.c0 += val;
                }
            }
        }
    }

    acc0 = dev_warp_reduce_ext(acc0);
    acc1 = dev_warp_reduce_ext(acc1);
    acc2 = dev_warp_reduce_ext(acc2);
    acc3 = dev_warp_reduce_ext(acc3);

    if (lane == 0U) {
        dev_store_smem_ext(s_f0, warp, acc0);
        dev_store_smem_ext(s_f1, warp, acc1);
        dev_store_smem_ext(s_f2, warp, acc2);
        dev_store_smem_ext(s_f3, warp, acc3);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
        ExtField b3 = (lane < 8U) ? dev_load_smem_ext(s_f3, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        b2 = dev_warp_reduce_ext(b2);
        b3 = dev_warp_reduce_ext(b3);
        if (lane == 0U) {
            block_out[4 * blockIdx.x + 0] = b0;
            block_out[4 * blockIdx.x + 1] = b1;
            block_out[4 * blockIdx.x + 2] = b2;
            block_out[4 * blockIdx.x + 3] = b3;
        }
    }
}

// Fast Delayed-Extension Horner-Batched Pure-Fp Kernel (for ZC[3,6,7,10..17] Round 0!):
// Evaluates every relation R_m in pure 64-bit Fp and accumulates W[m]*R_m via Ext*Fp ONLY when R_m != 0!
// 100% sound & bit-exact for both honest and dishonest witnesses, 0 Ext*Ext inside RPN, 0 B spills!
template <bool IsEqMode>
__global__ __launch_bounds__(256) void zc_rpn_eval_fp_horner_kernel(const GpuZcColMeta* __restrict__ priv_meta,
                                                                    uint32_t n_priv,
                                                                    const GpuZcColMeta* __restrict__ pub_meta,
                                                                    uint32_t n_pub,
                                                                    const GpuPolyInstFp* __restrict__ prog,
                                                                    uint32_t prog_len,
                                                                    const ExtField* __restrict__ weights,
                                                                    uint32_t num_weights,
                                                                    uint32_t degree,
                                                                    const ExtField* __restrict__ eq_lo,
                                                                    const ExtField* __restrict__ eq_hi,
                                                                    size_t lo_mask,
                                                                    uint32_t log2_n_lo,
                                                                    size_t half_dom,
                                                                    ExtField* __restrict__ block_out) {
    __shared__ GpuZcColMeta s_priv[CudaZeroCheckSession::kMaxPrivCols];
    __shared__ GpuZcColMeta s_pub[CudaZeroCheckSession::kMaxPubCols];
    __shared__ GpuPolyInstFp s_prog[CudaZeroCheckSession::kMaxProgLen];
    __shared__ uint64_t s_weights[kMaxHornerRels * 3];
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];
    __shared__ uint64_t s_f3[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;

    if (tid < n_priv) s_priv[tid] = priv_meta[tid];
    if (tid < n_pub) s_pub[tid] = pub_meta[tid];
    if (tid < prog_len) s_prog[tid] = prog[tid];
    if (tid < num_weights) dev_store_smem_ext(s_weights, tid, weights[tid]);
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    ExtField acc2 = ExtField::zero();
    ExtField acc3 = ExtField::zero();

    for (size_t idx = gid; idx < half_dom; idx += stride) {
        const uint64_t x = static_cast<uint64_t>(idx);
        ExtField w = ExtField::one();
        if constexpr (IsEqMode) {
            w = eq_lo[idx & lo_mask] * eq_hi[idx >> log2_n_lo];
        }

#pragma unroll 1
        for (uint32_t k = 0U; k <= degree; ++k) {
            RegStack8Fp st{};
            TmpBank4Fp tmps{};
            ExtField val = ExtField::zero();

#pragma unroll 1
            for (uint32_t pc = 0U; pc < prog_len; ++pc) {
                const GpuPolyInstFp inst = s_prog[pc];
                const uint8_t op = inst.op;
                if (op == kOpHornerEmitFirstPair) {
                    const Fp r1 = st.pop();
                    const Fp r0 = st.pop();
                    if (r0.v != 0ULL) val += dev_load_smem_ext(s_weights, 0U) * r0;
                    if (r1.v != 0ULL) val += dev_load_smem_ext(s_weights, 1U) * r1;
                } else if (op == kOpHornerEmitRel) {
                    const Fp rm = st.pop();
                    if (rm.v != 0ULL) val += dev_load_smem_ext(s_weights, inst.arg) * rm;
                } else {
                    switch (static_cast<GpuPolyOp>(op)) {
                        case GpuPolyOp::LOAD_PRIV:
                            st.push(dev_load_zc_col_fp(s_priv[inst.arg], x, k));
                            break;
                        case GpuPolyOp::LOAD_PUB:
                            st.push(dev_load_zc_col_fp(s_pub[inst.arg], x, k));
                            break;
                        case GpuPolyOp::CONST_FP:
                            st.push(inst.imm_fp);
                            break;
                        case GpuPolyOp::ADD: {
                            const Fp b = st.pop();
                            const Fp a = st.pop();
                            st.push(a + b);
                            break;
                        }
                        case GpuPolyOp::SUB: {
                            const Fp b = st.pop();
                            const Fp a = st.pop();
                            st.push(a - b);
                            break;
                        }
                        case GpuPolyOp::MUL: {
                            const Fp b = st.pop();
                            const Fp a = st.pop();
                            st.push(a * b);
                            break;
                        }
                        case GpuPolyOp::NEG:
                            st.push(-st.pop());
                            break;
                        case GpuPolyOp::DUP:
                            st.push(st.peek());
                            break;
                        case GpuPolyOp::SWAP: {
                            const Fp b = st.pop();
                            const Fp a = st.pop();
                            st.push(b);
                            st.push(a);
                            break;
                        }
                        case GpuPolyOp::SQUARE: {
                            const Fp a = st.pop();
                            st.push(a * a);
                            break;
                        }
                        case GpuPolyOp::ONE_MINUS:
                            st.push(Fp::one() - st.pop());
                            break;
                        case GpuPolyOp::SCALE_FP:
                            st.push(st.pop() * inst.imm_fp);
                            break;
                        case GpuPolyOp::ADD_FP:
                            st.push(st.pop() + inst.imm_fp);
                            break;
                        case GpuPolyOp::STORE_TMP:
                            tmps.store(inst.arg, st.pop());
                            break;
                        case GpuPolyOp::LOAD_TMP:
                            st.push(tmps.load(inst.arg));
                            break;
                        default:
                            break;
                    }
                }
            }

            if (!val.is_zero()) {
                if constexpr (IsEqMode) {
                    val = w * val;
                }
                if (k == 0U) acc0 += val;
                else if (k == 1U) acc1 += val;
                else if (k == 2U) acc2 += val;
                else acc3 += val;
            }
        }
    }

    acc0 = dev_warp_reduce_ext(acc0);
    acc1 = dev_warp_reduce_ext(acc1);
    acc2 = dev_warp_reduce_ext(acc2);
    acc3 = dev_warp_reduce_ext(acc3);

    if (lane == 0U) {
        dev_store_smem_ext(s_f0, warp, acc0);
        dev_store_smem_ext(s_f1, warp, acc1);
        dev_store_smem_ext(s_f2, warp, acc2);
        dev_store_smem_ext(s_f3, warp, acc3);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
        ExtField b3 = (lane < 8U) ? dev_load_smem_ext(s_f3, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        b2 = dev_warp_reduce_ext(b2);
        b3 = dev_warp_reduce_ext(b3);
        if (lane == 0U) {
            block_out[4 * blockIdx.x + 0] = b0;
            block_out[4 * blockIdx.x + 1] = b1;
            block_out[4 * blockIdx.x + 2] = b2;
            block_out[4 * blockIdx.x + 3] = b3;
        }
    }
}

// Statically analyze `prog` for pure-Fp or Horner-batched pure-Fp execution.
// 100% sound: verifies exact abstract stack/tmp types on every instruction before enabling fast path!
void compile_fp_rpn_variants(std::span<const GpuPolyInst> prog,
                             bool& is_pure_fp_out,
                             bool& is_horner_fp_out,
                             std::vector<GpuPolyInstFp>& fp_prog_out,
                             std::vector<ExtField>& horner_weights_out) {
    is_pure_fp_out = false;
    is_horner_fp_out = false;
    fp_prog_out.clear();
    horner_weights_out.clear();

    // Case 1: Strictly pure Fp (no CONST_EXT and no HORNER_STEP)
    bool pure = true;
    for (const auto& inst : prog) {
        if (inst.op == GpuPolyOp::CONST_EXT || inst.op == GpuPolyOp::HORNER_STEP) {
            pure = false;
            break;
        }
    }
    if (pure) {
        fp_prog_out.reserve(prog.size());
        for (const auto& inst : prog) {
            fp_prog_out.push_back(GpuPolyInstFp{static_cast<uint8_t>(inst.op), inst.arg, inst.imm.c0});
        }
        is_pure_fp_out = true;
        return;
    }

    // Case 2: Abstract-type check for top-level Horner-batched pure-Fp relations:
    //   R_0 * W_0 + R_1 * W_1 + ... + R_H * W_H
    enum class AbsT : uint8_t { UNDEF = 0, FP = 1, ACC = 2 };
    std::array<AbsT, 16> stk{};
    std::array<AbsT, 4> tmp{};
    tmp.fill(AbsT::UNDEF);
    int sp = 0;
    bool has_acc = false;
    std::vector<ExtField> etas;
    std::vector<GpuPolyInstFp> cand;
    cand.reserve(prog.size());

    auto fail = [&]() -> void {
        is_horner_fp_out = false;
        fp_prog_out.clear();
        horner_weights_out.clear();
    };

    for (const auto& inst : prog) {
        switch (inst.op) {
            case GpuPolyOp::LOAD_PRIV:
            case GpuPolyOp::LOAD_PUB:
            case GpuPolyOp::CONST_FP:
                if (sp >= 8 + (has_acc ? 1 : 0)) { fail(); return; }
                stk[static_cast<size_t>(sp++)] = AbsT::FP;
                cand.push_back(GpuPolyInstFp{static_cast<uint8_t>(inst.op), inst.arg, inst.imm.c0});
                break;
            case GpuPolyOp::CONST_EXT:
                fail();
                return;
            case GpuPolyOp::ADD:
            case GpuPolyOp::SUB:
            case GpuPolyOp::MUL:
                if (sp < 2 || stk[static_cast<size_t>(sp - 1)] != AbsT::FP ||
                    stk[static_cast<size_t>(sp - 2)] != AbsT::FP) {
                    fail();
                    return;
                }
                --sp;
                cand.push_back(GpuPolyInstFp{static_cast<uint8_t>(inst.op), inst.arg, inst.imm.c0});
                break;
            case GpuPolyOp::NEG:
            case GpuPolyOp::SQUARE:
            case GpuPolyOp::ONE_MINUS:
            case GpuPolyOp::SCALE_FP:
            case GpuPolyOp::ADD_FP:
                if (sp < 1 || stk[static_cast<size_t>(sp - 1)] != AbsT::FP) { fail(); return; }
                cand.push_back(GpuPolyInstFp{static_cast<uint8_t>(inst.op), inst.arg, inst.imm.c0});
                break;
            case GpuPolyOp::DUP:
                if (sp < 1 || sp >= 8 + (has_acc ? 1 : 0) || stk[static_cast<size_t>(sp - 1)] != AbsT::FP) {
                    fail();
                    return;
                }
                stk[static_cast<size_t>(sp++)] = AbsT::FP;
                cand.push_back(GpuPolyInstFp{static_cast<uint8_t>(inst.op), inst.arg, inst.imm.c0});
                break;
            case GpuPolyOp::SWAP:
                if (sp < 2 || stk[static_cast<size_t>(sp - 1)] != AbsT::FP ||
                    stk[static_cast<size_t>(sp - 2)] != AbsT::FP) {
                    fail();
                    return;
                }
                cand.push_back(GpuPolyInstFp{static_cast<uint8_t>(inst.op), inst.arg, inst.imm.c0});
                break;
            case GpuPolyOp::STORE_TMP:
                if (sp < 1 || inst.arg >= 4U || stk[static_cast<size_t>(sp - 1)] != AbsT::FP) {
                    fail();
                    return;
                }
                --sp;
                tmp[inst.arg] = AbsT::FP;
                cand.push_back(GpuPolyInstFp{static_cast<uint8_t>(inst.op), inst.arg, inst.imm.c0});
                break;
            case GpuPolyOp::LOAD_TMP:
                if (inst.arg >= 4U || tmp[inst.arg] != AbsT::FP || sp >= 8 + (has_acc ? 1 : 0)) {
                    fail();
                    return;
                }
                stk[static_cast<size_t>(sp++)] = AbsT::FP;
                cand.push_back(GpuPolyInstFp{static_cast<uint8_t>(inst.op), inst.arg, inst.imm.c0});
                break;
            case GpuPolyOp::HORNER_STEP: {
                if (sp != 2 || stk[1] != AbsT::FP) { fail(); return; }
                if (!has_acc) {
                    if (stk[0] != AbsT::FP) { fail(); return; }
                    has_acc = true;
                    stk[0] = AbsT::ACC;
                    sp = 1;
                    etas.push_back(inst.imm);
                    cand.push_back(GpuPolyInstFp{kOpHornerEmitFirstPair, 0U, Fp::zero()});
                } else {
                    if (stk[0] != AbsT::ACC) { fail(); return; }
                    sp = 1;
                    const uint32_t rel_idx = static_cast<uint32_t>(etas.size()) + 1U;
                    if (rel_idx >= kMaxHornerRels) { fail(); return; }
                    etas.push_back(inst.imm);
                    cand.push_back(GpuPolyInstFp{kOpHornerEmitRel, rel_idx, Fp::zero()});
                }
                break;
            }
        }
    }

    if (!has_acc || sp != 1 || stk[0] != AbsT::ACC || etas.empty() || etas.size() + 1U > kMaxHornerRels) {
        fail();
        return;
    }

    const size_t H = etas.size();
    horner_weights_out.resize(H + 1U);
    horner_weights_out[H] = ExtField::one();
    for (int m = static_cast<int>(H) - 1; m >= 0; --m) {
        horner_weights_out[static_cast<size_t>(m)] =
            horner_weights_out[static_cast<size_t>(m + 1)] * etas[static_cast<size_t>(m)];
    }
    fp_prog_out = std::move(cand);
    is_horner_fp_out = true;
}

// ============================================================================
// GPU LogUp-GKR Leaf Materialization + Fused Unit-Fp Bottom-Layer Kernels
// ============================================================================

struct GpuLogUpColDev {
    BitRunDesc desc{};
    const Fp* fp_ptr = nullptr;
    const ExtField* ext_ptr = nullptr;
    Fp scale = Fp::one();
    Fp shift = Fp::zero();
    uint8_t is_fp = 1U;
    uint8_t is_strip_contig = 0U;
};

__device__ __forceinline__ ExtField dev_eval_logup_col(const GpuLogUpColDev& c,
                                                       uint64_t row_idx,
                                                       size_t strip_pos) {
    const uint64_t idx = (c.is_strip_contig != 0U) ? static_cast<uint64_t>(strip_pos)
                                                   : dev_compact_bits_fast(row_idx, c.desc);
    if (c.is_fp != 0U) {
        return ExtField(c.fp_ptr[idx] * c.scale + c.shift);
    }
    return c.ext_ptr[idx] * c.scale + ExtField(c.shift);
}

__device__ __forceinline__ Fp dev_eval_logup_col_fp(const GpuLogUpColDev& c,
                                                    uint64_t row_idx,
                                                    size_t strip_pos) {
    const uint64_t idx = (c.is_strip_contig != 0U) ? static_cast<uint64_t>(strip_pos)
                                                   : dev_compact_bits_fast(row_idx, c.desc);
    return c.fp_ptr[idx] * c.scale + c.shift;
}

// Fast unit-numerator Fp leaf + Layer-(ell-1) fused reduction kernel (zero ExtField*ExtField muls!):
__global__ void logup_gkr_leaf_reduce_unit_fp_kernel(GpuLogUpColDev col0,
                                                     uint64_t half,
                                                     uint64_t strip_off,
                                                     size_t strip_take,
                                                     ExtField gamma,
                                                     ExtField two_gamma,
                                                     ExtField gamma2,
                                                     uint8_t gamma_is_base,
                                                     ExtField* __restrict__ p_out,
                                                     ExtField* __restrict__ q_out,
                                                     uint32_t* __restrict__ d_pole) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t t = gid; t < strip_take; t += stride) {
        const uint64_t i0 = strip_off + static_cast<uint64_t>(t);
        const uint64_t i1 = i0 + half;
        const Fp v0 = dev_eval_logup_col_fp(col0, i0, t);
        const Fp v1 = dev_eval_logup_col_fp(col0, i1, strip_take + t);
        if (gamma_is_base != 0U && (gamma.c0 == v0 || gamma.c0 == v1)) {
            atomicOr(d_pole, 1U);
        }
        const Fp s = v0 + v1;
        const Fp pr = v0 * v1;
        ExtField po = two_gamma;
        po.c0 -= s;
        ExtField qo = gamma2 - gamma * s;
        qo.c0 += pr;
        p_out[t] = po;
        q_out[t] = qo;
    }
}

// FUSED Bottom-Layer (k == ell - 1) Round 0 Evaluator directly from Fp (ZERO strip allocs/writes!):
//   F(gamma - u, gamma - w) = C0 - C1*(u + w) + C2*(u * w)
//   Uses exact linear identity (u2 + w2) = 2*(u1 + w1) - (u0 + w0) so acc_s2 = 2*acc_s1 - acc_s0!
//   Shared-memory C0/C1/C2 + sequential post-loop combine keeps register count low (~120 regs, 0 B spills!).
__global__ __launch_bounds__(256) void logup_gkr_bottom_r0_eval_unit_fp_kernel(GpuLogUpColDev col0,
                                                                               uint64_t half_elems,
                                                                               uint64_t elem_off,
                                                                               size_t strip_pairs,
                                                                               const ExtField* __restrict__ eq_lo,
                                                                               const ExtField* __restrict__ eq_hi,
                                                                               size_t lo_mask,
                                                                               uint32_t log2_n_lo,
                                                                               ExtField c0,
                                                                               ExtField c1,
                                                                               ExtField c2,
                                                                               ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_c[3 * 3];
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    if (tid == 0U) {
        dev_store_smem_ext(s_c, 0U, c0);
        dev_store_smem_ext(s_c, 1U, c1);
        dev_store_smem_ext(s_c, 2U, c2);
    }
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t elem_take = 2ULL * strip_pairs;

    ExtField acc_w = ExtField::zero();
    ExtField acc_s0 = ExtField::zero();
    ExtField acc_p0 = ExtField::zero();
    ExtField acc_s1 = ExtField::zero();
    ExtField acc_p1 = ExtField::zero();
    ExtField acc_p2 = ExtField::zero();

    for (size_t t = gid; t < strip_pairs; t += stride) {
        const ExtField w = eq_lo[t & lo_mask] * eq_hi[t >> log2_n_lo];
        const size_t sp0 = 2ULL * t;
        const size_t sp1 = sp0 + 1ULL;
        const uint64_t r0 = elem_off + static_cast<uint64_t>(sp0);
        const uint64_t r1 = r0 + 1ULL;

        const Fp u0 = dev_eval_logup_col_fp(col0, r0, sp0);
        const Fp u1 = dev_eval_logup_col_fp(col0, r1, sp1);
        const Fp w0 = dev_eval_logup_col_fp(col0, r0 + half_elems, elem_take + sp0);
        const Fp w1 = dev_eval_logup_col_fp(col0, r1 + half_elems, elem_take + sp1);
        const Fp u2 = (u1 + u1) - u0;
        const Fp w2 = (w1 + w1) - w0;

        acc_w += w;
        acc_s0 += w * (u0 + w0);
        acc_p0 += w * (u0 * w0);
        acc_s1 += w * (u1 + w1);
        acc_p1 += w * (u1 * w1);
        acc_p2 += w * (u2 * w2);
    }

    // Reduce the 6 linear accumulators per warp, then combine once per warp (7 Ext*Ext per warp instead of per thread)!
    acc_w = dev_warp_reduce_ext(acc_w);
    acc_s0 = dev_warp_reduce_ext(acc_s0);
    acc_p0 = dev_warp_reduce_ext(acc_p0);
    acc_s1 = dev_warp_reduce_ext(acc_s1);
    acc_p1 = dev_warp_reduce_ext(acc_p1);
    acc_p2 = dev_warp_reduce_ext(acc_p2);

    if (lane == 0U) {
        const ExtField sc0 = dev_load_smem_ext(s_c, 0U);
        const ExtField sc1 = dev_load_smem_ext(s_c, 1U);
        const ExtField sc2 = dev_load_smem_ext(s_c, 2U);
        const ExtField acc_s2_w = (acc_s1 + acc_s1) - acc_s0;
        const ExtField base_w = sc0 * acc_w;
        const ExtField f0 = base_w - sc1 * acc_s0 + sc2 * acc_p0;
        const ExtField f1 = base_w - sc1 * acc_s1 + sc2 * acc_p1;
        const ExtField f2 = base_w - sc1 * acc_s2_w + sc2 * acc_p2;
        dev_store_smem_ext(s_f0, warp, f0);
        dev_store_smem_ext(s_f1, warp, f1);
        dev_store_smem_ext(s_f2, warp, f2);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        b2 = dev_warp_reduce_ext(b2);
        if (lane == 0U) {
            block_out[3 * blockIdx.x + 0] = b0;
            block_out[3 * blockIdx.x + 1] = b1;
            block_out[3 * blockIdx.x + 2] = b2;
        }
    }
}

// FUSED Bottom-Layer (k == ell - 1) Round 0 Fold directly from Fp (0 Ext*Ext, writes ONLY q0, q1!):
//   q_out[t] = (gamma - u0) + gamma_r * ((gamma - u1) - (gamma - u0)) = (gamma + gamma_r*(u0 - u1)) - u0
__global__ void logup_gkr_bottom_r0_fold_unit_fp_kernel(GpuLogUpColDev col0,
                                                        uint64_t half_elems,
                                                        uint64_t elem_off,
                                                        size_t strip_pairs,
                                                        ExtField gamma,
                                                        ExtField gamma_r,
                                                        ExtField* __restrict__ q0_out,
                                                        ExtField* __restrict__ q1_out) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t elem_take = 2ULL * strip_pairs;
    for (size_t t = gid; t < strip_pairs; t += stride) {
        const size_t sp0 = 2ULL * t;
        const size_t sp1 = sp0 + 1ULL;
        const uint64_t r0 = elem_off + static_cast<uint64_t>(sp0);
        const uint64_t r1 = r0 + 1ULL;

        const Fp u0 = dev_eval_logup_col_fp(col0, r0, sp0);
        const Fp u1 = dev_eval_logup_col_fp(col0, r1, sp1);
        const Fp w0 = dev_eval_logup_col_fp(col0, r0 + half_elems, elem_take + sp0);
        const Fp w1 = dev_eval_logup_col_fp(col0, r1 + half_elems, elem_take + sp1);

        ExtField o0 = gamma + gamma_r * (u0 - u1);
        o0.c0 -= u0;
        ExtField o1 = gamma + gamma_r * (w0 - w1);
        o1.c0 -= w0;
        q0_out[t] = o0;
        q1_out[t] = o1;
    }
}

// General fused leaf + Layer-(ell-1) reduction kernel (d_col <= 16, arbitrary Fp/ExtField + p_col + negate_p)
__global__ void logup_gkr_leaf_reduce_general_kernel(const GpuLogUpColDev* __restrict__ val_cols,
                                                     uint32_t d_col,
                                                     const ExtField* __restrict__ alphas,
                                                     GpuLogUpColDev p_col,
                                                     uint8_t p_is_const_one,
                                                     uint8_t negate_p,
                                                     uint64_t half,
                                                     uint64_t strip_off,
                                                     size_t strip_take,
                                                     ExtField gamma,
                                                     ExtField* __restrict__ p_out,
                                                     ExtField* __restrict__ q_out,
                                                     uint32_t* __restrict__ d_pole) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t t = gid; t < strip_take; t += stride) {
        const uint64_t i0 = strip_off + static_cast<uint64_t>(t);
        const uint64_t i1 = i0 + half;

        ExtField val0 = dev_eval_logup_col(val_cols[0], i0, t);
        ExtField val1 = dev_eval_logup_col(val_cols[0], i1, strip_take + t);
        for (uint32_t c = 1U; c < d_col; ++c) {
            const ExtField al = alphas[c - 1U];
            val0 += al * dev_eval_logup_col(val_cols[c], i0, t);
            val1 += al * dev_eval_logup_col(val_cols[c], i1, strip_take + t);
        }
        const ExtField q0 = gamma - val0;
        const ExtField q1 = gamma - val1;
        if (q0.is_zero() || q1.is_zero()) {
            atomicOr(d_pole, 1U);
        }

        ExtField p0 = (p_is_const_one != 0U) ? ExtField::one() : dev_eval_logup_col(p_col, i0, t);
        ExtField p1 = (p_is_const_one != 0U) ? ExtField::one() : dev_eval_logup_col(p_col, i1, strip_take + t);
        if (negate_p != 0U) {
            p0 = -p0;
            p1 = -p1;
        }
        p_out[t] = p0 * q1 + p1 * q0;
        q_out[t] = q0 * q1;
    }
}

// Q-only general leaf-strip materializer when p0 == p1 == 1 and d_col >= 2 (e.g., LU[9] T_fn!)
__global__ void logup_gkr_leaf_strip_q_only_general_kernel(const GpuLogUpColDev* __restrict__ val_cols,
                                                           uint32_t d_col,
                                                           const ExtField* __restrict__ alphas,
                                                           uint64_t half,
                                                           uint64_t elem_off,
                                                           size_t elem_take,
                                                           ExtField gamma,
                                                           ExtField* __restrict__ q0_out,
                                                           ExtField* __restrict__ q1_out) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t t = gid; t < elem_take; t += stride) {
        const uint64_t i0 = elem_off + static_cast<uint64_t>(t);
        const uint64_t i1 = i0 + half;

        ExtField val0 = dev_eval_logup_col(val_cols[0], i0, t);
        ExtField val1 = dev_eval_logup_col(val_cols[0], i1, elem_take + t);
        for (uint32_t c = 1U; c < d_col; ++c) {
            const ExtField al = alphas[c - 1U];
            val0 += al * dev_eval_logup_col(val_cols[c], i0, t);
            val1 += al * dev_eval_logup_col(val_cols[c], i1, elem_take + t);
        }
        q0_out[t] = gamma - val0;
        q1_out[t] = gamma - val1;
    }
}

// General leaf-strip materializer for Layer k = ell - 1 Round 0
__global__ void logup_gkr_leaf_strip_general_kernel(const GpuLogUpColDev* __restrict__ val_cols,
                                                    uint32_t d_col,
                                                    const ExtField* __restrict__ alphas,
                                                    GpuLogUpColDev p_col,
                                                    uint8_t p_is_const_one,
                                                    uint8_t negate_p,
                                                    uint64_t half,
                                                    uint64_t elem_off,
                                                    size_t elem_take,
                                                    ExtField gamma,
                                                    ExtField* __restrict__ p0_out,
                                                    ExtField* __restrict__ q0_out,
                                                    ExtField* __restrict__ p1_out,
                                                    ExtField* __restrict__ q1_out) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t t = gid; t < elem_take; t += stride) {
        const uint64_t i0 = elem_off + static_cast<uint64_t>(t);
        const uint64_t i1 = i0 + half;

        ExtField val0 = dev_eval_logup_col(val_cols[0], i0, t);
        ExtField val1 = dev_eval_logup_col(val_cols[0], i1, elem_take + t);
        for (uint32_t c = 1U; c < d_col; ++c) {
            const ExtField al = alphas[c - 1U];
            val0 += al * dev_eval_logup_col(val_cols[c], i0, t);
            val1 += al * dev_eval_logup_col(val_cols[c], i1, elem_take + t);
        }
        ExtField p0 = (p_is_const_one != 0U) ? ExtField::one() : dev_eval_logup_col(p_col, i0, t);
        ExtField p1 = (p_is_const_one != 0U) ? ExtField::one() : dev_eval_logup_col(p_col, i1, elem_take + t);
        if (negate_p != 0U) {
            p0 = -p0;
            p1 = -p1;
        }
        p0_out[t] = p0;
        q0_out[t] = gamma - val0;
        p1_out[t] = p1;
        q1_out[t] = gamma - val1;
    }
}

// Helper managing raw source columns on GPU (zero-copy cached when in ScopedGpuTreeDataCache,
// resident with pinned upload when small/broadcast, streamed in strips only when uncached & huge!)
struct DeviceLogUpColHolder {
    GpuLogUpColSource host_src{};
    DeviceBuf<Fp> d_fp;
    DeviceBuf<ExtField> d_ext;
    const Fp* cached_fp_ptr = nullptr;
    const ExtField* cached_ext_ptr = nullptr;
    bool is_cached = false;
    bool is_full_streamed = false;
    uint32_t ell = 0U;

    void init(const GpuLogUpColSource& s,
              uint32_t tree_ell,
              bool allow_full_resident,
              size_t max_strip_take,
              IopGpuContext& ctx) {
        host_src = s;
        ell = tree_ell;
        cached_fp_ptr = nullptr;
        cached_ext_ptr = nullptr;
        is_cached = false;
        is_full_streamed = false;

        if (s.is_fp) {
            cached_fp_ptr = ctx.lookup_cached_dev_ptr(s.fp_data.data(), s.fp_data.size());
            if (cached_fp_ptr != nullptr) {
                is_cached = true;
                return;
            }
        } else {
            cached_ext_ptr = ctx.lookup_cached_dev_ptr(s.ext_data.data(), s.ext_data.size());
            if (cached_ext_ptr != nullptr) {
                is_cached = true;
                return;
            }
        }

        const uint64_t full_mask = (tree_ell >= 64U) ? ~0ULL : ((1ULL << tree_ell) - 1ULL);
        const bool is_full = (s.bit_dep_mask == full_mask);
        if (is_full && !allow_full_resident) {
            is_full_streamed = true;
            if (s.is_fp) {
                d_fp.alloc(2ULL * max_strip_take, "malloc logup strip col fp");
            } else {
                d_ext.alloc(2ULL * max_strip_take, "malloc logup strip col ext");
            }
        } else {
            is_full_streamed = false;
            if (s.is_fp) {
                d_fp.alloc(s.fp_data.size(), "malloc logup res col fp");
                ctx.upload_host_to_dev(d_fp.get(), s.fp_data.data(), s.fp_data.size() * sizeof(Fp), false);
            } else {
                d_ext.alloc(s.ext_data.size(), "malloc logup res col ext");
                ctx.upload_host_to_dev(d_ext.get(), s.ext_data.data(), s.ext_data.size() * sizeof(ExtField), false);
            }
        }
    }

    GpuLogUpColDev prepare_strip(uint64_t half, uint64_t off, size_t take, IopGpuContext& ctx) {
        GpuLogUpColDev dev{};
        dev.scale = host_src.scale;
        dev.shift = host_src.shift;
        dev.is_fp = host_src.is_fp ? 1U : 0U;
        if (is_cached) {
            dev.is_strip_contig = 0U;
            dev.desc = make_bit_run_desc(host_src.bit_dep_mask, ell);
            dev.fp_ptr = cached_fp_ptr;
            dev.ext_ptr = cached_ext_ptr;
            return dev;
        }
        if (is_full_streamed) {
            dev.is_strip_contig = 1U;
            if (host_src.is_fp) {
                d_fp.ensure(2ULL * take, "ensure logup strip col fp");
                ctx.upload_host_to_dev(d_fp.get(), host_src.fp_data.data() + off, take * sizeof(Fp), false);
                ctx.upload_host_to_dev(d_fp.get() + take, host_src.fp_data.data() + half + off,
                                       take * sizeof(Fp), false);
                dev.fp_ptr = d_fp.get();
            } else {
                d_ext.ensure(2ULL * take, "ensure logup strip col ext");
                ctx.upload_host_to_dev(d_ext.get(), host_src.ext_data.data() + off, take * sizeof(ExtField), false);
                ctx.upload_host_to_dev(d_ext.get() + take, host_src.ext_data.data() + half + off,
                                       take * sizeof(ExtField), false);
                dev.ext_ptr = d_ext.get();
            }
        } else {
            dev.is_strip_contig = 0U;
            dev.desc = make_bit_run_desc(host_src.bit_dep_mask, ell);
            dev.fp_ptr = d_fp.get();
            dev.ext_ptr = d_ext.get();
        }
        return dev;
    }
};

struct DeviceLogUpSourceBundle {
    uint64_t num_rows = 0ULL;
    uint32_t ell = 0U;
    bool negate_p = false;
    bool p_is_const_one = false;
    bool is_unit_p = false;
    bool is_unit_fp_fast = false;
    bool any_streamed = false;
    ExtField gamma = ExtField::zero();
    ExtField two_gamma = ExtField::zero();
    ExtField gamma2 = ExtField::zero();
    uint8_t gamma_is_base = 0U;

    std::vector<DeviceLogUpColHolder> val_holders;
    DeviceLogUpColHolder p_holder;
    DeviceBuf<GpuLogUpColDev> d_val_devs;
    DeviceBuf<ExtField> d_alphas;

    void init(const GpuLogUpSegmentSource& src,
              bool allow_full_resident,
              size_t max_strip_take,
              IopGpuContext& ctx) {
        ARCHZKP_CHECK(src.num_rows >= 2ULL && is_pow2_u64(src.num_rows));
        ARCHZKP_CHECK(!src.val_cols.empty() && src.val_cols.size() <= 16U);
        num_rows = src.num_rows;
        ell = log2_exact_u64(num_rows);
        negate_p = src.negate_p;
        p_is_const_one = src.p_is_const_one;
        is_unit_p = (p_is_const_one && !negate_p);
        gamma = src.gamma;
        two_gamma = gamma + gamma;
        gamma2 = gamma * gamma;
        gamma_is_base = (gamma.c1.v == 0ULL && gamma.c2.v == 0ULL) ? 1U : 0U;
        is_unit_fp_fast = (is_unit_p && src.val_cols.size() == 1U && src.val_cols[0].is_fp);

        // Count ONLY uncached source bytes against dynamic resident cap (up to 2 GiB on large-VRAM GPUs).
        uint64_t uncached_src_bytes = 0ULL;
        for (const auto& vc : src.val_cols) {
            const bool hit = vc.is_fp ? (ctx.lookup_cached_dev_ptr(vc.fp_data.data(), vc.fp_data.size()) != nullptr)
                                      : (ctx.lookup_cached_dev_ptr(vc.ext_data.data(), vc.ext_data.size()) != nullptr);
            if (!hit) {
                uncached_src_bytes += vc.is_fp ? (vc.fp_data.size() * sizeof(Fp))
                                               : (vc.ext_data.size() * sizeof(ExtField));
            }
        }
        if (!p_is_const_one) {
            const bool hit = src.p_col.is_fp
                                 ? (ctx.lookup_cached_dev_ptr(src.p_col.fp_data.data(), src.p_col.fp_data.size()) != nullptr)
                                 : (ctx.lookup_cached_dev_ptr(src.p_col.ext_data.data(), src.p_col.ext_data.size()) != nullptr);
            if (!hit) {
                uncached_src_bytes += src.p_col.is_fp ? (src.p_col.fp_data.size() * sizeof(Fp))
                                                      : (src.p_col.ext_data.size() * sizeof(ExtField));
            }
        }
        size_t free_b = 0, total_b = 0;
        (void)cudaMemGetInfo(&free_b, &total_b);
        const uint64_t res_limit = std::min<uint64_t>(2ULL << 30, static_cast<uint64_t>(free_b) / 8ULL);
        const bool keep_res = allow_full_resident && (uncached_src_bytes <= std::max<uint64_t>(256ULL << 20, res_limit));

        any_streamed = false;
        val_holders.resize(src.val_cols.size());
        for (size_t c = 0; c < src.val_cols.size(); ++c) {
            val_holders[c].init(src.val_cols[c], ell, keep_res, max_strip_take, ctx);
            if (val_holders[c].is_full_streamed) any_streamed = true;
        }
        if (!p_is_const_one) {
            p_holder.init(src.p_col, ell, keep_res, max_strip_take, ctx);
            if (p_holder.is_full_streamed) any_streamed = true;
        }
        if (!is_unit_fp_fast) {
            d_val_devs.alloc(src.val_cols.size(), "malloc logup d_val_devs");
            if (!src.alphas.empty()) {
                d_alphas.alloc(src.alphas.size(), "malloc logup d_alphas");
                check_cuda(cudaMemcpyAsync(d_alphas.get(), src.alphas.data(),
                                           src.alphas.size() * sizeof(ExtField), cudaMemcpyHostToDevice, ctx.stream),
                           "memcpy logup d_alphas");
            }
        }
    }

    void launch_leaf_reduce_strip(uint64_t off,
                                  size_t take,
                                  ExtField* d_p_out,
                                  ExtField* d_q_out,
                                  uint32_t* d_pole,
                                  IopGpuContext& ctx) {
        const uint64_t half = num_rows >> 1;
        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((take + 255ULL) / 256ULL, 65535ULL));
        if (is_unit_fp_fast) {
            const GpuLogUpColDev dev0 = val_holders[0].prepare_strip(half, off, take, ctx);
            logup_gkr_leaf_reduce_unit_fp_kernel<<<blocks, 256, 0, ctx.stream>>>(
                dev0, half, off, take, gamma, two_gamma, gamma2, gamma_is_base, d_p_out, d_q_out, d_pole);
            check_cuda(cudaGetLastError(), "logup_gkr_leaf_reduce_unit_fp_kernel");
            return;
        }
        std::vector<GpuLogUpColDev> h_devs(val_holders.size());
        for (size_t c = 0; c < val_holders.size(); ++c) {
            h_devs[c] = val_holders[c].prepare_strip(half, off, take, ctx);
        }
        check_cuda(cudaMemcpyAsync(d_val_devs.get(), h_devs.data(),
                                   h_devs.size() * sizeof(GpuLogUpColDev), cudaMemcpyHostToDevice, ctx.stream),
                   "memcpy logup d_val_devs");
        GpuLogUpColDev p_dev{};
        if (!p_is_const_one) {
            p_dev = p_holder.prepare_strip(half, off, take, ctx);
        }
        logup_gkr_leaf_reduce_general_kernel<<<blocks, 256, 0, ctx.stream>>>(
            d_val_devs.get(), static_cast<uint32_t>(val_holders.size()), d_alphas.get(), p_dev,
            p_is_const_one ? 1U : 0U, negate_p ? 1U : 0U, half, off, take, gamma, d_p_out, d_q_out, d_pole);
        check_cuda(cudaGetLastError(), "logup_gkr_leaf_reduce_general_kernel");
    }

    void launch_leaf_strip_q_only_materialize(uint64_t elem_off,
                                              size_t elem_take,
                                              ExtField* d_q0,
                                              ExtField* d_q1,
                                              IopGpuContext& ctx) {
        const uint64_t half = num_rows >> 1;
        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((elem_take + 255ULL) / 256ULL, 65535ULL));
        std::vector<GpuLogUpColDev> h_devs(val_holders.size());
        for (size_t c = 0; c < val_holders.size(); ++c) {
            h_devs[c] = val_holders[c].prepare_strip(half, elem_off, elem_take, ctx);
        }
        check_cuda(cudaMemcpyAsync(d_val_devs.get(), h_devs.data(),
                                   h_devs.size() * sizeof(GpuLogUpColDev), cudaMemcpyHostToDevice, ctx.stream),
                   "memcpy logup q_only d_val_devs");
        logup_gkr_leaf_strip_q_only_general_kernel<<<blocks, 256, 0, ctx.stream>>>(
            d_val_devs.get(), static_cast<uint32_t>(val_holders.size()), d_alphas.get(),
            half, elem_off, elem_take, gamma, d_q0, d_q1);
        check_cuda(cudaGetLastError(), "logup_gkr_leaf_strip_q_only_general_kernel");
    }

    void launch_leaf_strip_materialize(uint64_t elem_off,
                                       size_t elem_take,
                                       ExtField* d_p0,
                                       ExtField* d_q0,
                                       ExtField* d_p1,
                                       ExtField* d_q1,
                                       IopGpuContext& ctx) {
        const uint64_t half = num_rows >> 1;
        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((elem_take + 255ULL) / 256ULL, 65535ULL));
        std::vector<GpuLogUpColDev> h_devs(val_holders.size());
        for (size_t c = 0; c < val_holders.size(); ++c) {
            h_devs[c] = val_holders[c].prepare_strip(half, elem_off, elem_take, ctx);
        }
        check_cuda(cudaMemcpyAsync(d_val_devs.get(), h_devs.data(),
                                   h_devs.size() * sizeof(GpuLogUpColDev), cudaMemcpyHostToDevice, ctx.stream),
                   "memcpy logup strip d_val_devs");
        GpuLogUpColDev p_dev{};
        if (!p_is_const_one) {
            p_dev = p_holder.prepare_strip(half, elem_off, elem_take, ctx);
        }
        logup_gkr_leaf_strip_general_kernel<<<blocks, 256, 0, ctx.stream>>>(
            d_val_devs.get(), static_cast<uint32_t>(val_holders.size()), d_alphas.get(), p_dev,
            p_is_const_one ? 1U : 0U, negate_p ? 1U : 0U, half, elem_off, elem_take, gamma, d_p0, d_q0, d_p1, d_q1);
        check_cuda(cudaGetLastError(), "logup_gkr_leaf_strip_general_kernel");
    }
};

}  // namespace

// ============================================================================
// Public Scratch Release, VRAM Query, and ScopedGpuTreeDataCache
// ============================================================================

void cuda_iop_release_scratch() noexcept {
    iop_ctx().release_scratch();
}

uint64_t cuda_iop_effective_free_vram_bytes() noexcept {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0ULL;
    }
    const auto& ctx = iop_ctx();
    uint64_t eff = static_cast<uint64_t>(free_b);
    if (!ctx.arena_in_use) {
        eff += static_cast<uint64_t>(ctx.arena_cap);
    }
    return eff;
}

struct ScopedGpuTreeDataCache::Impl {
    std::vector<void*> dev_allocs;
    std::vector<const void*> external_ptrs;
};

ScopedGpuTreeDataCache::~ScopedGpuTreeDataCache() {
    release();
    delete impl_;
    impl_ = nullptr;
}

void ScopedGpuTreeDataCache::register_external_fp(std::span<const Fp> host_data, const Fp* dev_ptr) {
    if (host_data.empty() || dev_ptr == nullptr) return;
    auto& ctx = iop_ctx();
    ctx.ensure_init();
    const size_t bytes = host_data.size() * sizeof(Fp);
    if (impl_ == nullptr) impl_ = new Impl();
    impl_->external_ptrs.push_back(dev_ptr);
    const uintptr_t h_beg = reinterpret_cast<uintptr_t>(host_data.data());
    ctx.cached_ranges.push_back(
        CachedRange{h_beg, h_beg + bytes, reinterpret_cast<uintptr_t>(dev_ptr), sizeof(Fp)});
}

void ScopedGpuTreeDataCache::register_external_ext(std::span<const ExtField> host_data, const ExtField* dev_ptr) {
    if (host_data.empty() || dev_ptr == nullptr) return;
    auto& ctx = iop_ctx();
    ctx.ensure_init();
    const size_t bytes = host_data.size() * sizeof(ExtField);
    if (impl_ == nullptr) impl_ = new Impl();
    impl_->external_ptrs.push_back(dev_ptr);
    const uintptr_t h_beg = reinterpret_cast<uintptr_t>(host_data.data());
    ctx.cached_ranges.push_back(
        CachedRange{h_beg, h_beg + bytes, reinterpret_cast<uintptr_t>(dev_ptr), sizeof(ExtField)});
}

bool ScopedGpuTreeDataCache::try_cache_fp(std::span<const Fp> host_data, uint64_t min_headroom_bytes) {
    if (host_data.empty()) return true;
    auto& ctx = iop_ctx();
    ctx.ensure_init();
    const size_t bytes = host_data.size() * sizeof(Fp);

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (static_cast<uint64_t>(free_b) < static_cast<uint64_t>(bytes) + min_headroom_bytes) {
        if (!ctx.arena_in_use && ctx.d_arena != nullptr &&
            static_cast<uint64_t>(free_b) + static_cast<uint64_t>(ctx.arena_cap) >=
                static_cast<uint64_t>(bytes) + min_headroom_bytes) {
            ctx.release_scratch();
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
        }
        if (static_cast<uint64_t>(free_b) < static_cast<uint64_t>(bytes) + min_headroom_bytes) {
            return false;
        }
    }

    void* d_ptr = nullptr;
    if (cudaMalloc(&d_ptr, bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    try {
        ctx.upload_host_to_dev(d_ptr, host_data.data(), bytes, /*sync_after=*/true);
    } catch (...) {
        (void)cudaFree(d_ptr);
        return false;
    }
    if (impl_ == nullptr) impl_ = new Impl();
    impl_->dev_allocs.push_back(d_ptr);
    const uintptr_t h_beg = reinterpret_cast<uintptr_t>(host_data.data());
    ctx.cached_ranges.push_back(CachedRange{h_beg, h_beg + bytes, reinterpret_cast<uintptr_t>(d_ptr), sizeof(Fp)});
    return true;
}

bool ScopedGpuTreeDataCache::try_cache_ext(std::span<const ExtField> host_data, uint64_t min_headroom_bytes) {
    if (host_data.empty()) return true;
    auto& ctx = iop_ctx();
    ctx.ensure_init();
    const size_t bytes = host_data.size() * sizeof(ExtField);

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (static_cast<uint64_t>(free_b) < static_cast<uint64_t>(bytes) + min_headroom_bytes) {
        if (!ctx.arena_in_use && ctx.d_arena != nullptr &&
            static_cast<uint64_t>(free_b) + static_cast<uint64_t>(ctx.arena_cap) >=
                static_cast<uint64_t>(bytes) + min_headroom_bytes) {
            ctx.release_scratch();
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
        }
        if (static_cast<uint64_t>(free_b) < static_cast<uint64_t>(bytes) + min_headroom_bytes) {
            return false;
        }
    }

    void* d_ptr = nullptr;
    if (cudaMalloc(&d_ptr, bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    try {
        ctx.upload_host_to_dev(d_ptr, host_data.data(), bytes, /*sync_after=*/true);
    } catch (...) {
        (void)cudaFree(d_ptr);
        return false;
    }
    if (impl_ == nullptr) impl_ = new Impl();
    impl_->dev_allocs.push_back(d_ptr);
    const uintptr_t h_beg = reinterpret_cast<uintptr_t>(host_data.data());
    ctx.cached_ranges.push_back(
        CachedRange{h_beg, h_beg + bytes, reinterpret_cast<uintptr_t>(d_ptr), sizeof(ExtField)});
    return true;
}

void ScopedGpuTreeDataCache::release() noexcept {
    if (impl_ == nullptr || (impl_->dev_allocs.empty() && impl_->external_ptrs.empty())) return;
    auto& ctx = iop_ctx();
    if (ctx.initialized && ctx.stream != nullptr) {
        (void)cudaStreamSynchronize(ctx.stream);
    }
    for (const void* p : impl_->external_ptrs) {
        const uintptr_t dev_addr = reinterpret_cast<uintptr_t>(p);
        ctx.cached_ranges.erase(
            std::remove_if(ctx.cached_ranges.begin(), ctx.cached_ranges.end(),
                           [dev_addr](const CachedRange& r) { return r.dev_base == dev_addr; }),
            ctx.cached_ranges.end());
    }
    impl_->external_ptrs.clear();
    for (void* p : impl_->dev_allocs) {
        const uintptr_t dev_addr = reinterpret_cast<uintptr_t>(p);
        ctx.cached_ranges.erase(
            std::remove_if(ctx.cached_ranges.begin(), ctx.cached_ranges.end(),
                           [dev_addr](const CachedRange& r) { return r.dev_base == dev_addr; }),
            ctx.cached_ranges.end());
        (void)cudaFree(p);
    }
    impl_->dev_allocs.clear();
}

// ============================================================================
// Stateless CUDA IOP Entrypoints (Now Using Warp-Shuffle & GPU Final Reduction)
// ============================================================================

void cuda_fold_mle_ext(std::span<const ExtField> in_vals,
                       ExtField challenge,
                       std::span<ExtField> out_vals) {
    const size_t half = out_vals.size();
    ARCHZKP_CHECK(in_vals.size() == 2 * half);
    if (half == 0) return;

    auto& ctx = iop_ctx();
    ctx.ensure_init();
    constexpr size_t kChunkHalf = 1ULL << 22;
    const size_t cap = std::min(half, kChunkHalf);
    DeviceBuf<ExtField> d_in(2 * cap, "malloc fold_ext in");
    DeviceBuf<ExtField> d_out(cap, "malloc fold_ext out");

    const dim3 block(256);
    for (size_t off = 0; off < half; off += cap) {
        const size_t take = std::min(cap, half - off);
        ctx.upload_host_to_dev(d_in.get(), in_vals.data() + 2 * off, 2 * take * sizeof(ExtField), false);
        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((take + 255ULL) / 256ULL, 65535ULL));
        fold_mle_ext_kernel<<<dim3(blocks), block, 0, ctx.stream>>>(d_in.get(), take, challenge, d_out.get());
        check_cuda(cudaGetLastError(), "fold_mle_ext_kernel");
        check_cuda(cudaMemcpyAsync(out_vals.data() + off, d_out.get(), take * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy fold_ext out");
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync fold_ext");
    }
}

void cuda_lift_fold_mle_fp(std::span<const Fp> in_vals,
                           ExtField challenge,
                           std::span<ExtField> out_vals) {
    const size_t half = out_vals.size();
    ARCHZKP_CHECK(in_vals.size() == 2 * half);
    if (half == 0) return;

    auto& ctx = iop_ctx();
    ctx.ensure_init();
    constexpr size_t kChunkHalf = 1ULL << 22;
    const size_t cap = std::min(half, kChunkHalf);
    DeviceBuf<Fp> d_in(2 * cap, "malloc lift_fold in");
    DeviceBuf<ExtField> d_out(cap, "malloc lift_fold out");

    const dim3 block(256);
    for (size_t off = 0; off < half; off += cap) {
        const size_t take = std::min(cap, half - off);
        ctx.upload_host_to_dev(d_in.get(), in_vals.data() + 2 * off, 2 * take * sizeof(Fp), false);
        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((take + 255ULL) / 256ULL, 65535ULL));
        lift_fold_mle_fp_kernel<<<dim3(blocks), block, 0, ctx.stream>>>(d_in.get(), take, challenge, d_out.get());
        check_cuda(cudaGetLastError(), "lift_fold_mle_fp_kernel");
        check_cuda(cudaMemcpyAsync(out_vals.data() + off, d_out.get(), take * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy lift_fold out");
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync lift_fold");
    }
}

void cuda_logup_gkr_reduce_layer(std::span<const ExtField> p_in,
                                 std::span<const ExtField> q_in,
                                 std::span<ExtField> p_out,
                                 std::span<ExtField> q_out) {
    const size_t half = p_out.size();
    ARCHZKP_CHECK(p_in.size() == 2 * half && q_in.size() == 2 * half && q_out.size() == half);
    if (half == 0) return;

    auto& ctx = iop_ctx();
    ctx.ensure_init();
    constexpr size_t kChunkHalf = 1ULL << 22;
    const size_t cap = std::min(half, kChunkHalf);
    DeviceBuf<ExtField> d_pi(2 * cap, "malloc gkr d_pi");
    DeviceBuf<ExtField> d_qi(2 * cap, "malloc gkr d_qi");
    DeviceBuf<ExtField> d_po(cap, "malloc gkr d_po");
    DeviceBuf<ExtField> d_qo(cap, "malloc gkr d_qo");

    const dim3 block(256);
    for (size_t off = 0; off < half; off += cap) {
        const size_t take = std::min(cap, half - off);
        ctx.upload_host_to_dev(d_pi.get(), p_in.data() + off, take * sizeof(ExtField), false);
        ctx.upload_host_to_dev(d_pi.get() + take, p_in.data() + half + off, take * sizeof(ExtField), false);
        ctx.upload_host_to_dev(d_qi.get(), q_in.data() + off, take * sizeof(ExtField), false);
        ctx.upload_host_to_dev(d_qi.get() + take, q_in.data() + half + off, take * sizeof(ExtField), false);

        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((take + 255ULL) / 256ULL, 65535ULL));
        logup_gkr_reduce_layer_kernel<<<dim3(blocks), block, 0, ctx.stream>>>(
            d_pi.get(), d_qi.get(), take, d_po.get(), d_qo.get());
        check_cuda(cudaGetLastError(), "logup_gkr_reduce_layer_kernel");

        check_cuda(cudaMemcpyAsync(p_out.data() + off, d_po.get(), take * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy p_out");
        check_cuda(cudaMemcpyAsync(q_out.data() + off, d_qo.get(), take * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy q_out");
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr_reduce");
    }
}

void cuda_logup_gkr_round_evals(std::span<const ExtField> p0,
                                std::span<const ExtField> q0,
                                std::span<const ExtField> p1,
                                std::span<const ExtField> q1,
                                std::span<const ExtField> eq_lo,
                                std::span<const ExtField> eq_hi,
                                ExtField lambda_k,
                                std::array<ExtField, 3>& evals_out) {
    const size_t n = p0.size();
    const size_t half = n >> 1;
    const size_t n_lo = eq_lo.size();
    const size_t n_hi = eq_hi.size();
    ARCHZKP_CHECK(n >= 2 && (n & 1U) == 0U);
    ARCHZKP_CHECK(q0.size() == n && p1.size() == n && q1.size() == n);
    ARCHZKP_CHECK(is_pow2_u64(n_lo) && is_pow2_u64(n_hi));
    ARCHZKP_CHECK(half == n_lo * n_hi);

    auto& ctx = iop_ctx();
    ctx.ensure_init();
    const uint32_t log2_n_lo = log2_exact_u64(n_lo);
    const size_t lo_mask = n_lo - 1ULL;

    constexpr size_t kChunkHalf = 1ULL << 22;
    const size_t hi_cap = std::min(n_hi, std::max<size_t>(1ULL, kChunkHalf / n_lo));
    const size_t cap_half = hi_cap * n_lo;
    const size_t cap_n = 2 * cap_half;

    DeviceBuf<ExtField> d_p0(cap_n, "malloc d_p0");
    DeviceBuf<ExtField> d_q0(cap_n, "malloc d_q0");
    DeviceBuf<ExtField> d_p1(cap_n, "malloc d_p1");
    DeviceBuf<ExtField> d_q1(cap_n, "malloc d_q1");
    ctx.ensure_eq_bufs(n_lo, hi_cap);

    ctx.upload_host_to_dev(ctx.d_eq_lo, eq_lo.data(), n_lo * sizeof(ExtField), false);
    evals_out = {ExtField::zero(), ExtField::zero(), ExtField::zero()};

    for (size_t hi_off = 0; hi_off < n_hi; hi_off += hi_cap) {
        const size_t hi_take = std::min(hi_cap, n_hi - hi_off);
        const size_t strip_half = hi_take * n_lo;
        const size_t strip_n = 2 * strip_half;
        const size_t elem_off = 2 * hi_off * n_lo;
        const unsigned num_blocks = static_cast<unsigned>(
            std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (strip_half + 255ULL) / 256ULL));

        ctx.upload_host_to_dev(d_p0.get(), p0.data() + elem_off, strip_n * sizeof(ExtField), false);
        ctx.upload_host_to_dev(d_q0.get(), q0.data() + elem_off, strip_n * sizeof(ExtField), false);
        ctx.upload_host_to_dev(d_p1.get(), p1.data() + elem_off, strip_n * sizeof(ExtField), false);
        ctx.upload_host_to_dev(d_q1.get(), q1.data() + elem_off, strip_n * sizeof(ExtField), false);
        ctx.upload_host_to_dev(ctx.d_eq_hi, eq_hi.data() + hi_off, hi_take * sizeof(ExtField), false);

        logup_gkr_round_evals_kernel<<<num_blocks, 256, 0, ctx.stream>>>(
            d_p0.get(), d_q0.get(), d_p1.get(), d_q1.get(), ctx.d_eq_lo, ctx.d_eq_hi,
            lo_mask, log2_n_lo, strip_half, lambda_k, ctx.d_bout);
        check_cuda(cudaGetLastError(), "logup_gkr_round_evals_kernel");
        reduce_block_sums_ext_k_kernel<3><<<1, 256, 0, ctx.stream>>>(ctx.d_bout, num_blocks, ctx.d_out4);
        check_cuda(cudaGetLastError(), "reduce_block_sums_ext_k_kernel<3>");
        check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_out4, 3ULL * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy round_evals out3");
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync round_evals");

        evals_out[0] += ctx.h_scalar_out[0];
        evals_out[1] += ctx.h_scalar_out[1];
        evals_out[2] += ctx.h_scalar_out[2];
    }
}

// ============================================================================
// GPU-Resident CudaZeroCheckSession (Zero-Copy Cache, Single Arena, GPU EQ)
// ============================================================================

struct CudaZeroCheckSession::Impl {
    struct DevCol {
        uint64_t mask = 0ULL;
        size_t init_len = 0;
        size_t cur_len = 0;
        bool is_fp = false;
        uint8_t cur_bank = 0U;  // 0 = init_fp_ptr / init_ext_ptr, 1 = buf_a, 2 = buf_b
        const Fp* init_fp_ptr = nullptr;
        const ExtField* init_ext_ptr = nullptr;
        ExtField* buf_a = nullptr;  // capacity = init_len >> 1
        ExtField* buf_b = nullptr;  // capacity = init_len >> 2

        const ExtField* cur_ext_ptr() const noexcept {
            if (cur_bank == 1U) return buf_a;
            if (cur_bank == 2U) return buf_b;
            return init_ext_ptr;
        }
    };

    uint32_t ell = 0U;
    uint32_t degree = 1U;
    bool is_eq_mode = false;
    bool has_tau = false;
    bool prog_is_pure_fp = false;
    bool prog_is_horner_fp = false;
    uint32_t prog_len = 0U;
    uint32_t fp_prog_len = 0U;
    uint32_t num_horner_weights = 0U;

    std::vector<DevCol> priv_cols;
    std::vector<DevCol> pub_cols;

    // Single contiguous arena slab holding ALL uncached init cols, GPU eq_points, buf_a/buf_b,
    // AND metadata/program buffers (ZERO per-column / per-round cudaMalloc or cudaFree!).
    bool borrowed_arena = false;
    DeviceBuf<uint8_t> owned_arena;
    uint8_t* slab_base = nullptr;

    GpuZcColMeta* d_priv_meta = nullptr;
    GpuZcColMeta* d_pub_meta = nullptr;
    GpuPolyInst* d_prog = nullptr;
    GpuPolyInstFp* d_fp_prog = nullptr;
    ExtField* d_horner_weights = nullptr;
    ExtField* d_tau_local = nullptr;

    // Host scratch for round metadata (avoids heap alloc per round)
    std::vector<GpuZcColMeta> h_priv_meta;
    std::vector<GpuZcColMeta> h_pub_meta;

    ~Impl() {
        iop_ctx().release_arena(borrowed_arena);
    }

    void eval_round_impl(uint32_t r,
                         const ExtField* d_elo,
                         const ExtField* d_ehi,
                         size_t lo_mask,
                         uint32_t log2_n_lo,
                         std::array<ExtField, 4>& evals_out) {
        auto& ctx = iop_ctx();
        const uint32_t rem = ell - 1U - r;
        const size_t half_dom = size_t(1) << rem;

        bool all_cur_fp = (prog_is_pure_fp || prog_is_horner_fp);
        auto fill_meta = [&](const std::vector<DevCol>& cols, std::vector<GpuZcColMeta>& h_meta, GpuZcColMeta* d_meta) {
            if (cols.empty()) return;
            for (size_t c = 0; c < cols.size(); ++c) {
                const uint64_t m_cur = cols[c].mask >> r;
                const uint64_t m_shift = m_cur >> 1U;
                h_meta[c].desc = make_bit_run_desc(m_shift, rem);
                h_meta[c].fp_ptr = cols[c].is_fp ? cols[c].init_fp_ptr : nullptr;
                h_meta[c].ext_ptr = cols[c].is_fp ? nullptr : cols[c].cur_ext_ptr();
                h_meta[c].is_fp = cols[c].is_fp ? 1U : 0U;
                h_meta[c].has_lsb = ((m_cur & 1ULL) != 0ULL) ? 1U : 0U;
                if (!cols[c].is_fp) all_cur_fp = false;
            }
            check_cuda(cudaMemcpyAsync(d_meta, h_meta.data(), h_meta.size() * sizeof(GpuZcColMeta),
                                       cudaMemcpyHostToDevice, ctx.stream),
                       "memcpy zc d_meta");
        };
        fill_meta(priv_cols, h_priv_meta, d_priv_meta);
        fill_meta(pub_cols, h_pub_meta, d_pub_meta);

        const unsigned num_blocks = static_cast<unsigned>(
            std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (half_dom + 255ULL) / 256ULL));
        const uint32_t n_priv = static_cast<uint32_t>(priv_cols.size());
        const uint32_t n_pub = static_cast<uint32_t>(pub_cols.size());

        if (all_cur_fp && prog_is_pure_fp) {
            if (is_eq_mode) {
                zc_rpn_eval_fp_kernel<true><<<num_blocks, 256, 0, ctx.stream>>>(
                    d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len,
                    degree, d_elo, d_ehi, lo_mask, log2_n_lo, half_dom, ctx.d_bout);
            } else {
                zc_rpn_eval_fp_kernel<false><<<num_blocks, 256, 0, ctx.stream>>>(
                    d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len,
                    degree, nullptr, nullptr, 0ULL, 0U, half_dom, ctx.d_bout);
            }
            check_cuda(cudaGetLastError(), "zc_rpn_eval_fp_kernel");
        } else if (all_cur_fp && prog_is_horner_fp) {
            if (is_eq_mode) {
                zc_rpn_eval_fp_horner_kernel<true><<<num_blocks, 256, 0, ctx.stream>>>(
                    d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len,
                    d_horner_weights, num_horner_weights, degree, d_elo, d_ehi,
                    lo_mask, log2_n_lo, half_dom, ctx.d_bout);
            } else {
                zc_rpn_eval_fp_horner_kernel<false><<<num_blocks, 256, 0, ctx.stream>>>(
                    d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len,
                    d_horner_weights, num_horner_weights, degree, nullptr, nullptr,
                    0ULL, 0U, half_dom, ctx.d_bout);
            }
            check_cuda(cudaGetLastError(), "zc_rpn_eval_fp_horner_kernel");
        } else {
            if (is_eq_mode) {
                zc_rpn_eval_ext_kernel<true><<<num_blocks, 256, 0, ctx.stream>>>(
                    d_priv_meta, n_priv, d_pub_meta, n_pub, d_prog, prog_len,
                    degree, d_elo, d_ehi, lo_mask, log2_n_lo, half_dom, ctx.d_bout);
            } else {
                zc_rpn_eval_ext_kernel<false><<<num_blocks, 256, 0, ctx.stream>>>(
                    d_priv_meta, n_priv, d_pub_meta, n_pub, d_prog, prog_len,
                    degree, nullptr, nullptr, 0ULL, 0U, half_dom, ctx.d_bout);
            }
            check_cuda(cudaGetLastError(), "zc_rpn_eval_ext_kernel");
        }

        reduce_block_sums_ext_k_kernel<4><<<1, 256, 0, ctx.stream>>>(ctx.d_bout, num_blocks, ctx.d_out4);
        check_cuda(cudaGetLastError(), "zc reduce_block_sums_ext_k_kernel<4>");
        check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_out4, 4ULL * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy zc out4");
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync zc eval_round");

        evals_out = {ExtField::zero(), ExtField::zero(), ExtField::zero(), ExtField::zero()};
        for (uint32_t k = 0U; k <= degree; ++k) {
            evals_out[k] = ctx.h_scalar_out[k];
        }
    }
};

uint64_t CudaZeroCheckSession::estimate_vram_bytes(uint32_t ell,
                                                   std::span<const GpuZeroCheckColInput> priv_cols,
                                                   std::span<const GpuZeroCheckColInput> pub_cols) noexcept {
    const auto& ctx = iop_ctx();
    uint64_t total = 256ULL << 20;  // 256 MiB safety headroom
    auto acc_col = [&](const GpuZeroCheckColInput& c) {
        const uint64_t sz = 1ULL << host_popcount_u64(c.bit_dep_mask);
        // Ping-pong fold buffers: buf_a (sz/2 Ext) + buf_b (sz/4 Ext) <= 18*sz bytes
        if (sz >= 2ULL) total += 24ULL * (sz >> 1);
        if (sz >= 4ULL) total += 24ULL * (sz >> 2);
        if (c.is_gpu_eq_point) {
            total += 24ULL * sz;
        } else if (c.is_fp) {
            if (ctx.lookup_cached_dev_ptr(c.fp_data.data(), c.fp_data.size()) == nullptr) {
                total += 8ULL * sz;
            }
        } else {
            if (ctx.lookup_cached_dev_ptr(c.ext_data.data(), c.ext_data.size()) == nullptr) {
                total += 24ULL * sz;
            }
        }
        total += 1024ULL;
    };
    for (const auto& c : priv_cols) acc_col(c);
    for (const auto& c : pub_cols) acc_col(c);
    if (ell > 0U && ell <= 60U) {
        const uint32_t m_hi = ell - (ell / 2U);
        total += 48ULL * (1ULL << m_hi);
    }
    return total;
}

CudaZeroCheckSession::CudaZeroCheckSession(uint32_t ell,
                                           uint32_t degree,
                                           bool is_eq_mode,
                                           std::span<const GpuZeroCheckColInput> priv_cols,
                                           std::span<const GpuZeroCheckColInput> pub_cols,
                                           std::span<const GpuPolyInst> prog,
                                           std::span<const ExtField> tau)
    : impl_(new Impl()) {
    ARCHZKP_CHECK(ell >= 1U && degree >= 1U && degree <= 3U);
    ARCHZKP_CHECK(priv_cols.size() <= kMaxPrivCols && pub_cols.size() <= kMaxPubCols);
    ARCHZKP_CHECK(!prog.empty() && prog.size() <= kMaxProgLen);

    auto& ctx = iop_ctx();
    ctx.ensure_init();

    impl_->ell = ell;
    impl_->degree = degree;
    impl_->is_eq_mode = is_eq_mode;
    impl_->prog_len = static_cast<uint32_t>(prog.size());

    std::vector<GpuPolyInstFp> h_fp_prog;
    std::vector<ExtField> h_horner_weights;
    compile_fp_rpn_variants(prog, impl_->prog_is_pure_fp, impl_->prog_is_horner_fp, h_fp_prog, h_horner_weights);
    impl_->fp_prog_len = static_cast<uint32_t>(h_fp_prog.size());
    impl_->num_horner_weights = static_cast<uint32_t>(h_horner_weights.size());

    // Pass 1: Compute exact byte offsets inside one contiguous arena slab (0 per-column cudaMalloc!)
    size_t slab_off = 0;
    auto reserve = [&](size_t bytes) -> size_t {
        const size_t off = align_up_256(slab_off);
        slab_off = off + bytes;
        return off;
    };

    const size_t off_priv_meta = priv_cols.empty() ? 0 : reserve(priv_cols.size() * sizeof(GpuZcColMeta));
    const size_t off_pub_meta = pub_cols.empty() ? 0 : reserve(pub_cols.size() * sizeof(GpuZcColMeta));
    const size_t off_prog = reserve(prog.size() * sizeof(GpuPolyInst));
    const size_t off_fp_prog = h_fp_prog.empty() ? 0 : reserve(h_fp_prog.size() * sizeof(GpuPolyInstFp));
    const size_t off_weights = h_horner_weights.empty() ? 0 : reserve(h_horner_weights.size() * sizeof(ExtField));
    const size_t off_tau = tau.empty() ? 0 : reserve(tau.size() * sizeof(ExtField));

    struct ColPlan {
        bool is_cached = false;
        bool is_gpu_eq = false;
        size_t off_init = 0;
        size_t off_pt = 0;
        size_t off_buf_a = 0;
        size_t off_buf_b = 0;
        const Fp* cached_fp = nullptr;
        const ExtField* cached_ext = nullptr;
        size_t expected = 0;
    };
    auto plan_cols = [&](std::span<const GpuZeroCheckColInput> src, std::vector<ColPlan>& out_plans) {
        out_plans.resize(src.size());
        for (size_t c = 0; c < src.size(); ++c) {
            auto& cp = out_plans[c];
            cp.expected = size_t(1) << host_popcount_u64(src[c].bit_dep_mask);
            if (src[c].is_gpu_eq_point) {
                ARCHZKP_CHECK(src[c].eq_target_point.size() == host_popcount_u64(src[c].bit_dep_mask));
                cp.is_gpu_eq = true;
                cp.off_init = reserve(cp.expected * sizeof(ExtField));
                if (!src[c].eq_target_point.empty()) {
                    cp.off_pt = reserve(src[c].eq_target_point.size() * sizeof(ExtField));
                }
            } else if (src[c].is_fp) {
                ARCHZKP_CHECK(src[c].fp_data.size() == cp.expected);
                cp.cached_fp = ctx.lookup_cached_dev_ptr(src[c].fp_data.data(), cp.expected);
                if (cp.cached_fp != nullptr) {
                    cp.is_cached = true;
                } else {
                    cp.off_init = reserve(cp.expected * sizeof(Fp));
                }
            } else {
                ARCHZKP_CHECK(src[c].ext_data.size() == cp.expected);
                cp.cached_ext = ctx.lookup_cached_dev_ptr(src[c].ext_data.data(), cp.expected);
                if (cp.cached_ext != nullptr) {
                    cp.is_cached = true;
                } else {
                    cp.off_init = reserve(cp.expected * sizeof(ExtField));
                }
            }
            if (cp.expected >= 2ULL) {
                cp.off_buf_a = reserve((cp.expected >> 1) * sizeof(ExtField));
            }
            if (cp.expected >= 4ULL) {
                cp.off_buf_b = reserve((cp.expected >> 2) * sizeof(ExtField));
            }
        }
    };

    std::vector<ColPlan> priv_plans, pub_plans;
    plan_cols(priv_cols, priv_plans);
    plan_cols(pub_cols, pub_plans);

    impl_->slab_base = ctx.acquire_arena(slab_off, impl_->owned_arena, impl_->borrowed_arena);
    uint8_t* base = impl_->slab_base;

    impl_->d_priv_meta = priv_cols.empty() ? nullptr : reinterpret_cast<GpuZcColMeta*>(base + off_priv_meta);
    impl_->d_pub_meta = pub_cols.empty() ? nullptr : reinterpret_cast<GpuZcColMeta*>(base + off_pub_meta);
    impl_->d_prog = reinterpret_cast<GpuPolyInst*>(base + off_prog);
    impl_->d_fp_prog = h_fp_prog.empty() ? nullptr : reinterpret_cast<GpuPolyInstFp*>(base + off_fp_prog);
    impl_->d_horner_weights = h_horner_weights.empty() ? nullptr : reinterpret_cast<ExtField*>(base + off_weights);
    impl_->d_tau_local = tau.empty() ? nullptr : reinterpret_cast<ExtField*>(base + off_tau);
    impl_->has_tau = !tau.empty();

    check_cuda(cudaMemcpyAsync(impl_->d_prog, prog.data(), prog.size() * sizeof(GpuPolyInst),
                               cudaMemcpyHostToDevice, ctx.stream),
               "memcpy zc d_prog");
    if (!h_fp_prog.empty()) {
        check_cuda(cudaMemcpyAsync(impl_->d_fp_prog, h_fp_prog.data(), h_fp_prog.size() * sizeof(GpuPolyInstFp),
                                   cudaMemcpyHostToDevice, ctx.stream),
                   "memcpy zc d_fp_prog");
    }
    if (!h_horner_weights.empty()) {
        check_cuda(cudaMemcpyAsync(impl_->d_horner_weights, h_horner_weights.data(),
                                   h_horner_weights.size() * sizeof(ExtField), cudaMemcpyHostToDevice, ctx.stream),
                   "memcpy zc d_horner_weights");
    }
    if (!tau.empty()) {
        ARCHZKP_CHECK(tau.size() == ell);
        check_cuda(cudaMemcpyAsync(impl_->d_tau_local, tau.data(), tau.size() * sizeof(ExtField),
                                   cudaMemcpyHostToDevice, ctx.stream),
                   "memcpy zc d_tau");
    }

    auto bind_cols = [&](std::span<const GpuZeroCheckColInput> src,
                         const std::vector<ColPlan>& plans,
                         std::vector<Impl::DevCol>& dst) {
        dst.resize(src.size());
        for (size_t c = 0; c < src.size(); ++c) {
            auto& dc = dst[c];
            const auto& cp = plans[c];
            dc.mask = src[c].bit_dep_mask;
            dc.init_len = cp.expected;
            dc.cur_len = cp.expected;
            dc.cur_bank = 0U;
            dc.buf_a = (cp.expected >= 2ULL) ? reinterpret_cast<ExtField*>(base + cp.off_buf_a) : nullptr;
            dc.buf_b = (cp.expected >= 4ULL) ? reinterpret_cast<ExtField*>(base + cp.off_buf_b) : nullptr;

            if (cp.is_gpu_eq) {
                dc.is_fp = false;
                auto* dst_ext = reinterpret_cast<ExtField*>(base + cp.off_init);
                dc.init_ext_ptr = dst_ext;
                const uint32_t m = static_cast<uint32_t>(src[c].eq_target_point.size());
                if (m == 0U) {
                    const ExtField one = ExtField::one();
                    check_cuda(cudaMemcpyAsync(dst_ext, &one, sizeof(ExtField), cudaMemcpyHostToDevice, ctx.stream),
                               "memcpy zc eq0");
                } else {
                    auto* d_pt = reinterpret_cast<ExtField*>(base + cp.off_pt);
                    check_cuda(cudaMemcpyAsync(d_pt, src[c].eq_target_point.data(),
                                               m * sizeof(ExtField), cudaMemcpyHostToDevice, ctx.stream),
                               "memcpy zc eq_pt");
                    launch_build_eq_table_gpu(d_pt, m, dst_ext, ctx);
                }
            } else if (src[c].is_fp) {
                dc.is_fp = true;
                if (cp.is_cached) {
                    dc.init_fp_ptr = cp.cached_fp;
                } else {
                    auto* dst_fp = reinterpret_cast<Fp*>(base + cp.off_init);
                    dc.init_fp_ptr = dst_fp;
                    ctx.upload_host_to_dev(dst_fp, src[c].fp_data.data(), cp.expected * sizeof(Fp), false);
                }
            } else {
                dc.is_fp = false;
                if (cp.is_cached) {
                    dc.init_ext_ptr = cp.cached_ext;
                } else {
                    auto* dst_ext = reinterpret_cast<ExtField*>(base + cp.off_init);
                    dc.init_ext_ptr = dst_ext;
                    ctx.upload_host_to_dev(dst_ext, src[c].ext_data.data(), cp.expected * sizeof(ExtField), false);
                }
            }
        }
    };

    bind_cols(priv_cols, priv_plans, impl_->priv_cols);
    bind_cols(pub_cols, pub_plans, impl_->pub_cols);
    impl_->h_priv_meta.resize(priv_cols.size());
    impl_->h_pub_meta.resize(pub_cols.size());
}

CudaZeroCheckSession::~CudaZeroCheckSession() {
    delete impl_;
}

void CudaZeroCheckSession::eval_round(uint32_t r,
                                      std::span<const ExtField> eq_lo,
                                      std::span<const ExtField> eq_hi,
                                      std::array<ExtField, 4>& evals_out) {
    ARCHZKP_CHECK(r < impl_->ell);
    auto& ctx = iop_ctx();
    const uint32_t rem = impl_->ell - 1U - r;
    const size_t half_dom = size_t(1) << rem;

    size_t lo_mask = 0ULL;
    uint32_t log2_n_lo = 0U;
    const ExtField* d_elo = nullptr;
    const ExtField* d_ehi = nullptr;
    if (impl_->is_eq_mode) {
        ARCHZKP_CHECK(is_pow2_u64(eq_lo.size()) && is_pow2_u64(eq_hi.size()));
        ARCHZKP_CHECK(eq_lo.size() * eq_hi.size() == half_dom);
        lo_mask = eq_lo.size() - 1ULL;
        log2_n_lo = log2_exact_u64(eq_lo.size());
        ctx.ensure_eq_bufs(eq_lo.size(), eq_hi.size());
        check_cuda(cudaMemcpyAsync(ctx.d_eq_lo, eq_lo.data(), eq_lo.size() * sizeof(ExtField),
                                   cudaMemcpyHostToDevice, ctx.stream),
                   "memcpy zc d_eq_lo");
        check_cuda(cudaMemcpyAsync(ctx.d_eq_hi, eq_hi.data(), eq_hi.size() * sizeof(ExtField),
                                   cudaMemcpyHostToDevice, ctx.stream),
                   "memcpy zc d_eq_hi");
        d_elo = ctx.d_eq_lo;
        d_ehi = ctx.d_eq_hi;
    }

    impl_->eval_round_impl(r, d_elo, d_ehi, lo_mask, log2_n_lo, evals_out);
}

void CudaZeroCheckSession::eval_round_gpu_eq(uint32_t r, std::array<ExtField, 4>& evals_out) {
    ARCHZKP_CHECK(r < impl_->ell);
    auto& ctx = iop_ctx();
    const uint32_t rem = impl_->ell - 1U - r;

    size_t lo_mask = 0ULL;
    uint32_t log2_n_lo = 0U;
    const ExtField* d_elo = nullptr;
    const ExtField* d_ehi = nullptr;
    if (impl_->is_eq_mode) {
        ARCHZKP_CHECK(impl_->has_tau && impl_->d_tau_local != nullptr);
        const uint32_t m_lo = rem / 2U;
        const uint32_t m_hi = rem - m_lo;
        const size_t n_lo = size_t(1) << m_lo;
        const size_t n_hi = size_t(1) << m_hi;
        lo_mask = n_lo - 1ULL;
        log2_n_lo = m_lo;
        ctx.ensure_eq_bufs(n_lo, n_hi);
        launch_build_split_eq_pair(impl_->d_tau_local + (r + 1U), m_lo, m_hi, ctx.d_eq_lo, ctx.d_eq_hi, ctx.stream);
        d_elo = ctx.d_eq_lo;
        d_ehi = ctx.d_eq_hi;
    }

    impl_->eval_round_impl(r, d_elo, d_ehi, lo_mask, log2_n_lo, evals_out);
}

void CudaZeroCheckSession::fold_round(uint32_t r, ExtField gamma_r) {
    ARCHZKP_CHECK(r < impl_->ell);
    auto& ctx = iop_ctx();
    auto fold_vec = [&](std::vector<Impl::DevCol>& cols) {
        for (auto& col : cols) {
            if (((col.mask >> r) & 1ULL) == 0ULL) continue;
            const size_t nh = col.cur_len >> 1;
            ARCHZKP_CHECK(nh >= 1);
            const unsigned blocks = static_cast<unsigned>(std::min<size_t>((nh + 255ULL) / 256ULL, 65535ULL));
            if (col.cur_bank == 0U) {
                ARCHZKP_CHECK(col.buf_a != nullptr);
                if (col.is_fp) {
                    lift_fold_mle_fp_kernel<<<blocks, 256, 0, ctx.stream>>>(
                        col.init_fp_ptr, nh, gamma_r, col.buf_a);
                    check_cuda(cudaGetLastError(), "zc lift_fold_mle_fp_kernel");
                    col.is_fp = false;
                } else {
                    fold_mle_ext_kernel<<<blocks, 256, 0, ctx.stream>>>(
                        col.init_ext_ptr, nh, gamma_r, col.buf_a);
                    check_cuda(cudaGetLastError(), "zc fold_mle_ext_kernel bank0");
                }
                col.cur_bank = 1U;
            } else if (col.cur_bank == 1U) {
                ARCHZKP_CHECK(col.buf_b != nullptr);
                fold_mle_ext_kernel<<<blocks, 256, 0, ctx.stream>>>(
                    col.buf_a, nh, gamma_r, col.buf_b);
                check_cuda(cudaGetLastError(), "zc fold_mle_ext_kernel bank1");
                col.cur_bank = 2U;
            } else {
                ARCHZKP_CHECK(col.buf_a != nullptr);
                fold_mle_ext_kernel<<<blocks, 256, 0, ctx.stream>>>(
                    col.buf_b, nh, gamma_r, col.buf_a);
                check_cuda(cudaGetLastError(), "zc fold_mle_ext_kernel bank2");
                col.cur_bank = 1U;
            }
            col.cur_len = nh;
        }
    };
    fold_vec(impl_->priv_cols);
    fold_vec(impl_->pub_cols);
}

void CudaZeroCheckSession::download_state(std::vector<std::vector<ExtField>>& priv_ext_out,
                                          std::vector<std::vector<ExtField>>& pub_ext_out) {
    auto& ctx = iop_ctx();
    std::vector<std::pair<size_t, std::vector<Fp>>> fp_priv_tmp;
    std::vector<std::pair<size_t, std::vector<Fp>>> fp_pub_tmp;

    priv_ext_out.resize(impl_->priv_cols.size());
    for (size_t c = 0; c < impl_->priv_cols.size(); ++c) {
        const auto& col = impl_->priv_cols[c];
        priv_ext_out[c].resize(col.cur_len);
        if (col.is_fp) {
            fp_priv_tmp.emplace_back(c, std::vector<Fp>(col.cur_len));
            check_cuda(cudaMemcpyAsync(fp_priv_tmp.back().second.data(), col.init_fp_ptr,
                                       col.cur_len * sizeof(Fp), cudaMemcpyDeviceToHost, ctx.stream),
                       "memcpy zc dl priv fp");
        } else {
            check_cuda(cudaMemcpyAsync(priv_ext_out[c].data(), col.cur_ext_ptr(),
                                       col.cur_len * sizeof(ExtField), cudaMemcpyDeviceToHost, ctx.stream),
                       "memcpy zc dl priv ext");
        }
    }

    pub_ext_out.resize(impl_->pub_cols.size());
    for (size_t c = 0; c < impl_->pub_cols.size(); ++c) {
        const auto& col = impl_->pub_cols[c];
        pub_ext_out[c].resize(col.cur_len);
        if (col.is_fp) {
            fp_pub_tmp.emplace_back(c, std::vector<Fp>(col.cur_len));
            check_cuda(cudaMemcpyAsync(fp_pub_tmp.back().second.data(), col.init_fp_ptr,
                                       col.cur_len * sizeof(Fp), cudaMemcpyDeviceToHost, ctx.stream),
                       "memcpy zc dl pub fp");
        } else {
            check_cuda(cudaMemcpyAsync(pub_ext_out[c].data(), col.cur_ext_ptr(),
                                       col.cur_len * sizeof(ExtField), cudaMemcpyDeviceToHost, ctx.stream),
                       "memcpy zc dl pub ext");
        }
    }

    check_cuda(cudaStreamSynchronize(ctx.stream), "sync zc download_state");

    for (const auto& [c, fp_v] : fp_priv_tmp) {
        for (size_t i = 0; i < fp_v.size(); ++i) priv_ext_out[c][i] = ExtField(fp_v[i]);
    }
    for (const auto& [c, fp_v] : fp_pub_tmp) {
        for (size_t i = 0; i < fp_v.size(); ++i) pub_ext_out[c][i] = ExtField(fp_v[i]);
    }
}

void CudaZeroCheckSession::fetch_endpoints(std::span<ExtField> priv_end_out,
                                           std::span<ExtField> pub_end_out) {
    ARCHZKP_CHECK(priv_end_out.size() == impl_->priv_cols.size());
    ARCHZKP_CHECK(pub_end_out.size() == impl_->pub_cols.size());
    auto& ctx = iop_ctx();
    std::vector<std::pair<size_t, Fp>> fp_priv_vals, fp_pub_vals;

    for (size_t c = 0; c < impl_->priv_cols.size(); ++c) {
        const auto& col = impl_->priv_cols[c];
        ARCHZKP_CHECK(col.cur_len == 1);
        if (col.is_fp) {
            fp_priv_vals.emplace_back(c, Fp::zero());
            check_cuda(cudaMemcpyAsync(&fp_priv_vals.back().second, col.init_fp_ptr, sizeof(Fp),
                                       cudaMemcpyDeviceToHost, ctx.stream),
                       "memcpy zc end fp");
        } else {
            check_cuda(cudaMemcpyAsync(&priv_end_out[c], col.cur_ext_ptr(), sizeof(ExtField),
                                       cudaMemcpyDeviceToHost, ctx.stream),
                       "memcpy zc end ext");
        }
    }
    for (size_t c = 0; c < impl_->pub_cols.size(); ++c) {
        const auto& col = impl_->pub_cols[c];
        ARCHZKP_CHECK(col.cur_len == 1);
        if (col.is_fp) {
            fp_pub_vals.emplace_back(c, Fp::zero());
            check_cuda(cudaMemcpyAsync(&fp_pub_vals.back().second, col.init_fp_ptr, sizeof(Fp),
                                       cudaMemcpyDeviceToHost, ctx.stream),
                       "memcpy zc end pub fp");
        } else {
            check_cuda(cudaMemcpyAsync(&pub_end_out[c], col.cur_ext_ptr(), sizeof(ExtField),
                                       cudaMemcpyDeviceToHost, ctx.stream),
                       "memcpy zc end pub ext");
        }
    }
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync zc fetch_endpoints");
    for (const auto& [c, v] : fp_priv_vals) priv_end_out[c] = ExtField(v);
    for (const auto& [c, v] : fp_pub_vals) pub_end_out[c] = ExtField(v);
}

// ============================================================================
// GPU Pass-1 Streaming LogUp-GKR Root Reduction (Reusable Arena + Cache!)
// ============================================================================

std::pair<ExtField, ExtField> cuda_logup_gkr_reduce_root_from_source(const GpuLogUpSegmentSource& src,
                                                                     bool& pole_hit_out) {
    ARCHZKP_CHECK(src.num_rows >= 2ULL && is_pow2_u64(src.num_rows));
    pole_hit_out = false;

    auto& ctx = iop_ctx();
    ctx.ensure_init();

    const uint64_t half = src.num_rows >> 1;
    constexpr size_t kStripCap = 1ULL << 22;
    const size_t cap = static_cast<size_t>(std::min<uint64_t>(half, kStripCap));

    DeviceLogUpSourceBundle bundle;
    bundle.init(src, /*allow_full_resident=*/false, cap, ctx);

    const size_t half_b = std::max<size_t>(1, cap >> 1);
    const size_t off_pa = 0;
    const size_t off_qa = align_up_256(off_pa + cap * sizeof(ExtField));
    const size_t off_pb = align_up_256(off_qa + cap * sizeof(ExtField));
    const size_t off_qb = align_up_256(off_pb + half_b * sizeof(ExtField));
    const size_t need_bytes = align_up_256(off_qb + half_b * sizeof(ExtField));

    DeviceBuf<uint8_t> owned_arena;
    bool borrowed = false;
    uint8_t* slab = ctx.acquire_arena(need_bytes, owned_arena, borrowed);

    struct ArenaGuard {
        bool b = false;
        ~ArenaGuard() { iop_ctx().release_arena(b); }
    } guard{borrowed};

    auto* d_pa = reinterpret_cast<ExtField*>(slab + off_pa);
    auto* d_qa = reinterpret_cast<ExtField*>(slab + off_qa);
    auto* d_pb = reinterpret_cast<ExtField*>(slab + off_pb);
    auto* d_qb = reinterpret_cast<ExtField*>(slab + off_qb);

    check_cuda(cudaMemsetAsync(ctx.d_pole, 0, sizeof(uint32_t), ctx.stream), "memset lu_root d_pole");

    ExtField acc_p = ExtField::zero();
    ExtField acc_q = ExtField::one();

    for (uint64_t off = 0ULL; off < half; off += cap) {
        const size_t take = static_cast<size_t>(std::min<uint64_t>(cap, half - off));
        ARCHZKP_CHECK(is_pow2_u64(take));
        bundle.launch_leaf_reduce_strip(off, take, d_pa, d_qa, ctx.d_pole, ctx);

        ExtField* cur_p = d_pa;
        ExtField* cur_q = d_qa;
        ExtField* nxt_p = d_pb;
        ExtField* nxt_q = d_qb;
        size_t len = take;
        while (len > 1) {
            const size_t h = len >> 1;
            const unsigned blocks = static_cast<unsigned>(std::min<size_t>((h + 255ULL) / 256ULL, 65535ULL));
            logup_gkr_reduce_layer_kernel<<<blocks, 256, 0, ctx.stream>>>(cur_p, cur_q, h, nxt_p, nxt_q);
            check_cuda(cudaGetLastError(), "lu_root reduce_layer_kernel");
            std::swap(cur_p, nxt_p);
            std::swap(cur_q, nxt_q);
            len = h;
        }
        check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[0], cur_p, sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy lu_root sp");
        check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[1], cur_q, sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy lu_root sq");
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync lu_root strip");

        const ExtField sp = ctx.h_scalar_out[0];
        const ExtField sq = ctx.h_scalar_out[1];
        const ExtField new_p = acc_p * sq + sp * acc_q;
        const ExtField new_q = acc_q * sq;
        acc_p = new_p;
        acc_q = new_q;
    }

    check_cuda(cudaMemcpyAsync(ctx.h_pole_out, ctx.d_pole, sizeof(uint32_t),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy lu_root pole");
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync lu_root pole");
    pole_hit_out = (*ctx.h_pole_out != 0U);
    return {acc_p, acc_q};
}

// ============================================================================
// Persistent-HBM3 GPU LogUp-GKR Tree Engine (Single Arena, Unit-Fp/P Fusion!)
// ============================================================================

struct CudaLogUpGkrTree::Impl {
    static constexpr size_t kBottomStripElems = 1ULL << 22;  // 4M elems per half -> <= 384 MiB max

    uint32_t ell = 0U;
    uint64_t num_rows = 0ULL;

    DeviceLogUpSourceBundle src_bundle;

    // Single reusable arena slab: Phase A (slab + upper cur/nxt) and Phase B (bottom cur/nxt + optional strip)
    bool borrowed_arena = false;
    DeviceBuf<uint8_t> owned_arena;
    uint8_t* arena_base = nullptr;

    // 1-indexed binary-tree slab pointers (valid during Phase A, before begin_layer(ell - 1))
    ExtField* d_slab_p = nullptr;
    ExtField* d_slab_q = nullptr;

    // Active layer state
    uint32_t active_k = 0U;
    bool active_is_bottom = false;
    bool active_is_unit_p = false;
    bool active_is_unit_fp = false;
    bool bottom_cached_in_strip = false;
    bool cur_in_slab_or_strip = true;  // true until fold_layer_round(0, ...) populates d_cur_*
    bool has_tau = false;
    size_t cur_len = 0;

    // For k < ell - 1 Round 0, reads directly from slab pointers (zero copy!)
    const ExtField* slab_p0 = nullptr;
    const ExtField* slab_q0 = nullptr;
    const ExtField* slab_p1 = nullptr;
    const ExtField* slab_q1 = nullptr;

    // Active ping-pong pointers (slices inside arena_base)
    ExtField* d_cur_p0 = nullptr;
    ExtField* d_cur_q0 = nullptr;
    ExtField* d_cur_p1 = nullptr;
    ExtField* d_cur_q1 = nullptr;
    ExtField* d_nxt_p0 = nullptr;
    ExtField* d_nxt_q0 = nullptr;
    ExtField* d_nxt_p1 = nullptr;
    ExtField* d_nxt_q1 = nullptr;

    // Optional strip buffers for non-unit-fp bottom layer Round 0 (slices inside arena_base)
    ExtField* d_strip_p0 = nullptr;
    ExtField* d_strip_q0 = nullptr;
    ExtField* d_strip_p1 = nullptr;
    ExtField* d_strip_q1 = nullptr;

    ~Impl() {
        iop_ctx().release_arena(borrowed_arena);
    }

    void setup_phase_a_slab_ptrs() noexcept {
        const size_t n = static_cast<size_t>(num_rows);
        size_t off = 0;
        auto carve = [&](size_t count) -> ExtField* {
            const size_t cur = align_up_256(off);
            off = cur + count * sizeof(ExtField);
            return reinterpret_cast<ExtField*>(arena_base + cur);
        };
        d_slab_p = carve(n);
        d_slab_q = carve(n);
        d_cur_p0 = d_cur_q0 = d_cur_p1 = d_cur_q1 = nullptr;
        d_nxt_p0 = d_nxt_q0 = d_nxt_p1 = d_nxt_q1 = nullptr;
        d_strip_p0 = d_strip_q0 = d_strip_p1 = d_strip_q1 = nullptr;
    }

    // At Phase-A layer k (1 <= k < ell - 1), live children live in [2*half .. N) of d_slab_{p,q},
    // while [0 .. 2*half) of d_slab_{p,q} holds already-proved layers [0 .. k] that are never read again.
    // Aliasing d_cur_* into d_slab_p[0 .. 2*half) and d_nxt_* into d_slab_q[0 .. 2*half) is 100% disjoint
    // from [2*half .. N) and cuts Phase-A peak VRAM from 66*N -> 48*N (-18 GiB at ell=30)!
    void setup_phase_a_layer_ptrs(uint32_t k) noexcept {
        setup_phase_a_slab_ptrs();
        const size_t half = size_t(1) << k;
        const size_t cap_cur = std::max<size_t>(1, half >> 1);
        const size_t cap_nxt = std::max<size_t>(1, half >> 2);
        d_cur_p0 = d_slab_p;
        d_cur_q0 = d_slab_p + cap_cur;
        d_cur_p1 = d_slab_p + 2 * cap_cur;
        d_cur_q1 = d_slab_p + 3 * cap_cur;
        d_nxt_p0 = d_slab_q;
        d_nxt_q0 = d_slab_q + cap_nxt;
        d_nxt_p1 = d_slab_q + 2 * cap_nxt;
        d_nxt_q1 = d_slab_q + 3 * cap_nxt;
    }

    void setup_phase_b_ptrs() noexcept {
        const size_t half = static_cast<size_t>(num_rows >> 1);
        const size_t cap_cur = std::max<size_t>(1, half >> 1);
        const size_t cap_nxt = std::max<size_t>(1, half >> 2);
        const size_t cap_strip = std::min<size_t>(half, kBottomStripElems);

        d_slab_p = d_slab_q = nullptr;
        slab_p0 = slab_q0 = slab_p1 = slab_q1 = nullptr;
        size_t off = 0;
        auto carve = [&](size_t count) -> ExtField* {
            const size_t cur = align_up_256(off);
            off = cur + count * sizeof(ExtField);
            return reinterpret_cast<ExtField*>(arena_base + cur);
        };

        if (active_is_unit_p) {
            d_cur_p0 = d_cur_p1 = d_nxt_p0 = d_nxt_p1 = nullptr;
            d_strip_p0 = d_strip_p1 = nullptr;
            d_cur_q0 = carve(cap_cur);
            d_cur_q1 = carve(cap_cur);
            d_nxt_q0 = carve(cap_nxt);
            d_nxt_q1 = carve(cap_nxt);
            if (!active_is_unit_fp) {
                d_strip_q0 = carve(cap_strip);
                d_strip_q1 = carve(cap_strip);
            } else {
                d_strip_q0 = d_strip_q1 = nullptr;
            }
        } else {
            d_cur_p0 = carve(cap_cur);
            d_cur_q0 = carve(cap_cur);
            d_cur_p1 = carve(cap_cur);
            d_cur_q1 = carve(cap_cur);
            d_nxt_p0 = carve(cap_nxt);
            d_nxt_q0 = carve(cap_nxt);
            d_nxt_p1 = carve(cap_nxt);
            d_nxt_q1 = carve(cap_nxt);
            d_strip_p0 = carve(cap_strip);
            d_strip_q0 = carve(cap_strip);
            d_strip_p1 = carve(cap_strip);
            d_strip_q1 = carve(cap_strip);
        }
    }

    void eval_round_resident(const ExtField* d_elo,
                             const ExtField* d_ehi,
                             size_t lo_mask,
                             uint32_t log2_n_lo,
                             size_t half,
                             ExtField lambda_k,
                             uint32_t r,
                             std::array<ExtField, 3>& evals_out) {
        auto& ctx = iop_ctx();
        const unsigned num_blocks = static_cast<unsigned>(
            std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (half + 255ULL) / 256ULL));

        if (active_is_unit_p) {
            const ExtField* q0_ptr = (r == 0U) ? d_strip_q0 : d_cur_q0;
            const ExtField* q1_ptr = (r == 0U) ? d_strip_q1 : d_cur_q1;
            logup_gkr_round_evals_unit_p_kernel<<<num_blocks, 256, 0, ctx.stream>>>(
                q0_ptr, q1_ptr, d_elo, d_ehi, lo_mask, log2_n_lo, half, lambda_k, ctx.d_bout);
            check_cuda(cudaGetLastError(), "gkr_tree round_evals_unit_p_kernel");
        } else {
            const ExtField* p0_ptr = (r == 0U) ? (active_is_bottom ? d_strip_p0 : slab_p0) : d_cur_p0;
            const ExtField* q0_ptr = (r == 0U) ? (active_is_bottom ? d_strip_q0 : slab_q0) : d_cur_q0;
            const ExtField* p1_ptr = (r == 0U) ? (active_is_bottom ? d_strip_p1 : slab_p1) : d_cur_p1;
            const ExtField* q1_ptr = (r == 0U) ? (active_is_bottom ? d_strip_q1 : slab_q1) : d_cur_q1;
            logup_gkr_round_evals_kernel<<<num_blocks, 256, 0, ctx.stream>>>(
                p0_ptr, q0_ptr, p1_ptr, q1_ptr, d_elo, d_ehi, lo_mask, log2_n_lo, half, lambda_k, ctx.d_bout);
            check_cuda(cudaGetLastError(), "gkr_tree resident round_evals_kernel");
        }

        reduce_block_sums_ext_k_kernel<3><<<1, 256, 0, ctx.stream>>>(ctx.d_bout, num_blocks, ctx.d_out4);
        check_cuda(cudaGetLastError(), "gkr_tree reduce3");
        check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_out4, 3ULL * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy gkr_tree out3");
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr_tree eval");
        evals_out = {ctx.h_scalar_out[0], ctx.h_scalar_out[1], ctx.h_scalar_out[2]};
    }
};

uint64_t CudaLogUpGkrTree::estimate_vram_bytes(uint32_t ell, bool is_unit_p) noexcept {
    if (ell == 0U || ell > 40U) return ~0ULL;
    const uint64_t n = 1ULL << ell;
    const uint64_t half = n >> 1;
    // Phase A: 1-indexed binary-tree slab (48*N); upper cur/nxt reuse dead [0..2^(k+1)) prefix (0 extra bytes!)
    const uint64_t phase_a = 48ULL * n + 8192ULL;
    // Phase B: bottom cur/nxt + optional strip (reuses Phase A arena!)
    const uint64_t strip_cap = std::min<uint64_t>(half, Impl::kBottomStripElems);
    const uint64_t phase_b = is_unit_p ? (18ULL * n + 48ULL * strip_cap + 8192ULL)
                                       : (36ULL * n + 96ULL * strip_cap + 8192ULL);
    // Add 768 MiB safety headroom (cached trees use 0 extra source VRAM!)
    return std::max(phase_a, phase_b) + (768ULL << 20);
}

CudaLogUpGkrTree::CudaLogUpGkrTree(const GpuLogUpSegmentSource& src, std::string_view stmt_id)
    : impl_(new Impl()) {
    ARCHZKP_CHECK(src.num_rows >= 2ULL && is_pow2_u64(src.num_rows));
    auto& ctx = iop_ctx();
    ctx.ensure_init();

    impl_->num_rows = src.num_rows;
    impl_->ell = log2_exact_u64(src.num_rows);
    const uint64_t n = src.num_rows;
    const uint64_t half = n >> 1;

    const size_t strip_cap = static_cast<size_t>(std::min<uint64_t>(half, Impl::kBottomStripElems));
    impl_->src_bundle.init(src, /*allow_full_resident=*/true, strip_cap, ctx);

    const uint64_t phase_a = 48ULL * n + 8192ULL;
    const uint64_t phase_b = impl_->src_bundle.is_unit_p
                                 ? (18ULL * n + 48ULL * strip_cap + 8192ULL)
                                 : (36ULL * n + 96ULL * strip_cap + 8192ULL);
    const size_t arena_bytes = static_cast<size_t>(std::max(phase_a, phase_b));

    impl_->arena_base = ctx.acquire_arena(arena_bytes, impl_->owned_arena, impl_->borrowed_arena);
    impl_->setup_phase_a_slab_ptrs();

    check_cuda(cudaMemsetAsync(ctx.d_pole, 0, sizeof(uint32_t), ctx.stream), "memset gkr_tree d_pole");

    // Fill layer ell - 1 directly at offset `half`: single launch when resident/cached, striped only if uncached & huge!
    if (!impl_->src_bundle.any_streamed) {
        impl_->src_bundle.launch_leaf_reduce_strip(
            0ULL, static_cast<size_t>(half), impl_->d_slab_p + half, impl_->d_slab_q + half, ctx.d_pole, ctx);
    } else {
        for (uint64_t off = 0ULL; off < half; off += strip_cap) {
            const size_t take = static_cast<size_t>(std::min<uint64_t>(strip_cap, half - off));
            impl_->src_bundle.launch_leaf_reduce_strip(
                off, take, impl_->d_slab_p + half + off, impl_->d_slab_q + half + off, ctx.d_pole, ctx);
        }
    }

    // Build layers ell - 2 down to 0 strictly in HBM3e before single pole check sync!
    for (int k = static_cast<int>(impl_->ell) - 2; k >= 0; --k) {
        const size_t len = size_t(1) << static_cast<uint32_t>(k);
        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((len + 255ULL) / 256ULL, 65535ULL));
        logup_gkr_reduce_layer_kernel<<<blocks, 256, 0, ctx.stream>>>(
            impl_->d_slab_p + 2 * len, impl_->d_slab_q + 2 * len, len,
            impl_->d_slab_p + len, impl_->d_slab_q + len);
        check_cuda(cudaGetLastError(), "gkr_tree build reduce_layer_kernel");
    }

    check_cuda(cudaMemcpyAsync(ctx.h_pole_out, ctx.d_pole, sizeof(uint32_t),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy gkr_tree pole");
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr_tree build");
    if (*ctx.h_pole_out != 0U) {
        delete impl_;
        impl_ = nullptr;
        throw LogUpPoleAbortError("LogUp-GKR denominator pole detected on GPU in " + std::string(stmt_id));
    }
}

CudaLogUpGkrTree::~CudaLogUpGkrTree() {
    delete impl_;
}

uint32_t CudaLogUpGkrTree::ell() const noexcept {
    return impl_->ell;
}

std::pair<ExtField, ExtField> CudaLogUpGkrTree::root_values() const {
    ARCHZKP_CHECK(impl_->d_slab_p != nullptr && impl_->d_slab_q != nullptr);
    auto& ctx = iop_ctx();
    check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[0], impl_->d_slab_p + 1, sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy gkr_tree root p");
    check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[1], impl_->d_slab_q + 1, sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy gkr_tree root q");
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr_tree root_values");
    return {ctx.h_scalar_out[0], ctx.h_scalar_out[1]};
}

void CudaLogUpGkrTree::copy_layer_to_host(uint32_t layer_idx,
                                          std::vector<ExtField>& p_out,
                                          std::vector<ExtField>& q_out) const {
    ARCHZKP_CHECK(layer_idx < impl_->ell);
    ARCHZKP_CHECK(impl_->d_slab_p != nullptr);
    auto& ctx = iop_ctx();
    const size_t len = size_t(1) << layer_idx;
    p_out.resize(len);
    q_out.resize(len);
    check_cuda(cudaMemcpyAsync(p_out.data(), impl_->d_slab_p + len, len * sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy gkr_tree copy_layer p");
    check_cuda(cudaMemcpyAsync(q_out.data(), impl_->d_slab_q + len, len * sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy gkr_tree copy_layer q");
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr_tree copy_layer");
}

void CudaLogUpGkrTree::begin_layer(uint32_t k) {
    ARCHZKP_CHECK(k >= 1U && k < impl_->ell);
    auto& ctx = iop_ctx();
    impl_->active_k = k;
    const size_t half = size_t(1) << k;
    impl_->cur_len = half;
    impl_->cur_in_slab_or_strip = true;
    impl_->has_tau = false;

    if (k + 1U < impl_->ell) {
        impl_->setup_phase_a_layer_ptrs(k);
        impl_->active_is_bottom = false;
        impl_->active_is_unit_p = false;
        impl_->active_is_unit_fp = false;
        impl_->bottom_cached_in_strip = false;
        const size_t base = size_t(1) << (k + 1U);
        impl_->slab_p0 = impl_->d_slab_p + base;
        impl_->slab_q0 = impl_->d_slab_q + base;
        impl_->slab_p1 = impl_->d_slab_p + base + half;
        impl_->slab_q1 = impl_->d_slab_q + base + half;
    } else {
        impl_->active_is_bottom = true;
        impl_->active_is_unit_p = impl_->src_bundle.is_unit_p;
        impl_->active_is_unit_fp = impl_->src_bundle.is_unit_fp_fast;
        impl_->setup_phase_b_ptrs();

        if (impl_->active_is_unit_fp) {
            // Fused Fp bottom-layer path needs ZERO strip materialization!
            impl_->bottom_cached_in_strip = false;
        } else if (half <= Impl::kBottomStripElems) {
            impl_->bottom_cached_in_strip = true;
            if (impl_->active_is_unit_p) {
                impl_->src_bundle.launch_leaf_strip_q_only_materialize(
                    0ULL, half, impl_->d_strip_q0, impl_->d_strip_q1, ctx);
            } else {
                impl_->src_bundle.launch_leaf_strip_materialize(
                    0ULL, half, impl_->d_strip_p0, impl_->d_strip_q0, impl_->d_strip_p1, impl_->d_strip_q1, ctx);
            }
        } else {
            impl_->bottom_cached_in_strip = false;
        }
    }
}

void CudaLogUpGkrTree::begin_layer_with_tau(uint32_t k, std::span<const ExtField> r_cur) {
    ARCHZKP_CHECK(r_cur.size() == k);
    begin_layer(k);
    auto& ctx = iop_ctx();
    ctx.ensure_tau_cap(k);
    check_cuda(cudaMemcpyAsync(ctx.d_tau, r_cur.data(), k * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.stream),
               "memcpy gkr_tree d_tau");
    impl_->has_tau = true;
}

void CudaLogUpGkrTree::eval_layer_round(uint32_t r,
                                        std::span<const ExtField> eq_lo,
                                        std::span<const ExtField> eq_hi,
                                        ExtField lambda_k,
                                        std::array<ExtField, 3>& evals_out) {
    ARCHZKP_CHECK(r < impl_->active_k);
    auto& ctx = iop_ctx();
    const size_t n = impl_->cur_len;
    const size_t half = n >> 1;
    const size_t n_lo = eq_lo.size();
    const size_t n_hi = eq_hi.size();
    ARCHZKP_CHECK(is_pow2_u64(n_lo) && is_pow2_u64(n_hi) && n_lo * n_hi == half);

    const uint32_t log2_n_lo = log2_exact_u64(n_lo);
    const size_t lo_mask = n_lo - 1ULL;

    // Fused bottom-layer Round 0 directly from Fp (single launch when resident/cached!)
    if (r == 0U && impl_->active_is_bottom && impl_->active_is_unit_fp) {
        const ExtField c0 = impl_->src_bundle.two_gamma + lambda_k * impl_->src_bundle.gamma2;
        ExtField c1 = lambda_k * impl_->src_bundle.gamma;
        c1.c0 += Fp::one();
        const ExtField c2 = lambda_k;
        const uint64_t half_elems = impl_->num_rows >> 1;

        if (!impl_->src_bundle.any_streamed) {
            ctx.ensure_eq_bufs(n_lo, n_hi);
            check_cuda(cudaMemcpyAsync(ctx.d_eq_lo, eq_lo.data(), n_lo * sizeof(ExtField),
                                       cudaMemcpyHostToDevice, ctx.stream),
                       "memcpy gkr unit_fp eq_lo");
            check_cuda(cudaMemcpyAsync(ctx.d_eq_hi, eq_hi.data(), n_hi * sizeof(ExtField),
                                       cudaMemcpyHostToDevice, ctx.stream),
                       "memcpy gkr unit_fp eq_hi");
            const GpuLogUpColDev dev0 = impl_->src_bundle.val_holders[0].prepare_strip(half_elems, 0ULL, n, ctx);
            const unsigned num_blocks = static_cast<unsigned>(
                std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (half + 255ULL) / 256ULL));
            logup_gkr_bottom_r0_eval_unit_fp_kernel<<<num_blocks, 256, 0, ctx.stream>>>(
                dev0, half_elems, 0ULL, half, ctx.d_eq_lo, ctx.d_eq_hi, lo_mask, log2_n_lo,
                c0, c1, c2, ctx.d_bout);
            check_cuda(cudaGetLastError(), "logup_gkr_bottom_r0_eval_unit_fp_kernel");
            reduce_block_sums_ext_k_kernel<3><<<1, 256, 0, ctx.stream>>>(ctx.d_bout, num_blocks, ctx.d_out4);
            check_cuda(cudaGetLastError(), "gkr unit_fp reduce3");
            check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_out4, 3ULL * sizeof(ExtField),
                                       cudaMemcpyDeviceToHost, ctx.stream),
                       "memcpy gkr unit_fp out3");
            check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr unit_fp eval");
            evals_out = {ctx.h_scalar_out[0], ctx.h_scalar_out[1], ctx.h_scalar_out[2]};
            return;
        }

        // Streamed uncached Fp fallback
        const size_t strip_pairs_cap = Impl::kBottomStripElems >> 1;
        ARCHZKP_CHECK(n_lo <= strip_pairs_cap);
        const size_t hi_cap = std::min(n_hi, std::max<size_t>(1ULL, strip_pairs_cap / n_lo));
        ctx.ensure_eq_bufs(n_lo, hi_cap);
        check_cuda(cudaMemcpyAsync(ctx.d_eq_lo, eq_lo.data(), n_lo * sizeof(ExtField),
                                   cudaMemcpyHostToDevice, ctx.stream),
                   "memcpy gkr stream unit_fp eq_lo");
        evals_out = {ExtField::zero(), ExtField::zero(), ExtField::zero()};
        for (size_t hi_off = 0; hi_off < n_hi; hi_off += hi_cap) {
            const size_t hi_take = std::min(hi_cap, n_hi - hi_off);
            const size_t strip_pairs = hi_take * n_lo;
            const size_t elem_take = 2ULL * strip_pairs;
            const uint64_t elem_off = 2ULL * hi_off * n_lo;
            const GpuLogUpColDev dev0 =
                impl_->src_bundle.val_holders[0].prepare_strip(half_elems, elem_off, elem_take, ctx);
            check_cuda(cudaMemcpyAsync(ctx.d_eq_hi, eq_hi.data() + hi_off, hi_take * sizeof(ExtField),
                                       cudaMemcpyHostToDevice, ctx.stream),
                       "memcpy gkr stream unit_fp eq_hi");
            const unsigned num_blocks = static_cast<unsigned>(
                std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (strip_pairs + 255ULL) / 256ULL));
            logup_gkr_bottom_r0_eval_unit_fp_kernel<<<num_blocks, 256, 0, ctx.stream>>>(
                dev0, half_elems, elem_off, strip_pairs, ctx.d_eq_lo, ctx.d_eq_hi, lo_mask, log2_n_lo,
                c0, c1, c2, ctx.d_bout);
            check_cuda(cudaGetLastError(), "gkr stream bottom_r0_eval_unit_fp_kernel");
            reduce_block_sums_ext_k_kernel<3><<<1, 256, 0, ctx.stream>>>(ctx.d_bout, num_blocks, ctx.d_out4);
            check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_out4, 3ULL * sizeof(ExtField),
                                       cudaMemcpyDeviceToHost, ctx.stream),
                       "memcpy gkr stream unit_fp out3");
            check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr stream unit_fp");
            evals_out[0] += ctx.h_scalar_out[0];
            evals_out[1] += ctx.h_scalar_out[1];
            evals_out[2] += ctx.h_scalar_out[2];
        }
        return;
    }

    // Streamed bottom-layer Round 0 for general / unit_p multi-col when half > kBottomStripElems
    if (r == 0U && impl_->active_is_bottom && !impl_->bottom_cached_in_strip) {
        const size_t strip_pairs_cap = Impl::kBottomStripElems >> 1;
        ARCHZKP_CHECK(n_lo <= strip_pairs_cap);
        const size_t hi_cap = std::min(n_hi, std::max<size_t>(1ULL, strip_pairs_cap / n_lo));
        ctx.ensure_eq_bufs(n_lo, hi_cap);
        check_cuda(cudaMemcpyAsync(ctx.d_eq_lo, eq_lo.data(), n_lo * sizeof(ExtField),
                                   cudaMemcpyHostToDevice, ctx.stream),
                   "memcpy gkr stream eq_lo");

        evals_out = {ExtField::zero(), ExtField::zero(), ExtField::zero()};
        for (size_t hi_off = 0; hi_off < n_hi; hi_off += hi_cap) {
            const size_t hi_take = std::min(hi_cap, n_hi - hi_off);
            const size_t strip_pairs = hi_take * n_lo;
            const size_t elem_take = 2ULL * strip_pairs;
            const uint64_t elem_off = 2ULL * hi_off * n_lo;

            if (impl_->active_is_unit_p) {
                impl_->src_bundle.launch_leaf_strip_q_only_materialize(
                    elem_off, elem_take, impl_->d_strip_q0, impl_->d_strip_q1, ctx);
            } else {
                impl_->src_bundle.launch_leaf_strip_materialize(
                    elem_off, elem_take, impl_->d_strip_p0, impl_->d_strip_q0,
                    impl_->d_strip_p1, impl_->d_strip_q1, ctx);
            }
            check_cuda(cudaMemcpyAsync(ctx.d_eq_hi, eq_hi.data() + hi_off, hi_take * sizeof(ExtField),
                                       cudaMemcpyHostToDevice, ctx.stream),
                       "memcpy gkr stream eq_hi");

            std::array<ExtField, 3> part{};
            impl_->eval_round_resident(ctx.d_eq_lo, ctx.d_eq_hi, lo_mask, log2_n_lo, strip_pairs, lambda_k, 0U, part);
            evals_out[0] += part[0];
            evals_out[1] += part[1];
            evals_out[2] += part[2];
        }
        return;
    }

    ctx.ensure_eq_bufs(n_lo, n_hi);
    check_cuda(cudaMemcpyAsync(ctx.d_eq_lo, eq_lo.data(), n_lo * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.stream),
               "memcpy gkr_tree d_eq_lo");
    check_cuda(cudaMemcpyAsync(ctx.d_eq_hi, eq_hi.data(), n_hi * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.stream),
               "memcpy gkr_tree d_eq_hi");
    impl_->eval_round_resident(ctx.d_eq_lo, ctx.d_eq_hi, lo_mask, log2_n_lo, half, lambda_k, r, evals_out);
}

void CudaLogUpGkrTree::eval_layer_round_gpu_eq(uint32_t r,
                                               ExtField lambda_k,
                                               std::array<ExtField, 3>& evals_out) {
    ARCHZKP_CHECK(r < impl_->active_k && impl_->has_tau);
    auto& ctx = iop_ctx();
    const uint32_t rem = impl_->active_k - 1U - r;
    const uint32_t m_lo = rem / 2U;
    const uint32_t m_hi = rem - m_lo;
    const size_t n_lo = size_t(1) << m_lo;
    const size_t n_hi = size_t(1) << m_hi;
    const size_t half = n_lo * n_hi;
    const size_t lo_mask = n_lo - 1ULL;
    const uint32_t log2_n_lo = m_lo;

    ctx.ensure_eq_bufs(n_lo, n_hi);
    launch_build_split_eq_pair(ctx.d_tau + (r + 1U), m_lo, m_hi, ctx.d_eq_lo, ctx.d_eq_hi, ctx.stream);

    // Fused bottom-layer Round 0 directly from Fp (single launch when resident/cached!)
    if (r == 0U && impl_->active_is_bottom && impl_->active_is_unit_fp) {
        const ExtField c0 = impl_->src_bundle.two_gamma + lambda_k * impl_->src_bundle.gamma2;
        ExtField c1 = lambda_k * impl_->src_bundle.gamma;
        c1.c0 += Fp::one();
        const ExtField c2 = lambda_k;
        const uint64_t half_elems = impl_->num_rows >> 1;

        if (!impl_->src_bundle.any_streamed) {
            const GpuLogUpColDev dev0 =
                impl_->src_bundle.val_holders[0].prepare_strip(half_elems, 0ULL, impl_->cur_len, ctx);
            const unsigned num_blocks = static_cast<unsigned>(
                std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (half + 255ULL) / 256ULL));
            logup_gkr_bottom_r0_eval_unit_fp_kernel<<<num_blocks, 256, 0, ctx.stream>>>(
                dev0, half_elems, 0ULL, half, ctx.d_eq_lo, ctx.d_eq_hi, lo_mask, log2_n_lo,
                c0, c1, c2, ctx.d_bout);
            check_cuda(cudaGetLastError(), "logup_gkr_bottom_r0_eval_unit_fp_kernel gpu_eq");
            reduce_block_sums_ext_k_kernel<3><<<1, 256, 0, ctx.stream>>>(ctx.d_bout, num_blocks, ctx.d_out4);
            check_cuda(cudaGetLastError(), "gkr unit_fp gpu_eq reduce3");
            check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_out4, 3ULL * sizeof(ExtField),
                                       cudaMemcpyDeviceToHost, ctx.stream),
                       "memcpy gkr unit_fp gpu_eq out3");
            check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr unit_fp gpu_eq");
            evals_out = {ctx.h_scalar_out[0], ctx.h_scalar_out[1], ctx.h_scalar_out[2]};
            return;
        }

        // Streamed uncached Fp fallback using GPU-generated ctx.d_eq_hi + hi_off!
        const size_t strip_pairs_cap = Impl::kBottomStripElems >> 1;
        ARCHZKP_CHECK(n_lo <= strip_pairs_cap);
        const size_t hi_cap = std::min(n_hi, std::max<size_t>(1ULL, strip_pairs_cap / n_lo));
        evals_out = {ExtField::zero(), ExtField::zero(), ExtField::zero()};
        for (size_t hi_off = 0; hi_off < n_hi; hi_off += hi_cap) {
            const size_t hi_take = std::min(hi_cap, n_hi - hi_off);
            const size_t strip_pairs = hi_take * n_lo;
            const size_t elem_take = 2ULL * strip_pairs;
            const uint64_t elem_off = 2ULL * hi_off * n_lo;
            const GpuLogUpColDev dev0 =
                impl_->src_bundle.val_holders[0].prepare_strip(half_elems, elem_off, elem_take, ctx);
            const unsigned num_blocks = static_cast<unsigned>(
                std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (strip_pairs + 255ULL) / 256ULL));
            logup_gkr_bottom_r0_eval_unit_fp_kernel<<<num_blocks, 256, 0, ctx.stream>>>(
                dev0, half_elems, elem_off, strip_pairs, ctx.d_eq_lo, ctx.d_eq_hi + hi_off,
                lo_mask, log2_n_lo, c0, c1, c2, ctx.d_bout);
            check_cuda(cudaGetLastError(), "gkr stream gpu_eq bottom_r0_eval_unit_fp");
            reduce_block_sums_ext_k_kernel<3><<<1, 256, 0, ctx.stream>>>(ctx.d_bout, num_blocks, ctx.d_out4);
            check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_out4, 3ULL * sizeof(ExtField),
                                       cudaMemcpyDeviceToHost, ctx.stream),
                       "memcpy gkr stream gpu_eq unit_fp out3");
            check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr stream gpu_eq unit_fp");
            evals_out[0] += ctx.h_scalar_out[0];
            evals_out[1] += ctx.h_scalar_out[1];
            evals_out[2] += ctx.h_scalar_out[2];
        }
        return;
    }

    // Streamed bottom-layer Round 0 for general / unit_p multi-col when half > kBottomStripElems
    if (r == 0U && impl_->active_is_bottom && !impl_->bottom_cached_in_strip) {
        const size_t strip_pairs_cap = Impl::kBottomStripElems >> 1;
        ARCHZKP_CHECK(n_lo <= strip_pairs_cap);
        const size_t hi_cap = std::min(n_hi, std::max<size_t>(1ULL, strip_pairs_cap / n_lo));

        evals_out = {ExtField::zero(), ExtField::zero(), ExtField::zero()};
        for (size_t hi_off = 0; hi_off < n_hi; hi_off += hi_cap) {
            const size_t hi_take = std::min(hi_cap, n_hi - hi_off);
            const size_t strip_pairs = hi_take * n_lo;
            const size_t elem_take = 2ULL * strip_pairs;
            const uint64_t elem_off = 2ULL * hi_off * n_lo;

            if (impl_->active_is_unit_p) {
                impl_->src_bundle.launch_leaf_strip_q_only_materialize(
                    elem_off, elem_take, impl_->d_strip_q0, impl_->d_strip_q1, ctx);
            } else {
                impl_->src_bundle.launch_leaf_strip_materialize(
                    elem_off, elem_take, impl_->d_strip_p0, impl_->d_strip_q0,
                    impl_->d_strip_p1, impl_->d_strip_q1, ctx);
            }
            std::array<ExtField, 3> part{};
            impl_->eval_round_resident(
                ctx.d_eq_lo, ctx.d_eq_hi + hi_off, lo_mask, log2_n_lo, strip_pairs, lambda_k, 0U, part);
            evals_out[0] += part[0];
            evals_out[1] += part[1];
            evals_out[2] += part[2];
        }
        return;
    }

    impl_->eval_round_resident(ctx.d_eq_lo, ctx.d_eq_hi, lo_mask, log2_n_lo, half, lambda_k, r, evals_out);
}

void CudaLogUpGkrTree::fold_layer_round(uint32_t r, ExtField gamma_r) {
    ARCHZKP_CHECK(r < impl_->active_k);
    auto& ctx = iop_ctx();
    const size_t nh = impl_->cur_len >> 1;
    ARCHZKP_CHECK(nh >= 1);

    if (r == 0U) {
        if (impl_->active_is_bottom && impl_->active_is_unit_fp) {
            const uint64_t half_elems = impl_->num_rows >> 1;
            if (!impl_->src_bundle.any_streamed) {
                const GpuLogUpColDev dev0 =
                    impl_->src_bundle.val_holders[0].prepare_strip(half_elems, 0ULL, impl_->cur_len, ctx);
                const unsigned blocks = static_cast<unsigned>(std::min<size_t>((nh + 255ULL) / 256ULL, 65535ULL));
                logup_gkr_bottom_r0_fold_unit_fp_kernel<<<blocks, 256, 0, ctx.stream>>>(
                    dev0, half_elems, 0ULL, nh, impl_->src_bundle.gamma, gamma_r, impl_->d_cur_q0, impl_->d_cur_q1);
                check_cuda(cudaGetLastError(), "logup_gkr_bottom_r0_fold_unit_fp_kernel");
            } else {
                const size_t pair_cap = Impl::kBottomStripElems >> 1;
                for (size_t pair_off = 0; pair_off < nh; pair_off += pair_cap) {
                    const size_t pair_take = std::min(pair_cap, nh - pair_off);
                    const size_t elem_take = 2ULL * pair_take;
                    const uint64_t elem_off = 2ULL * pair_off;
                    const GpuLogUpColDev dev0 =
                        impl_->src_bundle.val_holders[0].prepare_strip(half_elems, elem_off, elem_take, ctx);
                    const unsigned blocks = static_cast<unsigned>(
                        std::min<size_t>((pair_take + 255ULL) / 256ULL, 65535ULL));
                    logup_gkr_bottom_r0_fold_unit_fp_kernel<<<blocks, 256, 0, ctx.stream>>>(
                        dev0, half_elems, elem_off, pair_take, impl_->src_bundle.gamma, gamma_r,
                        impl_->d_cur_q0 + pair_off, impl_->d_cur_q1 + pair_off);
                    check_cuda(cudaGetLastError(), "gkr stream bottom_r0_fold_unit_fp_kernel");
                }
            }
            impl_->cur_len = nh;
            impl_->cur_in_slab_or_strip = false;
            return;
        }

        if (impl_->active_is_bottom && !impl_->bottom_cached_in_strip) {
            const size_t pair_cap = Impl::kBottomStripElems >> 1;
            for (size_t pair_off = 0; pair_off < nh; pair_off += pair_cap) {
                const size_t pair_take = std::min(pair_cap, nh - pair_off);
                const size_t elem_take = 2ULL * pair_take;
                const uint64_t elem_off = 2ULL * pair_off;
                const unsigned blocks = static_cast<unsigned>(
                    std::min<size_t>((pair_take + 255ULL) / 256ULL, 65535ULL));
                if (impl_->active_is_unit_p) {
                    impl_->src_bundle.launch_leaf_strip_q_only_materialize(
                        elem_off, elem_take, impl_->d_strip_q0, impl_->d_strip_q1, ctx);
                    logup_gkr_fold2_kernel<<<blocks, 256, 0, ctx.stream>>>(
                        impl_->d_strip_q0, impl_->d_strip_q1, pair_take, gamma_r,
                        impl_->d_cur_q0 + pair_off, impl_->d_cur_q1 + pair_off);
                    check_cuda(cudaGetLastError(), "gkr_tree stream fold2_kernel");
                } else {
                    impl_->src_bundle.launch_leaf_strip_materialize(
                        elem_off, elem_take, impl_->d_strip_p0, impl_->d_strip_q0,
                        impl_->d_strip_p1, impl_->d_strip_q1, ctx);
                    logup_gkr_fold4_kernel<<<blocks, 256, 0, ctx.stream>>>(
                        impl_->d_strip_p0, impl_->d_strip_q0, impl_->d_strip_p1, impl_->d_strip_q1,
                        pair_take, gamma_r,
                        impl_->d_cur_p0 + pair_off, impl_->d_cur_q0 + pair_off,
                        impl_->d_cur_p1 + pair_off, impl_->d_cur_q1 + pair_off);
                    check_cuda(cudaGetLastError(), "gkr_tree stream fold4_kernel");
                }
            }
            impl_->cur_len = nh;
            impl_->cur_in_slab_or_strip = false;
            return;
        }

        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((nh + 255ULL) / 256ULL, 65535ULL));
        if (impl_->active_is_unit_p) {
            logup_gkr_fold2_kernel<<<blocks, 256, 0, ctx.stream>>>(
                impl_->d_strip_q0, impl_->d_strip_q1, nh, gamma_r, impl_->d_cur_q0, impl_->d_cur_q1);
            check_cuda(cudaGetLastError(), "gkr_tree r0 fold2_kernel");
        } else {
            const ExtField* p0_ptr = impl_->active_is_bottom ? impl_->d_strip_p0 : impl_->slab_p0;
            const ExtField* q0_ptr = impl_->active_is_bottom ? impl_->d_strip_q0 : impl_->slab_q0;
            const ExtField* p1_ptr = impl_->active_is_bottom ? impl_->d_strip_p1 : impl_->slab_p1;
            const ExtField* q1_ptr = impl_->active_is_bottom ? impl_->d_strip_q1 : impl_->slab_q1;
            logup_gkr_fold4_kernel<<<blocks, 256, 0, ctx.stream>>>(
                p0_ptr, q0_ptr, p1_ptr, q1_ptr, nh, gamma_r,
                impl_->d_cur_p0, impl_->d_cur_q0, impl_->d_cur_p1, impl_->d_cur_q1);
            check_cuda(cudaGetLastError(), "gkr_tree r0 fold4_kernel");
        }
        impl_->cur_len = nh;
        impl_->cur_in_slab_or_strip = false;
        return;
    }

    // Rounds r >= 1: ping-pong fold in HBM3e (ZERO malloc/free!)
    const unsigned blocks = static_cast<unsigned>(std::min<size_t>((nh + 255ULL) / 256ULL, 65535ULL));
    if (impl_->active_is_unit_p) {
        logup_gkr_fold2_kernel<<<blocks, 256, 0, ctx.stream>>>(
            impl_->d_cur_q0, impl_->d_cur_q1, nh, gamma_r, impl_->d_nxt_q0, impl_->d_nxt_q1);
        check_cuda(cudaGetLastError(), "gkr_tree fold2_kernel");
        std::swap(impl_->d_cur_q0, impl_->d_nxt_q0);
        std::swap(impl_->d_cur_q1, impl_->d_nxt_q1);
    } else {
        logup_gkr_fold4_kernel<<<blocks, 256, 0, ctx.stream>>>(
            impl_->d_cur_p0, impl_->d_cur_q0, impl_->d_cur_p1, impl_->d_cur_q1,
            nh, gamma_r, impl_->d_nxt_p0, impl_->d_nxt_q0, impl_->d_nxt_p1, impl_->d_nxt_q1);
        check_cuda(cudaGetLastError(), "gkr_tree fold4_kernel");
        std::swap(impl_->d_cur_p0, impl_->d_nxt_p0);
        std::swap(impl_->d_cur_q0, impl_->d_nxt_q0);
        std::swap(impl_->d_cur_p1, impl_->d_nxt_p1);
        std::swap(impl_->d_cur_q1, impl_->d_nxt_q1);
    }
    impl_->cur_len = nh;
}

void CudaLogUpGkrTree::download_active_layer(std::vector<ExtField>& p0_out,
                                             std::vector<ExtField>& q0_out,
                                             std::vector<ExtField>& p1_out,
                                             std::vector<ExtField>& q1_out) {
    auto& ctx = iop_ctx();
    const size_t n = impl_->cur_len;
    ARCHZKP_CHECK(n >= 1 && !impl_->cur_in_slab_or_strip);
    q0_out.resize(n);
    q1_out.resize(n);
    if (impl_->active_is_unit_p) {
        p0_out.assign(n, ExtField::one());
        p1_out.assign(n, ExtField::one());
        check_cuda(cudaMemcpyAsync(q0_out.data(), impl_->d_cur_q0, n * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy gkr dl q0");
        check_cuda(cudaMemcpyAsync(q1_out.data(), impl_->d_cur_q1, n * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy gkr dl q1");
    } else {
        p0_out.resize(n);
        p1_out.resize(n);
        check_cuda(cudaMemcpyAsync(p0_out.data(), impl_->d_cur_p0, n * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy gkr dl p0");
        check_cuda(cudaMemcpyAsync(q0_out.data(), impl_->d_cur_q0, n * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy gkr dl q0");
        check_cuda(cudaMemcpyAsync(p1_out.data(), impl_->d_cur_p1, n * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy gkr dl p1");
        check_cuda(cudaMemcpyAsync(q1_out.data(), impl_->d_cur_q1, n * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy gkr dl q1");
    }
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr download_active_layer");
}

std::array<ExtField, 4> CudaLogUpGkrTree::finish_layer() {
    ARCHZKP_CHECK(impl_->cur_len == 1 && !impl_->cur_in_slab_or_strip);
    auto& ctx = iop_ctx();
    if (impl_->active_is_unit_p) {
        check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[1], impl_->d_cur_q0, sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy fin q0");
        check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[3], impl_->d_cur_q1, sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy fin q1");
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync fin unit_p");
        return {ExtField::one(), ctx.h_scalar_out[1], ExtField::one(), ctx.h_scalar_out[3]};
    }
    check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[0], impl_->d_cur_p0, sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy fin p0");
    check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[1], impl_->d_cur_q0, sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy fin q0");
    check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[2], impl_->d_cur_p1, sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy fin p1");
    check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[3], impl_->d_cur_q1, sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy fin q1");
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync fin");
    return {ctx.h_scalar_out[0], ctx.h_scalar_out[1], ctx.h_scalar_out[2], ctx.h_scalar_out[3]};
}

// ============================================================================
// Standalone Per-Layer GPU-Resident LogUp-GKR Session (Fallback for Huge Trees)
// ============================================================================

struct CudaLogUpGkrLayerSession::Impl {
    size_t cur_len = 0;
    DeviceBuf<ExtField> d_cur_p0, d_cur_q0, d_cur_p1, d_cur_q1;
    DeviceBuf<ExtField> d_nxt_p0, d_nxt_q0, d_nxt_p1, d_nxt_q1;
};

CudaLogUpGkrLayerSession::CudaLogUpGkrLayerSession(std::span<const ExtField> p0,
                                                   std::span<const ExtField> q0,
                                                   std::span<const ExtField> p1,
                                                   std::span<const ExtField> q1)
    : impl_(new Impl()) {
    const size_t n = p0.size();
    ARCHZKP_CHECK(n >= 2 && is_pow2_u64(n) && q0.size() == n && p1.size() == n && q1.size() == n);
    auto& ctx = iop_ctx();
    ctx.ensure_init();
    impl_->cur_len = n;
    impl_->d_cur_p0.alloc(n, "malloc gkr_sess p0");
    impl_->d_cur_q0.alloc(n, "malloc gkr_sess q0");
    impl_->d_cur_p1.alloc(n, "malloc gkr_sess p1");
    impl_->d_cur_q1.alloc(n, "malloc gkr_sess q1");
    ctx.upload_host_to_dev(impl_->d_cur_p0.get(), p0.data(), n * sizeof(ExtField), false);
    ctx.upload_host_to_dev(impl_->d_cur_q0.get(), q0.data(), n * sizeof(ExtField), false);
    ctx.upload_host_to_dev(impl_->d_cur_p1.get(), p1.data(), n * sizeof(ExtField), false);
    ctx.upload_host_to_dev(impl_->d_cur_q1.get(), q1.data(), n * sizeof(ExtField), false);

    const size_t nh = n >> 1;
    impl_->d_nxt_p0.alloc(nh, "malloc gkr_sess nxt p0");
    impl_->d_nxt_q0.alloc(nh, "malloc gkr_sess nxt q0");
    impl_->d_nxt_p1.alloc(nh, "malloc gkr_sess nxt p1");
    impl_->d_nxt_q1.alloc(nh, "malloc gkr_sess nxt q1");
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr_sess init");
}

CudaLogUpGkrLayerSession::~CudaLogUpGkrLayerSession() {
    delete impl_;
}

void CudaLogUpGkrLayerSession::eval_round(std::span<const ExtField> eq_lo,
                                          std::span<const ExtField> eq_hi,
                                          ExtField lambda_k,
                                          std::array<ExtField, 3>& evals_out) {
    auto& ctx = iop_ctx();
    const size_t half = impl_->cur_len >> 1;
    ARCHZKP_CHECK(is_pow2_u64(eq_lo.size()) && is_pow2_u64(eq_hi.size()) && eq_lo.size() * eq_hi.size() == half);
    const uint32_t log2_n_lo = log2_exact_u64(eq_lo.size());
    const size_t lo_mask = eq_lo.size() - 1ULL;

    ctx.ensure_eq_bufs(eq_lo.size(), eq_hi.size());
    check_cuda(cudaMemcpyAsync(ctx.d_eq_lo, eq_lo.data(), eq_lo.size() * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.stream),
               "memcpy gkr_sess eq_lo");
    check_cuda(cudaMemcpyAsync(ctx.d_eq_hi, eq_hi.data(), eq_hi.size() * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.stream),
               "memcpy gkr_sess eq_hi");

    const unsigned num_blocks = static_cast<unsigned>(
        std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (half + 255ULL) / 256ULL));
    logup_gkr_round_evals_kernel<<<num_blocks, 256, 0, ctx.stream>>>(
        impl_->d_cur_p0.get(), impl_->d_cur_q0.get(), impl_->d_cur_p1.get(), impl_->d_cur_q1.get(),
        ctx.d_eq_lo, ctx.d_eq_hi, lo_mask, log2_n_lo, half, lambda_k, ctx.d_bout);
    check_cuda(cudaGetLastError(), "gkr_sess round_evals_kernel");
    reduce_block_sums_ext_k_kernel<3><<<1, 256, 0, ctx.stream>>>(ctx.d_bout, num_blocks, ctx.d_out4);
    check_cuda(cudaGetLastError(), "gkr_sess reduce3");
    check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_out4, 3ULL * sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy gkr_sess out3");
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr_sess eval");

    evals_out = {ctx.h_scalar_out[0], ctx.h_scalar_out[1], ctx.h_scalar_out[2]};
}

void CudaLogUpGkrLayerSession::fold_round(ExtField gamma_r) {
    auto& ctx = iop_ctx();
    const size_t nh = impl_->cur_len >> 1;
    ARCHZKP_CHECK(nh >= 1);
    const unsigned blocks = static_cast<unsigned>(std::min<size_t>((nh + 255ULL) / 256ULL, 65535ULL));
    logup_gkr_fold4_kernel<<<blocks, 256, 0, ctx.stream>>>(
        impl_->d_cur_p0.get(), impl_->d_cur_q0.get(), impl_->d_cur_p1.get(), impl_->d_cur_q1.get(),
        nh, gamma_r,
        impl_->d_nxt_p0.get(), impl_->d_nxt_q0.get(), impl_->d_nxt_p1.get(), impl_->d_nxt_q1.get());
    check_cuda(cudaGetLastError(), "gkr_sess fold4_kernel");

    std::swap(impl_->d_cur_p0, impl_->d_nxt_p0);
    std::swap(impl_->d_cur_q0, impl_->d_nxt_q0);
    std::swap(impl_->d_cur_p1, impl_->d_nxt_p1);
    std::swap(impl_->d_cur_q1, impl_->d_nxt_q1);
    impl_->cur_len = nh;
}

std::array<ExtField, 4> CudaLogUpGkrLayerSession::fetch_endpoints() {
    ARCHZKP_CHECK(impl_->cur_len == 1);
    auto& ctx = iop_ctx();
    check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[0], impl_->d_cur_p0.get(), sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy sess p0");
    check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[1], impl_->d_cur_q0.get(), sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy sess q0");
    check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[2], impl_->d_cur_p1.get(), sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy sess p1");
    check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[3], impl_->d_cur_q1.get(), sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy sess q1");
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync sess fetch_endpoints");
    return {ctx.h_scalar_out[0], ctx.h_scalar_out[1], ctx.h_scalar_out[2], ctx.h_scalar_out[3]};
}

}  // namespace archzkp::cuda
